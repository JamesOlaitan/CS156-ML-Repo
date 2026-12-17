"""Reproduce the lightning-talk recaptures and the legal rook counterfactual."""
import argparse
import ctypes as ct
import csv
import gzip
import json

import chess
import chess.engine
import numpy as np
import torch

from .network import MOVES, RUN, load_model, encode, move_id
from .search import Trees, REVERSED
from .supervise import CORPUS
from .sweep import STOCKFISH

FEN = "rn1q1rk1/pp2ppbp/3p2p1/2pPn3/2P1P3/2N2b2/PP2BPPP/R1BQR1K1 w - - 0 11"


def cases():
    with gzip.open(CORPUS, "rt") as f:
        examples = {r["row_id"]:chess.Board(r["fen"]) for r in csv.DictReader(f)
                    if r["game_id"]=="78419397331"}
    early = examples["78419397331:24"]
    late = examples["78419397331:30"]
    other = early.copy()
    for san in ("Nc3","Nd5","Nxd5","cxd5","Rb1","Nf6"):
        other.push_san(san)
    return [("recapture",chess.Board(FEN),["e2f3","g2f3"]),
            ("early",early,["c2h7"]),("c_file",late,["c2h7"]),
            ("b_file",other.copy(stack=False),["c2h7"])]


def inspect_branch(trees, board, path=()):
    b = board.copy()
    ids = []
    for uci in path:
        ids.append(move_id(b,b.parse_uci(uci)))
        b.push_uci(uci)
    keys = np.array(ids,np.int32)
    info = np.empty(3,np.float32)
    data = np.empty((256,4),np.float32)
    function = trees.lib.branch
    ptr = ct.c_void_p
    function.argtypes = [ptr,ct.c_int,ptr,ct.c_int,ptr,ptr]
    function.restype = ct.c_int
    n = function(trees.handle,0,keys.ctypes.data,len(ids),info.ctypes.data,data.ctypes.data)
    if n<0:
        return None
    vocab = MOVES if b.turn else REVERSED
    actions = {}
    for action, count, prior, total in data[:n].tolist():
        uci = vocab[int(action)]
        actions[uci] = dict(san=b.san(b.parse_uci(uci)), visits=int(count),
                            prior=prior, q=total/count if count else None, total=total)
    return dict(fen=b.fen(), value=float(info[0]), n=int(info[1]), terminal=bool(info[2]),
                edges=actions)


@torch.inference_mode()
def trace(model, board, candidates):
    x = torch.from_numpy(encode(board)[None])
    logits, value = model(x)
    latent = model.stem(x)
    for block in model.blocks:
        latent = block(latent)
    features = model.policy(latent)[0].flatten(1)
    legal = [move_id(board,m) for m in board.legal_moves]
    norm = logits[0,legal].logsumexp(0).item()
    pool = Trees([board])
    pool.run(model,sims=8)
    first = inspect_branch(pool,board)
    pick = max(first["edges"],key=lambda m:first["edges"][m]["prior"])
    leaf = inspect_branch(pool,board,[pick])
    assert leaf is not None
    edge = first["edges"][pick]
    assert abs(edge["q"]+leaf["value"]) < 1e-5
    first_path = dict(move=pick, prior=edge["prior"], u=1.6*edge["prior"],
                      unvisited_q=value.item()-.15,
                      puct=value.item()-.15+1.6*edge["prior"],
                      child_value=leaf["value"], parent_q=edge["q"], edge_visits=edge["visits"],
                      first_batch={m:r["visits"] for m,r in first["edges"].items() if r["visits"]})
    direct = {}
    for m in dict.fromkeys(candidates+[pick]):
        move = board.parse_uci(m)
        action = move_id(board,move)
        a,b = move.from_square, move.to_square
        assert board.turn
        q,k = features[:8,a],features[8:16,b]
        dot = (q*k).sum().item()
        start,end = features[16,a].item(), features[17,b].item()
        bias = model.action_bias[action].item()
        score = dot/np.sqrt(8)+start+end+bias
        assert abs(score-logits[0,action].item())<1e-5
        direct[m] = dict(san=board.san(move),index=action,src=q.tolist(),dst=k.tolist(),
                         dot=dot,from_bias=start,to_bias=end,action_bias=bias,logit=score,
                         prior=float(np.exp(score-norm)))
        assert abs(direct[m]["prior"]-first["edges"][m]["prior"])<1e-5
    snapshots = {}
    for sims, extra in [(400,392),(800,400)]:
        pool.run(model,sims=extra)
        root = inspect_branch(pool,board)
        assert sum(e["visits"] for e in root["edges"].values())==sims
        winner = max(root["edges"],key=lambda m:root["edges"][m]["visits"])
        root["winner"] = winner
        root["children"] = {m:inspect_branch(pool,board,[m])
                            for m in dict.fromkeys(candidates+[winner])}
        snapshots[sims] = root
    pool.close()
    return dict(fen=board.fen(), side_value=value.item(), logsumexp=norm,
                legal=len(legal), direct=direct, first_path=first_path, snapshots=snapshots)


def scores(positions, sf):
    out = {}
    with chess.engine.SimpleEngine.popen_uci(str(sf)) as engine:
        engine.configure({"Threads":1,"Hash":32,"Skill Level":20,"UCI_ShowWDL":True})
        for key,b,candidates in positions:
            out[key] = {}
            for move in ["best"]+candidates:
                forced = [b.parse_uci(move)] if move!="best" else None
                line = engine.analyse(b,chess.engine.Limit(nodes=250000),game=object(),root_moves=forced)
                wdl = line["wdl"].pov(b.turn)
                out[key][move] = dict(cp=line["score"].pov(b.turn).score(),
                                      expected=wdl.expectation(), nodes=line["nodes"],
                                      pv=b.variation_san(line["pv"][:8]))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--names",nargs="+",default=["init","supervised","A","B"])
    p.add_argument("--sf",default=STOCKFISH)
    args = p.parse_args()
    torch.set_num_threads(1)
    positions = cases()
    folder = RUN/"trace"
    folder.mkdir(parents=True,exist_ok=True)
    if not (folder/"stockfish.json").exists():
        (folder/"stockfish.json").write_text(json.dumps(scores(positions,args.sf),indent=2))
    for name in args.names:
        model = load_model(name)
        out = {key:trace(model,b,candidates) for key,b,candidates in positions}
        (folder/f"{name}.json").write_text(json.dumps(out,indent=2))
        r = out["recapture"]
        print(name,r["first_path"],r["snapshots"][400]["winner"])


if __name__=="__main__":
    main()
