"""Pair a recorded forcing move with a legal alternative on the identical board."""
import argparse
import gzip
import io
import json
from pathlib import Path

import chess
import chess.engine
import chess.pgn
import pandas as pd

from .predict import score_batch
from .replay import ARCHIVE, RUN, VALUE
from .evaluate import cluster_info


def new_threat(board, m):
    other = not board.turn
    prior = board.attacks_mask(m.from_square)
    board.push(m)
    try:
        cost = VALUE[board.piece_type_at(m.to_square)]
        hits = board.attacks_mask(m.to_square) & board.occupied_co[other] & ~prior
        return any(VALUE[board.piece_type_at(q)] > cost for q in chess.scan_forward(hits))
    finally:
        board.pop()


def cases():
    frame = pd.read_csv(RUN/"predictions.csv.gz").set_index("row_id")
    with gzip.open(ARCHIVE,"rt") as file:
        for meta in map(json.loads,file):
            if meta["split"]!="test" or meta["time_control"]!="60":
                continue
            g = chess.pgn.read_game(io.StringIO(meta["pgn"]))
            board = g.board()
            for i,m in enumerate(g.mainline_moves()):
                rid = meta["url"].rsplit("/",1)[1]+":"+str(i)
                if rid in frame.index:
                    r = frame.loc[rid]
                    if r.check or r.threat:
                        label = "check" if r.check else "threat"
                        candidates = [a for a in board.legal_moves if not board.gives_check(a)
                                      and (label=="check" or not new_threat(board,a))]
                        if candidates:
                            yield board.copy(), m, r, label, candidates
                board.push(m)


def grade(engine, board, nodes, roots=None):
    result = engine.analyse(board, chess.engine.Limit(nodes=nodes), root_moves=roots, game=object())
    return result["pv"][0], result["wdl"].pov(board.turn).expectation()


def record(engine, board, played, r, label, candidates, nodes):
    best, quality = grade(engine, board, nodes)
    alt, _ = grade(engine, board, nodes, candidates)
    # Force both candidate roots under identical budgets, independent of discovery.
    _, observed = grade(engine, board, nodes, [played])
    _, alternative = grade(engine, board, nodes, [alt])
    reference = max(quality,observed,alternative)
    return dict(game_id=str(r.game_id),row_id=r.name,kind=label,fen=board.fen(),own_s=r.own_s,
                opponent_s=r.opponent_s,actual_elapsed_s=r.own_elapsed_s,actual_reply_s=r.reply_s,
                result=r.ending,played=board.san(played),alternative=board.san(alt),
                played_uci=played.uci(),alternative_uci=alt.uci(),best=board.san(best),
                nodes=nodes,reference=reference,played_score=observed,alternative_score=alternative,
                played_loss=reference-observed, alternative_loss=reference-alternative)


def summarize(df):
    data = {}
    for kind in ["check","threat"]:
        sample = df[df.kind==kind]
        block = dict(comparable=len(sample))
        for tol in [.01,.02,.05]:
            viable = sample[sample.alternative_loss<=tol+1e-9]
            both = viable[viable.played_loss<=tol+1e-9]
            for key,g in (("alternative",viable), ("both",both), ("late",viable[viable.opponent_s<=10])):
                record = dict(n=len(g),games=g.game_id.nunique(),submitted_replies=int(g.actual_reply_s.notna().sum()))
                if len(g):
                    record.update(gave_up_tenth=int((g.played_loss>=.10-1e-9).sum()),
                                  actual_reply_mean=float(g.actual_reply_s.mean()),
                                  longer_reply=int((g.reply_diff>0).sum()),
                                  played_better_on_clock=int((g.flag_diff>0).sum()),
                                  worse_chess_better_clock=int(((g.flag_diff>0)&(g.score_diff<0)).sum()))
                    for suffix in ("reply","flag","score"):
                        record[suffix+"_diff"] = cluster_info(g, g[suffix+"_diff"])
                block[f"{key}_{tol}"] = record
        data[kind] = block
    return data


def run(executable, nodes=25_000):
    results, queries = [], []
    with chess.engine.SimpleEngine.popen_uci(str(executable)) as engine:
        engine.configure({"Threads":1, "Hash":64, "UCI_ShowWDL":True})
        for board, m, r, label, candidates in cases():
            row = record(engine, board, m, r, label, candidates, nodes)
            alt = board.parse_uci(row["alternative_uci"])
            for move in [m,alt]:
                queries.append((board,move,r.own_s,r.opponent_s))
            results.append(row)
            if len(results)%100==0:
                print(len(results),"pairs",flush=True)
    paired = pd.DataFrame(results)
    predictions = score_batch(queries)
    for label, field in (("reply","reply_s"),("flag","flag_win"),("options","reply_count")):
        paired["played_"+label] = [r[field] for r in predictions[::2]]
        paired["alternative_"+label] = [r[field] for r in predictions[1::2]]
    for s in ["reply","flag","score"]:
        paired[s+"_diff"] = paired["played_"+s]-paired["alternative_"+s]
    paired.to_csv(RUN/"pairs.csv",index=False)
    comparable = paired[paired.alternative_options>0]
    summary = summarize(comparable)
    summary["terminal_alternatives_removed"] = len(paired)-len(comparable)
    (RUN/"alternatives.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    print(summary["check"]["alternative_0.02"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engine",required=True,type=Path)
    p.add_argument("--nodes",default=25_000,type=int)
    args = p.parse_args()
    run(args.engine,args.nodes)
