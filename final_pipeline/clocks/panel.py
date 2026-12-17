"""Compare analysts on identical historical choices, with a 60+0 timing analysis.

Each hypothetical move inherits exactly the clocks remaining at James's actual
submission. This estimates the opponent's behavior under *equal own time*. No
timing information is supplied to the transformers or engines by this module.
"""
import argparse
import gzip
import io
import json
import hashlib
from pathlib import Path

import chess
import chess.pgn
import numpy as np
import pandas as pd
import torch

from final_pipeline.engine import load_model, policies
from final_pipeline.engine.sweep import Judge, STOCKFISH
from final_pipeline.transformers.audit import unseen
from .evaluate import cluster_info
from .predict import score_batch
from .replay import ARCHIVE, HERE, RUN

GHOST = HERE.parent/"ghost/choices.csv.gz"
DIRECT = HERE.parent/"transformers/results/moves.csv.gz"


def states(panel):
    by_id = {r["row_id"]:r for r in panel}
    games = {r["game_id"] for r in panel}
    boards = {}
    with gzip.open(ARCHIVE,"rt") as handle:
        for game in map(json.loads,handle):
            game_id = game["url"].rsplit("/",1)[1]
            if game_id not in games:
                continue
            pgn = chess.pgn.read_game(io.StringIO(game["pgn"]))
            board = pgn.board()
            for move in pgn.mainline_moves():
                rid = game_id+":"+str(board.ply())
                if rid in by_id:
                    assert board.fen()==by_id[rid]["fen"] and move.uci()==by_id[rid]["move_uci"]
                    boards[rid] = board.copy()
                board.push(move)
    assert set(boards)==set(by_id)
    return boards


def engine_actions(path, boards, device, sims):
    digest = hashlib.sha256(path.read_bytes()+str((sims, list(boards))).encode()).hexdigest()
    out = RUN / f"engine_{path.parent.name}_{sims}_{digest[:12]}.json"
    if out.exists():
        return json.loads(out.read_text())
    model = load_model(path,device=device)
    moves = {}
    for start in range(0,len(boards),64):
        keys = list(boards)[start:start+64]
        group = [boards[k] for k in keys]
        predictions = policies(model,group,sims=sims)
        moves.update({k:max(p,key=p.get) for k,p in zip(keys,predictions)})
    out.write_text(json.dumps(moves,indent=1)+"\n")
    return moves


def actions(panel, boards, direct=False, engines=False, device="cpu", search=400):
    choices = {"James":{r["row_id"]:r["move_uci"] for r in panel}}
    ghost = pd.read_csv(GHOST)
    for name,g in ghost.groupby("model"):
        choices["ghost_"+name] = dict(zip(g.row_id,g.top_uci))
    if direct:
        tf = pd.read_csv(DIRECT)
        tf = tf[tf.split=="test"]
        for name,g in tf.groupby("model"):
            choices[name] = dict(zip(g.row_id,g.uci))
    if engines:
        for name in ["A","B"]:
            path = HERE.parent/f"engine/results/{name}/r024.pt"
            for n in (0, search):
                choices[f"engine_{name}_{n}"] = engine_actions(path, boards, device, n)
    for name,group in choices.items():
        assert set(group)==set(boards),name
    return choices


def grade(panel, boards, choices, engine):
    scores, query, keys = {}, [], []
    sf = Judge(RUN/"forced.jsonl",engine)
    try:
        for i,r in enumerate(panel):
            key = r["row_id"]
            b = boards[key]
            for m in sorted(set(d[key] for d in choices.values())):
                move = b.parse_uci(m)
                score = sf.score(r,b,m)
                loss = max(0.,float(r["best_expected_score"])-score)
                scores[key,m] = dict(loss=loss,check=int(b.gives_check(move)),value=score,
                                      mistake=int(loss>=.10-1e-9),match=int(m==r["best_move_uci"]))
                if r["format"]=="bullet" and float(r["base_seconds"])==60 and float(r["increment_seconds"])==0:
                    query.append((b,move,float(r["post_clock_seconds"]),float(r["opponent_pre_clock_seconds"])))
                    keys.append((key,m))
            if (i+1)%200==0:
                print(i+1,"boards",len(scores),"candidate moves",flush=True)
    finally:
        sf.close()
    for k,row in zip(keys,score_batch(query)):
        assert scores[k]["check"]==row.pop("check")
        row.pop("uci")
        scores[k].update(row)
    out = []
    for r in panel:
        key = r["row_id"]
        for name,d in choices.items():
            m = d[key]
            out.append(dict(row_id=key,game_id=r["game_id"],format=r["format"],model=name,uci=m,
                            pre_s=float(r["pre_clock_seconds"]),post_s=float(r["post_clock_seconds"]),
                            opponent_s=float(r["opponent_pre_clock_seconds"]),**scores[key,m]))
    return pd.DataFrame(out)


def summarize(df):
    out, contrasts = [], []
    bullet = df[df.flag_win.notna()]
    windows = {"all_bullet":df[df.format=="bullet"],"rapid":df[df.format=="rapid"],
               "60+0":bullet,"last10":bullet[bullet.opponent_s<=10]}
    for name, panel in windows.items():
        fields = ["loss","check","mistake","match"]
        if name in ("60+0","last10"):
            fields += ["reply_s","flag_win"]
        grouped = {k:g.set_index("row_id").sort_index() for k,g in panel.groupby("model")}
        for label, subset in grouped.items():
            record = dict(group=name,model=label,n=len(subset),games=subset.game_id.nunique(),
                          with_reply_prediction=subset.reply_s.notna().sum() if "reply_s" in fields else None)
            record.update({f:subset[f].mean() for f in fields})
            out.append(record)
            references = ["James","ghost_original","B_supervised","encoder_primary","decoder_primary"]
            references.extend(k for k in grouped if k.startswith("engine_"))
            for ref in references:
                if ref not in grouped or label==ref:
                    continue
                base = grouped[ref]
                assert subset.index.equals(base.index) and subset.index.is_unique
                for f in fields:
                    diff = (subset[f]-base[f]).dropna()
                    used = subset.loc[diff.index]
                    change=cluster_info(used, diff)
                    contrasts.append(dict(group=name,model=label,reference=ref,field=f,n=len(diff),
                        games=used.game_id.nunique(),mean_change=change["mean"],
                        low=change["ci95"][0],high=change["ci95"][1]))
    return pd.DataFrame(out), pd.DataFrame(contrasts)


def run(engine, direct=False, engines=False, device="cpu", search=400):
    torch.set_num_threads(2)
    panel = [r for r in unseen() if r["split"]=="test"]
    boards = states(panel)
    choices = actions(panel, boards, direct, engines, device, search)
    df = grade(panel, boards, choices, engine)
    table, differences = summarize(df)
    df.to_csv(RUN/"panel.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    table.to_csv(RUN/"panel_means.csv",index=False)
    differences.to_csv(RUN/"panel_contrasts.csv",index=False)
    print(table[table.group=="60+0"].to_string(index=False))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engine",type=Path,default=STOCKFISH)
    p.add_argument("--direct",action="store_true",help="Include transformer and supervised results")
    p.add_argument("--engines",action="store_true",help="Include final self-play checkpoints")
    p.add_argument("--device",default="cpu")
    p.add_argument("--search",type=int,default=400)
    run(**vars(p.parse_args()))
