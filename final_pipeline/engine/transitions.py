"""Paired search effects, including changes that help and changes that hurt."""
import argparse
import json
import chess
import numpy as np
import pandas as pd

from .sweep import OUT, SEED, bootstrap, digest, write_records


def run(names):
    pairs = [("direct",f"learned_{n}_d32") for n in [25,50,100,200,400,800]]
    pairs += [(f"learned_{n}_d32",f"learned_{2*n}_d32") for n in (25,50,100,200,400)]
    pairs += [(f"uniform_{n}_d32",f"learned_{n}_d32") for n in (400,800)]
    pairs += [(f"learned_400_d{d}",f"learned_400_d{2*d}") for d in [2,4,8,16]]
    data,examples = [],[]
    for arm in names:
        scores = pd.read_csv(OUT/f"{arm}_decisions.csv")
        for fmt in ("bullet","rapid","pooled"):
            part = scores if fmt=="pooled" else scores[scores.format==fmt]
            losses = part.pivot(index="row_id",columns="variant",values="loss")
            moves = part.pivot(index="row_id",columns="variant",values="move")
            n = len(losses)
            index = np.random.default_rng(SEED).integers(n,size=(5000,n))
            for start,end in pairs:
                delta = losses[start]-losses[end]
                lo,hi = bootstrap(delta.to_numpy(),index)
                data.append(dict(model=arm,format=fmt,before=start,after=end,n=n,
                                 changed=int((moves[start]!=moves[end]).sum()),
                                 improved=int((delta>0).sum()),worsened=int((delta<0).sum()),
                                 same_score=int((delta==0).sum()),improved_010=int((delta>=.1).sum()),
                                 worsened_010=int((delta<=-.1).sum()),
                                 gain=delta.mean(),lo=lo,hi=hi))
                if fmt=="pooled" and start=="direct" and end=="learned_400_d32":
                    for sign,label in [(1,"help"),(-1,"harm")]:
                        ids = delta.index[sign*delta>=.1]
                        if not len(ids):
                            continue
                        selected = min(ids,key=digest)
                        row = part[part.row_id==selected].iloc[0]
                        b = chess.Board(row.fen)
                        before = moves.loc[selected,start]
                        after = moves.loc[selected,end]
                        examples.append(dict(model=arm,effect=label,row_id=selected,fen=row.fen,
                                             direct=before,direct_san=b.san(b.parse_uci(before)),
                                             searched=after,searched_san=b.san(b.parse_uci(after)),
                                             direct_loss=losses.loc[selected,start],
                                             searched_loss=losses.loc[selected,end],
                                             best=row.best_move_uci,change=delta[selected]))
    write_records(OUT/"transitions.csv",data)
    write_records(OUT/"worked_search.csv",examples)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--models",nargs="+",default=["A","B","supervised","anchored"])
    run(p.parse_args().models)
