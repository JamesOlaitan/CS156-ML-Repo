"""Verify recorded self-play against python-chess and compare learning budgets."""
import argparse
from collections import Counter
import gzip
import json

import torch

from .network import RUN, move_id
from .selfplay import opening, ending
from .sweep import write_records


def verify(arm, last=24, root=RUN):
    path = root/arm/f"r{last:03}.pt"
    saved = torch.load(path,map_location="cpu",weights_only=True)
    state = saved["state"]
    opts = saved["settings"]
    serial = [0]*opts["games"]
    lengths = [0]*opts["games"]
    boards = [opening(i,0,opts["seed"]) for i in range(opts["games"])]
    decisions = inherited = 0
    unique = set()
    ended = {}
    for stage in range(1,last+1):
        path = root/arm/f"r{stage:03}.jsonl.gz"
        with gzip.open(path,"rt") as f:
            for j,row in enumerate(map(json.loads,f)):
                slot = j%len(boards)
                board = boards[slot]
                gid = f"{slot}:{serial[slot]}"
                assert row["game"]==gid and row["ply"]==lengths[slot]
                assert board.fen(en_passant="fen")==row["fen"]
                assert set(row["ids"])=={move_id(board,m) for m in board.legal_moves}
                assert len(row["ids"])==len(row["visits"])==len(set(row["ids"]))
                assert min(row["visits"])>=0
                assert sum(row["visits"])==opts["sims"]+row["reused"]
                assert row["max_depth"]<=opts["depth"]
                action = move_id(board,board.parse_uci(row["uci"]))
                assert row["visits"][row["ids"].index(action)]>0
                unique.add(" ".join(row["fen"].split()[:4]))
                decisions+=1
                inherited+=row["reused"]
                board.push_uci(row["uci"])
                lengths[slot]+=1
                out = ending(board,lengths[slot],opts["limit"])
                if out:
                    reason,winner = out
                    ended[gid] = dict(reason=reason,winner=winner,plies=lengths[slot])
                    serial[slot]+=1
                    lengths[slot]=0
                    boards[slot]=opening(slot,serial[slot],opts["seed"])
        rec = saved["history"][stage-1]
        assert decisions==rec["generated"]
        assert decisions*opts["sims"]==rec["simulations"]
        assert inherited==sum(x["reused"] for x in saved["history"][:stage])
    assert ended==state["outcomes"] and lengths==state["lengths"] and serial==state["count"]
    assert [[m.uci() for m in b.move_stack] for b in boards]==state["history"]
    reasons = Counter(row["reason"] for row in ended.values())
    masked = sum(lengths)+sum(g["plies"] for g in ended.values() if g["reason"]=="CUT")
    return dict(arm=arm,rounds=last,positions=decisions,distinct_positions=len(unique),
                simulations=decisions*opts["sims"],inherited=inherited,
                new_inputs=sum(h["leaves"] for h in saved["history"]),
                updates=last*opts["updates"],reasons=dict(reasons),ended=len(ended),
                completed=len(ended)-reasons["CUT"],live=sum(n>0 for n in lengths),
                decisive=sum(g["winner"] is not None for g in ended.values()),
                white_wins=sum(g["winner"]==1 for g in ended.values()),
                black_wins=sum(g["winner"]==0 for g in ended.values()),
                unresolved_positions=masked,resolved_positions=decisions-masked,
                seconds=rec["total_seconds"],
                learning_seconds=sum(h["learning_s"] for h in saved["history"]))


def clocks(last=24):
    """Use the last completed checkpoint within a common wall budget, without interpolation."""
    epochs = [json.loads(s) for s in (RUN/"supervised.jsonl").read_text().splitlines()]
    stage = min(epochs,key=lambda x:x["objective"])
    all_snapshots = {}
    for arm in ("A","B"):
        curve = json.loads((RUN/arm/"curve.json").read_text())
        initial = dict(round=0,total_seconds=0,generated=0,updates=0,simulations=0,**curve["before"])
        all_snapshots[arm] = [initial]+curve["history"][:last]
    records = []
    for definition,offset in [("to_chosen_epoch",stage["train_seconds"]),
                              ("including_early_stopping",epochs[-1]["train_seconds"])]:
        maximum = min(all_snapshots["A"][-1]["total_seconds"],
                      all_snapshots["B"][-1]["total_seconds"]+offset)
        for limit in [t for t in (60,120,300,600,900,1200,1500) if t<maximum]+[maximum]:
            for arm,items in all_snapshots.items():
                charge = offset if arm=="B" else 0
                row = max((v for v in items if v["total_seconds"]+charge<=limit),
                          key=lambda x:x["round"])
                records.append(dict(charge=definition,limit_s=limit,model=arm,
                                    used_s=row["total_seconds"]+charge,supervised_s=charge,
                                    **{k:row[k] for k in
                                       ("round","generated","updates","simulations","top1","top3","nll","mse")}))
    write_records(RUN/"equal_seconds.csv",records)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--rounds",type=int,default=24)
    p.add_argument("--anchored", action="store_true", help="Audit only the additional mixed-replay training run.")
    args=p.parse_args()
    if args.anchored:
        summary = verify("anchored",args.rounds)
        destination = RUN/"anchored_audit.json"
    else:
        summary = [verify(arm,args.rounds) for arm in ("A","B")]
        destination = RUN/"selfplay_audit.json"
        clocks(args.rounds)
    print(json.dumps(summary,indent=2))
    destination.write_text(json.dumps(summary,indent=2))
