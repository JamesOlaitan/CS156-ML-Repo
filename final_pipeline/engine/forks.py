"""One-factor training ablations from B's frozen supervised seed.

All settings spend 4,915,200 new PUCT traversals and 192 gradient steps.
Depth caps can return a cached value. Report the number of neural evaluations
and actual elapsed seconds rather than assuming equal wall-clock cost.
"""
import argparse
import shutil
import torch

from .network import RUN, SEED
from .selfplay import one_round, validation
from .sweep import OUT, FIXED, STOCKFISH, run, write_records

ARMS = (("base",400,32),("s200",200,32),("s800",800,32),
        ("cap2",400,2),("cap4",400,4),("cap8",400,8))


def compare(device, sf=STOCKFISH):
    torch.set_num_threads(1)
    valid = validation(device)
    folder = RUN/"forks"
    folder.mkdir(exist_ok=True)
    records = []
    settings = []
    for label,sims,depth in ARMS:
        if label=="base":
            path = RUN/"B"/"r002.pt"
            if not path.exists():
                raise FileNotFoundError("Run two matched self-play rounds first")
            shutil.copyfile(path,folder/"base.pt")
        else:
            opts = argparse.Namespace(
                arm=label, arms=[label], run=str(folder), device=device, start="supervised",
                games=64, plies=96*400//sims, rounds=2, sims=sims, depth=depth, width=8,
                limit=512, seed=SEED, batch=128, updates=96, replay=24576, lr=.00035)
            for i in [1,2]:
                one_round(opts, valid, i)
        path = folder/f"{label}.pt"
        settings.append((label,path,FIXED[0]))
        ckpt = torch.load(path,map_location="cpu",weights_only=True)
        h = ckpt["history"]
        assert h[-1]["simulations"]==4915200 and h[-1]["updates"]==192
        records.append(dict(variant=label, sims=sims, depth=depth,
                            decisions=h[-1]["generated"], simulations=h[-1]["simulations"],
                            updates=h[-1]["updates"], seconds=h[-1]["total_seconds"],
                            neural_inputs=sum(r["leaves"] for r in h),
                            inherited=sum(r["reused"] for r in h),
                            max_depth=max(r["max_depth"] for r in h),
                            mean_depth=sum(r["mean_depth"] for r in h)/2,
                            breadth=sum(r["mean_breadth"] for r in h)/2,
                            capped=sum(r["cap_fraction"] for r in h)/2,
                            outcomes=sum(r["ended"]-r["cut"] for r in h),
                            ended_decisive=sum(r["decisive"] for r in h),
                            direct_top1=h[-1]["top1"], direct_nll=h[-1]["nll"]))
        write_records(folder/"training.csv",records)
    run("forks",settings,device,sf)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device",default="cpu")
    p.add_argument("--sf",default=STOCKFISH)
    args = p.parse_args()
    compare(args.device,args.sf)
