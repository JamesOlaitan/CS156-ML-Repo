"""Score each completed checkpoint on the identical paired validation panel."""
import argparse
import json
import time

import torch

from .network import RUN, load_model
from .sweep import (OUT, BUDGETS, STOCKFISH, Judge, choose, sample, replay,
                    run, summarize, write_records)


def progress(rounds,device,sf,wait,names=("A","B")):
    torch.set_num_threads(1)
    panel = sample()
    boards = replay(panel)
    fields = ("row_id","game_id","format","fen","best_move_uci","best_expected_score",
              "move_uci","played_expected_score")
    selected = [{k:r[k] for k in fields} for r in panel]
    directory = OUT/"rounds"
    directory.mkdir(exist_ok=True,parents=True)
    for stage in range(rounds+1):
        for name in names:
            path = RUN/name/f"r{stage:03}.pt" if stage else RUN/("init.pt" if name=="A" else "supervised.pt")
            save = directory/f"{name}{stage:03}.json"
            if save.exists():
                continue
            while wait and not path.exists():
                time.sleep(12)
            if not path.exists():
                raise FileNotFoundError(path)
            model = load_model(path,device=device)
            output = []
            judge = Judge(OUT/("supplement.jsonl" if name=="anchored" else "forced.jsonl"),sf)
            try:
                for sims in [0,400]:
                    preds = choose(model,boards,sims,32,False)
                    for r,b,pred in zip(selected,boards,preds):
                        value = judge.score(r,b,pred["move"])
                        output.append(dict(model=name,variant=f"r{stage:03}",sims=sims,depth=32,
                                           uniform=False,device=device,expected=value,
                                           loss=max(0.,float(r["best_expected_score"])-value),**r,**pred))
            finally:
                judge.close()
            temp = save.with_suffix(".tmp")
            temp.write_text(json.dumps(output))
            temp.replace(save)
            print(name,stage,"scored",flush=True)
    table = []
    for name in names:
        rows = [r for path in sorted(directory.glob(name+"*.json"))
                for r in json.loads(path.read_text())]
        for sims in (0,400):
            subset = [r for r in rows if r["sims"]==sims]
            table.extend(dict(**r,sims=sims) for r in summarize(subset,name))
    write_records(OUT/("progress_anchored.csv" if names==("anchored",) else "progress.csv"),table)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rounds",type=int,default=24)
    p.add_argument("--device",default="cpu")
    p.add_argument("--sf",default=STOCKFISH)
    p.add_argument("--wait",action="store_true")
    p.add_argument("--sweep",action="store_true")
    p.add_argument("--anchored",action="store_true")
    opts = p.parse_args()
    names = ("anchored",) if opts.anchored else ("A","B")
    progress(opts.rounds,opts.device,opts.sf,opts.wait,names)
    if opts.sweep:
        for name in names:
            path = RUN/name/f"r{opts.rounds:03}.pt"
            settings = [(("uniform" if u else "learned")+f"_{s}_d{d}" if s else "direct",
                         path,(s,d,u)) for s,d,u in BUDGETS]
            run(name,settings,opts.device,opts.sf)


if __name__=="__main__":
    main()
