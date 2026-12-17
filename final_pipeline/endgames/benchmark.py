"""One CPU thread. Score the frozen players without access to attribution or labels."""
import os
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS","MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import csv
import json
import time
import chess
import torch
from .panel import HERE, PANEL, MANIFEST, digest
from .. import engine, transformers

BATCH = 32
CONFIG = {"A":[0,400,800],"B":[0,400,800],"supervised":[0,400,800],
          "anchored":[400],"encoder":[0],"decoder":[0]}


def record(row, name, budget, policy, visits=None):
    scores = row["move_wdl"]
    assert set(scores)==set(policy)
    if visits is not None:
        assert sum(visits.values())==budget
    chosen = max(policy,key=policy.get)
    return dict(id=row["id"],task=row["task"],turn=row["turn"],player=name,budget=budget,
                move=chosen,san=row["san"][chosen],wdl=scores[chosen],
                retained=int(scores[chosen]==row["wdl"]),legal=len(scores),
                optimal=sum(s==row["wdl"] for s in scores.values()),
                weights=json.dumps(visits if visits is not None else {u:float(p) for u,p in policy.items()}))


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    checksum = digest(PANEL.read_bytes())
    assert checksum==json.loads(MANIFEST.read_text())["panel_sha256"]
    rows = json.loads(PANEL.read_text())
    assert len(rows)==256
    results, hashes = [],{}
    for player,budgets in CONFIG.items():
        start = time.monotonic()
        transformer = player in ("encoder","decoder")
        folder = "transformers/results/primary" if transformer else "engine/results"
        path = HERE.parent/folder/(player+".pt")
        hashes[player] = digest(path.read_bytes())
        net = (transformers if transformer else engine).load_model(player,"cpu")
        assert not net.training and next(net.parameters()).device.type=="cpu"
        for i in range(0,len(rows),BATCH):
            part = rows[i:i+BATCH]
            boards = [chess.Board(r["fen"]) for r in part]
            if 0 in budgets:
                policies = (transformers if transformer else engine).policies(net,boards)
                results.extend(record(r,player,0,p) for r,p in zip(part,policies,strict=True))
            if 400 in budgets:
                trees = engine.Trees(boards)
                try:
                    for budget in budgets:
                        if budget==0:
                            continue
                        # At 800 continue the same noise-free searches from visit 401.
                        searched = trees.results(net,sims=400,width=8,depth=32)
                        for root,r in zip(searched,part,strict=True):
                            assert root.reused==budget-400
                            results.append(record(r,player,budget,root.policy,root.visits))
                        if i==0 and budget==800:
                            fresh = engine.search(net,boards,sims=800,width=8,depth=32)
                            assert all(a.visits==b.visits for a,b in zip(fresh,searched,strict=True))
                finally:
                    trees.close()
            if i==0:
                print(player,"first batch",round(time.monotonic()-start,1),"s",flush=True)
        print(player,"done",round(time.monotonic()-start,1),"s",flush=True)
    assert len(results)==len(rows)*sum(map(len,CONFIG.values()))
    with (HERE/"choices.csv").open("w",newline="") as f:
        out = csv.DictWriter(f,fieldnames=list(results[0]))
        out.writeheader()
        out.writerows(results)
    metadata = dict(panel_sha256=checksum,weights_sha256=hashes,batch=BATCH,device="cpu",
                    threads=torch.get_num_threads(),torch=str(torch.__version__),chess=chess.__version__)
    (HERE/"run.json").write_text(json.dumps(metadata,indent=2)+"\n")


if __name__=="__main__":
    run()
