"""Final paired scores and transparent checkpoint selection for B and its extra control."""
import json

import numpy as np
import pandas as pd

from .network import RUN, SEED
from .sweep import OUT, write_records, bootstrap


def read_checkpoints():
    raw = []
    histories = {}
    for arm in ("A","B","anchored"):
        curve = json.loads((RUN/arm/"curve.json").read_text())
        histories[arm] = [curve["before"]]+curve["history"]
        for stage in range(25):
            path = OUT/"rounds"/f"{arm}{stage:03}.json"
            d = json.loads(path.read_text())
            for r in d:
                r["stage"] = stage
                raw.append(r)
    return pd.DataFrame(raw),histories


def run():
    df,histories = read_checkpoints()
    comparisons,milestone,method = [],[],[]
    for fmt in ("bullet","rapid","pooled"):
        f = df if fmt=="pooled" else df[df.format==fmt]
        for sims in [0,400]:
            table = f[f.sims==sims].pivot(index="row_id",columns=["model","stage"],values="loss")
            assert not table.isna().any().any()
            idx = np.random.default_rng(SEED).integers(len(table),size=(5000,len(table)))
            for arm in ("A","B","anchored"):
                series = table[arm].mean()
                best = int(series.idxmin())
                objective_epoch = min(range(25),key=lambda k:histories[arm][k]["objective"])
                for label,stage in [("before",0),("best_loss",best),("best_joint_validation",objective_epoch),
                                    ("fixed_final",24)]:
                    entry = histories[arm][stage]
                    method.append(dict(format=fmt,sims=sims,model=arm,selection=label,round=stage,
                                       expected_loss=series[stage],n=len(table),
                                       validation_objective=entry["objective"],
                                       validation_top1=entry["top1"]))
                for stage in range(25):
                    y = table[arm,stage].values
                    lo,hi = bootstrap(y,idx)
                    delta = y-table[arm,0].values
                    dl,dh = bootstrap(delta,idx)
                    milestone.append(dict(format=fmt,sims=sims,model=arm,round=stage,n=len(table),
                                          loss=y.mean(),lo=lo,hi=hi,delta_initial=delta.mean(),
                                          delta_lo=dl,delta_hi=dh))
            for one,two in [(("B",24),("A",24)),(("B",24),("B",0)),
                            (("A",24),("A",0)),(("anchored",24),("B",24)),
                            (("anchored",24),("B",0)),(("B",12),("B",0))]:
                a,b = table[one].values,table[two].values
                low,high = bootstrap(a-b,idx)
                comparisons.append(dict(format=fmt,sims=sims,n=len(table),first=f"{one[0]}{one[1]}",
                                        second=f"{two[0]}{two[1]}",first_loss=a.mean(),second_loss=b.mean(),
                                        delta=(a-b).mean(),lo=low,hi=high,better=int((a<b).sum()),
                                        tied=int((a==b).sum()),worse=int((a>b).sum())))
    write_records(OUT/"checkpoint_selection.csv",method)
    write_records(OUT/"checkpoint_quality.csv",milestone)
    write_records(OUT/"checkpoint_differences.csv",comparisons)


if __name__=="__main__":
    run()
