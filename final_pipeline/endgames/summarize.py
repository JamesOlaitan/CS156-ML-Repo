"""Compute exact retention and stratified, paired resampling intervals."""
import csv
import json
import numpy as np
from .panel import HERE, PANEL, digest

ORDER = ["uniform","A","A400","A800","B","B400","B800","supervised",
         "supervised400","supervised800","anchored400","encoder","decoder"]


def write(name,values):
    with (HERE/name).open("w",newline="") as handle:
        out=csv.DictWriter(handle,list(values[0]))
        out.writeheader()
        out.writerows(values)


def main():
    rows=json.loads(PANEL.read_text())
    assert digest(PANEL.read_bytes())==json.loads((HERE/"run.json").read_text())["panel_sha256"]
    chosen={}
    with (HERE/"choices.csv").open() as handle:
        for row in csv.DictReader(handle):
            key=row["player"]+("" if row["budget"]=="0" else row["budget"])
            pos=int(row["id"])-1
            trial=rows[pos]
            assert (pos,key) not in chosen
            assert int(row["wdl"])==trial["move_wdl"][row["move"]]
            assert int(row["retained"])==int(trial["wdl"]==int(row["wdl"]))
            assert trial["san"][row["move"]]==row["san"]
            weights=json.loads(row["weights"])
            assert set(weights)==set(trial["san"]) and max(weights,key=weights.get)==row["move"]
            chosen[pos,key]=row
    assert len(chosen)==256*(len(ORDER)-1)
    good=np.array([sum(v==r["wdl"] for v in r["move_wdl"].values()) for r in rows])
    legal=np.array([len(r["move_wdl"]) for r in rows])
    retained={"uniform":good/legal}
    for label in ORDER[1:]:
        retained[label]=np.array([int(chosen[i,label]["retained"]) for i in range(256)])
    tasks=np.array([r["task"] for r in rows])
    who=np.array([r["turn"] for r in rows])
    promo=np.array([any(len(uci)==5 for uci in r["san"]) for r in rows])
    groups={"all":np.ones(256,bool),"win":tasks=="win","draw":tasks=="draw",
            "only_one":good==1,"no_promotion":~promo,"promotion":promo}
    summary,contrasts=[],[]
    for group,mask in groups.items():
        ix=np.flatnonzero(mask)
        rng=np.random.default_rng(156259)
        draws=np.concatenate([rng.choice(part,(5000,len(part))) for role in ("win","draw")
                              for side in ("white","black")
                              if len(part:=np.flatnonzero(mask & (tasks==role) & (who==side)))],axis=1)
        means={}
        for label,v in retained.items():
            estimates=v[draws].mean(1)
            means[label]=estimates
            lo,hi=np.quantile(estimates,[.025,.975])
            summary.append(dict(group=group,player=label,n=len(ix),retained=float(v[ix].sum()),
                                rate=v[ix].mean(),lo=lo,hi=hi,points_lost=.5*(1-v[ix].mean())))
        comparisons=[(p,"uniform") for p in ORDER[1:]]
        for name in ("A","B","supervised"):
            comparisons.extend([(name+"400",name),(name+"800",name+"400"),(name+"800",name)])
        comparisons.extend([("B400","A400"),("B800","A800"),("B","A"),
                            ("supervised400","B400"),("supervised800","B800"),
                            ("anchored400","B400"),("anchored400","supervised400"),
                            ("decoder","encoder"),("B400","decoder"),("B800","decoder"),
                            ("B800","encoder"),("supervised400","decoder")])
        for a,b in comparisons:
            diff=retained[a][ix]-retained[b][ix]
            lo,hi=np.quantile(means[a]-means[b],[.025,.975])
            contrasts.append(dict(group=group,first=a,second=b,n=len(ix),delta=diff.mean(),
                                  lo=lo,hi=hi,better=int((diff>0).sum()),worse=int((diff<0).sum())))
    write("summary.csv",summary)
    write("contrasts.csv",contrasts)
    detail=[]
    for i in range(2):
        detail.append(dict(**rows[i],decisions={name:chosen[i,name]["san"] for name in ORDER[1:]}))
    (HERE/"examples.json").write_text(json.dumps(detail,indent=2)+"\n")
    for label in ORDER:
        print(f"{label:15}",*(f"{row['rate']:6.1%}" for row in summary if row["player"]==label))


if __name__=="__main__":
    main()
