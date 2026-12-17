"""Read frozen probes on puzzle positions split by direct engine agreement."""
import csv
import json

import numpy as np
from scipy.stats import rankdata
import torch

from ..engine import load_model
from .intervene import summary
from .panel import Panel, LABELS, OUT
from .probes import gram_center, write, LAYERS


def comparison(y, scores):
    positives = int(y.sum())
    if not 0 < positives < len(y):
        return None, None, None
    def score(x, pred):
        m = x.sum(-1)
        area = (rankdata(pred,axis=-1)*x).sum(-1) - m*(m+1)/2
        return area/(m*(x.shape[-1]-m))
    a,b = scores
    point = score(y,b)-score(y,a)
    if min(positives,len(y)-positives)<5:
        return point,None,None
    rng = np.random.default_rng(156)
    ix = rng.integers(len(y),size=(2000,len(y)))
    n = y[ix].sum(-1)
    ix = ix[(n>0)&(n<len(y))]
    delta = score(y[ix],b[ix])-score(y[ix],a[ix])
    return point,*np.quantile(delta,[.025,.975])


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    p=Panel("tactics")
    ids=[r["row_id"] for r in p.rows[p.n:]]
    with (OUT/"surrogate_moves.csv").open() as handle:
        direct={(r["model"],r["row_id"]):r["uci"] for r in csv.DictReader(handle)}
    same=np.array([direct["A",i]==direct["B",i] for i in ids])
    x=torch.from_numpy(p.x[p.n:])
    activations={}
    for arm in ("A","B"):
        model=load_model(arm)
        z=x
        for layer,module in zip(LAYERS,[model.stem,*model.blocks]):
            z=module(z)
            activations[arm,layer]=z.numpy()
    pred=np.load(OUT/"tactics_predictions.npz")
    results=[]
    for group,keep in (("same",same),("different",~same),("all",np.ones_like(same))):
        for layer in LAYERS:
            ga,gb=(gram_center(activations[m,layer][keep]) for m in ("A","B"))
            cka=(ga*gb).sum()
            order=np.random.default_rng(156).permutation(len(ga))
            shuffled=(ga*gb[order,:][:,order]).sum()
            for j,concept in enumerate(LABELS):
                y=p.y[p.n:,j][keep]
                scores=[pred[f"{m}_24_{layer}"][keep,j] for m in ("A","B")]
                delta,lo,hi=comparison(y,scores)
                results.append(dict(group=group,layer=layer,concept=concept,n=len(y),positive=int(y.sum()),
                                    cka=cka,shuffle=shuffled,auc_b_minus_a=delta,lo=lo,hi=hi))
    write(OUT/"agreement.csv",results)


def sensitivity():
    """Descriptive subsets of matched legal changes, using frozen predictions."""
    with (OUT/"effects.csv").open() as handle:
        effects={(r["row_id"],r["model"]):r for r in csv.DictReader(handle)}
    groups={"benefit":[],"cost":[],"other":[],"checking_line":[]}
    for row in json.loads((OUT/"triplets.json").read_text()):
        ident=row["row_id"]
        a=effects[ident,"A"]
        # Differences in Stockfish losses relative to each of the two cue-present boards.
        scores=(float(a["sf_negative"]),float(a["sf_difference"]))
        group="benefit" if min(scores)>=.10 else "cost" if max(scores)<=-.10 else "other"
        groups[group].append(ident)
        if row["theme"]=="opens" and row["positive"]["check"]:
            groups["checking_line"].append(ident)
    output=[]
    for group,idents in groups.items():
        for term in ["prob_negative","prob_difference","visits_negative","visits_difference",
                     "margin_residual","value_residual","visits_residual"]:
            a,b=([float(effects[ident,arm][term]) for ident in idents] for arm in ("A","B"))
            for arm,values in (("A",a),("B",b),("B_minus_A",np.subtract(b,a))):
                output.append(dict(group=group,model=arm,metric=term,**summary(values)))
    write(OUT/"sensitivity.csv",output)


if __name__=="__main__":
    run()
    sensitivity()
