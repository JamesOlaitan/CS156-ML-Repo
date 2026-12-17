"""Paired frozen linear probes and linear centered kernel alignment."""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
import torch

from ..engine import load_model
from ..engine.network import RUN
from .panel import LABELS, OUT, Panel

LAYERS = ("stem","block1","block2","block3")


def write(path, records):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as f:
        writer = csv.DictWriter(f, list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    tmp.replace(path)


def fit_probe(panel, features):
    """One centered ridge regression per label, plus fixed shuffled training targets.

    Solve all independent regressions with one common matrix factorization.
    The first coordinates use source and destination activations. Transform the
    coefficients back to activation units for the intervention experiment.
    """
    n = panel.n
    mu, std = features[:n].mean(0), features[:n].std(0)
    scale = np.where(std > 1e-6, std, 1.)
    x = (features[:n]-mu)/scale
    y = panel.y[:n]
    rng = np.random.default_rng(156)
    y = np.hstack([y,y[rng.permutation(n)]])
    gram = x.T @ x
    gram.flat[::len(gram)+1] += .02*n
    weights = np.linalg.solve(gram,x.T@(y-y.mean(0))) / scale[:,None]
    pred = (features[n:]-mu)@weights + y.mean(0)
    return pred, weights, mu


def auc(y, s):
    """Mann-Whitney form of AUROC, with half credit for tied outcomes."""
    ranks = rankdata(s, axis=0)
    pos = y.sum(0)
    return ((ranks*y).sum(0)-pos*(pos+1)/2)/(pos*(len(y)-pos))


def score(panel, features, model, stage, layer):
    pred,_,_ = fit_probe(panel,features)
    y = panel.y[panel.n:]
    real,shuf = np.split(pred,2,axis=1)
    fitted,control = auc(y,real),auc(y,shuf)
    output = []
    for j,label in enumerate(LABELS):
        output.append(dict(panel=panel.name, model=model, round=stage, layer=layer, concept=label,
                           n_train=panel.n, train_positive=int(panel.y[:panel.n,j].sum()),
                           n_eval=len(y), positive=int(y[:,j].sum()),
                           auc=fitted[j], shuffled=control[j]))
    return output,real


def gram_center(z):
    x = z.reshape(len(z),-1).astype(np.float64)
    x -= x.mean(0)
    gram = x@x.T
    return gram/np.linalg.norm(gram)


@torch.inference_mode()
def features(model, panel, batch=128):
    """Return localized probe features and whole-board validation kernels."""
    parts = [[] for _ in LAYERS]
    for start in range(0,len(panel.x),batch):
        x = torch.from_numpy(panel.x[start:start+batch]).to(next(model.parameters()).device)
        for j,layer in enumerate([model.stem,*model.blocks]):
            x = layer(x)
            parts[j].append(x.cpu().numpy())
    for j in range(len(LAYERS)):
        z = np.concatenate(parts[j])
        parts[j].clear()
        yield LAYERS[j], panel.features(z), gram_center(z[panel.n:])


def cka(panel, a, b, stage, comparison="A_B"):
    rng = np.random.default_rng(156)
    order = rng.permutation(len(a[0]))
    items = []
    for j,gr in enumerate(b):
        shuffled = gr[order,:][:,order]
        for i,left in enumerate(a):
            items.append(dict(panel=panel.name, round=stage, comparison=comparison,
                              left=LAYERS[i], right=LAYERS[j], n=len(order),
                              cka=(left*gr).sum(), shuffled=(left*shuffled).sum()))
    return items


def evaluate(panel, stage_count, device="cpu", root=RUN, destination=OUT):
    """Keep predictions for paired differences between trained and initial features."""
    out,similarity,predictions = [],[],{}
    for kind, matrix in [
            ("coordinates",panel.coords), ("raw",panel.features(panel.x)),
            ("raw_full",np.hstack([panel.x.reshape(len(panel.x),-1),panel.coords]))]:
        records,predictions[kind] = score(panel,matrix,"baseline",-1,kind)
        out.extend(records)
    for stage in range(stage_count+1):
        left = root/"init.pt" if not stage else root/"A"/f"r{stage:03}.pt"
        right = root/"supervised.pt" if not stage else root/"B"/f"r{stage:03}.pt"
        if not left.exists() or not right.exists():
            raise FileNotFoundError(f"Both checkpoints required for stage {stage}.")
        grams = {}
        for name,path in [("A",left),("B",right)]:
            model = load_model(path,device)
            grams[name] = []
            for layer, matrix, gram in features(model,panel):
                records,yhat = score(panel,matrix,name,stage,layer)
                out.extend(records)
                if stage in (0,stage_count):
                    predictions[f"{name}_{stage}_{layer}"] = yhat
                grams[name].append(gram)
        if stage==0:
            base = grams["A"]
            similarity.extend(cka(panel,base,base,-1,"initial_initial"))
        similarity.extend(cka(panel,grams["A"],grams["B"],stage))
        for name in ["A","B"]:
            similarity.extend(cka(panel,base,grams[name],stage,"initial_"+name))
        print(panel.name,stage,"complete",flush=True)
    write(destination/f"{panel.name}_probes.csv",out)
    write(destination/f"{panel.name}_cka.csv",similarity)
    np.savez_compressed(destination/f"{panel.name}_predictions.npz",**predictions)
    return out,similarity


def contrasts(panel,stage,destination=OUT,replicates=1000):
    """Same held-out games and bootstrap indices for all labels and comparisons."""
    pred = np.load(destination/f"{panel.name}_predictions.npz")
    target = panel.y[panel.n:]
    rng = np.random.default_rng(1512)
    # Replace a resample containing no positives or no negatives.
    indices = []
    while len(indices)<replicates:
        sample = rng.integers(len(target),size=len(target))
        counts = target[sample].sum(0)
        if ((counts>0)&(counts<len(target))).all():
            indices.append(sample)
    intervals = []
    for layer in LAYERS:
        keys = [f"A_{stage}_{layer}",f"B_{stage}_{layer}",f"A_0_{layer}",f"B_0_{layer}","raw"]
        scores = np.hstack([pred[k] for k in keys])
        y = np.tile(target,(1,len(keys)))
        original = auc(y,scores).reshape(len(keys),len(LABELS))
        draws = np.array([auc(y[index],scores[index]).reshape(len(keys),len(LABELS))
                          for index in indices])
        for k,(i,j) in {"A_initial":(0,2),"B_initial":(1,2),"B_supervised":(1,3),
                        "A_raw":(0,4),"B_raw":(1,4),"B_A":(1,0)}.items():
            low,high = np.quantile(draws[:,i]-draws[:,j],[.025,.975],axis=0)
            for c,concept in enumerate(LABELS):
                intervals.append(dict(panel=panel.name,stage=stage,layer=layer,concept=concept,
                                      contrast=k,delta=original[i,c]-original[j,c],
                                      lo=low[c],hi=high[c],resamples=replicates))
    write(destination/f"{panel.name}_contrasts.csv",intervals)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--rounds",type=int,default=24)
    p.add_argument("--device",default="cpu")
    p.add_argument("--out",type=Path,default=OUT)
    p.add_argument("--root",type=Path,default=RUN)
    p.add_argument("--panels",nargs="+",default=["tactics","personal"])
    args=p.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(exist_ok=True,parents=True)
    for kind in args.panels:
        panel=Panel(kind)
        evaluate(panel,args.rounds,args.device,args.root,args.out)
        contrasts(panel,args.rounds,args.out)
