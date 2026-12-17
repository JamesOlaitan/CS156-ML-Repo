"""Paired input edits and matched-norm root-only activation interventions."""
import argparse
import json
from pathlib import Path

import chess
import numpy as np
import torch

from ..engine import encode, move_id, search, load_model
from ..engine.network import RUN
from .panel import OUT, LABELS, Panel
from .probes import features, fit_probe, write

LAYER = "block2"


@torch.inference_mode()
def direction(panel, model):
    """Localization uses the two queried squares and excludes pooled/move metadata."""
    for layer,matrix,_ in features(model,panel):
        if layer==LAYER:
            _,w,mu = fit_probe(panel,matrix)
            weights = w[:64,:len(LABELS)].T
            return weights/np.linalg.norm(weights,axis=1)[:,None],mu[:64]
    raise ValueError(LAYER)


def perturb(model, boards, candidates, concepts, vectors, center, mode):
    """For one root batch only, zero centered projection or add equal-sized noise."""
    device = next(model.parameters()).device
    src, dst = [], []
    for b,uci in zip(boards,candidates):
        m = b.parse_uci(uci)
        flip = 0 if b.turn else 56
        src.append(m.from_square^flip)
        dst.append(m.to_square^flip)
    coeff = vectors[[LABELS.index(c) for c in concepts]]
    rng = np.random.default_rng(156)
    random = rng.normal(size=coeff.shape)
    random -= (random*coeff).sum(1,keepdims=True)*coeff
    random /= np.linalg.norm(random,axis=1,keepdims=True)
    weights = torch.as_tensor(coeff,dtype=torch.float32,device=device)
    mu = torch.as_tensor(center,dtype=torch.float32,device=device)
    correction = weights if mode=="remove" else torch.as_tensor(random,dtype=torch.float32,device=device)
    norms = []
    def hook(module, args, output):
        # The root gets modified once. Every subsequent leaf sees the original network.
        if norms:
            return output
        idx = torch.arange(len(boards),device=device)
        assert len(output)==len(idx)
        z = output.flatten(2).clone()
        a = torch.tensor(src,device=device)
        b = torch.tensor(dst,device=device)
        saved = torch.cat([z[idx,:,a],z[idx,:,b]],dim=1)
        distance = ((saved-mu)*weights).sum(1,keepdim=True)
        changed = saved - distance*correction
        norms.extend(distance.abs().flatten().cpu().tolist())
        z[idx,:,a] = changed[:,:32]
        z[idx,:,b] = changed[:,32:]
        return z.view_as(output)
    handle = model.blocks[1].register_forward_hook(hook)
    return handle,norms


@torch.inference_mode()
def predict(model, rows, mode="base", vector=None, batch=48, sims=400):
    answers = []
    device = next(model.parameters()).device
    for offset in range(0,len(rows),batch):
        block = rows[offset:offset+batch]
        boards = [chess.Board(r["fen"]) for r in block]
        candidates = [r["candidate"] for r in block]
        concepts = [r["theme"] for r in block]
        x = torch.from_numpy(np.stack([encode(b) for b in boards])).to(device)
        def begin():
            if mode=="base":
                return None,[0.]*len(block)
            return perturb(model, boards, candidates, concepts, *vector, mode)
        handle,norms = begin()
        try:
            logits,values = model(x)
            logits = logits.cpu().numpy()
        finally:
            if handle is not None:
                handle.remove()
        handle,norms2 = begin()
        try:
            results = search(model,boards,sims=sims,depth=32,width=8)
        finally:
            if handle is not None:
                handle.remove()
        assert np.allclose(norms,norms2,atol=1e-4)
        for i,(r,b,action,s) in enumerate(zip(block,boards,candidates,results)):
            assert set(s.visits)=={m.uci() for m in b.legal_moves}
            assert sum(s.visits.values())==sims
            legal = {m.uci():float(logits[i,move_id(b,m)]) for m in b.legal_moves}
            best = max(legal,key=legal.get)
            other = max(v for m,v in legal.items() if m!=action)
            answers.append(dict(**r,mode=mode,norm=norms[i],value=s.value,
                                margin=legal[action]-other, direct=best,
                                searched=max(s.visits,key=s.visits.get),prob=s.priors[action],
                                visits=s.visits[action],share=s.policy[action],sims=sims))
    return answers


def summary(values):
    v = np.asarray(values,dtype=np.float64)
    rng = np.random.default_rng(156)
    idx = rng.integers(len(v),size=(5000,len(v)))
    lo,hi = np.quantile(v[idx].mean(1),[.025,.975])
    return dict(n=len(v),mean=v.mean(),lo=lo,hi=hi,positive=int((v>0).sum()),
                negative=int((v<0).sum()),zero=int((v==0).sum()))


def compare(raw, destination):
    ref = { (r["row_id"],r["condition"]):r for r in
           map(json.loads,(OUT/"triplets_sf.jsonl").read_text().splitlines()) }
    indexed = {(r["row_id"],r["model"],r["condition"],r["mode"]):r for r in raw}
    results = []
    ids = list(dict.fromkeys(r["row_id"] for r in raw))
    for ident in ids:
        def get(model,cond="positive",mode="base"):
            return indexed[ident,model,cond,mode]
        agreement = int(get("A")["direct"]==get("B")["direct"])
        after = int(get("A")["searched"]==get("B")["searched"])
        for model in ("A","B"):
            base = get(model)
            row = dict(row_id=ident,game=base["game"],model=model,theme=base["theme"],
                       candidate=base["candidate"],agreement=agreement,search_agreement=after)
            row["sf_negative"] = ref[ident,"negative"]["loss"]-ref[ident,"positive"]["loss"]
            row["sf_control"] = ref[ident,"control"]["loss"]-ref[ident,"positive"]["loss"]
            row["sf_difference"] = row["sf_negative"]-row["sf_control"]
            for field in ("margin","value","prob","visits","share"):
                row[field+"_negative"] = base[field]-get(model,"negative")[field]
                row[field+"_control"] = base[field]-get(model,"control")[field]
                row[field+"_difference"] = row[field+"_negative"]-row[field+"_control"]
                row[field+"_remove"] = base[field]-get(model,mode="remove")[field]
                row[field+"_random"] = base[field]-get(model,mode="random")[field]
                row[field+"_residual"] = row[field+"_remove"]-row[field+"_random"]
            assert abs(get(model,mode="random")["norm"]-get(model,mode="remove")["norm"])<1e-5
            row["norm"] = get(model,mode="remove")["norm"]
            results.append(row)
    write(destination/"effects.csv",results)
    summary_rows = []
    numeric = list(results[0])[7:]
    for group in ["all","agree","differ","search_agree","search_differ","fork","opens","sole"]:
        focused = [r for r in results if (group=="all" or group==r["theme"] or
                   group=="agree" and r["agreement"] or group=="differ" and not r["agreement"] or
                   group=="search_agree" and r["search_agreement"] or
                   group=="search_differ" and not r["search_agreement"])]
        if not focused:
            continue
        for key in numeric:
            a,b = ([r[key] for r in focused if r["model"]==name] for name in ("A","B"))
            for name,values in (("A",a),("B",b),("B_minus_A",np.subtract(b,a))):
                summary_rows.append(dict(group=group,model=name,metric=key,**summary(values)))
    write(destination/"effects_summary.csv",summary_rows)


def run(stage,device,destination,sims=400):
    torch.set_num_threads(1)
    destination.mkdir(parents=True,exist_ok=True)
    panel = Panel("tactics")
    triplets = json.loads((OUT/"triplets.json").read_text())
    rows = [dict(row_id=r["row_id"],game=r["game"],theme=r["theme"],candidate=r["candidate"],
                 condition=cond,fen=r[cond]["fen"]) for r in triplets
            for cond in ("positive","negative","control")]
    positive = [r for r in rows if r["condition"]=="positive"]
    results = []
    for name in ("A","B"):
        path = RUN/name/f"r{stage:03}.pt" if stage else ("init" if name=="A" else "supervised")
        model = load_model(path,device)
        vectors = direction(panel,model)
        for mode in ("base","remove","random"):
            part = predict(model,rows if mode=="base" else positive,mode,vectors,sims=sims)
            results.extend(dict(model=name,stage=stage,**r) for r in part)
            print(name,mode,len(part),flush=True)
    write(destination/"interventions.csv",results)
    compare(results,destination)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--round",type=int,default=24)
    p.add_argument("--sims",type=int,default=400)
    p.add_argument("--device",default="cpu")
    p.add_argument("--out",type=Path,default=OUT)
    args = p.parse_args()
    run(args.round,args.device,args.out,args.sims)
