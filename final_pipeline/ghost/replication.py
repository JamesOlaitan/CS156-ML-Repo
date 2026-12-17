"""Exploratory selector stability on the same test games with four fresh training seeds.

This run only writes replication* outputs. The completed seed-156 run is read as saved.
No fitting, selection, ranking or comparison uses the participant exercises.
"""
import hashlib
import json
import sqlite3
from unittest.mock import patch

import chess
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from . import controls, study
from .choices import interval
from .costs import THEMES
from .fit import Historic, SEED, batches
from .player import Ghost, HERE, FORMATS
from .prepare import EVAL
from .study import Panel, Referee


SEEDS = range(SEED+1,SEED+5)
METHODS = ("random","rules","probe","auxiliary")
PAIRS = (("probe","random"),("probe","rules"),("rules","random"),("auxiliary","probe"))


def referee_copy():
    """Copy the referee cache into memory, where new scores will also be stored."""
    memory = sqlite3.connect(":memory:")
    source = sqlite3.connect((HERE/"scores.sqlite").as_uri()+"?mode=ro",uri=True)
    source.backup(memory)
    source.close()
    with patch.object(sqlite3,"connect",return_value=memory):
        return Referee()


def matching_inputs(train,choice):
    boards = [chess.Board(p["fen"]) for p in train.rows]
    features,geometry = {},{}
    for name,expected in choice["teachers"].items():
        teacher = train.teacher(name)
        assert teacher["info"]["hash_state"]==expected
        features[name] = controls.activations(name,boards)
        for theme in THEMES:
            geometry[name,theme] = np.array([
                controls.classify(board,chess.Move.from_uci(move),theme)
                for board,move in zip(boards,teacher["moves"])],dtype=bool)
    return features,geometry


def sample(train,assigned,probes,geometry):
    picks = {method:[] for method in METHODS[:-1]}
    labels = torch.zeros(len(train.rows))
    for theme in THEMES:
        key = assigned[theme],theme
        groups = controls.matched(train,theme,probes[key],geometry[key])
        for method,idx in groups.items():
            picks[method].extend(idx)
            labels[idx] = torch.tensor(probes[key][idx],dtype=torch.float32)
    draws = []
    for method,idx in picks.items():
        d = train.data.loc[idx,["id","theme","rating","fen"]].copy()
        d["side"] = d.pop("fen").str.split().str[1]
        d["band"] = d.rating//100
        draws.append(d.assign(method=method))
    draws = pd.concat(draws)
    counts = draws.groupby(["theme","side","band","method"]).size().unstack(fill_value=0)
    assert (counts.nunique(axis=1)==1).all()
    picks["auxiliary"] = picks["probe"]
    return picks,labels,draws


@torch.inference_mode()
def probabilities(panel,fmt,ids,model):
    x = panel.inputs[fmt]
    logits = torch.cat([model.eval()(fmt,x["extra"][idx],x["tokens"][idx])[1]
                        for idx in batches(ids)])
    return logits.masked_fill(~x["legal"][ids],-torch.inf).softmax(-1)


def compare(graded,seed,fmt,probs):
    out = []
    for m,r in PAIRS:
        a = graded[graded.model.eq(m)].reset_index(drop=True)
        b = graded[graded.model.eq(r)].reset_index(drop=True)
        assert a.id.equals(b.id) and a.id.is_unique
        for scope,mask in [("all_taught",a.theme.isin(THEMES)),("all_test",a.split.eq("test"))]:
            j = np.flatnonzero(mask)
            changed = (a.move!=b.move).to_numpy()[j]
            tv = (probs[m][j]-probs[r][j]).abs().sum(1).numpy()/2
            assert np.array_equal(changed,(probs[m][j].argmax(1)!=probs[r][j].argmax(1)).numpy())
            difference = b.loss[mask]-a.loss[mask]
            out.append(dict(seed=seed,format=fmt,scope=scope,n=len(j),model=m,baseline=r,
                loss=a.loss[mask].mean(),baseline_loss=b.loss[mask].mean(),gain=difference.mean(),
                changed=int(changed.sum()),better=int((difference>1e-8).sum()),
                worse=int((difference< -1e-8).sum()),mean_tv=tv.mean(),max_tv=tv.max()))
    return out


def summarize(scores,rows):
    """Keep the five versions of each test position together in paired game resampling."""
    primary = scores[scores.scope.eq("all_taught")]
    summary = primary.groupby(["format","model","baseline"]).agg(
        seeds=("seed","size"),mean_gain=("gain","mean"),min_gain=("gain","min"),
        max_gain=("gain","max"),wins=("gain",lambda v:(v>1e-8).sum()),
        changes=("changed","sum"),mean_tv=("mean_tv","mean"),max_tv=("max_tv","max"))
    for fmt,m,r in summary.index:
        group = rows[rows["format"].eq(fmt)&rows.theme.isin(THEMES)]
        tab = group.pivot(index=["source_game","seed"],columns="model",values="loss")
        assert len(tab)==256*5 and not tab.isna().any().any()
        paired = (tab[r]-tab[m]).groupby("source_game").mean()
        assert len(paired)==256
        stats = interval(paired.index,paired)
        assert np.isclose(summary.loc[(fmt,m,r),"mean_gain"],stats["difference"])
        for key in ["games","low","high"]:
            summary.loc[(fmt,m,r),key] = stats[key]
    summary["games"] = summary.games.astype(int)
    summary.to_csv(HERE/"replication_summary.csv")
    print(summary.to_string())


def run():
    choice = json.loads((HERE/"selection.json").read_text())
    assert hashlib.sha256((HERE/"weights"/"original.pt").read_bytes()).hexdigest()==choice["personal_hash"]
    train,test,history = Panel(),Panel(EVAL),Historic()
    tid = train.select("train")
    ids = test.select("test")
    assert len(ids)==384 and len(test.select("test",THEMES))==256
    features,geometry = matching_inputs(train,choice)
    previous = pd.read_csv(HERE/"selector_rows.csv.gz")
    results,grades,draws = [],[],[]
    with referee_copy() as sf:
        for seed in (SEED,*SEEDS):
            # Only the local process changes seed. The production modules and files stay intact.
            with patch.object(controls,"SEED",seed),patch.object(study,"SEED",seed):
                probes = {(name,t):controls.probe(tid,train.data.theme.eq(t).to_numpy(),x)[0]
                          for name,x in features.items() for t in THEMES}
                for fmt in FORMATS:
                    history.use_norm(train.inputs[fmt]["info"])
                    assigned = choice["assignments"][fmt]
                    picks,labels,draw = sample(train,assigned,probes,geometry)
                    draws.append(draw.assign(seed=seed,format=fmt))
                    if seed==SEED:
                        old = pd.read_csv(HERE/"selector_samples.csv.gz")
                        for method,sub in draw.groupby("method"):
                            assert old[old["format"].eq(fmt)&old.method.eq(method)].id.tolist()==sub.id.tolist()
                    probs,frames = {},[]
                    for method in METHODS:
                        if seed==SEED:
                            model = Ghost("selector_"+method).model
                            frame = previous[previous["format"].eq(fmt)&previous.model.eq(method)]
                        else:
                            model,log = study.teach(train,history,fmt,assigned,pick=picks[method],
                                auxiliary=labels if method=="auxiliary" else None)
                            assert log["lessons"]==512 and log["updates"]==64
                            frame = test.assess(sf,method,fmt,ids,model=model)
                        probs[method] = probabilities(test,fmt,ids,model)
                        assert frame.id.tolist()==[test.ids[i] for i in ids]
                        frames.append(frame)
                    frame = pd.concat(frames).assign(seed=seed)
                    grades.append(frame)
                    results.extend(compare(frame,seed,fmt,probs))
                    print("Done",seed,fmt,flush=True)
    scores = pd.DataFrame(results)
    scores.to_csv(HERE/"replication.csv",index=False)
    pd.concat(grades).to_csv(HERE/"replication_rows.csv.gz",index=False)
    pd.concat(draws).to_csv(HERE/"replication_samples.csv.gz",index=False)
    summarize(scores,pd.concat(grades))


if __name__=="__main__":
    torch.set_num_threads(1)
    with threadpool_limits(1):
        run()
