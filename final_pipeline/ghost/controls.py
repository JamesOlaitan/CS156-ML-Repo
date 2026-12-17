"""Does a teacher's concept signal help choose examples or add a useful training target?"""
import argparse
import json

import chess
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import torch

from ..engine import load_model, encode
from ..practice.prepare import classify
from .calibrate import freeze
from .costs import THEMES
from .evaluate import comparative
from .fit import SEED, Historic, batches
from .player import FORMATS, Ghost, HERE
from .prepare import CACHE, EVAL
from .study import Panel, Referee, part, merge, teach


@torch.no_grad()
def activations(name,boards):
    checkpoint = HERE.parent/"engine"/"results"/name/"r024.pt" if name in ("A","B") else name
    model = load_model(checkpoint)
    features = []
    for idx in batches(np.arange(len(boards))):
        encoded = torch.from_numpy(np.stack([encode(boards[i]) for i in idx]))
        hidden = model.stem(encoded)
        for layer in model.blocks:
            hidden = layer(hidden)
        # Global means and maxima use the same dimensionality for every board.
        features.append(torch.cat([hidden.mean((2,3)),hidden.amax((2,3))],1).numpy())
    return np.vstack(features)


def probe(train,y,features):
    """Return cross-fitted probabilities on training data and one fit for validation."""
    predictions = np.zeros(len(features))
    cv = StratifiedKFold(n_splits=5,shuffle=True,random_state=SEED)
    estimator = make_pipeline(StandardScaler(),LogisticRegression(C=.05,random_state=SEED,max_iter=500))
    for left,right in cv.split(features[train],y[train]):
        estimator.fit(features[train[left]],y[train[left]])
        predictions[train[right]] = estimator.predict_proba(features[train[right]])[:,1]
    estimator.fit(features[train],y[train])
    return predictions,estimator.predict_proba(features)[:,1]


def matched(panel,theme,p,rule):
    """Choose half of 256 within shared rating-band and side strata."""
    rng = np.random.default_rng(SEED)
    ids = panel.select("train",[theme])
    rows = panel.data.loc[ids].copy()
    rows["side"] = rows.fen.str.split().str[1]
    rows["band"] = rows.rating//100
    by = list(rows.groupby(["side","band"]))
    counts = {k:len(g)//2 for k,g in by}
    deficit = len(ids)//2-sum(counts.values())
    odd = [k for k,g in by if len(g)%2]
    for j in rng.permutation(len(odd))[:deficit]:
        counts[odd[j]]+=1
    chosen = {name:[] for name in ["random","rules","probe"]}
    for key,g in by:
        idx = rng.permutation(g.index)
        n = counts[key]
        chosen["random"].extend(idx[:n])
        chosen["rules"].extend(sorted(idx,key=lambda j:-int(rule[j]))[:n])
        strong = sorted(idx,key=lambda j:-p[j])[:(n+1)//2]
        others = [i for i in idx if i not in strong]
        close = sorted(others,key=lambda j:abs(p[j]-.5))[:n-len(strong)]
        chosen["probe"].extend(strong+close)
    assert all(len(set(v))==128 for v in chosen.values())
    return chosen


def run(rehearse=False):
    folder = CACHE/"rehearsal" if rehearse else HERE
    choice = json.loads((folder/"selection.json").read_text())
    panel,history = Panel(),Historic()
    boards = [chess.Board(p["fen"]) for p in panel.rows]
    trained = panel.select("train")
    valid = panel.select("validation")
    validation,logs,selected,grade = [],[],[],[]
    scores,geometry = {},{}
    for name in choice["teachers"]:
        x = activations(name,boards)
        policy = panel.teacher(name)
        assert choice["teachers"][name]==policy["info"]["hash_state"]
        for theme in THEMES:
            y = panel.data.theme.eq(theme).to_numpy()
            p,held = probe(trained,y,x)
            scores[name,theme] = p
            rule = np.array([classify(b,chess.Move.from_uci(m),theme)
                             for b,m in zip(boards,policy["moves"])],dtype=bool)
            geometry[name,theme] = rule
            validation.append(dict(teacher=name,theme=theme,n=len(valid),positives=int(y[valid].sum()),
                probe_auc=roc_auc_score(y[valid],held[valid]),
                geometric_auc=roc_auc_score(y[valid],rule[valid])))
    pd.DataFrame(validation).to_csv(folder/"teaching_probes.csv",index=False)
    states = {}
    for fmt in FORMATS:
        history.use_norm(panel.inputs[fmt]["info"])
        assigned = choice["assignments"][fmt]
        picks = {"random":[],"rules":[],"probe":[]}
        labels = torch.zeros(len(boards))
        for theme in THEMES:
            key = (assigned[theme],theme)
            subsets = matched(panel,theme,scores[key],geometry[key])
            for method,idx in subsets.items():
                picks[method].extend(idx)
                labels[idx] = torch.tensor(scores[key][idx],dtype=torch.float32)
                for i in idx:
                    selected.append(dict(format=fmt,theme=theme,teacher=key[0],method=method,
                        id=panel.rows[i]["id"],rating=panel.rows[i]["rating"],side=boards[i].turn,
                        probe=scores[key][i],rule=geometry[key][i]))
        picks["auxiliary"] = picks["probe"]
        for method,idx in picks.items():
            model,log = teach(panel,history,fmt,assigned,pick=idx,
                              auxiliary=labels if method=="auxiliary" else None)
            logs.append(dict(log,selector=method))
            print(fmt,method,log["lessons"],log["seconds"],flush=True)
            states.setdefault(method,{})[fmt] = part(model,fmt)
    pd.DataFrame(logs).to_csv(folder/"selector_runs.csv",index=False)
    pd.DataFrame(selected).to_csv(folder/"selector_samples.csv.gz",index=False)
    if rehearse:
        return
    for method,weights in states.items():
        merge(weights,"selector_"+method,Ghost().metadata)
    panel = Panel(EVAL)
    ids = panel.select("test")
    with Referee() as sf:
        for fmt in FORMATS:
            for method in states:
                player = Ghost("selector_"+method)
                grade.append(panel.assess(sf,method,fmt,ids,model=player.model))
    graded = pd.concat(grade)
    graded.to_csv(HERE/"selector_rows.csv.gz",index=False)
    records = []
    for fmt,g in graded.groupby("format"):
        for t in [*g.theme.unique(),"all_taught"]:
            tab = g[g.theme.isin(THEMES)] if t=="all_taught" else g[g.theme.eq(t)]
            for m,ref in (("probe","random"),("probe","rules"),("rules","random"),("auxiliary","probe")):
                records.append({"format":fmt,"theme":t,**comparative(tab,m,ref)})
    pd.DataFrame(records).to_csv(HERE/"selector_scores.csv",index=False)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rehearse",action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(1):
        run(args.rehearse)
