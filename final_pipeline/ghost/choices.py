"""Historical game comparisons, including uncertainty from resampling whole games."""
import argparse
import json

import numpy as np
import pandas as pd
import torch

from .fit import predictions, Historic
from .player import HERE, FORMATS, Ghost, VOCAB, mirror_move
from .referee import Referee
from .study import style_frame, style_values, WEIGHTS

MODELS = ("generic","original","A","B","combined","transformer","general","practical",
          "unconstrained","light","heavy")


def interval(key, values, draws=4000):
    """Board-weighted estimate. Each sampled game brings all its decisions."""
    data = pd.DataFrame({"game":np.asarray(key),"score":np.asarray(values,dtype=float)})
    x = data.groupby("game").score.agg(["sum","count"]).to_numpy()
    gen = np.random.default_rng(156)
    counts = gen.integers(len(x),size=(draws,len(x)))
    totals = x[counts].sum(1)
    lo,hi = np.quantile(totals[:,0]/totals[:,1],[.025,.975])
    return {"difference":float(data.score.mean()), "low":float(lo), "high":float(hi),
            "n":len(data), "games":len(x)}


def pairs(df, keys, fields, reference="original"):
    """Resample differences on the same boards, retaining clustering by game."""
    records = []
    for key, group in df.groupby(keys,sort=False):
        base = group[group.model.eq(reference)].set_index("row_id").sort_index()
        for name, sub in group.groupby("model",sort=False):
            if name==reference:
                continue
            paired = sub.set_index("row_id").sort_index()
            assert paired.index.equals(base.index) and paired.index.is_unique
            for fld in fields:
                contrast = paired[fld].astype(float)-base[fld].astype(float)
                records.append({**dict(zip(keys,key if isinstance(key,tuple) else [key])),
                    "model":name,"reference":reference,"field":fld,
                    "value":paired[fld].mean(),"baseline":base[fld].mean(),
                    **interval(paired.game_id,contrast)})
    return pd.DataFrame(records)


def baseline():
    initial = pd.read_csv(HERE/"imitation_rows.csv.gz",dtype={"game_id":str})
    initial = initial[initial.split.eq("test")].copy()
    path = HERE/"choices.csv.gz"
    if not path.exists():
        initial.to_csv(path,index=False)
    comp = pd.concat([initial.assign(subset="all"),
                      initial.assign(subset=np.where(initial.substantial_mistake,"mistake","other"))])
    pairs(comp,["format","subset"],["top1","top3","nll"],"generic").to_csv(
        HERE/"imitation_contrasts.csv",index=False)


def generate():
    assert (HERE/"selection.json").exists() and (HERE/"practical.json").exists()
    hist = Historic()
    rows, styles = [], []
    for fmt in FORMATS:
        hist.use_norm(Ghost().metadata[fmt])
        ids = hist.ids[fmt,"test"]
        for name in MODELS:
            model = None if name=="generic" else Ghost(name).model
            pred = predictions(hist,model,fmt,ids)
            pred["top_uci"] = [mirror_move(VOCAB[j]) if flip else VOCAB[j]
                               for j,flip in zip(pred.choice,hist.cached["black"][ids])]
            keep = ["game_id","row_id","substantial_mistake","move_uci","format","split"]
            rows.append(hist.rows.loc[ids,keep].join(pred.drop(columns="choice")).assign(model=name))
            for tol in (.01,.02,.05):
                frame = style_frame(hist,fmt,"test",tol)
                if len(frame):
                    style = style_values(hist,fmt,frame,model).drop(columns="i")
                    styles.append(style.assign(format=fmt,model=name,tolerance=tol))
    choices = pd.concat(rows,ignore_index=True)
    styles = pd.concat(styles,ignore_index=True)
    styles.to_csv(HERE/"preferences.csv.gz",index=False)
    pairs(styles,["format","tolerance"],["preference","sound","actual","nll"]).to_csv(
        HERE/"preference_contrasts.csv",index=False)
    temp = HERE/"cache"/"complete_choices.csv.gz"
    choices.to_csv(temp,index=False)
    temp.replace(HERE/"choices.csv.gz")
    pairs(choices,["format"],["top1","top3","nll"]).to_csv(HERE/"choice_contrasts.csv",index=False)


def score():
    """Re-score the historical played and chosen moves under the same root setup."""
    from .history import read
    hist = read().set_index("row_id")
    choices = pd.read_csv(HERE/"choices.csv.gz",dtype={"game_id":str})
    with Referee() as sf:
        audit = []
        for i,(rid,g) in enumerate(choices.groupby("row_id")):
            row = hist.loc[rid]
            moves = set(g.top_uci) | {row.move_uci}
            marks = {m:sf.score(row.fen,m) for m in moves}
            audit.extend({"row_id":rid,"top_uci":m,"actual_loss":marks[row.move_uci]["loss"],
                          **value} for m,value in marks.items())
            if i%200==0:
                print(i,len(audit),flush=True)
    board_scores = choices.merge(pd.DataFrame(audit),on=["row_id","top_uci"],validate="m:1")
    board_scores["costly"] = board_scores.loss.ge(.1-1e-9)
    board_scores["sound"] = board_scores.loss.le(.02+1e-9)
    board_scores.to_csv(HERE/"choosing_scores.csv.gz",index=False)
    groups = pd.concat([board_scores.assign(subset="all"),
                        board_scores[board_scores.substantial_mistake.eq(1)].assign(subset="historical_error"),
                        board_scores[board_scores.actual_loss.le(.02+1e-9)].assign(subset="historical_sound")])
    pairs(groups,["format","subset"],["loss","costly","sound","top1","top3","nll"]).to_csv(
        HERE/"strength_contrasts.csv",index=False)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage",choices=("baseline","generate","score"))
    args = p.parse_args()
    torch.set_num_threads(1)
    {"baseline":baseline,"generate":generate,"score":score}[args.stage]()
