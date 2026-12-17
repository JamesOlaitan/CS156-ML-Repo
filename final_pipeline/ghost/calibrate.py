"""Measure isolated teaching gains, freeze teacher assignments and choose a style constraint."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .costs import THEMES
from .fit import SEED, Historic
from .player import Ghost, HERE, FORMATS
from .prepare import CACHE, STUDY_HASH, EXTRA_HASH
from .referee import Referee
from .study import (Panel, WEIGHT, WEIGHTS, STYLE_TOLERANCE, style_frame, style_values, teach,
                    part, merge)


def freeze(path,obj):
    blob = json.dumps(obj,indent=2,sort_keys=True)+"\n"
    if path.exists() and path.read_text()!=blob:
        raise RuntimeError(f"Selection already frozen at {path} with different values.")
    path.write_text(blob)


def prior_tournament():
    """Tournament scoring and original opponents must be on disk before students train."""
    root = HERE.parent/"arena"/"results"
    pick = json.loads((root/"champions.json").read_text())
    baseline = hashlib.sha256((HERE/"weights"/"original.pt").read_bytes()).hexdigest()
    winners = {}
    for fmt in FORMATS:
        with gzip.open(root/f"before_{fmt}.json.gz","rt") as f:
            record = json.load(f)
        cfg = record["settings"]
        assert cfg["format"]==fmt and cfg["split"]=="test" and record["games"]
        assert cfg["hashes"]["g-original"]==baseline
        assert all(pick[fmt][kind] in cfg["hashes"] for kind in ("transformer","engine"))
        winners[fmt] = pick[fmt]["transformer"]
        # Confirm the chosen transformer is still the one that faced the original ghost.
        path = HERE.parent/"transformers"/"results"/"primary"/(winners[fmt]+".pt")
        assert hashlib.sha256(path.read_bytes()).hexdigest()==cfg["hashes"][winners[fmt]]
    return winners


def tune_az(sf, panel, history, teachers, out, real):
    logs, effects, evidence, samples, assignments = [], [], [], {}, {}
    for fmt in FORMATS:
        print("isolated",fmt,flush=True)
        history.use_norm(panel.inputs[fmt]["info"])
        original = Ghost()
        val = panel.select("validation")
        baseline = panel.assess(sf,"original",fmt,val,model=original.model)
        evidence.append(baseline)
        means = baseline.groupby("theme").loss.mean()
        controls = {}
        losses = {theme:{} for theme in THEMES}
        for name in teachers:
            evidence.append(panel.assess(sf,"teacher_"+name,fmt,val,teacher=name))
            key = "general_"+name
            # Both teachers see the same first 256 general boards.
            player,log = teach(panel,history,fmt,{"general":name},pick=panel.select("train",["general"])[:256])
            samples.setdefault(key,{})[fmt] = part(player,fmt)
            logs.append(dict(log,model=key))
            general = panel.assess(sf,key,fmt,val,model=player)
            evidence.append(general)
            controls[name] = general.groupby("theme").loss.mean()
            for theme in THEMES:
                key = f"{name}_{theme}"
                ids = panel.select("validation",[theme])
                player,log = teach(panel,history,fmt,{theme:name})
                samples.setdefault(key,{})[fmt] = part(player,fmt)
                logs.append(dict(log,model=key))
                learned = panel.assess(sf,key,fmt,ids,model=player)
                evidence.append(learned)
                losses[theme][name] = learned.loss.mean()
                print(fmt,key,"n",len(ids),"mean loss",losses[theme][name],flush=True)
        assignments[fmt] = {}
        # Use integer half-permille units to break only exact ties by a seeded draw.
        rng = np.random.default_rng(SEED)
        for theme in THEMES:
            sums = {k:round(v*64*2000) for k,v in losses[theme].items()}
            winner = str(rng.choice([k for k in teachers if sums[k]==min(sums.values())]))
            assignments[fmt][theme] = winner
            chosen = losses[theme][winner]
            gain = means[theme]-chosen
            beyond_general = controls[winner][theme]-chosen
            effects.append({"format":fmt,"theme":theme,"teacher":winner,"original":means[theme],
                           **losses[theme],"general":controls[winner][theme],"gain":gain,
                           "over_general":beyond_general,"supported":gain>1e-8 and beyond_general>1e-8})
        if real:
            # Keep memory bounded by serializing only two-format adapters.
            for key in samples:
                if set(samples[key])==set(FORMATS):
                    merge(samples[key],key,original.metadata)
    pd.concat(evidence).to_csv(out/"validation_isolated.csv.gz",index=False)
    pd.DataFrame(logs).to_csv(out/"isolated_runs.csv",index=False)
    table = pd.DataFrame(effects).merge(pd.read_csv(HERE/"recurrence.csv"),on=["theme","format"],validate="1:1")
    table["eligible"] = table.supported & (table.error_games>=2)
    ranks = table.groupby("format")[["points_per_100","over_general"]].rank(pct=True)
    table["priority"] = ranks.mean(axis=1)
    table.to_csv(out/"teacher_selection.csv",index=False)
    table[table.eligible].sort_values(["format","priority"],ascending=[True,False]).to_csv(
        out/"recommendations.csv",index=False)
    f = {"assignments":assignments,"personal_hash":hashlib.sha256((HERE/"weights"/"original.pt").read_bytes()).hexdigest(),
         "teachers":{t:panel.teacher(t)["info"]["hash_state"] for t in teachers},
         "test_sha256":STUDY_HASH,"extra_sha256":EXTRA_HASH,"weight":WEIGHT,"seed":SEED}
    freeze(out/"selection.json",f)
    return assignments


def train_az(sf, panel, history, teachers, assignments, out, real):
    if real:
        prior_tournament()
        fixed = json.loads((out/"selection.json").read_text())
        assert assignments==fixed["assignments"]
        assert {t:panel.teacher(t)["info"]["hash_state"] for t in teachers}==fixed["teachers"]
    results, styles, logs, cohorts, states = [], [], [], [], {}
    best = {}
    for fmt in FORMATS:
        print("combined",fmt,flush=True)
        history.use_norm(panel.inputs[fmt]["info"])
        original = Ghost()
        val = panel.select("validation")
        frame = style_frame(history,fmt,"validation")
        trained = {k:({t:k for t in THEMES},WEIGHT) for k in teachers}
        trained.update({name:(assignments[fmt],weight) for name,weight in WEIGHTS.items()})
        trained["general"] = (assignments[fmt],WEIGHT)
        scores = []
        for name in ["original",*trained]:
            if name=="original":
                model = original.model
            else:
                targets,weight = trained[name]
                model,log = teach(panel,history,fmt,targets,weight,general=name=="general")
                logs.append(dict(log,model=name))
                states.setdefault(name,{})[fmt] = part(model,fmt)
                if real and set(states[name])==set(FORMATS):
                    merge(states[name],name,original.metadata)
            values = style_values(history,fmt,frame,model)
            styles.append(values.assign(format=fmt,model=name))
            assessed = panel.assess(sf,name,fmt,val,model=model)
            results.append(assessed)
            thematic = assessed[assessed.theme.isin(THEMES)]
            scores.append({"format":fmt,"model":name, "weight":WEIGHTS.get(name, np.nan),
                           "preference":values.preference.mean(),"sound":values.sound.mean(),
                           "loss":thematic.loss.mean(),"n_style":len(values),"n_boards":len(thematic)})
            print(fmt,name,"validation loss",scores[-1]["loss"],flush=True)
        sheet = pd.DataFrame(scores)
        base = float(sheet.loc[sheet.model.eq("original"),"preference"].iloc[0])
        eligible = sheet[sheet.model.isin(["original",*WEIGHTS])]
        for tolerance in (0., .005, STYLE_TOLERANCE, .02, .05, 1.):
            valid = eligible[eligible.preference>=base-tolerance]
            choice = valid.loc[valid.loss.idxmin()]
            cohorts.append({"format":fmt,"tolerance":tolerance,"winner":choice.model,
                            "preference":choice.preference,"loss":choice.loss})
            if tolerance==STYLE_TOLERANCE:
                best[fmt] = choice.model
        sheet.to_csv(out/f"validation_practical_{fmt}.csv",index=False)
    pd.DataFrame(cohorts).to_csv(out/"validation_frontier.csv",index=False)
    pd.DataFrame(logs).to_csv(out/"combined_runs.csv",index=False)
    pd.concat(styles).to_csv(out/"validation_preferences.csv.gz",index=False)
    pd.concat(results).to_csv(out/"validation_students.csv.gz",index=False)
    freeze(out/"practical.json",{"choice":best,"tolerance":STYLE_TOLERANCE})
    if real:
        merge({fmt:part(Ghost(name).model,fmt) for fmt,name in best.items()},"practical",original.metadata)


def train_transformer(panel, history, winners):
    assert prior_tournament()==winners
    logs, states = [], {}
    for fmt in FORMATS:
        history.use_norm(panel.inputs[fmt]["info"])
        ident = winners[fmt]
        model,detail = teach(panel,history,fmt,{t:ident for t in THEMES})
        states[fmt] = part(model,fmt)
        logs.append(dict(detail,model="transformer",teacher=ident))
    freeze(HERE/"transformer_selection.json",{
        "assignments":winners,"teachers": {t:panel.teacher(t)["info"]["hash_state"] for t in set(winners.values())}})
    merge(states,"transformer",Ghost().metadata)
    pd.DataFrame(logs).to_csv(HERE/"transformer_runs.csv",index=False)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--stage",choices=["both","isolated","combined","transformer"],default="both")
    p.add_argument("--winners",nargs=2,choices=["encoder","decoder"],help="Optional check, Bullet then Rapid")
    p.add_argument("--rehearse",action="store_true",help="Use untaught checkpoints, save only to cache")
    args = p.parse_args()
    torch.set_num_threads(1)
    history, panel = Historic(),Panel()
    if args.stage=="transformer":
        winners = prior_tournament()
        if args.winners:
            assert winners==dict(zip(FORMATS,args.winners))
        train_transformer(panel,history,winners)
    else:
        out = CACHE/"rehearsal" if args.rehearse else HERE
        out.mkdir(exist_ok=True)
        teachers = ("init","supervised") if args.rehearse else ("A","B")
        with Referee() as sf:
            if args.stage in ["both","isolated"]:
                assignments = tune_az(sf,panel,history,teachers,out,not args.rehearse)
            else:
                assignments = json.loads((out/"selection.json").read_text())["assignments"]
            if args.stage in ["both","combined"]:
                train_az(sf,panel,history,teachers,assignments,out,not args.rehearse)
