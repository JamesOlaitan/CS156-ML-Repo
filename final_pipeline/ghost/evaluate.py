"""Final independent transfer scores, teacher versus student contrasts and ghost-only ranking."""
import argparse
import hashlib
import json

import numpy as np
import pandas as pd
import torch

from .calibrate import freeze
from .choices import interval
from .costs import THEMES
from .player import HERE, FORMATS, Ghost
from .prepare import EVAL
from .study import Panel, Referee, WEIGHTS

PRIMARY = ["original","A","B","combined","general","transformer","practical"]
CONTROL = ["general_A","general_B",*[f"{m}_{t}" for t in THEMES for m in ("A","B")]]
STUDENTS = PRIMARY + [m for m in WEIGHTS if m!="combined"] + CONTROL


def comparative(group, name, ref="original", metric="loss"):
    a = group[group.model.eq(ref)].set_index("id").sort_index()
    b = group[group.model.eq(name)].set_index("id").sort_index()
    assert a.index.equals(b.index) and not a.index.duplicated().any()
    # A positive number means the student's expected points lost decreased.
    paired = a[metric]-b[metric]
    return {"model":name, "baseline":ref,"baseline_loss":float(a[metric].mean()),
            "loss":float(b[metric].mean()),"solution_match":float(b.solution_match.mean()),
            "better":int((paired>1e-8).sum()),"worse":int((paired< -1e-8).sum()),
            **interval(a.source_game,paired)}


def compare(group, models, ref="original"):
    return [comparative(group,m,ref) for m in models]


def rank_human(human):
    """Use all triplet members, before any access to human responses."""
    primary = human[human["format"].eq("rapid") & human.model.isin(["original","combined"])]
    original,combined = [primary[primary.model.eq(n)].set_index("id") for n in ["original","combined"]]
    assert len(original)==90 and len(combined)==90
    diffs = original[["theme","source_game","triplet","loss"]].rename(columns={"loss":"before"})
    diffs["after"] = combined.loss
    diffs["gain"] = diffs.before-diffs.after
    assert all(diffs.groupby("triplet").size()==3)
    means = diffs.groupby("theme").gain.mean()
    taught = means.loc[list(THEMES)]
    ranks = taught.round(12).rank(ascending=False)
    rows = []
    for rid,r in diffs.iterrows():
        rest = diffs.drop(index=rid).groupby("theme").gain.mean().loc[list(THEMES)]
        loo = rest.round(12).rank(ascending=False)
        rows.append(dict(removed=rid,theme=r.theme,top_change=int(loo.idxmin()!=ranks.idxmin()),
                         **loo.to_dict()))
    pd.DataFrame(rows).to_csv(HERE/"rank_leave_one_out.csv",index=False)
    diffs.to_csv(HERE/"human_boards_ghost_only.csv")
    record = {"format":"rapid","student":"combined","reference":"original",
              "directions":"Positive gain means lower mean expected loss over all 18 unseen boards.",
              "games":len(diffs),"means":means.to_dict(),"taught_ranks":ranks.to_dict(),
              "leave_one_board_out_top_changes":sum(row["top_change"] for row in rows),
              "selection_sha256":hashlib.sha256((HERE/"selection.json").read_bytes()).hexdigest(),
              "student_sha256":hashlib.sha256((HERE/"weights"/"combined.pt").read_bytes()).hexdigest()}
    freeze(HERE/"ghost_rank.json",record)


def summarize(data,assignments):
    main,contrasts,interference,sensitivity = [], [], [], []
    for (fmt,split), g in data.groupby(["format","split"]):
        themes = list(g.theme.unique())+["all_taught"]
        for theme in themes:
            selected = g[g.theme.isin(THEMES)] if theme=="all_taught" else g[g.theme.eq(theme)]
            keys = {"format":fmt,"split":split,"theme":theme}
            for record in compare(selected,selected.model.unique()):
                main.append(dict(keys,**record))
            for model,ref in [("A","B"),("combined","A"),("combined","B"),("combined","general"),
                              ("A","general"),("B","general"),("transformer","general"),
                              ("practical","combined"),("teacher_transformer","teacher_A"),
                              ("teacher_transformer","teacher_B"),
                              ("transformer","A"),("transformer","B"),("transformer","combined"),
                              ("teacher_A","teacher_B")]:
                if model in set(g.model) and ref in set(g.model):
                    contrasts.append(dict(keys,**comparative(selected,model,ref)))
            if theme in THEMES:
                for t in ("A","B"):
                    for name,ref in [(f"{t}_{theme}","general_"+t),(t,f"{t}_{theme}")]:
                        interference.append(dict(keys,**comparative(selected,name,ref)))
                chosen = assignments[fmt][theme]
                interference.append(dict(keys,**comparative(selected,"combined",f"{chosen}_{theme}")))
                for flag,part in selected.groupby("direct"):
                    for record in compare(part,PRIMARY):
                        sensitivity.append(dict(keys,direct=flag,**record))
    pd.DataFrame(main).to_csv(HERE/"transfer_scores.csv",index=False)
    pd.DataFrame(contrasts).to_csv(HERE/"transfer_contrasts.csv",index=False)
    pd.DataFrame(interference).to_csv(HERE/"interference.csv",index=False)
    pd.DataFrame(sensitivity).to_csv(HERE/"directness.csv",index=False)
    # Validation-frozen choices under each imposed style constraint. No test re-selection.
    frontier = pd.read_csv(HERE/"validation_frontier.csv")
    result = []
    for fmt,rows in frontier.groupby("format"):
        test = data[data["format"].eq(fmt) & data.split.eq("test") & data.theme.isin(THEMES)]
        free = rows[rows.tolerance.eq(1.)].winner.iloc[0]
        for r in rows.itertuples():
            result.append({"format":fmt,"tolerance":r.tolerance,**comparative(test,r.winner,free)})
    pd.DataFrame(result).to_csv(HERE/"test_frontier.csv",index=False)


def run():
    chosen = json.loads((HERE/"selection.json").read_text())
    winners = json.loads((HERE/"transformer_selection.json").read_text())
    assert hashlib.sha256((HERE/"weights"/"original.pt").read_bytes()).hexdigest()==chosen["personal_hash"]
    assert (HERE/"practical.json").exists()
    panel = Panel(EVAL)
    ids = np.arange(len(panel.rows))
    student_frames = []
    with Referee() as sf:
        for fmt in reversed(FORMATS):
            for name in STUDENTS:
                model = Ghost(name)
                assert model.metadata[fmt]==panel.inputs[fmt]["info"]
                frame = panel.assess(sf,name,fmt,ids,model=model.model)
                student_frames.append(frame)
                print(fmt,name,len(frame),"scored",flush=True)
            if fmt=="rapid":
                grades = pd.concat(student_frames)
                rank_human(grades[grades.split.eq("human")])
            for label in ("A","B","transformer"):
                teacher = winners["assignments"][fmt] if label=="transformer" else label
                source = winners if label=="transformer" else chosen
                assert panel.teacher(teacher)["info"]["hash_state"]==source["teachers"][teacher]
                frame = panel.assess(sf,"teacher_"+label,fmt,ids,teacher=teacher)
                student_frames.append(frame)
            pd.concat(student_frames).to_csv(HERE/"transfer_rows.csv.gz",index=False)
    df = pd.concat(student_frames)
    summarize(df,chosen["assignments"])


if __name__=="__main__":
    torch.set_num_threads(1)
    run()
