"""Enrich the listening pool with low-loss wins. Keep the original 60-game study unchanged."""
import argparse
from collections import Counter
import csv
import json
import random
from time import monotonic

from .select import HERE, SEED, DEFAULT_ENGINE, archive, candidates, write_csv, score_one, verify


def choose(source):
    rng = random.Random(SEED+1)
    with (HERE/"selection.csv").open() as f:
        used = {row["game_id"] for row in csv.DictReader(f)}
    available = candidates(source,min_plies=40,max_plies=80)
    groups = {}
    for fmt in ("bullet","rapid"):
        rows = [r for r in available if r["format"]==fmt and r["outcome"]=="win"]
        rng.shuffle(rows)
        rows.sort(key=lambda row:row["sampled_loss"])
        # Store a quintile for the eligible 40–80 ply wins; ties broken by a seeded shuffle.
        group = [dict(r,loss_quintile=1+(5*i)//len(rows)) for i,r in enumerate(rows) if r["game_id"] not in used]
        groups[fmt] = group[:40]
    return [g[i] for i in range(40) for g in groups.values() if len(g)>i]


def run(engine):
    start = monotonic()
    source = archive()
    path = HERE/"supplement_candidates.csv"
    if not path.exists():
        write_csv(path,choose(source))
    with path.open() as f:
        rows = list(csv.DictReader(f))
    counts = Counter()
    attempts,selected = [],[]
    for row in rows:
        fmt = row["format"]
        if min(counts[fmt,"great"],counts[fmt,"neither"])>=4:
            continue
        completed = score_one(row,source[row["game_id"]],engine)
        cat = completed["own_category"]
        use = cat in ("great","neither") and counts[fmt,cat]<4
        attempts.append(dict(completed,selected=use))
        if use:
            selected.append(completed)
            counts[fmt,cat]+=1
            write_csv(HERE/"supplement.csv",selected)
        write_csv(HERE/"supplement_attempts.csv",attempts)
        print(len(attempts),fmt,cat,round(monotonic()-start,1),dict(counts),flush=True)
    summary = [{"format":fmt,"attempts":sum(x["format"]==fmt for x in attempts),
                "great":counts[fmt,"great"],"neither":counts[fmt,"neither"]} for fmt in ("bullet","rapid")]
    (HERE/"supplement_audit.json").write_text(json.dumps(summary,indent=2)+"\n")


def audit():
    def read(name):
        with (HERE/name).open() as f:
            return list(csv.DictReader(f))
    attempts = read("supplement_attempts.csv")
    selected = read("supplement.csv")
    committed = {r["game_id"] for r in attempts}
    targets = [r for r in read("supplement_candidates.csv") if r["game_id"] in committed]
    assert not committed.intersection(r["game_id"] for r in read("manifest.csv"))
    assert len(targets)==len(attempts) and len(committed)==len(attempts)
    assert {r["game_id"] for r in selected}=={r["game_id"] for r in attempts if r["selected"]=="True"}
    for fmt in ("rapid","bullet"):
        x = [r for r in attempts if r["format"]==fmt]
        assert len(x)<=40
        for cat in ("neither","great"):
            n = sum(r["own_category"]==cat and r["format"]==fmt for r in selected)
            assert n==min(4,sum(r["own_category"]==cat for r in x))
            assert n==4 or len(x)==40
    verify(targets,archive(),HERE/"supplement_attempts.csv")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine",default=DEFAULT_ENGINE)
    parser.add_argument("--verify-only",action="store_true")
    args = parser.parse_args()
    if args.verify_only:
        audit()
    else:
        run(args.engine)
