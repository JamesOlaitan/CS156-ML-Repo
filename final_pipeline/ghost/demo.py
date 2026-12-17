"""Recompute the imitation headline from row-level predictions using only the standard library."""
from collections import defaultdict
import csv
import gzip
from pathlib import Path
import statistics

HERE = Path(__file__).resolve().parent


def demo():
    with gzip.open(HERE/"imitation_rows.csv.gz","rt") as f:
        forecasts = [r for r in csv.DictReader(f) if r["split"]=="test"]
    with (HERE/"imitation.csv").open() as f:
        published = {(r["format"],r["model"]):r for r in csv.DictReader(f)
                     if r["split"]=="test" and r["subset"]=="all"}
    print("Format   Player      Games   Turns    Top 1    Top 3     NLL")
    for fmt in ("bullet","rapid"):
        ids = None
        for model in ("generic","original"):
            rows = [r for r in forecasts if r["model"]==model and r["format"]==fmt]
            keys = {r["row_id"] for r in rows}
            assert len(keys)==len(rows) and (ids is None or keys==ids)
            ids = keys
            n = len(rows)
            games = len({r["game_id"] for r in rows})
            top = statistics.mean(r["move_uci"]==r["top_uci"] for r in rows)
            three = statistics.mean(r["top3"]=="True" for r in rows)
            loss = statistics.mean(float(r["nll"]) for r in rows)
            check = published[fmt,model]
            for key,value in zip(("n","games","top1","top3","nll"),(n,games,top,three,loss)):
                assert abs(value-float(check[key]))<1e-7
            print(f"{fmt:<9}{model:<12}{games:>5}   {n:>5}   {top:>6.1%}   {three:>6.1%}   {loss:>5.3f}")


if __name__=="__main__":
    demo()
