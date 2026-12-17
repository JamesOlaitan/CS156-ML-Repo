"""Measure a single CPU decision separately from batched GPU throughput."""
import time
import numpy as np
import torch

from .network import RUN, load_model
from .sweep import OUT, BUDGETS, replay, sample, write_records
from .search import policies


def run():
    torch.set_num_threads(1)
    examples = sample(16)
    boards = replay(examples)
    rng = np.random.default_rng(156)
    records = []
    for name in ["A","B"]:
        model = load_model(RUN/name/"r024.pt")
        for sims,depth,uniform in BUDGETS:
            variant = ("uniform" if uniform else "learned")+f"_{sims}_d{depth}" if sims else "direct"
            policies(model,[boards[0]],sims,depth,uniform)
            for j in rng.permutation(len(boards)):
                start = time.perf_counter_ns()
                policy, = policies(model,[boards[j]],sims,depth,uniform)
                us = (time.perf_counter_ns()-start)/1000
                records.append(dict(model=name,variant=variant,format=examples[j]["format"],
                                    row_id=examples[j]["row_id"],ms=us/1000,move=max(policy,key=policy.get)))
    write_records(OUT/"latency.csv",records)
    summarize(records)


def summarize(records):
    table, by_format = [], []
    for model,variant in dict.fromkeys((r["model"],r["variant"]) for r in records):
        runs = [r for r in records if r["model"]==model and r["variant"]==variant]
        for fmt in ("pooled", "bullet", "rapid"):
            times = [float(r["ms"]) for r in runs if fmt=="pooled" or r["format"]==fmt]
            row = dict(model=model, variant=variant, n=len(times), mean_ms=np.mean(times),
                       median_ms=np.median(times), p90_ms=np.quantile(times,.90))
            if fmt=="pooled":
                table.append(row)
            else:
                by_format.append(dict(format=fmt, **row))
    write_records(OUT/"latency_summary.csv",table)
    write_records(OUT/"latency_by_format.csv",by_format)


if __name__=="__main__":
    run()
