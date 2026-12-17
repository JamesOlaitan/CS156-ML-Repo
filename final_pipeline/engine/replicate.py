"""Check early variability with a second initialization and fresh game randomness."""
import argparse

from .network import RUN
from .selfplay import one_round, validation
from .supervise import run as supervised_run


def run(device):
    seed = 8156
    folder = RUN/"replicate"
    if not (folder/"complete").exists():
        supervised_run(device=device,seed=seed,destination=folder)
        (folder/"complete").write_text("Supervised sweep completed.\n")
    panel = validation(device)
    for i in (1,2):
        for arm in ("A","B"):
            path = folder/("init.pt" if arm=="A" else "supervised.pt")
            opts = argparse.Namespace(
                arm=arm, arms=["A","B"], run=str(folder), device=device, start=str(path),
                games=64, plies=96, rounds=2, sims=400, depth=32, width=8,
                limit=512, seed=seed, batch=128, updates=96, replay=24576, lr=.00035)
            one_round(opts,panel,i)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--device",default="cpu")
    run(p.parse_args().device)
