"""Post hoc replay experiment. The main A and B training paths remain unchanged."""
import argparse
import torch

from .network import RUN, SEED
from .selfplay import one_round, validation


def run(device):
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    valid = validation(device)
    opts = argparse.Namespace(
        arm="anchored", arms=["anchored"], run=str(RUN), device=device, start="supervised",
        games=64, plies=96, rounds=24, sims=400, depth=32, width=8, anchor=True,
        limit=512, seed=SEED, batch=128, updates=96, replay=24576, lr=.00035)
    for i in range(1,25):
        one_round(opts,valid,i)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--device",default="cpu")
    run(p.parse_args().device)
