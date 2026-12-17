"""Cache frozen Maia-2 puzzle prefixes, separately from labels and teacher predictions."""
import argparse
import hashlib
import json
import time

import chess
import numpy as np
import torch

from .history import key
from .player import HERE, FORMATS, external_inputs, VOCAB, MOVE_INDEX, mirror_move
from .referee import TRIALS
from .costs import THEMES

CACHE = HERE / "cache"
STUDY_HASH = "e7f57cd394a798806eb33f70276c4f9c7116295e25e1cd8beccf33aab55d8d01"
EXTRA = TRIALS.with_name("extra_general.json")
EXTRA_HASH = "d0bcc74c8ac3cf767d8c10f5e54bcda627e5f856a2d4d666037b8afda849baa6"
TRAIN = ("train", "validation")
EVAL = ("test", "human")


def read_trials(splits):
    assert hashlib.sha256(TRIALS.read_bytes()).hexdigest() == STUDY_HASH
    assert hashlib.sha256(EXTRA.read_bytes()).hexdigest() == EXTRA_HASH
    all_trials = json.loads(TRIALS.read_text()) + json.loads(EXTRA.read_text())
    for x in ("source_game", "id"):
        assert len({p[x] for p in all_trials}) == len(all_trials)
    assert len({key(p["fen"]) for p in all_trials}) == len(all_trials)
    if any(s in EVAL for s in splits) and not (HERE / "selection.json").exists():
        raise RuntimeError("Freeze the validation teacher assignments before accessing the tests")
    return [p for p in all_trials if p["split"] in splits and
            (p["split"] != "train" or p["theme"] in THEMES + ("general",))]


def cache_name(fmt, splits):
    return CACHE / f"{fmt}_{splits[0]}.pt"


def prepare(splits, device):
    CACHE.mkdir(exist_ok=True)
    info = json.loads((HERE / "fit.json").read_text())
    rows = read_trials(splits)
    boards = [chess.Board(p["fen"]) for p in rows]
    for fmt in FORMATS:
        start = time.monotonic()
        tok, extra, legal = [], [], []
        for k in range(0,len(rows),64):
            t,x,l = external_inputs(boards[k:k+64],fmt,info[fmt],device=device)
            tok.append(t.cpu())
            extra.append(x)
            legal.append(l)
            if k % 512 == 0:
                print(fmt,k,round(time.monotonic()-start,1),flush=True)
        torch.save({"tokens":torch.cat(tok),"extra":torch.cat(extra),"legal":torch.cat(legal),
                    "ids":[p["id"] for p in rows],"info":info[fmt]}, cache_name(fmt,splits))
        print(fmt, len(rows), time.monotonic()-start, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--final", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    prepare(EVAL if args.final else TRAIN,args.device)
