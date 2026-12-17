"""Fit B from the historical training fold. Leave the test fold closed."""
import argparse
import csv
import gzip
import hashlib
import json
import math
import time

import chess
import numpy as np
import torch
from torch.nn import functional as F

from .network import HERE, RUN, SEED, EXCLUDED, Network, encode, move_id, save

CORPUS = HERE.parents[1] / "pipeline_2/data/processed/positions.csv.gz"


def rows(split):
    with gzip.open(CORPUS, "rt") as source:
        for r in csv.DictReader(source):
            if r["split"] == split and r["game_id"] not in EXCLUDED:
                yield r


def encoded(split, device="cpu"):
    signature = hashlib.sha256(CORPUS.read_bytes() + str(sorted(EXCLUDED)).encode()).hexdigest()
    path = HERE / ".cache" / f"{split}_{signature[:12]}.npz"
    if not path.exists():
        xs, moves, targets, values = [], [], [], []
        for r in rows(split):
            b = chess.Board(r["fen"])
            moves.append([move_id(b, m) for m in b.legal_moves])
            targets.append(moves[-1].index(move_id(b, b.parse_uci(r["best_move_uci"]))))
            values.append(float(r["best_expected_score"]) * 2 - 1)
            xs.append(encode(b))
        legal = np.full((len(moves), max(map(len, moves))), -1, dtype=np.int32)
        for i, indices in enumerate(moves):
            legal[i, :len(indices)] = indices
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.with_suffix(".tmp").open("wb") as f:
            np.savez(f, x=np.asarray(xs, np.uint8), legal=legal,
                     y=np.array(targets), z=np.asarray(values, np.float32))
        path.with_suffix(".tmp").replace(path)
    data = np.load(path)
    return tuple(torch.from_numpy(data[k]).to(device=device, dtype=d)
                 for k, d in zip(("x", "legal", "y", "z"),
                                 (torch.float32, torch.long, torch.long, torch.float32)))


def legal_scores(logits, indices):
    return logits.gather(1, indices.clamp_min(0)).masked_fill(indices < 0, -1e9)


@torch.inference_mode()
def evaluate(model, data, batch_size=512):
    model.eval()
    xs, ids, targets, values = data
    metrics = []
    for i in range(0, len(xs), batch_size):
        sl = slice(i, i+batch_size)
        logits, value = model(xs[sl])
        scores = legal_scores(logits, ids[sl])
        y = targets[sl]
        metrics.append(torch.stack([
            F.cross_entropy(scores, y, reduction="none"),
            (value - values[sl]).square(),
            (scores.argmax(1) == y).float(),
            (scores.topk(3).indices == y[:, None]).any(1).float(),
            (logits.argmax(1)[:, None] == ids[sl]).any(1).float()]))
    nll, mse, top1, top3, legal = torch.cat(metrics, 1).mean(1).cpu().tolist()
    return dict(nll=nll, mse=mse, objective=nll+mse, top1=top1, top3=top3,
                raw_top1_legal=legal, positions=len(xs))


def run(device="cpu", epochs=60, patience=10, batch=256, seed=SEED, destination=RUN):
    torch.set_num_threads(3)
    torch.manual_seed(seed)
    model = Network().to(device)
    save(model, destination/"init.pt", seed=seed)
    train = encoded("train", device)
    valid = encoded("validation", device)
    n = len(train[0])
    print(n, "training positions", len(valid[0]), "validation positions", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0025, weight_decay=0.001)
    best, best_epoch, elapsed = math.inf, 0, 0
    with open(destination/"supervised.jsonl", "w") as f:
        for epoch in range(epochs + 1):
            lr = 0.0025 * (0.5 ** ((max(1, epoch)-1) // 8))
            mean = None
            if epoch:
                for group in opt.param_groups:
                    group["lr"] = lr
                model.train()
                start = time.perf_counter()
                losses = []
                for idx in torch.randperm(n).to(device).split(batch):
                    x, legal, target, z = (t.index_select(0, idx) for t in train)
                    logits, value = model(x)
                    best_move = legal.gather(1, target[:, None]).flatten()
                    loss = (F.cross_entropy(legal_scores(logits, legal), target) + F.mse_loss(value, z)
                            + 0.10 * F.cross_entropy(logits, best_move))
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    losses.append(loss.detach() * len(idx))
                mean = float(torch.stack(losses).sum().cpu()) / n
                elapsed += time.perf_counter() - start
            row = dict(epoch=epoch, train=mean, n=n, device=device, seed=seed, lr=lr,
                       train_seconds=elapsed, updates=epoch*math.ceil(n/batch), **evaluate(model, valid))
            if not math.isfinite(row["objective"]):
                raise ArithmeticError(row)
            if best > row["objective"]:
                best_epoch, best = epoch, row["objective"]
                save(model, destination/"supervised.pt", **row)
            row["best_epoch"] = best_epoch
            save(model, destination / "epochs" / f"e{epoch:02}.pt", **row)
            print(json.dumps(row), file=f, flush=True)
            print(json.dumps(row), flush=True)
            if epoch - best_epoch >= patience:
                break


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cpu")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--patience", type=int, default=10)
    run(**vars(p.parse_args()))
