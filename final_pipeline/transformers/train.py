"""Identical boards, labels, losses, learning rate schedule and stopping rule as B."""
import argparse
import json
import math
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from final_pipeline.engine.network import SEED, save
from final_pipeline.engine.supervise import encoded
from .model import BoardTransformer, RUN


@torch.inference_mode()
def metrics(model, valid, batch):
    model.eval()
    parts = []
    for i in range(0, len(valid[0]), batch):
        x, ids, y, z = (a[i:i+batch] for a in valid)
        raw, v = model(x)
        legal = model.legal(raw, ids)
        winner = ids.gather(1, legal.argmax(1, keepdim=True)).flatten()
        parts.append(torch.stack((F.cross_entropy(legal, y, reduction="none"),
                                  (v-z).square(), (legal.argmax(1)==y).float(),
                                  (legal.topk(3).indices==y[:, None]).any(1).float(),
                                  (raw.argmax(1)==model.slots[winner]).float())))
    nll, mse, top1, top3, raw_legal = torch.cat(parts, 1).mean(1).cpu().tolist()
    return dict(nll=nll, mse=mse, objective=nll+mse, top1=top1, top3=top3,
                raw_top1_legal=raw_legal, positions=len(valid[0]))


def train_one(kind, device, train, valid, epochs=60, patience=10, batch=256, folder=RUN, auxiliary=.10):
    torch.manual_seed(SEED)
    model = BoardTransformer(kind).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=.0025, weight_decay=.001)
    n = len(train[0])
    count = sum(p.numel() for p in model.parameters())
    elapsed, best, best_epoch = 0., math.inf, 0
    folder.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    with (folder/f"{kind}.jsonl").open("w") as f:
        for epoch in range(epochs+1):
            lr = .0025 * (.5 ** ((max(epoch, 1)-1)//8))
            training_loss = None
            if epoch:
                for g in opt.param_groups:
                    g["lr"] = lr
                model.train()
                clock = time.perf_counter()
                losses = []
                # Independent shuffle stream means both architectures see identical batches.
                rng = torch.Generator().manual_seed(SEED+epoch)
                for idx in torch.randperm(n, generator=rng).to(device).split(batch):
                    x, ids, y, z = (t.index_select(0, idx) for t in train)
                    logits, value = model(x)
                    loss = F.cross_entropy(model.legal(logits, ids), y) + F.mse_loss(value, z)
                    if auxiliary:
                        target = model.slots[ids.gather(1, y[:, None]).flatten()]
                        loss = loss + auxiliary * F.cross_entropy(logits, target)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    losses.append(loss.detach()*len(idx))
                training_loss = float(torch.stack(losses).sum().cpu())/n
                elapsed += time.perf_counter()-clock
            row = dict(kind=kind, epoch=epoch, n=n, examples=epoch*n, device=device, seed=SEED,
                       params=count, batch=batch, train=training_loss, train_seconds=elapsed,
                       lr=lr, auxiliary=auxiliary, updates=epoch*math.ceil(n/batch), **metrics(model, valid, batch),
                       wall_seconds=time.perf_counter()-start)
            if not math.isfinite(row["objective"]):
                raise ArithmeticError(row)
            if row["objective"] < best:
                best, best_epoch = row["objective"], epoch
                save(model, folder/f"{kind}.pt", **row)
            row["best_epoch"] = best_epoch
            print(json.dumps(row), file=f, flush=True)
            print(json.dumps(row), flush=True)
            if epoch - best_epoch >= patience:
                break


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"])
    p.add_argument("--models", nargs="+", choices=["encoder", "decoder"], default=["encoder", "decoder"])
    p.add_argument("--epochs", default=60, type=int)
    p.add_argument("--patience", default=10, type=int)
    p.add_argument("--batch", default=256, type=int)
    p.add_argument("--folder", default=RUN/"primary", type=Path)
    p.add_argument("--auxiliary", type=float, default=.10)
    args = p.parse_args()
    torch.set_num_threads(2)
    train, valid = (encoded(split, args.device) for split in ("train", "validation"))
    for kind in args.models:
        train_one(kind, args.device, train, valid, args.epochs, args.patience, args.batch, args.folder,
                  args.auxiliary)


if __name__ == "__main__":
    main()
