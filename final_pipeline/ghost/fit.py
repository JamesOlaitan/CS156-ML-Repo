"""Refit the separate-tail adaptation with nested samples of the most recent training games."""
import argparse
import hashlib
import json
import time

import chess
import numpy as np
import pandas as pd
import torch

from .history import read, SPLITS
from .player import (FORMATS, HERE, Ghost, backbone, new_player, save, external_inputs, VOCAB,
                     mirror_move, restore, snapshot, context)
from maia_features import CHECKPOINT_DIR, get_cache, finish_embedding
from maia_transfer import clock_inputs, binary_loss, move_loss, HEAD_LR, TAIL_LR, MOVE_WEIGHT

SEED = 156
BATCH = 128
CLOCKS = ["pre_clock_seconds", "opponent_pre_clock_seconds", "base_seconds", "increment_seconds", "ply"]


class Historic:
    def __init__(self, audit=False):
        self.rows = read(audit)
        self.cached = get_cache(self.rows, backbone(), CHECKPOINT_DIR, BATCH, "cpu")
        self.ids = {(fmt, s): np.flatnonzero(self.rows.use & self.rows["format"].eq(fmt) &
                                              self.rows.split.eq(s)) for fmt in FORMATS for s in SPLITS}
        self.labels = torch.tensor(self.rows.substantial_mistake.values, dtype=torch.float)
        self.clocks = self.rows[CLOCKS].to_numpy(float)

    def configure(self, fit_ids):
        subset = self.rows.iloc[fit_ids]
        _, norm = clock_inputs(subset)
        rating = int(subset.drop_duplicates("game_id").player_elo.median())
        info = {"clock": norm, "rating": rating, "games": int(subset.game_id.nunique()),
                "turns": len(subset), "train_ids_sha256":
                    hashlib.sha256("\n".join(subset.row_id).encode()).hexdigest()}
        self.use_norm(info)
        return info

    def use_norm(self, info):
        self.extra = context(self.clocks, info["clock"])
        # The two missing initial player ratings use this fit's median, never a future game.
        self.overrides = {}
        for i in np.flatnonzero(self.rows.player_elo.isna()):
            row = self.rows.iloc[i]
            self.overrides[i] = external_inputs([chess.Board(row.fen)], row["format"], info)[0][0]

    def inputs(self, ids):
        tok = self.cached["prefix_tokens"][self.cached["indices"][ids]]
        for j, k in enumerate(ids):
            if k in self.overrides:
                tok[j] = self.overrides[k]
        return tok, self.extra[ids], self.cached["legal"][ids], self.cached["target"][ids]


def batches(ids):
    for i in range(0, len(ids), BATCH):
        yield ids[i:i+BATCH]


@torch.no_grad()
def predictions(data, model, fmt, ids):
    parts = []
    for group in batches(ids):
        tok, extra, legal, target = data.inputs(group)
        if model is None:
            net = backbone()
            logits = net.fc_1(finish_embedding(tok, net.transformer.elo_layers[-1][-1],
                                              net.transformer.norm, net.last_ln))
        else:
            _, logits = model.eval()(fmt, extra, tok)
        p = logits.masked_fill(~legal, -torch.inf).log_softmax(-1)
        nll = -p.gather(1, target[:, None]).flatten()
        rank = (p > -nll[:, None]).sum(1) + 1
        top = p.argmax(1)
        parts.append(np.stack((rank.numpy(), nll.numpy(), top.numpy()), axis=1))
    rank, nll, top = np.concatenate(parts).T
    return pd.DataFrame({"top1": rank <= 1, "top3": rank <= 3, "nll": nll,
                         "choice": top.astype(int)}, index=ids)


def scores(df):
    return {"n": len(df), **{k: float(df[k].mean()) for k in ["top1", "top3", "nll"]}}


def fit_one(data, fmt, train, epochs, curve):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    info = data.configure(train)
    model = new_player()
    opt = torch.optim.AdamW([
        {"params": list(model.risk[fmt].parameters()) + list(model.moves[fmt].parameters()),
         "lr": HEAD_LR, "weight_decay": .01},
        {"params": model.tails[fmt].parameters(), "lr": TAIL_LR, "weight_decay": 0.},
    ], foreach=False)
    start = time.monotonic()
    best = (float("inf"), 0, None)
    for epoch in range(1, epochs+1):
        model.train()
        for ids in batches(rng.permutation(train)):
            tok, game, legal, target = data.inputs(ids)
            risk, logits = model(fmt, game, tok)
            loss = binary_loss(risk, data.labels[ids]) + MOVE_WEIGHT * move_loss(logits, legal, target).mean()
            opt.zero_grad(set_to_none=True)
            (len(ids) / BATCH * loss).backward()
            opt.step()
        metrics = scores(predictions(data, model, fmt, data.ids[fmt, "validation"]))
        curve.append({"format": fmt, "train_games": info["games"], "train_turns": len(train),
                      "epoch": epoch, "seconds": time.monotonic() - start, **metrics})
        print(fmt, info["games"], epoch, round(metrics["nll"], 5),
              round(curve[-1]["seconds"], 1), flush=True)
        if metrics["nll"] < best[0]:
            best = (metrics["nll"], epoch,
                    {k:v for k,v in snapshot(model).items() if f".{fmt}." in k})
    restore(model, best[2])
    info.update({"epoch": best[1], "validation_nll": best[0]})
    return model.eval(), best[2], info


def run(epochs=12):
    data = Historic(audit=True)
    curve, nested, metrics, frames, meta = [], [], [], [], {}
    original = new_player()

    def evaluate(fmt, model, name, info, keep=False):
        for split in ("validation", "test"):
            pred = predictions(data, model, fmt, data.ids[fmt, split])
            frame = data.rows.loc[pred.index, ["game_id","row_id","substantial_mistake","move_uci"]].join(pred)
            nested.append({"model": name, "format": fmt, "split": split, "games": info["games"],
                           "turns": info["turns"], "epoch": info["epoch"], **scores(pred)})
            if keep:
                for label, part in [("all", frame), ("mistake", frame[frame.substantial_mistake.eq(1)]),
                                    ("other", frame[frame.substantial_mistake.eq(0)])]:
                    metrics.append({"format": fmt, "model": name, "split": split, "subset": label,
                                    "games": part.game_id.nunique(), **scores(part)})
                frame["top_uci"] = [mirror_move(VOCAB[j]) if flip else VOCAB[j]
                                   for j,flip in zip(frame.choice, data.cached["black"][frame.index.values])]
                frames.append(frame.drop(columns="choice").assign(model=name, format=fmt, split=split))

    trains = {}
    for fmt in FORMATS:
        train = data.rows.loc[data.ids[fmt, "train"]].sort_values(["end_time","ply"])
        trains[fmt] = train
        model, state, info = fit_one(data, fmt, train.index.to_numpy(), epochs, curve)
        restore(original, state)
        meta[fmt] = info
        pd.DataFrame(curve).to_csv(HERE / "epochs.csv", index=False)
    save("original", original, meta, seed=SEED, epochs=epochs)
    reloaded = Ghost()
    for fmt in FORMATS:
        data.use_norm(meta[fmt])
        evaluate(fmt, None, "generic", {"games": 0, "turns": 0, "epoch": 0}, True)
        evaluate(fmt, reloaded.model, "original", meta[fmt], True)
    pd.DataFrame(metrics).to_csv(HERE / "imitation.csv", index=False)
    pd.concat(frames).to_csv(HERE / "imitation_rows.csv.gz", index=False)
    (HERE / "fit.json").write_text(json.dumps(meta, indent=2) + "\n")
    for fmt, train in trains.items():
        sizes = [16, 32, 64, 123, 256, 512, 1024] if fmt == "bullet" else [16, 32, 64]
        for n in sizes:
            games = train.drop_duplicates("game_id").game_id.tail(n)
            ids = train[train.game_id.isin(games)].index.to_numpy()
            model, _, info = fit_one(data, fmt, ids, epochs, curve)
            evaluate(fmt, model, "subset", info)
            pd.DataFrame(curve).to_csv(HERE / "epochs.csv", index=False)
            pd.DataFrame(nested).sort_values(["format","split","games"]).to_csv(HERE / "nested.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=12)
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.epochs)
