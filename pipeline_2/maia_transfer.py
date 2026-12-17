"""Fit personal mistake and move heads on the same official Maia-2 Rapid checkpoint."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import time

from maia2 import __version__ as maia_version
from maia2.inference import prepare
from maia2.utils import mirror_move
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from maia_features import (
    CHECKPOINT_DIR, CHECKPOINT_SHA256, CHECKPOINT_URL, FORMATS, ROOT,
    finish_embedding, get_cache, load_maia, load_rows,
)
from risk_metrics import risk_metrics


HEAD_WIDTH = 48
MOVE_RANK = 16
MOVE_WEIGHT = 0.30
HEAD_LR = 0.001
TAIL_LR = 0.00002
MODELS = {
    "maia_context": "format_heads",
    "maia_frozen": "format_heads",
    "maia_shared": "shared",
    "maia_separate": "separate",
    "maia_zero_shot": "pretrained",
}


def clock_inputs(rows):
    """Transform pre-move timing and phase, using training rows to set the scale."""
    fields = ["pre_clock_seconds", "opponent_pre_clock_seconds", "base_seconds", "increment_seconds", "ply"]
    numbers = rows[fields].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    missing = ~np.isfinite(numbers)
    transformed = np.log1p(np.maximum(np.where(missing, 0.0, numbers), 0.0))
    train = rows.split.eq("train").to_numpy()
    # Each median uses observed training inputs only. Missingness remains explicit.
    medians = np.array([
        np.median(transformed[train & ~missing[:, j], j]) if (train & ~missing[:, j]).any() else 0.0
        for j in range(len(fields))
    ])
    filled = np.where(missing, medians, transformed)
    center = filled[train].mean(axis=0)
    scale = filled[train].std(axis=0)
    scale[scale < 1e-6] = 1.0
    combined = np.column_stack([np.clip((filled - center) / scale, -8.0, 8.0), missing])
    return torch.from_numpy(combined).float(), {
        "fields": fields, "log1p_train_medians": medians.tolist(),
        "filled_train_mean": center.tolist(), "filled_train_std": scale.tolist(),
    }


class RiskHead(nn.Module):
    """A manually parameterized one-hidden-layer Bernoulli predictor."""

    def __init__(self, width):
        super().__init__()
        self.weight_in = nn.Parameter(torch.empty(width, HEAD_WIDTH))
        self.bias_in = nn.Parameter(torch.zeros(HEAD_WIDTH))
        self.weight_out = nn.Parameter(torch.empty(HEAD_WIDTH))
        self.bias_out = nn.Parameter(torch.zeros(()))
        nn.init.xavier_uniform_(self.weight_in)
        nn.init.normal_(self.weight_out, std=0.05)

    def forward(self, features):
        hidden = F.gelu(features @ self.weight_in + self.bias_in)
        return F.dropout(hidden, p=0.15, training=self.training) @ self.weight_out + self.bias_out


class MoveHead(nn.Module):
    """A low-rank residual over Maia's policy and a positive logit temperature."""

    def __init__(self, width, moves):
        super().__init__()
        self.to_latent = nn.Parameter(torch.empty(width, MOVE_RANK))
        self.to_policy = nn.Parameter(torch.zeros(MOVE_RANK, moves))
        self.log_temperature = nn.Parameter(torch.zeros(()))
        nn.init.xavier_uniform_(self.to_latent)

    def forward(self, features, maia_logits):
        correction = torch.tanh(features @ self.to_latent) @ self.to_policy
        temperature = self.log_temperature.clamp(-1.0, 1.0).exp()
        return maia_logits / temperature + correction


class PersonalMaia(nn.Module):
    def __init__(self, variant, maia, clock_width):
        super().__init__()
        self.variant = variant
        uses_board = variant != "maia_context"
        width = clock_width + (maia.cfg.dim_vit if uses_board else 0)
        self.risk = nn.ModuleDict({fmt: RiskHead(width) for fmt in FORMATS})
        self.moves = nn.ModuleDict({fmt: MoveHead(width, maia.fc_1.out_features) for fmt in FORMATS}) if uses_board else nn.ModuleDict()
        self.tails = nn.ModuleDict()
        pretrained_tail = maia.transformer.elo_layers[-1][-1]
        if variant == "maia_shared":
            self.tails["both"] = deepcopy(pretrained_tail).requires_grad_(True)
        if variant == "maia_separate":
            self.tails.update({fmt: deepcopy(pretrained_tail).requires_grad_(True) for fmt in FORMATS})
        self.token_norm = maia.transformer.norm
        self.board_norm = maia.last_ln
        self.policy = maia.fc_1

    def forward(self, fmt, context, board):
        # Keep the original normalization and pretrained dropout in inference mode.
        if self.tails:
            tail = self.tails["both" if self.variant == "maia_shared" else fmt].eval()
            board = finish_embedding(board, tail, self.token_norm, self.board_norm)
        if self.variant == "maia_context":
            return self.risk[fmt](context), None
        features = torch.cat((board, context), dim=1)
        return self.risk[fmt](features), self.moves[fmt](features, self.policy(board))


def move_loss(logits, legal, chosen):
    # logsumexp normalizes only the legal moves on each individual board.
    masked = logits.masked_fill(~legal, -torch.inf)
    chosen_logit = masked.gather(1, chosen[:, None]).squeeze(1)
    return torch.logsumexp(masked, dim=1) - chosen_logit


def legal_move_summary(logits, legal, chosen):
    logits, legal, chosen = logits.cpu(), legal.cpu(), chosen.cpu()
    normalized = logits.masked_fill(~legal, -torch.inf).log_softmax(dim=1)
    # A stable sort resolves tied values by Maia's fixed vocabulary order.
    ranked = normalized.argsort(dim=1, descending=True, stable=True)
    top_indices = ranked[:, :3]
    return {
        "move_nll": -normalized.gather(1, chosen[:, None]).squeeze(1).numpy(),
        "rank": (1 + (ranked == chosen[:, None]).nonzero()[:, 1]).numpy(),
        "top_indices": top_indices.numpy(),
        "top_probabilities": normalized.gather(1, top_indices).exp().numpy(),
        "legal_count": legal.sum(1).numpy(),
    }


def binary_loss(logits, chosen):
    return (F.softplus(logits) - chosen * logits).mean()


def clock_and_board_batches(indices_by_format, batch_size, rng=None):
    batches = []
    for fmt, ids in indices_by_format.items():
        shuffled = rng.permutation(ids) if rng is not None else ids
        batches.extend((fmt, shuffled[i:i + batch_size]) for i in range(0, len(shuffled), batch_size))
    if rng is not None:
        rng.shuffle(batches)
    return batches


class Data:
    def __init__(self, rows, cached, maia, batch_size, device, require_labels=True):
        labels = np.empty(len(rows), dtype=np.float32)
        labels.fill(np.nan)
        if require_labels:
            labels = pd.to_numeric(rows.substantial_mistake, errors="raise").to_numpy()
            if not np.isin(labels, [0, 1]).all():
                raise ValueError("Mistake labels must be binary.")
        self.labels = torch.tensor(labels, dtype=torch.float32)
        self.context, self.clock_audit = clock_inputs(rows)
        self.splits = {
            split: {fmt: np.flatnonzero(rows.split.eq(split) & rows["format"].eq(fmt)) for fmt in FORMATS}
            for split in ("train", "validation", "test")
        }
        if any(not len(ids) for group in self.splits.values() for ids in group.values()):
            raise ValueError("Maia requires both formats in every split.")
        if require_labels:
            for ids in self.splits["validation"].values():
                if torch.unique(self.labels[ids]).numel() != 2:
                    raise ValueError("Each validation format needs both binary mistake classes.")
        self.device = device
        self.cached = cached
        pretrained_tail = maia.transformer.elo_layers[-1][-1]
        self.prefix = cached["prefix_tokens"]
        with torch.no_grad():
            self.frozen = torch.cat([
                finish_embedding(tokens.to(device), pretrained_tail, maia.transformer.norm, maia.last_ln).cpu()
                for tokens in self.prefix.split(batch_size)
            ])

    def inputs(self, ids, variant):
        embedding = None
        if variant != "maia_context":
            representations = self.prefix if variant in {"maia_shared", "maia_separate"} else self.frozen
            embedding = representations[self.cached["indices"][ids]].to(self.device)
        return self.context[ids].to(self.device), embedding

    def targets(self, ids):
        return tuple(tensor[ids].to(self.device) for tensor in (
            self.labels, self.cached["legal"], self.cached["target"],
        ))


def snapshot(model):
    return {name: tensor.detach().cpu().clone() for name, tensor in model.named_parameters() if tensor.requires_grad}


def restore(model, state):
    with torch.no_grad():
        for name, value in state.items():
            model.get_parameter(name).copy_(value)


def infer(model, data, split, batch_size, maia=None, rank_moves=True):
    """Keep estimates aligned by row ID and compute move ranks over legal moves."""
    if model is not None:
        model.eval()
    variant = model.variant if model is not None else "maia_zero_shot"
    result = {fmt: [] for fmt in FORMATS}
    with torch.no_grad():
        for fmt, ids in clock_and_board_batches(data.splits[split], batch_size):
            context, board = data.inputs(ids, variant)
            labels, legal, chosen = data.targets(ids)
            if model is None:
                risk_logit, move_logits = None, maia.fc_1(board)
            else:
                risk_logit, move_logits = model(fmt, context, board)
            record = {"ids": ids, "truth": labels.cpu().numpy()}
            if risk_logit is not None:
                record["probability"] = risk_logit.sigmoid().cpu().numpy()
            if move_logits is not None:
                if rank_moves:
                    record.update(legal_move_summary(move_logits, legal, chosen))
                else:
                    record["move_nll"] = move_loss(move_logits, legal, chosen).cpu().numpy()
            result[fmt].append(record)
    return {fmt: {key: np.concatenate([batch[key] for batch in records]) for key in records[0]} for fmt, records in result.items()}


def fit_variant(variant, data, maia, epochs, batch_size, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    personal = PersonalMaia(variant, maia, data.context.shape[1]).to(data.device)
    heads = list(personal.risk.parameters()) + list(personal.moves.parameters())
    optimizer = torch.optim.AdamW([
        {"params": heads, "lr": HEAD_LR, "weight_decay": 0.01},
        {"params": personal.tails.parameters(), "lr": TAIL_LR, "weight_decay": 0.0},
    ])
    train_groups = data.splits["train"]
    total = sum(map(len, train_groups.values()))
    # Weight each position inversely by the number of training rows of its format.
    format_weight = {fmt: total / (len(FORMATS) * len(ids)) for fmt, ids in train_groups.items()}
    history = []
    best = {"risk": (-np.inf, 0, None), "move": (-np.inf, 0, None)}
    started = time.monotonic()

    for epoch in range(1, epochs + 1):
        personal.train()
        for fmt, ids in clock_and_board_batches(train_groups, batch_size, rng):
            context, board = data.inputs(ids, variant)
            labels, legal, chosen = data.targets(ids)
            risk_logit, move_logits = personal(fmt, context, board)
            loss = binary_loss(risk_logit, labels)
            if move_logits is not None:
                loss = loss + MOVE_WEIGHT * move_loss(move_logits, legal, chosen).mean()
            optimizer.zero_grad(set_to_none=True)
            (len(ids) / batch_size * format_weight[fmt] * loss).backward()
            optimizer.step()

        validation = infer(personal, data, "validation", batch_size, rank_moves=False)
        scores = {"risk": float(np.mean([
            risk_metrics(part["truth"], part["probability"])["ap"] for part in validation.values()
        ]))}
        if variant != "maia_context":
            scores["move"] = -float(np.mean([part["move_nll"].mean() for part in validation.values()]))
        history.append({"epoch": epoch, "macro_ap": scores["risk"], "macro_move_log_loss": -scores["move"] if "move" in scores else None})
        for objective, score in scores.items():
            if score > best[objective][0]:
                best[objective] = (score, epoch, snapshot(personal))
        if epoch == 1 or epoch % 4 == 0 or epoch == epochs:
            print(f"{variant}: epoch {epoch:02d}, validation macro AP {scores['risk']:.4f}", flush=True)

    info = {
        "validation_history": history,
        "risk_epoch": best["risk"][1], "move_epoch": best["move"][1] or None,
        "trainable_head_parameters": sum(p.numel() for p in heads),
        "trainable_encoder_parameters": sum(p.numel() for p in personal.tails.parameters()),
        "seconds": time.monotonic() - started,
    }
    return personal, best, info


def add_risks(rows, variant, split, result, prediction_frames, metric_records):
    for fmt, part in result.items():
        group = rows.iloc[part["ids"]][["row_id", "game_id", "split", "format", "substantial_mistake"]].copy()
        group["model"] = variant
        group["training_scope"] = MODELS[variant]
        group["probability"] = part["probability"]
        prediction_frames.append(group)
        metric_records.append({
            "model": variant, "training_scope": MODELS[variant], "split": split, "format": fmt,
            **risk_metrics(part["truth"], part["probability"]),
        })


def add_moves(rows, variant, split, result, cached, prediction_frames, metric_records):
    _, _, vocabulary = prepare()
    for fmt, part in result.items():
        ids = part["ids"]
        fields = ["row_id", "game_id", "split", "format", "move_uci"]
        if "substantial_mistake" in rows:
            fields.append("substantial_mistake")
        group = rows.iloc[ids][fields].copy()
        group["model"] = variant
        group["training_scope"] = MODELS[variant]
        group["rank"] = part["rank"]
        group["move_log_loss"] = part["move_nll"]
        group["actual_move_probability"] = np.exp(-part["move_nll"])
        group["legal_count"] = part["legal_count"]
        black = cached["black"][ids].tolist()
        for rank in range(3):
            move_codes = [vocabulary[i] for i in part["top_indices"][:, rank]]
            group[f"top{rank + 1}_uci"] = [
                (mirror_move(move) if flip else move) if count > rank else ""
                for move, flip, count in zip(move_codes, black, part["legal_count"])
            ]
            group[f"top{rank + 1}_probability"] = part["top_probabilities"][:, rank]
        prediction_frames.append(group)
        metric_records.append({
            "model": variant, "training_scope": MODELS[variant], "split": split, "format": fmt,
            "n": int(len(ids)), "top1": float((part["rank"] <= 1).mean()),
            "top3": float((part["rank"] <= 3).mean()), "move_log_loss": float(part["move_nll"].mean()),
            "uniform_top1": float((1.0 / part["legal_count"]).mean()),
            "uniform_top3": float(np.minimum(3.0 / part["legal_count"], 1.0).mean()),
            "uniform_move_log_loss": float(np.log(part["legal_count"]).mean()),
        })


def choose_variant(records, objective, maximize):
    table = pd.DataFrame(records)
    scores = table.loc[table.split.eq("validation")].groupby("model")[objective].mean()
    return str(scores.idxmax() if maximize else scores.idxmin())


def run_zero_shot(positions, output, checkpoint_dir, device, batch_size, encoder_batch_size):
    rows = load_rows(positions)
    maia = load_maia(checkpoint_dir, device)
    cached = get_cache(rows, maia, checkpoint_dir, encoder_batch_size, device)
    data = Data(rows, cached, maia, batch_size, device, require_labels=False)
    frames, metrics = [], []
    for split in ("validation", "test"):
        add_moves(rows, "maia_zero_shot", split, infer(None, data, split, batch_size, maia), cached, frames, metrics)
    output.mkdir(parents=True, exist_ok=True)
    pd.concat(frames, ignore_index=True).to_csv(output / "maia_zero_shot_predictions.csv.gz", index=False)
    pd.DataFrame(metrics).to_csv(output / "maia_zero_shot_metrics.csv", index=False)


def run(positions, output, checkpoint_dir, device, batch_size, encoder_batch_size, epochs, seed):
    rows = load_rows(positions)
    maia = load_maia(checkpoint_dir, device)
    cached = get_cache(rows, maia, checkpoint_dir, encoder_batch_size, device)
    # Apple MPS is fast for the frozen pass. CPU avoids nonfinite updates observed
    # when both fine-tuning variants were optimized in succession on MPS.
    fit_device = "cpu" if torch.device(device).type == "mps" else device
    data = Data(rows, cached, maia.to(fit_device), batch_size, fit_device)
    risk_frames, move_frames = [], []
    risk_records, move_records = [], []
    fitting = {}

    # All hyperparameter and test-model selection decisions use only validation.
    fitted = {}
    for variant in MODELS:
        if variant == "maia_zero_shot":
            validation = infer(None, data, "validation", batch_size, maia)
            add_moves(rows, variant, "validation", validation, cached, move_frames, move_records)
            continue
        personal, best, fitting[variant] = fit_variant(variant, data, maia, epochs, batch_size, seed)
        fitted[variant] = (personal, best)
        restore(personal, best["risk"][2])
        add_risks(rows, variant, "validation", infer(personal, data, "validation", batch_size), risk_frames, risk_records)
        if best["move"][2] is not None:
            restore(personal, best["move"][2])
            add_moves(rows, variant, "validation", infer(personal, data, "validation", batch_size), cached, move_frames, move_records)

    selected_risk = choose_variant(risk_records, "ap", maximize=True)
    selected_move = choose_variant(move_records, "move_log_loss", maximize=False)
    for variant, (personal, best) in fitted.items():
        restore(personal, best["risk"][2])
        add_risks(rows, variant, "test", infer(personal, data, "test", batch_size), risk_frames, risk_records)
        if best["move"][2] is not None:
            restore(personal, best["move"][2])
            add_moves(rows, variant, "test", infer(personal, data, "test", batch_size), cached, move_frames, move_records)
    zero_shot = infer(None, data, "test", batch_size, maia)
    add_moves(rows, "maia_zero_shot", "test", zero_shot, cached, move_frames, move_records)

    output.mkdir(parents=True, exist_ok=True)
    pd.concat(risk_frames, ignore_index=True).to_csv(output / "maia_risk_predictions.csv.gz", index=False)
    pd.concat(move_frames, ignore_index=True).to_csv(output / "maia_move_predictions.csv.gz", index=False)
    pd.DataFrame(risk_records).to_csv(output / "maia_risk_metrics.csv", index=False)
    pd.DataFrame(move_records).to_csv(output / "maia_move_metrics.csv", index=False)
    details = {
        "checkpoint": {"package_version": maia_version, "type": "rapid", "url": CHECKPOINT_URL, "sha256": CHECKPOINT_SHA256},
        "device": fit_device, "torch_version": torch.__version__, "seed": seed,
        "head_lr": HEAD_LR, "tail_lr": TAIL_LR, "move_rank": MOVE_RANK,
        "risk_hidden_width": HEAD_WIDTH, "move_loss_weight": MOVE_WEIGHT,
        "batch_size": batch_size, "encoder_batch_size": encoder_batch_size, "max_epochs": epochs,
        "prefix_tokens_per_board": list(cached["prefix_tokens"].shape[1:]),
        "encoder_output_width": maia.cfg.dim_vit, "move_vocabulary_size": maia.fc_1.out_features,
        "prefix_unique_inputs": len(cached["prefix_tokens"]), "prefix_seconds": cached["prefix_seconds"],
        "prefix_reused_inputs": cached.get("prefix_reused_inputs"),
        "prefix_device": cached.get("prefix_device"),
        "ratings": cached["rating_audit"], "clock_encoding": data.clock_audit,
        "models": fitting, "selected_by_validation": {"risk": selected_risk, "move": selected_move},
    }
    (output / "maia_run.json").write_text(json.dumps(details, indent=2) + "\n")
    print(f"Validation selections: risk {selected_risk}, moves {selected_move}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("positions", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--checkpoint-dir", type=Path, default=CHECKPOINT_DIR)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--encoder-batch-size", type=int, default=128)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--seed", type=int, default=156)
    parser.add_argument("--zero-shot-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    if args.zero_shot_only:
        run_zero_shot(args.positions, args.output, args.checkpoint_dir, args.device, args.batch_size, args.encoder_batch_size)
    else:
        run(args.positions, args.output, args.checkpoint_dir, args.device, args.batch_size, args.encoder_batch_size, args.epochs, args.seed)


if __name__ == "__main__":
    main()
