"""Measure what changes when the same chess learner sees more training games."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from hashlib import sha256
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from baseline_features import Standardizer, build_features
from baselines import FORMATS, network_candidates, tree_candidates, validate_dataset
from evaluate_risk import bootstrapped_metrics, confidence_interval, game_draws
from risk_metrics import risk_metrics


ROOT = Path(__file__).resolve().parent
PERCENTS = (10, 25, 50, 75, 100)
SUBSET_SEEDS = (1201, 1202, 1203, 1204, 1205, 1206)
BOOTSTRAP_SEED = 156
DRAWS = 4_000
DATE_BLOCKS = 5
MODELS = ("Fully connected", "XGBoost")
COUNT_COLUMNS = (
    "train_games", "train_positions", "train_bullet_games", "train_rapid_games",
    "train_bullet_positions", "train_rapid_positions",
)
ROW_META = ["row_id", "game_id", "format", "substantial_mistake"]


def chronological_games(training):
    games = training[["game_id", "format", "game_end_utc"]].drop_duplicates()
    if not games["game_id"].is_unique or games["game_end_utc"].isna().any():
        raise ValueError("Every game must have exactly one format and completion time")
    return games.sort_values(["format", "game_end_utc", "game_id"]).reset_index(drop=True)


def ranked_games(games, seed):
    """Interleave random rankings from five contiguous chronological blocks per format."""
    rng = np.random.default_rng(seed)
    result = []
    for fmt in FORMATS:
        group = games.loc[games["format"] == fmt]
        blocks = np.array_split(group.index.to_numpy(), DATE_BLOCKS)
        if any(len(block) == 0 for block in blocks):
            raise ValueError(f"At least {DATE_BLOCKS} training games are needed in {fmt}")
        ranks = []
        tie_order = rng.permutation(len(blocks))
        for block_number, block in enumerate(blocks):
            shuffled = rng.permutation(block)
            ranked = group.loc[shuffled].assign(
                date_block=block_number + 1,
                block_rank=np.arange(len(block)) + 1,
                priority=(np.arange(len(block)) + 0.5) / len(block),
                block_tie=tie_order[block_number],
            )
            ranks.append(ranked)
        ordered = pd.concat(ranks).sort_values(["priority", "block_tie"])
        ordered = ordered.assign(format_rank=np.arange(len(ordered)) + 1, format_games=len(ordered))
        result.append(ordered.drop(columns=["priority", "block_tie"]))
    return pd.concat(result, ignore_index=True).assign(subset_seed=seed)


def fit_counts(data):
    result = {"train_games": data["game_id"].nunique(), "train_positions": len(data)}
    for mode in FORMATS:
        group = data.loc[data["format"] == mode]
        result[f"train_{mode}_games"] = group["game_id"].nunique()
        result[f"train_{mode}_positions"] = len(group)
    return result


def build_subsets(dataset):
    training = dataset.loc[dataset["split"] == "train"]
    games = chronological_games(training)
    masks = [((100, None), training.index.to_numpy())]
    rankings = []
    for seed in SUBSET_SEEDS:
        ranking = ranked_games(games, seed)
        previous = set()
        for percent in PERCENTS:
            # Round each format quota to the nearest game, with half-games rounded up.
            active = ranking["format_rank"] <= ((ranking["format_games"] * percent + 50) // 100)
            selected = set(ranking.loc[active, "game_id"])
            if not previous < selected:
                raise ValueError(f"Non-nested training design for seed {seed}, size {percent}%")
            earlier = ranking.get("first_percent", pd.Series(0, index=ranking.index))
            ranking["first_percent"] = np.where((earlier == 0) & active, percent, earlier)
            previous = selected
            if percent < 100:
                rows = training.index[training["game_id"].isin(selected)].to_numpy()
                masks.append(((percent, seed), rows))
        rankings.append(ranking)
    return masks, pd.concat(rankings, ignore_index=True)


@dataclass
class Fit:
    model: str
    train_percent: int
    subset_seed: int | None
    settings: dict
    steps_run: int
    validation: np.ndarray
    test: np.ndarray


def fit_one(meta, x, y, validation, test, val_formats, job):
    model_name, percent, seed, train = job
    scaler = Standardizer.fit(x[train])
    train_x = scaler.transform(x[train])
    val_x = scaler.transform(x[validation])
    test_x = scaler.transform(x[test])
    settings = meta[model_name]
    history = []
    if model_name == "Fully connected":
        model, fitted = network_candidates(
            model_name, train_x, y[train], val_x, y[validation], val_formats, "pooled",
            [{"hidden": tuple(settings["hidden"])}], history,
        )
        check = ("candidate", "max_steps", "seed", "learning_rate", "weight_decay",
                 "batch_size", "patience", "parameters")
    else:
        model, fitted = tree_candidates(
            train_x, y[train], val_x, y[validation], val_formats, "pooled",
            [{"depth": settings["depth"]}], history,
        )
        check = ("depth", "learning_rate", "regularization", "split_cost", "max_bins", "max_steps")
    if any(fitted[field] != settings[field] for field in check):
        raise ValueError(f"{model_name} settings differ from the full archived run")
    print(f"{model_name} · {percent}% · seed {seed} · "
          f"{len(train):,} turns · validation AP {fitted['validation_ap']:.4f}", flush=True)
    return Fit(model_name, percent, seed, fitted, history[-1]["step"],
               model.predict_proba(val_x), model.predict_proba(test_x))


def verify_full_fit(fit, dataset, row_index, split, original, settings):
    position_ids = dataset.loc[row_index, "row_id"]
    reference = original.loc[
        original["model"].eq(fit.model) & original["training_scope"].eq("pooled") & original["split"].eq(split)
    ].set_index("row_id").reindex(position_ids)
    if reference["probability"].isna().any():
        raise ValueError(f"Existing full-model predictions do not cover {split}")
    np.testing.assert_array_equal(reference["substantial_mistake"], dataset.loc[row_index, "substantial_mistake"])
    difference = float(np.max(np.abs(getattr(fit, split) - reference["probability"].to_numpy())))
    np.testing.assert_allclose(getattr(fit, split), reference["probability"], rtol=1e-6, atol=1e-8)
    if fit.settings["step"] != settings["step"]:
        raise ValueError(f"{fit.model} selected a different full-data checkpoint")
    return difference


def score_fit(fit, dataset, validation, test, counts):
    rows = []
    fit_meta = dict(model=fit.model, train_percent=fit.train_percent, subset_seed=fit.subset_seed,
                    **counts, selected_step=fit.settings["step"], steps_run=fit.steps_run,
                    tree_min_leaf=fit.settings.get("min_leaf"))
    predictions = {
        "validation": dataset.loc[validation, ROW_META].assign(probability=fit.validation),
        "test": dataset.loc[test, ROW_META].assign(probability=fit.test),
    }
    for split, frame in predictions.items():
        by_format = []
        for mode, part in frame.groupby("format", sort=True):
            scores = risk_metrics(part["substantial_mistake"], part["probability"])
            by_format.append(dict(format=mode, games=part["game_id"].nunique(), **scores))
        if len(by_format) != len(FORMATS):
            raise ValueError("Expected both formats in every evaluation set")
        for group in by_format:
            rows.append(dict(split=split, **fit_meta, **group))
        macro = {key: np.mean([g[key] for g in by_format])
                 for key in ("positive_rate", "ap", "auroc", "brier", "log_loss")}
        rows.append(dict(split=split, format="macro", **fit_meta, **macro, n=len(frame),
                         games=frame["game_id"].nunique()))
    return rows, predictions["test"].assign(
        model=fit.model, train_percent=fit.train_percent, subset_seed=fit.subset_seed, split="test",
    )


def summarize(scores):
    columns = {"fits": ("ap", "size")}
    for name in COUNT_COLUMNS:
        columns.update({f"{name}_{suffix}": (name, suffix) for suffix in ("mean", "min", "max")})
    for metric in ("ap", "brier"):
        columns.update({
            f"{metric}_mean": (metric, "mean"), f"{metric}_seed_sd": (metric, "std"),
            f"{metric}_seed_min": (metric, "min"), f"{metric}_seed_max": (metric, "max"),
        })
    return scores.groupby(["model", "train_percent", "split", "format"], sort=True).agg(**columns).reset_index()


def late_gain(scores, fits, test):
    """Evaluate full minus mean 75%-fit performance on matched test-game draws."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    samples = {}
    for mode in FORMATS:
        included = test["format"].eq(mode).to_numpy()
        group = test.loc[included]
        labels = group["substantial_mistake"].to_numpy(dtype=np.int32)
        game_idx, counts = game_draws(group["game_id"].to_numpy(), rng, DRAWS)
        for fit in fits:
            if fit.train_percent in (75, 100):
                key = (fit.model, fit.train_percent, fit.subset_seed, mode)
                samples[key] = bootstrapped_metrics(labels, fit.test[included], game_idx, counts)

    contrasts = []
    for model in MODELS:
        for mode in ("macro", *FORMATS):
            group = scores.loc[scores["model"].eq(model) & scores["format"].eq(mode) & scores["split"].eq("test")]
            full = group.loc[group["train_percent"].eq(100)].iloc[0]
            smaller = group.loc[group["train_percent"].eq(75)]
            for metric in ("ap", "brier"):
                modes = FORMATS if mode == "macro" else (mode,)
                full_draw = np.mean([samples[model, 100, None, fmt][metric] for fmt in modes], axis=0)
                smaller_draw = np.mean([
                    samples[model, 75, seed, fmt][metric] for seed in SUBSET_SEEDS for fmt in modes
                ], axis=0)
                low, high, valid = confidence_interval(full_draw - smaller_draw)
                seed_delta = full[metric] - smaller[metric]
                contrasts.append({
                    "model": model, "format": mode, "metric": metric,
                    "full_value": full[metric], "smaller_seed_mean": smaller[metric].mean(),
                    "difference": seed_delta.mean(), "ci_low": low, "ci_high": high,
                    "seed_delta_min": seed_delta.min(), "seed_delta_max": seed_delta.max(),
                    "draws": valid,
                })
    return pd.DataFrame(contrasts)


def plot_summary(summary, path):
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.4), sharey=True)
    fig.patch.set_facecolor("white")
    colors = {"Fully connected": "#285F60", "XGBoost": "#A44D2D"}
    titles = {"macro": "Equal-format mean", "bullet": "Bullet", "rapid": "Rapid"}
    for axis, mode in zip(axes, titles):
        for model, color in colors.items():
            cells = summary.loc[
                summary["model"].eq(model) & summary["format"].eq(mode) & summary["split"].eq("test")
            ].sort_values("train_percent")
            axis.fill_between(cells["train_percent"], cells["ap_seed_min"], cells["ap_seed_max"],
                              color=color, alpha=0.13, linewidth=0)
            axis.plot(cells["train_percent"], cells["ap_mean"], marker="o", ms=4.4, lw=1.8,
                      color=color, label=model if model != "XGBoost" else "Boosted trees")
        axis.set_title(titles[mode], loc="left")
        axis.set_xlabel("Training games retained")
        axis.set_xticks(PERCENTS, [f"{value}%" for value in PERCENTS])
        axis.set_xlim(6, 104)
        axis.grid(axis="y", alpha=0.16)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Test average precision")
    handles, labels = axes[-1].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="upper center", ncol=2)
    fig.text(0.5, 0.04, "Shading shows the range across six training draws. The 100% fit is shared.",
             ha="center", color="#4e5860", fontsize=9)
    fig.subplots_adjust(left=0.08, right=0.985, bottom=0.25, top=0.75, wspace=0.16)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def run(positions, results, figure, workers):
    if workers < 1:
        raise ValueError("Use at least one worker")
    dataset = pd.read_csv(positions, dtype={"row_id": str, "game_id": str})
    validate_dataset(dataset)
    baseline = json.loads((results / "baseline_models.json").read_text())
    source_hash = sha256(positions.read_bytes()).hexdigest()
    if source_hash != baseline["source_sha256"]:
        raise ValueError("The original full-archive model settings use a different position table")
    settings = {row["model"]: row for row in baseline["models"]
                if row["model"] in MODELS and row["training_scope"] == "pooled"}
    original = pd.read_csv(results / "baseline_predictions.csv.gz", dtype={"row_id": str})
    subsets, membership = build_subsets(dataset)
    counts = {key: fit_counts(dataset.loc[indices]) for key, indices in subsets}
    tabular = build_features(dataset).tabular
    validation = dataset.index[dataset["split"].eq("validation")].to_numpy()
    test = dataset.index[dataset["split"].eq("test")].to_numpy()
    val_formats = dataset.loc[validation, "format"].to_numpy()
    labels = dataset["substantial_mistake"].to_numpy(dtype=np.float32)
    jobs = [(model, *key, indices) for key, indices in subsets for model in MODELS]
    train = partial(fit_one, settings, tabular, labels, validation, test, val_formats)
    if workers == 1:
        fits = list(map(train, jobs))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            fits = list(pool.map(train, jobs))

    full_audit = {}
    score_rows, prediction_frames = [], []
    for fit in fits:
        if fit.train_percent == 100:
            full_audit[fit.model] = {
                split: verify_full_fit(fit, dataset, row_index, split, original, settings[fit.model])
                for split, row_index in (("validation", validation), ("test", test))
            }
        rows, frame = score_fit(fit, dataset, validation, test, counts[fit.train_percent, fit.subset_seed])
        score_rows.extend(rows)
        prediction_frames.append(frame)
    scores = pd.DataFrame(score_rows)
    summary = summarize(scores)
    contrasts = late_gain(scores, fits, dataset.loc[test])
    manifest = {
        "status": "executed",
        "source_sha256": source_hash,
        "training_percentages": list(PERCENTS),
        "subset_seeds": list(SUBSET_SEEDS),
        "date_blocks_per_format": DATE_BLOCKS,
        "subset_rule": (
            "Within format, sort games by completion and divide into five contiguous equal-count blocks. "
            "Permute each block once per seed and interleave by normalized rank. "
            "Take a prefix with the nearest whole-game quota within each format. "
            "Keep every archived turn of each sampled game and preserve original position order."
        ),
        "settings": settings,
        "tree_min_leaf_rule": "max(15, ceil(1% of fitting positions))",
        "validation_rule": (
            "Fixed full-validation games and macro AP checkpoint rule. "
            "Dense stops with the original step limit and patience. "
            "Trees inspect rounds 1, 2, then every fourth round up to 104."
        ),
        "training_budget": (
            "All dense fits use the same batch size and epoch limit. "
            "A larger subset therefore supplies more optimizer updates per epoch."
        ),
        "full_fit": "Refit once per model, then verify checkpoint and probabilities against the archived full run.",
        "full_fit_max_probability_differences": full_audit,
        "row_level_predictions": "The prediction export contains test rows only. Both splits appear in the score export.",
        "held_out": (
            "All fits score the original test turns. These games were inspected in the earlier pipeline analysis. "
            "The size results are a retrospective comparison on the same test set."
        ),
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_draws": DRAWS,
        "bootstrap_rule": (
            "Resample whole test games within format. Use the same game multiplicities for every fit. "
            "For each draw, subtract the mean of six 75% scores from the full-fit score. "
            "Macro gives the two formats equal weight. Use the 2.5th and 97.5th percentiles. "
            "Intervals condition on fitted models and the six sampled training subsets; "
            "the fixed-test range across subset seeds describes training-set sensitivity."
        ),
    }
    gzip = {"method": "gzip", "mtime": 1}
    scores.to_csv(results / "training_size_scores.csv", index=False)
    summary.to_csv(results / "training_size_summary.csv", index=False)
    contrasts.to_csv(results / "training_size_contrasts.csv", index=False)
    membership.to_csv(results / "training_size_membership.csv.gz", index=False, compression=gzip)
    pd.concat(prediction_frames, ignore_index=True).to_csv(
        results / "training_size_predictions.csv.gz", index=False, compression=gzip,
    )
    (results / "training_size_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    plot_summary(summary, figure)
    return contrasts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--positions", type=Path, default=ROOT / "data/processed/positions.csv.gz")
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--figure", type=Path, default=ROOT / "figures/training_size.png")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    print(run(args.positions, args.results, args.figure, args.workers).to_string(index=False))


if __name__ == "__main__":
    main()
