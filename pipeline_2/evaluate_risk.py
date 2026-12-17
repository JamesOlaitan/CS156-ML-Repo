"""Select a mistake-risk model on validation and pair the held-out comparisons by game."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from risk_metrics import risk_metrics


ROOT = Path(__file__).resolve().parent
FORMATS = ("bullet", "rapid")
SCRATCH = (("XGBoost", "pooled"), ("Fully connected", "pooled"), ("CNN", "pooled"))
MAIA = (("maia_frozen", "format_heads"), ("maia_shared", "shared"), ("maia_separate", "separate"))
MATCHED_CONTEXT = ("maia_context", "format_heads")
CONTEXT_TREE = ("Context-only XGBoost", "pooled")
PREVALENCE = ("Training prevalence", "pooled")
SELECTION_MODELS = (*SCRATCH, *MAIA)
TABLE_MODELS = (PREVALENCE, CONTEXT_TREE, *SCRATCH, MATCHED_CONTEXT, *MAIA)
MODEL_DISPLAY = {
    PREVALENCE: "Training prevalence",
    CONTEXT_TREE: "Context-only XGBoost",
    ("XGBoost", "pooled"): "Pooled XGBoost",
    ("Fully connected", "pooled"): "Pooled fully connected",
    ("CNN", "pooled"): "Pooled CNN",
    MATCHED_CONTEXT: "Maia context-only heads",
    MAIA[0]: "Frozen Maia-2",
    MAIA[1]: "Fine-tuned shared Maia-2",
    MAIA[2]: "Fine-tuned separate Maia-2",
}
KEY = ["row_id", "game_id", "split", "format", "substantial_mistake"]


def load_predictions(positions, paths):
    rows = pd.read_csv(positions, dtype={"row_id": str, "game_id": str}, usecols=KEY)
    population = rows[rows["split"].isin(["validation", "test"])].reset_index(drop=True)
    if population["row_id"].duplicated().any():
        raise ValueError("Position IDs must uniquely identify the evaluation population")
    reference = population.set_index("row_id")
    predictions = {}
    for path in paths:
        frame = pd.read_csv(path, dtype={"row_id": str, "game_id": str})
        for config, group in frame.groupby(["model", "training_scope"], sort=False):
            if config in predictions:
                raise ValueError(f"Predictions for {config} occur in multiple files")
            if group["row_id"].duplicated().any() or set(group["row_id"]) != set(reference.index):
                raise ValueError(f"{config} must predict each validation and test position exactly once")
            aligned = group.set_index("row_id").reindex(reference.index)
            for field in KEY[1:]:
                if not np.array_equal(aligned[field].to_numpy(), reference[field].to_numpy()):
                    raise ValueError(f"{config} has misaligned {field} values")
            probability = aligned["probability"].to_numpy(dtype=float)
            if not ((probability >= 0) & (probability <= 1)).all():
                raise ValueError(f"{config} contains an invalid probability")
            predictions[config] = probability
    missing = set(TABLE_MODELS) - set(predictions)
    if missing:
        raise ValueError(f"Missing declared comparison models: {sorted(missing)}")
    return population, predictions


def measure(population, predictions):
    groups = population.groupby(["split", "format"], sort=False).indices
    labels = population["substantial_mistake"].to_numpy()
    records = []
    for (model, scope), probability in predictions.items():
        for (split, fmt), indices in groups.items():
            records.append({
                "model": model, "training_scope": scope, "split": split, "format": fmt,
                "games": population.iloc[indices]["game_id"].nunique(),
                **risk_metrics(labels[indices], probability[indices]),
            })
    return pd.DataFrame(records)


def rank_validation(metrics):
    validation = metrics[metrics["split"] == "validation"]
    index = ["model", "training_scope"]
    rankings = validation.pivot(index=index, columns="format", values="ap").loc[list(TABLE_MODELS)]
    rankings = rankings.rename(columns={"bullet": "bullet_ap", "rapid": "rapid_ap"})
    rankings["macro_ap"] = (rankings["bullet_ap"] + rankings["rapid_ap"]) / 2
    for name in ("bullet", "rapid", "macro"):
        rankings[f"{name}_rank"] = rankings[f"{name}_ap"].rank(ascending=False, method="min").astype(int)
    rankings["selection_eligible"] = rankings.index.isin(SELECTION_MODELS)
    rankings = rankings.sort_values("macro_ap", ascending=False, kind="stable")
    best_eligible = rankings[rankings["selection_eligible"]].index[0]
    best_scratch = rankings[rankings.index.isin(SCRATCH)].index[0]
    return rankings, best_eligible, best_scratch


def game_draws(game_ids, generator, repeats):
    _, game_of_row = np.unique(game_ids, return_inverse=True)
    games = int(game_of_row.max()) + 1
    sampled = generator.integers(0, games, size=(repeats, games))
    counts = np.zeros((repeats, games), dtype=np.int32)
    np.add.at(counts, (np.arange(repeats)[:, None], sampled), 1)
    return game_of_row, counts


def bootstrapped_metrics(labels, risk, game_of_row, multiplicities):
    """Score the same predictions with whole-game multiplicities as row weights."""
    # AP changes only at distinct score thresholds, including the final tied group.
    order = np.argsort(-risk, kind="stable")
    ordered_risk = risk[order]
    last_of_tie = np.r_[ordered_risk[:-1] != ordered_risk[1:], True]
    sorted_game = game_of_row[order]
    sorted_label = labels[order]
    games = multiplicities.shape[1]
    rows_per_game = np.bincount(game_of_row, minlength=games)
    squares_per_game = np.bincount(game_of_row, weights=(risk-labels)**2, minlength=games)
    ap = np.empty(len(multiplicities), dtype=float)
    brier = (multiplicities @ squares_per_game) / (multiplicities @ rows_per_game)
    for start in range(0, len(multiplicities), 128):
        stop = min(start + 128, len(multiplicities))
        weights = multiplicities[start:stop, sorted_game]
        ranked_total = weights.cumsum(axis=1)[:, last_of_tie]
        true_positive = (weights * sorted_label).cumsum(axis=1)[:, last_of_tie]
        precision = np.divide(true_positive, ranked_total, out=np.zeros(true_positive.shape),
                              where=ranked_total > 0)
        positive_gain = np.diff(true_positive, axis=1, prepend=0)
        observed = true_positive[:, -1]
        has_both_classes = (observed > 0) & (observed < ranked_total[:, -1])
        ap[start:stop] = np.divide((precision * positive_gain).sum(axis=1), observed,
                                  out=np.full(len(weights), np.nan), where=has_both_classes)
    return {"ap": ap, "brier": brier}


def confidence_interval(samples):
    usable = samples[np.isfinite(samples)]
    if not len(usable):
        return np.nan, np.nan, 0
    low, high = np.quantile(usable, (0.025, 0.975))
    return float(low), float(high), int(len(usable))


def bootstrap_test(population, predictions, metrics, selected, scratch, seed, repeats):
    rng = np.random.default_rng(seed)
    lookup = metrics[metrics["split"] == "test"].set_index(["model", "training_scope", "format"])
    pairs = (
        ("Selected minus best pooled scratch", selected, scratch),
        ("Frozen minus matched context", MAIA[0], MATCHED_CONTEXT),
        ("Frozen minus best pooled scratch", MAIA[0], scratch),
        ("Shared fine-tuning minus separate fine-tuning", MAIA[1], MAIA[2]),
        ("Full tree minus context-only tree", SCRATCH[0], CONTEXT_TREE),
        ("CNN minus full tree", SCRATCH[2], SCRATCH[0]),
    )
    rows = []
    contrasts = []
    for mode in FORMATS:
        indices = (population["split"] == "test") & (population["format"] == mode)
        subset = population.loc[indices]
        truth = subset["substantial_mistake"].to_numpy(dtype=np.int32)
        centers = subset["game_id"].to_numpy()
        game_of_row, counts = game_draws(centers, rng, repeats)
        samples = {
            model: bootstrapped_metrics(truth, predictions[model][indices], game_of_row, counts)
            for model in TABLE_MODELS
        }
        for model in TABLE_MODELS:
            point = lookup.loc[(*model, mode)].to_dict()
            row = dict(model=model[0], training_scope=model[1], format=mode, **point)
            for metric, draw in samples[model].items():
                low, high, valid = confidence_interval(draw)
                row.update({f"{metric}_low": low, f"{metric}_high": high, f"{metric}_draws": valid})
            rows.append(row)
        for label, first, second in pairs:
            for name in ("ap", "brier"):
                difference = float(lookup.loc[(*first, mode), name] - lookup.loc[(*second, mode), name])
                low, high, valid = confidence_interval(samples[first][name] - samples[second][name])
                contrasts.append({
                    "contrast": label, "first_model": MODEL_DISPLAY[first], "second_model": MODEL_DISPLAY[second],
                    "format": mode, "metric": name, "difference": difference,
                    "ci_low": low, "ci_high": high, "games": counts.shape[1], "draws": valid,
                })
    return pd.DataFrame(rows), pd.DataFrame(contrasts)


def comparison_table(test, rankings, selected):
    held_out = test.pivot(index=["model", "training_scope"], columns="format",
                          values=["n", "games", "ap", "ap_low", "ap_high", "auroc", "brier", "log_loss"])
    held_out.columns = [f"test_{mode}_{metric}" for metric, mode in held_out.columns]
    summary = rankings[["macro_ap", "bullet_ap", "rapid_ap", "selection_eligible"]].add_prefix("validation_")
    table = held_out.join(summary).loc[list(TABLE_MODELS)]
    table["method"] = [MODEL_DISPLAY[key] for key in table.index]
    table["selected"] = table.index == selected
    return table.reset_index()


def write_markdown(table, output_path):
    def cell(row, mode):
        key = f"test_{mode}_"
        return (
            f"{row[key + 'ap']:.3f} [{row[key + 'ap_low']:.3f}, {row[key + 'ap_high']:.3f}] / "
            f"{row[key + 'auroc']:.3f} / {row[key + 'brier']:.3f}"
        )

    lines = [
        "| Risk model | Validation macro AP | Bullet AP [95% interval] / AUROC / Brier | Rapid AP [95% interval] / AUROC / Brier |",
        "|---|---:|---:|---:|",
    ]
    for _, row in table.iterrows():
        name = row["method"] + (" (selected)" if row["selected"] else "")
        lines.append(f"| {name} | {row['validation_macro_ap']:.3f} | {cell(row, 'bullet')} | {cell(row, 'rapid')} |")
    output_path.write_text("\n".join(lines) + "\n")


def run(positions, prediction_paths, results, seed=156, repeats=4000):
    if repeats < 1:
        raise ValueError("At least one bootstrap draw is needed")
    population, predictions = load_predictions(positions, prediction_paths)
    metrics = measure(population, predictions)
    rankings, selected, scratch = rank_validation(metrics)
    test, contrasts = bootstrap_test(population, predictions, metrics, selected, scratch, seed, repeats)
    table = comparison_table(test, rankings, selected)
    transfer = metrics.loc[
        (metrics["split"] == "test") & metrics["model"].isin(model for model, _ in SCRATCH),
    ]
    results.mkdir(exist_ok=True, parents=True)
    metrics.to_csv(results / "risk_metrics_all.csv", index=False)
    rankings.to_csv(results / "risk_validation_rankings.csv")
    transfer.to_csv(results / "risk_transfer_grid.csv", index=False)
    table.to_csv(results / "risk_heldout_comparison.csv", index=False)
    contrasts.to_csv(results / "risk_bootstrap_contrasts.csv", index=False)
    write_markdown(table, results / "risk_heldout_table.md")
    test_mask = population["split"] == "test"
    population.loc[test_mask, ["row_id", "game_id", "format"]].assign(
        risk=predictions[selected][test_mask],
    ).to_csv(results / "selected_test_risk.csv", index=False)
    report = {
        "risk_metric": "Mean of bullet and rapid average precision on validation games",
        "candidate_scope": ["Pooled scratch", "Frozen Maia-2", "Shared Maia-2", "Separate Maia-2"],
        "tie_rule": "First eligible model in the declared table order",
        "selected_risk": {"model": selected[0], "training_scope": selected[1],
                          "display": MODEL_DISPLAY[selected], "validation_macro_ap": rankings.loc[selected, "macro_ap"]},
        "best_pooled_scratch": {"model": scratch[0], "training_scope": scratch[1],
                                "display": MODEL_DISPLAY[scratch], "validation_macro_ap": rankings.loc[scratch, "macro_ap"]},
        "bootstrap": {
            "draws_per_format": repeats, "seed": seed,
            "unit": "Whole games within each test format",
            "comparison": "Identical game draws for all models in a format",
            "interval": "2.5th and 97.5th percentiles",
        },
    }
    (results / "risk_selection.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--positions", type=Path, default=ROOT / "data/processed/positions.csv.gz")
    parser.add_argument("--predictions", nargs="+", type=Path, default=[
        ROOT / "results/baseline_predictions.csv.gz", ROOT / "results/maia_risk_predictions.csv.gz",
    ])
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--seed", type=int, default=156)
    parser.add_argument("--repeats", type=int, default=4000)
    args = parser.parse_args()
    report = run(args.positions, args.predictions, args.results, args.seed, args.repeats)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
