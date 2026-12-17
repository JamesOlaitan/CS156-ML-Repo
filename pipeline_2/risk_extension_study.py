"""Compare new risk models and a validation-selected blend on aligned turns."""
from itertools import product
from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from evaluate_risk import bootstrapped_metrics, confidence_interval, game_draws, load_predictions
from risk_metrics import risk_metrics

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
POSITIONS = ROOT / "data/processed/positions.csv.gz"
FORMATS = ("bullet", "rapid")
ANCHOR = ("Fully connected", "pooled")
SEQUENCE = ("Sequence GRU", "pooled")
SHUFFLED = ("Shuffled history GRU", "pooled")
GRAPH = ("Graph GNN", "pooled")
SIDE_MIXING = ("Side-mixing GNN", "pooled")
SOURCES = (ANCHOR, SEQUENCE, GRAPH)
BLEND = ("Validation blend", "pooled")
SEED = 156
DRAWS = 4000
WEIGHT_STEPS = 4
METRICS = ("ap", "brier")
FLAGS = ("loose_piece", "absolute_pin", "knight_fork", "in_check")


def validation_ap(population, estimates):
    scores = []
    for fmt in FORMATS:
        mask = population["split"].eq("validation") & population["format"].eq(fmt)
        scores.append(average_precision_score(population.loc[mask, "substantial_mistake"], estimates[mask]))
    return float(np.mean(scores))


def choose_blend(population, predictions):
    matrix = np.column_stack([predictions[source] for source in SOURCES])
    grid = []
    for units in product(range(WEIGHT_STEPS + 1), repeat=len(SOURCES)):
        if sum(units) != WEIGHT_STEPS or np.count_nonzero(units) < 2:
            continue
        weights = np.asarray(units) / WEIGHT_STEPS
        # Only validation outcomes enter the comparison.
        score = validation_ap(population, matrix @ weights)
        grid.append((score, units))
    # In an exact tie prefer more weight on the previously selected network.
    best = max(grid)
    score, units = best
    weights = np.asarray(units) / WEIGHT_STEPS
    return matrix @ weights, score, weights, sorted(grid, reverse=True)


def evaluation(population, estimates):
    rng = np.random.default_rng(SEED)
    metric_rows, contrast_rows = [], []
    test_draws = {}
    contrasts = (
        (SEQUENCE, ANCHOR), (SEQUENCE, SHUFFLED),
        (GRAPH, ANCHOR), (GRAPH, SIDE_MIXING), (BLEND, ANCHOR),
    )
    for split in ("validation", "test"):
        for fmt in FORMATS:
            mask = population["split"].eq(split) & population["format"].eq(fmt)
            ground_truth = population.loc[mask, "substantial_mistake"].to_numpy()
            points = {name: risk_metrics(ground_truth, estimates[name][mask]) for name in estimates}
            metric_rows.extend(
                {"model": name[0], "split": split, "format": fmt, **point}
                for name, point in points.items()
            )
            if split == "test":
                games, counts = game_draws(population.loc[mask, "game_id"].to_numpy(), rng, DRAWS)
                draws = {name: bootstrapped_metrics(ground_truth, score[mask], games, counts)
                         for name, score in estimates.items()}
                for first, second in contrasts:
                    for metric in METRICS:
                        differences = draws[first][metric] - draws[second][metric]
                        lo, hi, usable = confidence_interval(differences)
                        test_draws[first, second, fmt, metric] = differences
                        contrast_rows.append({"first": first[0], "second": second[0], "format": fmt,
                                              "metric": metric, "difference": points[first][metric] - points[second][metric],
                                              "ci_low": lo, "ci_high": hi, "draws": usable})
    scores = pd.DataFrame(metric_rows)
    macro = scores.loc[scores["split"].eq("test")].groupby("model")[list(METRICS)].mean()
    for first, second in contrasts:
        for metric in METRICS:
            draws = np.mean([test_draws[first, second, fmt, metric] for fmt in FORMATS], axis=0)
            lo, hi, usable = confidence_interval(draws)
            contrast_rows.append({"first": first[0], "second": second[0], "format": "macro",
                                  "metric": metric, "difference": macro.loc[first[0], metric] - macro.loc[second[0], metric],
                                  "ci_low": lo, "ci_high": hi, "draws": usable})
    return scores, pd.DataFrame(contrast_rows)


def motif_diagnostics(population, estimates):
    keys = ["row_id", "game_id", "split", "format"]
    flags = pd.read_csv(RESULTS / "tactical_flags.csv.gz", dtype={"row_id": str, "game_id": str},
                        usecols=[*keys, *FLAGS])
    predicted = population.copy()
    for model, values in estimates.items():
        predicted[model[0]] = values
    data = predicted.merge(flags, on=keys, validate="one_to_one", how="left", indicator=True)
    if not data["_merge"].eq("both").all():
        raise ValueError("Missing pre-move tactical flags")
    rows = []
    for (split, fmt), group in data.groupby(["split", "format"]):
        for flag in FLAGS:
            selected = group.loc[group[flag]]
            rows.append({"split": split, "format": fmt, "motif": flag, "turns": len(selected),
                         "games": selected["game_id"].nunique(), "mistakes": int(selected["substantial_mistake"].sum()),
                         "observed": selected["substantial_mistake"].mean(),
                         **{model[0]: selected[model[0]].mean() for model in estimates}})
    return pd.DataFrame(rows)


def main():
    population, predictions = load_predictions(
        POSITIONS, [RESULTS / name for name in (
            "baseline_predictions.csv.gz", "maia_risk_predictions.csv.gz",
            "sequence_predictions.csv.gz", "graph_predictions.csv.gz",
        )],
    )
    original = json.loads((RESULTS / "risk_selection.json").read_text())["selected_risk"]
    if (original["model"], original["training_scope"]) != ANCHOR:
        raise ValueError("The earlier winner changed. Check the blend comparison before running.")
    blend, _, weights, grid = choose_blend(population, predictions)
    estimates = {name: predictions[name] for name in (ANCHOR, SEQUENCE, SHUFFLED, GRAPH, SIDE_MIXING)}
    estimates[BLEND] = blend
    validation = {name: validation_ap(population, estimates[name]) for name in (*SOURCES, BLEND)}
    eligible = max(validation, key=validation.get)
    scores, contrasts = evaluation(population, estimates)
    motif_products = motif_diagnostics(population, estimates)
    blend_scores = population.copy()
    blend_scores["probability"] = blend
    case_ids = {record["case"]: record["row_id"] for record in json.loads((RESULTS / "cases.json").read_text())}
    lookup = {row_id: index for index, row_id in enumerate(population["row_id"])}
    case_risks = {case: {name[0]: float(estimate[lookup[row_id]])
                        for name, estimate in estimates.items()} for case, row_id in case_ids.items()}
    summary = {
        "target_expected_points_loss": 0.10,
        "criterion": "Mean Bullet and Rapid validation average precision",
        "eligible_candidates": [name[0] for name in validation],
        "validation_ap": {name[0]: value for name, value in validation.items()},
        "selected": eligible[0],
        "blend_weights": {model[0]: float(weight) for model, weight in zip(SOURCES, weights)},
        "blend_grid": [{"validation_ap": rate, "weight_quarters": list(units)} for rate, units in grid],
        "test_bootstrap": {"unit": "Whole games within each format", "draws": DRAWS, "seed": SEED},
        "case_risks": case_risks,
    }
    scores.to_csv(RESULTS / "risk_extension_metrics.csv", index=False)
    contrasts.to_csv(RESULTS / "risk_extension_contrasts.csv", index=False)
    motif_products.to_csv(RESULTS / "risk_extension_motifs.csv", index=False)
    blend_scores.to_csv(RESULTS / "risk_extension_blend.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    (RESULTS / "risk_extension_study.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
