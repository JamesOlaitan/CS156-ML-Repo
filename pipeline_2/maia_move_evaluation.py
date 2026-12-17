"""Evaluate move imitation and reproduce the paired whole-game intervals."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
REFERENCE = "maia_zero_shot"
MOVE_MEASURES = ["top3", "move_log_loss"]


def comparison(held_out, candidate="maia_shared", repeats=4000, seed=156):
    """Resample paired games within each format, preserving move-weighted metrics."""
    if candidate == REFERENCE:
        raise ValueError("Choose a personalized candidate to compare with zero-shot Maia.")
    models = [REFERENCE, candidate]
    relevant = held_out.loc[held_out.model.isin(models)]
    wide = relevant.pivot(index=["format", "game_id", "row_id"], columns="model", values=MOVE_MEASURES)
    if set(wide.columns.get_level_values("model")) != set(models) or wide.isna().any().any():
        raise ValueError("Each position requires a prediction from both models.")
    rng = np.random.default_rng(seed)
    intervals = []
    for fmt, group in wide.groupby(level="format"):
        baseline = group.xs(REFERENCE, axis=1, level="model")
        improved = group.xs(candidate, axis=1, level="model")
        difference = improved - baseline
        per_game = difference.groupby(level="game_id")
        totals = per_game.sum().to_numpy()
        counts = per_game.size().to_numpy()
        draws = rng.integers(0, len(counts), (repeats, len(counts)))
        replicates = totals[draws].sum(axis=1) / counts[draws].sum(axis=1)[:, None]
        lows, highs = np.quantile(replicates, (0.025, 0.975), axis=0)
        for metric, low, high in zip(MOVE_MEASURES, lows, highs):
            intervals.append({
                "format": fmt, "metric": metric, "games": len(counts), "positions": len(group),
                "candidate_model": candidate, "reference_model": REFERENCE,
                "candidate": improved[metric].mean(), "reference": baseline[metric].mean(),
                "difference": difference[metric].mean(), "ci_low": low, "ci_high": high,
                "bootstrap_repeats": repeats, "seed": seed,
            })
    return pd.DataFrame(intervals)


def error_subset(held_out):
    mistakes = held_out.loc[held_out.substantial_mistake.eq(1)]
    return mistakes.groupby(["format", "model"], as_index=False).agg(
        games=("game_id", "nunique"), positions=("row_id", "size"),
        top3_hits=("top3", "sum"), top3=("top3", "mean"),
    )


def run(predictions, output, candidate=None, repeats=4000, seed=156):
    moves = pd.read_csv(predictions, dtype={"row_id": str, "game_id": str})
    if candidate is None:
        validation = moves.loc[moves.split.eq("validation") & moves.model.ne(REFERENCE)]
        by_format = validation.groupby(["model", "format"]).move_log_loss.mean().unstack()
        if by_format.empty or set(by_format.columns) != {"bullet", "rapid"} or by_format.isna().any().any():
            raise ValueError("Validation move predictions must cover both formats for every personalized model.")
        candidate = str(by_format.mean(axis=1).idxmin())
    test = moves.loc[moves.split.eq("test")].assign(top3=lambda rows: rows["rank"].le(3).astype(int))
    if test.empty:
        raise ValueError("The move evaluation requires held-out predictions.")
    pairs = comparison(test, candidate, repeats, seed)
    mistakes = error_subset(test)
    output.mkdir(parents=True, exist_ok=True)
    pairs.to_csv(output / "maia_move_comparison.csv", index=False)
    mistakes.to_csv(output / "maia_mistake_move_metrics.csv", index=False)
    return pairs, mistakes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, default=ROOT / "results" / "maia_move_predictions.csv.gz")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--candidate", help="Defaults to the personalized model with lowest macro validation move log loss.")
    parser.add_argument("--repeats", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=156)
    args = parser.parse_args()
    pairs, mistakes = run(args.predictions, args.output, args.candidate, args.repeats, args.seed)
    print(pairs.to_string(index=False))
    print(mistakes.to_string(index=False))


if __name__ == "__main__":
    main()
