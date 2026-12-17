"""Re-fit the Pipeline 2 risk models under three Stockfish loss cutoffs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from baseline_features import build_features
from baselines import CONFIGS, FORMATS, model_inputs, network_candidates, tree_candidates, validate_dataset
from evaluate_risk import MAIA, MODEL_DISPLAY, PREVALENCE, SCRATCH, bootstrapped_metrics, confidence_interval, game_draws
from manual_models import subset
from risk_metrics import risk_metrics


ROOT = Path(__file__).resolve().parent
CUTOFFS = (5, 10, 15)
PRIMARY = 10
REFIT = (5, 15)
VARIANTS = (*SCRATCH, *MAIA)
KEY = ["row_id", "game_id", "split", "format"]
BOOTSTRAP_SEED = 156
DRAWS = 4_000


def load_positions(path):
    rows = pd.read_csv(path, dtype={"row_id": str, "game_id": str})
    validate_dataset(rows)
    expected_ticks = []
    for move in ("best", "played"):
        wdl = rows[f"{move}_wdl"].str.split(expand=True).to_numpy(dtype=np.int32)
        if wdl.shape != (len(rows), 3) or (wdl < 0).any() or not (wdl.sum(axis=1) == 1000).all():
            raise ValueError(f"Invalid native {move} WDL triples")
        expected_ticks.append(2 * wdl[:, 0] + wdl[:, 1])
    difference = np.maximum(0, expected_ticks[0] - expected_ticks[1])
    np.testing.assert_allclose(difference / 2000, rows["expected_score_loss"], rtol=0, atol=1e-12)
    labels = labels_at(rows, PRIMARY)
    np.testing.assert_array_equal(labels.astype(int), rows["substantial_mistake"].to_numpy())
    return rows


def labels_at(rows, cutoff):
    # Native WDL expected points are integer multiples of 1/2000.
    loss = rows["expected_score_loss"].to_numpy(dtype=float)
    if not np.isfinite(loss).all() or ((loss < 0) | (loss > 1)).any():
        raise ValueError("Invalid native expected-point losses")
    ticks = np.rint(2000 * loss).astype(np.int32)
    np.testing.assert_allclose(ticks / 2000, loss, rtol=0, atol=1e-12)
    return (ticks >= cutoff * 20).astype(np.float32)


def scratch_fit(features, rows, task):
    cutoff, model = task
    labels = labels_at(rows, cutoff)
    train = rows["split"].eq("train").to_numpy()
    validation = rows["split"].eq("validation").to_numpy()
    full_input, _ = model_inputs(model, features, train)
    train_x, val_x = subset(full_input, train), subset(full_input, validation)
    val_formats = rows.loc[validation, "format"].to_numpy()
    history = []
    if model == "XGBoost":
        fit, settings = tree_candidates(train_x, labels[train], val_x, labels[validation], val_formats,
                                         "pooled", CONFIGS[model], history)
    else:
        fit, settings = network_candidates(model, train_x, labels[train], val_x, labels[validation],
                                             val_formats, "pooled", CONFIGS[model], history)
    evaluate = ~train
    frame = rows.loc[evaluate, KEY].assign(
        cutoff=cutoff / 100, model=model, training_scope="pooled",
        substantial_mistake=labels[evaluate].astype(int),
        probability=fit.predict_proba(subset(full_input, evaluate)),
    )
    return frame, dict(model=model, cutoff=cutoff / 100, **settings)


def fit_scratch(rows, workers):
    features = build_features(rows)
    fit = partial(scratch_fit, features, rows)
    tasks = [(cutoff, model) for cutoff in REFIT for model, _ in SCRATCH]
    if workers == 1:
        return list(map(fit, tasks))
    with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
        return list(pool.map(fit, tasks))


def fit_maia(path, rows, cutoffs, threads, checkpoint, current_run):
    import torch
    from maia_features import CHECKPOINT_SHA256, get_cache, load_maia, load_rows
    from maia_transfer import Data, fit_variant, infer, restore

    torch.set_num_threads(threads)
    if current_run["checkpoint"]["sha256"] != CHECKPOINT_SHA256:
        raise ValueError("The configured Maia checkpoint differs from the original run")
    aligned = load_rows(path)
    np.testing.assert_array_equal(aligned["row_id"], rows.sort_values("row_id")["row_id"])
    maia = load_maia(checkpoint, "cpu")
    cached = get_cache(aligned, maia, checkpoint, current_run["encoder_batch_size"], "cpu")
    batch_size = current_run["batch_size"]
    data = Data(aligned, cached, maia, batch_size, "cpu")
    results = []
    for cutoff in cutoffs:
        labels = labels_at(aligned, cutoff)
        data.labels = torch.from_numpy(labels)
        for model, scope in MAIA:
            print(f"Cutoff {cutoff / 100:.2f}, training {model}", flush=True)
            fit, best, metadata = fit_variant(model, data, maia, current_run["max_epochs"],
                                               batch_size, current_run["seed"])
            best_ap, best_step, state = best["risk"]
            restore(fit, state)
            frames = []
            for split in ("validation", "test"):
                for group in infer(fit, data, split, batch_size, rank_moves=False).values():
                    ids = group["ids"]
                    frames.append(aligned.iloc[ids][KEY].assign(
                        cutoff=cutoff / 100, model=model, training_scope=scope,
                        substantial_mistake=labels[ids].astype(int), probability=group["probability"],
                    ))
            results.append((pd.concat(frames, ignore_index=True), {
                "model": model, "cutoff": cutoff / 100, "candidate": model, "step": best_step,
                "validation_ap": best_ap, "max_steps": current_run["max_epochs"],
                "trainable_head_parameters": metadata["trainable_head_parameters"],
                "trainable_encoder_parameters": metadata["trainable_encoder_parameters"],
            }))
    return results


def save_refits(cache, tag, fits, digest):
    cache.mkdir(parents=True, exist_ok=True)
    csv = cache / f"{tag}.csv.gz"
    json_path = cache / f"{tag}.json"
    pd.concat([frame for frame, _ in fits], ignore_index=True).to_csv(csv, index=False)
    json_path.write_text(json.dumps({"source_sha256": digest, "fits": [info for _, info in fits]}, indent=2) + "\n")


def read_refits(cache, digest):
    frames, settings = [], []
    for tag in ["scratch", *(f"maia_{cutoff}" for cutoff in REFIT)]:
        meta = json.loads((cache / f"{tag}.json").read_text())
        if meta["source_sha256"] != digest:
            raise ValueError(f"{tag} was fitted on a different archive")
        settings.extend(meta["fits"])
        frames.append(pd.read_csv(cache / f"{tag}.csv.gz", dtype={"row_id": str, "game_id": str}))
    return frames, settings


def published_predictions(results, digest):
    baseline = json.loads((results / "baseline_models.json").read_text())
    if baseline["source_sha256"] != digest:
        raise ValueError("The original 0.10 model settings use a different position table")
    maia = json.loads((results / "maia_run.json").read_text())
    sources = {
        model_family: pd.read_csv(results / file, dtype={"row_id": str, "game_id": str})
        for model_family, file in (("scratch", "baseline_predictions.csv.gz"), ("maia", "maia_risk_predictions.csv.gz"))
    }
    frames, settings = [], []
    for name, scope in VARIANTS:
        is_baseline = scope == "pooled"
        selected = sources["scratch" if is_baseline else "maia"]
        frames.append(selected.loc[selected["model"].eq(name) & selected["training_scope"].eq(scope)]
                      .assign(cutoff=PRIMARY / 100))
        if is_baseline:
            info = next(row for row in baseline["models"] if row["model"] == name and row["training_scope"] == scope)
        else:
            original = maia["models"][name]
            epoch = original["risk_epoch"]
            validation_ap = next(e["macro_ap"] for e in original["validation_history"] if e["epoch"] == epoch)
            info = {"model": name, "candidate": name, "step": epoch, "validation_ap": validation_ap,
                    "max_steps": maia["max_epochs"]}
        settings.append(dict(cutoff=PRIMARY / 100, reused_published_fit=True, **info))
    return frames, settings


def prepare_groups(rows, threshold, frames):
    truth = rows.assign(substantial_mistake=labels_at(rows, threshold).astype(int))
    observed = truth.loc[truth["split"].isin(["validation", "test"])].reset_index(drop=True)
    indexed = observed.set_index("row_id")
    forecasts = {}
    for (model, scope), group in frames.groupby(["model", "training_scope"], sort=False):
        if not group["row_id"].is_unique or set(group["row_id"]) != set(indexed.index):
            raise ValueError(f"{model}, {threshold / 100:.2f}: mismatched evaluation positions")
        aligned = group.set_index("row_id").reindex(indexed.index)
        for key in [*KEY[1:], "substantial_mistake"]:
            np.testing.assert_array_equal(aligned[key], indexed[key])
        forecasts[(model, scope)] = aligned["probability"].to_numpy(dtype=float)
    if set(forecasts) != set(VARIANTS):
        raise ValueError(f"Expected all six variants at {threshold / 100:.2f}")
    forecasts[PREVALENCE] = np.full(len(indexed), truth.loc[truth["split"].eq("train"), "substantial_mistake"].mean())
    return truth, observed, forecasts


def score_cutoff(rows, cutoff, predictions):
    truth, observed, forecasts = prepare_groups(rows, cutoff, predictions)
    val_groups = observed.groupby(["split", "format"]).indices
    labels = observed["substantial_mistake"].to_numpy(dtype=np.int32)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    samples = {
        fmt: game_draws(observed.iloc[val_groups["test", fmt]]["game_id"].to_numpy(), rng, DRAWS)
        for fmt in FORMATS
    }
    bootstrap_prevalence = {}
    for fmt, (assignment, counts) in samples.items():
        indices = val_groups["test", fmt]
        bootstrap_prevalence[fmt] = bootstrapped_metrics(
            labels[indices], forecasts[PREVALENCE][indices], assignment, counts,
        )["ap"]
    metrics = []
    for model, scope in (*VARIANTS, PREVALENCE):
        probability = forecasts[model, scope]
        for split in ("validation", "test"):
            parts, lifts = [], []
            for fmt in FORMATS:
                indices = val_groups[split, fmt]
                group = observed.iloc[indices]
                score = risk_metrics(labels[indices], probability[indices])
                score.update(format=fmt, games=group["game_id"].nunique(), positives=int(labels[indices].sum()),
                             ap_lift=score["ap"] - score["positive_rate"],
                             ap_ratio=score["ap"] / score["positive_rate"])
                if split == "test":
                    assignment, counts = samples[fmt]
                    bootstrap_ap = bootstrapped_metrics(labels[indices], probability[indices], assignment, counts)["ap"]
                    lift = bootstrap_ap - bootstrap_prevalence[fmt]
                    low, high, draws = confidence_interval(lift)
                    lifts.append(lift)
                    score.update(ap_lift_ci_low=low, ap_lift_ci_high=high, valid_game_draws=draws)
                parts.append(score)
            macro = {name: np.mean([row[name] for row in parts])
                     for name in ["positive_rate", "ap", "ap_lift", "auroc", "brier", "log_loss"]}
            macro.update(
                format="macro", n=sum(row["n"] for row in parts), positives=sum(row["positives"] for row in parts),
                games=sum(row["games"] for row in parts), ap_ratio=macro["ap"] / macro["positive_rate"],
            )
            if lifts:
                low, high, draws = confidence_interval(np.mean(lifts, axis=0))
                macro.update(ap_lift_ci_low=low, ap_lift_ci_high=high, valid_game_draws=draws)
            metrics.extend(dict(cutoff=cutoff / 100, model=model, training_scope=scope, split=split,
                                method=MODEL_DISPLAY[model, scope], **record) for record in [*parts, macro])
    counts = truth.groupby(["split", "format"]).agg(
        n=("row_id", "size"), games=("game_id", "nunique"), positives=("substantial_mistake", "sum"),
        positive_rate=("substantial_mistake", "mean"),
    ).reset_index().assign(cutoff=cutoff / 100)
    scores = pd.DataFrame(metrics)
    eligible = scores.loc[scores["split"].eq("validation") & scores["format"].eq("macro")
                          & scores["model"].ne(PREVALENCE[0])]
    winner = eligible.sort_values("ap", ascending=False, kind="stable").iloc[0]
    selected = scores.loc[scores["split"].eq("test") & scores["model"].eq(winner["model"])].copy()
    selected["validation_macro_ap"] = winner["ap"]
    return scores, counts, selected


def summarize(rows, results, cache, digest):
    original, original_settings = published_predictions(results, digest)
    refits, fitted_settings = read_refits(cache, digest)
    predictions = pd.concat([*original, *refits], ignore_index=True)
    scores, counts, selected = [], [], []
    for threshold in CUTOFFS:
        current = predictions.loc[predictions["cutoff"].eq(threshold / 100)]
        score, support, winner = score_cutoff(rows, threshold, current)
        scores.append(score)
        counts.append(support)
        selected.append(winner)
    prefix = results / "threshold_sensitivity"
    pd.concat(scores, ignore_index=True).to_csv(prefix.with_suffix(".csv"), index=False)
    pd.concat(counts, ignore_index=True).to_csv(prefix.with_suffix(".counts.csv"), index=False)
    selection = pd.concat(selected, ignore_index=True)
    selection.to_csv(prefix.with_suffix(".selected.csv"), index=False)
    predictions.to_csv(prefix.with_suffix(".predictions.csv.gz"), index=False,
                       compression={"method": "gzip", "mtime": 1})
    manifest = {
        "source_sha256": digest,
        "thresholds": [cutoff / 100 for cutoff in CUTOFFS],
        "target": "Positive if native Stockfish expected game points lost are at least the threshold. "
                  "Compare integer expected-points ticks out of 2000, including values exactly on the cutoff.",
        "training": "Re-fit the six pooled scratch and Maia risk model variants at 0.05 and 0.15 "
                    "with the original candidate grids and update rules. The independently "
                    "validated 0.10 fits were reused after checking every original label.",
        "selection": "Independent within each cutoff. Choose configurations, checkpoints and model "
                     "using average precision averaged equally over Bullet and Rapid validation. "
                     "List order resolves exact model ties.",
        "AP_reference": "A constant risk score based on pooled training frequency. Its AP equals "
                        "the actual prevalence in the evaluated subset. Macro averages are equal by format.",
        "AP_lift": "Model AP minus the prevalence in the same split and format. The ratio divides "
                   "AP by prevalence; the macro ratio divides macro AP by mean format prevalence.",
        "bootstrap": dict(seed=BOOTSTRAP_SEED, draws=DRAWS, unit="Whole test games within each format",
                          comparison="AP lift against the constant score on each draw",
                          interval="2.5th and 97.5th percentiles conditional on the fitted models"),
        "limits": "This is a comparison on the same previously inspected test games across different, "
                  "nested targets. Absolute AP changes partly track prevalence. Finite engine searches "
                  "can shift labels near a cutoff. Thresholds were fixed before the comparison.",
        "fits": [*original_settings, *fitted_settings],
    }
    prefix.with_suffix(".json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(selection[["cutoff", "method", "format", "n", "positives", "positive_rate", "ap",
                     "ap_lift", "ap_lift_ci_low", "ap_lift_ci_high", "brier"]].to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--positions", type=Path, default=ROOT / "data/processed/positions.csv.gz")
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--cache", type=Path, default=ROOT / ".cache/threshold_sensitivity")
    parser.add_argument("--maia-checkpoint", type=Path, default=ROOT / ".cache/maia")
    parser.add_argument("--component", choices=["all", "scratch", "maia", "summarize"], default="all")
    parser.add_argument("--maia-cutoff", type=int, choices=REFIT)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--torch-threads", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1 or args.torch_threads < 1:
        parser.error("Worker and thread counts must be positive")
    if args.maia_cutoff is not None and args.component != "maia":
        parser.error("--maia-cutoff requires --component maia")
    rows = load_positions(args.positions)
    digest = sha256(args.positions.read_bytes()).hexdigest()
    if args.component in ("all", "scratch"):
        save_refits(args.cache, "scratch", fit_scratch(rows, args.workers), digest)
    if args.component in ("all", "maia"):
        cutoffs = REFIT if args.maia_cutoff is None else (args.maia_cutoff,)
        maia = json.loads((args.results / "maia_run.json").read_text())
        fits = fit_maia(args.positions, rows, cutoffs, args.torch_threads, args.maia_checkpoint, maia)
        for cutoff in cutoffs:
            current_fits = [entry for entry in fits if entry[1]["cutoff"] == cutoff / 100]
            save_refits(args.cache, f"maia_{cutoff}", current_fits, digest)
    if args.component in ("all", "summarize"):
        summarize(rows, args.results, args.cache, digest)


if __name__ == "__main__":
    main()
