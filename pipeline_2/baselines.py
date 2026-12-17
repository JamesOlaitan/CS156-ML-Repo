"""Fit the course baselines and compare them across bullet and rapid."""

import argparse
import hashlib
import json
import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from baseline_features import CONTEXT_NAMES, PLANE_NAMES, TABULAR_NAMES, Standardizer, build_features
from manual_models import (
    HistogramBinner, ManualCNN, ManualMLP, ManualXGBoost, logit_prevalence,
    neural_epochs, sigmoid, subset,
)
from risk_metrics import risk_metrics


HERE = Path(__file__).resolve().parent
FORMATS = ("bullet", "rapid")
SCOPES = ("pooled", *FORMATS)
BASELINES = ("XGBoost", "Fully connected", "CNN")
SEED = 156
CONFIGS = {
    "XGBoost": [{"depth": 2}, {"depth": 3}],
    "Fully connected": [{"hidden": (24, 12)}, {"hidden": (48, 24)}],
    "CNN": [{"filters": 8, "hidden": 24}, {"filters": 12, "hidden": 24}],
}


def validate_dataset(dataset):
    required = {
        "row_id", "game_id", "format", "split", "fen", "player_color",
        "pre_clock_seconds", "opponent_pre_clock_seconds", "base_seconds",
        "increment_seconds", "fullmove_number", "substantial_mistake",
    }
    missing = required - set(dataset.columns)
    if missing:
        raise ValueError(f"Missing data fields: {sorted(missing)}")
    if dataset["row_id"].isna().any() or dataset["row_id"].duplicated().any():
        raise ValueError("Each position needs a unique, nonmissing row_id")
    if dataset["game_id"].isna().any() or dataset.groupby("game_id")["split"].nunique().max() != 1:
        raise ValueError("Every game must belong to exactly one split")
    if set(dataset["split"]) != {"train", "validation", "test"} or set(dataset["format"]) != set(FORMATS):
        raise ValueError("Expected train, validation, and test games for bullet and rapid")
    if not dataset["substantial_mistake"].isin([0, 1]).all():
        raise ValueError("Labels must be binary and nonmissing")


def validation_average_precision(labels, probabilities, formats, scope):
    """Give bullet and rapid equal weight when selecting a pooled model."""
    groups = FORMATS if scope == "pooled" else (scope,)
    average_precisions = []
    for mode in groups:
        included = formats == mode
        y = labels[included]
        if not len(y) or not (y.min() < y.max()):
            raise ValueError(f"Validation {mode} needs positions of both classes")
        average_precisions.append(average_precision_score(y, probabilities[included]))
    return float(np.mean(average_precisions))


def training_ap(labels, probabilities):
    return float(average_precision_score(labels, probabilities))


def tree_candidates(train_x, train_y, val_x, val_y, val_formats, scope, configs, history):
    max_bins = 32
    binner = HistogramBinner(train_x, max_bins)
    train_bins = binner.transform(train_x)
    val_bins = binner.transform(val_x)
    common = {
        "learning_rate": 0.06, "regularization": 3.0, "split_cost": 0.05,
        "min_leaf": max(15, math.ceil(0.01 * len(train_y))),
    }
    selected = None
    for setup in configs:
        candidate = f"depth_{setup['depth']}"
        model = ManualXGBoost(binner, logit_prevalence(train_y), **setup, **common)
        max_rounds = 104
        validation = np.full(len(val_y), model.prior_logit)
        training = np.full(len(train_y), model.prior_logit)
        best = -np.inf
        best_step = 0
        for step in model.rounds(train_bins, train_y, max_rounds):
            validation += model.learning_rate * model.trees[-1].predict(val_bins)
            training += model.learning_rate * model.trees[-1].predict(train_bins)
            if step not in (1, 2) and step % 4:
                continue
            val_ap = validation_average_precision(val_y, sigmoid(validation), val_formats, scope)
            history.append({
                "candidate": candidate, "step": step,
                "validation_ap": val_ap, "train_ap": training_ap(train_y, sigmoid(training)),
            })
            if val_ap > best:
                best = val_ap
                best_step = step
        print(f"  {candidate} best validation AP {best:.4f} at {best_step} rounds", flush=True)
        if selected is None or best > selected[1]["validation_ap"]:
            del model.trees[best_step:]
            settings = dict(setup, **common, max_bins=max_bins, max_steps=max_rounds,
                            step=best_step, candidate=candidate, validation_ap=best)
            selected = model, settings
    return selected


def network_candidates(kind, train_x, train_y, val_x, val_y, val_formats, scope, configs, history):
    selected = None
    max_epochs = 28 if kind == "Fully connected" else 20
    learning_rate = 0.002 if kind == "Fully connected" else 0.0015
    weight_decay = 0.03
    batch_size = 96
    patience = 6
    prior_logit = logit_prevalence(train_y)
    for setup in configs:
        if kind == "Fully connected":
            candidate = "width_" + "_".join(map(str, setup["hidden"]))
            model = ManualMLP(train_x.shape[1], **setup, prior_logit=prior_logit, seed=SEED)
        else:
            candidate = f"filters_{setup['filters']}"
            model = ManualCNN(train_x[0].shape[-1], train_x[1].shape[1],
                              **setup, prior_logit=prior_logit, seed=SEED)
        best = -np.inf
        best_step = 0
        best_weights = None
        for step in neural_epochs(
            model, train_x, train_y, learning_rate, weight_decay, batch_size, max_epochs, SEED,
        ):
            val_probs = model.predict_proba(val_x)
            val_ap = validation_average_precision(val_y, val_probs, val_formats, scope)
            history.append({
                "candidate": candidate, "step": step, "validation_ap": val_ap,
                "train_ap": training_ap(train_y, model.predict_proba(train_x)),
            })
            if val_ap > best:
                best = val_ap
                best_step = step
                best_weights = {name: value.copy() for name, value in model.parameters.items()}
            if step >= 8 and step - best_step >= patience:
                break
        print(f"  {candidate} best validation AP {best:.4f} at epoch {best_step}", flush=True)
        if selected is None or best > selected[1]["validation_ap"]:
            model.parameters = best_weights
            settings = dict(setup, step=best_step, candidate=candidate, validation_ap=best,
                            max_steps=max_epochs, seed=SEED, learning_rate=learning_rate,
                            weight_decay=weight_decay, batch_size=batch_size, patience=patience,
                            parameters=sum(p.size for p in best_weights.values()))
            selected = model, settings
    return selected


def index_masks(dataset, scope):
    scope_mask = np.ones(len(dataset), dtype=bool)
    if scope != "pooled":
        scope_mask = dataset["format"].to_numpy() == scope
    train = (dataset["split"] == "train").to_numpy() & scope_mask
    validation = (dataset["split"] == "validation").to_numpy()
    test = (dataset["split"] == "test").to_numpy()
    return train, validation, test


def model_inputs(kind, features, train):
    raw = features.tabular if kind in ("XGBoost", "Fully connected") else features.context
    standardizer = Standardizer.fit(raw[train])
    scaled = standardizer.transform(raw)
    if kind == "CNN":
        return (features.planes, scaled), standardizer
    return scaled, standardizer


def save_model(results, kind, scope, model, settings, standardizer, feature_names):
    folder = results / "baseline_checkpoints"
    folder.mkdir(exist_ok=True)
    file_stem = kind.lower().replace(" ", "_") + "_" + scope
    stats = {name: np.asarray(value) for name, value in asdict(standardizer).items()}
    if isinstance(model, ManualXGBoost):
        payload = {
            "settings": settings, "prior_logit": model.prior_logit,
            "feature_names": feature_names, "scaling": {k: v.tolist() for k, v in stats.items()},
            "edge_values": [edges.tolist() for edges in model.binner.edges],
            "trees": [asdict(tree) for tree in model.trees],
        }
        path = folder / f"{file_stem}.json"
        path.write_text(json.dumps(payload, separators=(",", ":")) + "\n")
    else:
        path = folder / f"{file_stem}.npz"
        np.savez_compressed(path, **stats, **model.parameters)
    return str(path.relative_to(results))


def cnn_example(model, all_x, dataset, labels, validation, results):
    """Trace one reproducible validation board through filter zero."""
    idx = np.flatnonzero(validation & (dataset["format"] == "bullet").to_numpy())[0]
    logits, state = model.forward(subset(all_x, np.array([idx])))
    activations, _, _, _, _, patches, _ = state
    row, col = map(int, np.unravel_index(activations[0, :, :, 0].argmax(), (8, 8)))
    patch = patches[row*8 + col]
    kernel = model.parameters["first_weight"][:, :, :, 0].ravel()
    pointwise_products = (kernel * patch).reshape(3, 3, len(PLANE_NAMES))
    by_plane = pointwise_products.sum(axis=(0, 1))
    summary = {
        "row_id": dataset.iloc[idx]["row_id"],
        "format": dataset.iloc[idx]["format"],
        "fen": dataset.iloc[idx]["fen"],
        "indexing": "Normalized board, rank and file indices start at zero",
        "plane_names": PLANE_NAMES,
        "filter": 0, "row": row, "column": col,
        "patch_values": patch.reshape(3, 3, len(PLANE_NAMES)).tolist(),
        "kernel_values": kernel.reshape(3, 3, len(PLANE_NAMES)).tolist(),
        "per_plane_contributions": dict(zip(PLANE_NAMES, map(float, by_plane))),
        "patch_dot": float(patch @ kernel),
        "filter_bias": float(model.parameters["first_bias"][0]),
        "activation": float(activations[0, row, col, 0]),
        "predicted_probability": float(sigmoid(logits)[0]),
        "label": int(labels[idx]),
        "activation_map": activations[0, :, :, 0].tolist(),
    }
    (results / "cnn_example.json").write_text(json.dumps(summary, indent=2) + "\n")


def collect_predictions(dataset, y, names, probabilities, validation, test):
    rows = []
    metrics = []
    kind, scope = names
    for split, index in (("validation", validation), ("test", test)):
        frame = dataset.loc[index, ["row_id", "game_id", "format"]].copy()
        frame["model"] = kind
        frame["training_scope"] = scope
        frame["split"] = split
        frame["substantial_mistake"] = y[index].astype(int)
        frame["probability"] = probabilities[split]
        rows.append(frame)
        for mode, group in frame.groupby("format", sort=True):
            metrics.append(dict(model=kind, training_scope=scope, split=split, format=mode,
                                **risk_metrics(group["substantial_mistake"], group["probability"])))
    return rows, metrics


def fit_scope(dataset, features, y, results, scope):
    all_predictions = []
    all_metrics = []
    all_history = []
    fitted_models = []
    train, validation, test = index_masks(dataset, scope)
    val_formats = dataset.loc[validation, "format"].to_numpy()
    if len(np.unique(y[train])) != 2:
        raise ValueError(f"Training {scope} needs positions of both classes")
    prevalence = np.mean(y[train])
    predictions, metrics = collect_predictions(
        dataset, y, ("Training prevalence", scope),
        {"validation": np.full(validation.sum(), prevalence), "test": np.full(test.sum(), prevalence)},
        validation, test,
    )
    all_predictions.extend(predictions)
    all_metrics.extend(metrics)

    kinds = (*BASELINES, "Context-only XGBoost") if scope == "pooled" else BASELINES
    for kind in kinds:
        print(f"Training {kind}, {scope} ({train.sum():,} positions)", flush=True)
        all_x, standardizer = model_inputs(kind, features, train)
        train_x = subset(all_x, train)
        val_x = subset(all_x, validation)
        history = []
        if kind in ("XGBoost", "Context-only XGBoost"):
            model, settings = tree_candidates(
                train_x, y[train], val_x, y[validation], val_formats, scope,
                CONFIGS["XGBoost"], history,
            )
        else:
            model, settings = network_candidates(
                kind, train_x, y[train], val_x, y[validation], val_formats, scope,
                CONFIGS[kind], history,
            )
        names = {"model": kind, "training_scope": scope}
        history = [dict(**names, **record) for record in history]
        all_history.extend(history)
        feature_names = TABULAR_NAMES if kind in ("XGBoost", "Fully connected") else CONTEXT_NAMES
        checkpoint = save_model(results, kind, scope, model, settings, standardizer, feature_names)
        fitted_models.append(dict(**names, **settings, checkpoint=checkpoint))
        probabilities = {
            "validation": model.predict_proba(val_x),
            "test": model.predict_proba(subset(all_x, test)),
        }
        predictions, metrics = collect_predictions(
            dataset, y, (kind, scope), probabilities, validation, test,
        )
        all_predictions.extend(predictions)
        all_metrics.extend(metrics)
        if kind == "CNN" and scope == "pooled":
            cnn_example(model, all_x, dataset, y, validation, results)

    return all_predictions, all_metrics, all_history, fitted_models


def run(dataset_path, results, workers=1):
    if workers < 1:
        raise ValueError("workers must be at least 1")
    dataset = pd.read_csv(dataset_path, dtype={"row_id": str, "game_id": str})
    validate_dataset(dataset)
    results.mkdir(parents=True, exist_ok=True)
    features = build_features(dataset)
    y = dataset["substantial_mistake"].to_numpy(dtype=np.float32)
    metadata = {
        "source_sha256": hashlib.sha256(dataset_path.read_bytes()).hexdigest(),
        "seed": SEED, "position_count": len(dataset),
        "feature_names": {"tabular": TABULAR_NAMES, "context": CONTEXT_NAMES, "planes": PLANE_NAMES},
        "models": [],
    }
    # Fitting scopes are independent. Ordered map keeps file order and seeds identical.
    fit = partial(fit_scope, dataset, features, y, results)
    if workers == 1:
        fitted = list(map(fit, SCOPES))
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(SCOPES))) as pool:
            fitted = list(pool.map(fit, SCOPES))
    all_predictions = []
    all_metrics = []
    all_history = []
    for predictions, metrics, history, models in fitted:
        all_predictions.extend(predictions)
        all_metrics.extend(metrics)
        all_history.extend(history)
        metadata["models"].extend(models)

    pd.concat(all_predictions, ignore_index=True).to_csv(
        results / "baseline_predictions.csv.gz", index=False, compression={"method": "gzip", "mtime": 1},
    )
    pd.DataFrame(all_metrics).to_csv(results / "baseline_metrics.csv", index=False)
    pd.DataFrame(all_history).to_csv(results / "baseline_history.csv", index=False)
    (results / "baseline_models.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return pd.DataFrame(all_metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--positions", type=Path, default=HERE / "data/processed/positions.csv.gz")
    parser.add_argument("--results", type=Path, default=HERE / "results")
    parser.add_argument("--workers", type=int, default=1, help="Independent training-scope processes")
    args = parser.parse_args()
    metrics = run(args.positions, args.results, args.workers)
    print(metrics.loc[metrics["split"] == "test"].to_string(index=False))


if __name__ == "__main__":
    main()
