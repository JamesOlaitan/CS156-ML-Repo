"""Shared probability metrics for the baseline and Maia experiments."""

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def risk_metrics(labels, probabilities):
    """Score a set of positions with one substantial-mistake outcome per row."""
    labels = np.asarray(labels, dtype=float).reshape(-1)
    probabilities = np.asarray(probabilities, dtype=float).reshape(-1)
    if labels.shape != probabilities.shape:
        raise ValueError("Labels and probabilities must have the same length")
    if not np.isin(labels, [0, 1]).all() or not ((probabilities >= 0) & (probabilities <= 1)).all():
        raise ValueError("Expected binary labels and finite probabilities in [0, 1]")
    if not len(labels):
        return {"n": 0, "positive_rate": np.nan, "ap": np.nan, "auroc": np.nan,
                "brier": np.nan, "log_loss": np.nan}
    mixed_labels = labels.min() != labels.max()
    bounded = np.clip(probabilities, 1e-12, 1 - 1e-12)
    return {
        "n": len(labels),
        "positive_rate": float(labels.mean()),
        "ap": float(average_precision_score(labels, probabilities)) if mixed_labels else np.nan,
        "auroc": float(roc_auc_score(labels, probabilities)) if mixed_labels else np.nan,
        "brier": float(np.mean((probabilities - labels) ** 2)),
        "log_loss": float(-np.mean(labels * np.log(bounded) + (1-labels) * np.log1p(-bounded))),
    }
