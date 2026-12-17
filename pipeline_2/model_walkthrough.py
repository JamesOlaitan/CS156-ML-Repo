"""Trace two saved risk models on the same held-out Rapid move."""
from pathlib import Path
import json

import chess
import numpy as np
import pandas as pd

from baseline_features import PLANE_NAMES, TABULAR_NAMES, Standardizer, build_features
from manual_models import (
    ManualCNN, ManualMLP, cross_correlate_backward, dense_backward, mean_pool_backward, sigmoid,
)

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
CHECKPOINTS = RESULTS / "baseline_checkpoints"


def load_parameters(model, filename):
    with np.load(CHECKPOINTS / filename) as saved:
        model.parameters = {name: saved[name] for name in model.parameters}
        return Standardizer(*(saved[name] for name in ("medians", "means", "scales", "active")))


def dense_walkthrough(raw, y):
    model = ManualMLP(54, (24, 12), prior_logit=0, seed=0)
    scaler = load_parameters(model, "fully_connected_pooled.npz")
    x = scaler.transform(raw)
    w = model.parameters
    z, first, second = model.forward(x)
    risk = float(sigmoid(z)[0])
    first_unit, second_unit = 0, 2
    clock = TABULAR_NAMES.index("log_player_clock")
    features = (clock, TABULAR_NAMES.index("opponent_material"), TABULAR_NAMES.index("own_material"))
    terms = x[0] * w["first_weight"][:, first_unit]
    second_terms = first[0] * w["second_weight"][:, second_unit]
    output_terms = second[0] * w["output_weight"][:, 0]
    active_paths = w["second_weight"][first_unit] * (second[0] > 0) * w["output_weight"][:, 0]
    first_delta = (risk - y) * float(active_paths.sum()) * int(first[0, first_unit] > 0)
    clock_gradient = float(x[0, clock]) * first_delta
    gradient = model.gradients(x, np.array([y], dtype=np.float32))["first_weight"][clock, first_unit]
    np.testing.assert_allclose(clock_gradient, gradient, rtol=1e-6)
    np.testing.assert_allclose(output_terms.sum() + w["output_bias"][0], z[0], atol=1e-6)
    return {
        "clock_log": float(raw[0, clock]), "clock_train_mean": float(scaler.means[clock]),
        "clock_train_sd": float(scaler.scales[clock]),
        "first_unit": first_unit, "second_unit": second_unit,
        "first_bias": float(w["first_bias"][first_unit]),
        "first_terms": [
            {"feature": TABULAR_NAMES[i], "raw_feature": float(raw[0, i]),
             "scaled": float(x[0, i]), "weight": float(w["first_weight"][i, first_unit]),
             "contribution": float(terms[i])}
            for i in features
        ],
        "first_other_terms": float(terms.sum() - terms[list(features)].sum()),
        "first_activation": float(first[0, first_unit]),
        "inactive_example_preactivation": float((x @ w["first_weight"] + w["first_bias"])[0, 1]),
        "second_first_weight": float(w["second_weight"][first_unit, second_unit]),
        "second_first_contribution": float(second_terms[first_unit]),
        "second_other_terms": float(second_terms.sum() - second_terms[first_unit]),
        "second_bias": float(w["second_bias"][second_unit]),
        "second_activation": float(second[0, second_unit]),
        "output_second_weight": float(w["output_weight"][second_unit, 0]),
        "output_second_contribution": float(output_terms[second_unit]),
        "output_other_terms": float(output_terms.sum() - output_terms[second_unit]),
        "output_bias": float(w["output_bias"][0]), "logit": float(z[0]), "risk": risk,
        "output_delta": risk - y,
        "active_path_sum": float(active_paths.sum()), "first_delta": first_delta,
        "clock_weight_gradient": clock_gradient,
    }


def cnn_walkthrough(features, y):
    model = ManualCNN(17, 11, 8, 24, prior_logit=0, seed=0)
    scaler = load_parameters(model, "cnn_pooled.npz")
    x = features.planes, scaler.transform(features.context)
    w = model.parameters
    logits, (first, second, pooled, joined, hidden, patches, second_patches) = model.forward(x)
    square, k = chess.E2, 4
    r, c = chess.square_rank(square), chess.square_file(square)
    patch = patches[r * 8 + c].reshape(3, 3, len(PLANE_NAMES))
    kernel = w["first_weight"][:, :, :, k]
    terms = [
        {"square": chess.square_name(chess.square(c + j - 1, r + i - 1)),
         "plane": PLANE_NAMES[d], "weight": float(kernel[i, j, d])}
        for i, j, d in zip(*np.nonzero(patch))
    ]
    conv1_sum = float(w["first_bias"][k]) + sum(t["weight"] for t in terms)
    np.testing.assert_allclose(max(0, conv1_sum), first[0, r, c, k], atol=1e-6)
    conv2_weight = w["second_weight"][1, 1, k, k]
    conv2_term = float(first[0, r, c, k] * conv2_weight)
    pool_r, pool_c = r // 2, c // 2
    block = second[0, 2 * pool_r:2 * pool_r + 2, 2 * pool_c:2 * pool_c + 2, k]
    np.testing.assert_allclose(block.mean(), pooled[0, pool_r, pool_c, k])
    pool_index = np.ravel_multi_index((pool_r, pool_c, k), pooled.shape[1:])
    dense_path_strength = abs(w["dense_weight"][pool_index] * w["output_weight"][:, 0]) * (hidden[0] > 0)
    unit = int(dense_path_strength.argmax())
    dense_terms = joined[0] * w["dense_weight"][:, unit]
    output_terms = hidden[0] * w["output_weight"][:, 0]
    risk = float(sigmoid(logits)[0])

    labels = np.array([y], dtype=np.float32)
    output_delta = (sigmoid(logits) - labels)[:, None]
    hidden_back, _, _ = dense_backward(hidden, w["output_weight"], output_delta)
    joined_back, _, _ = dense_backward(joined, w["dense_weight"], hidden_back * (hidden > 0))
    pooled_back = joined_back[:, :pooled[0].size].reshape(pooled.shape)
    second_back = mean_pool_backward(pooled_back)
    second_delta = second_back * (second > 0)
    first_back, _, _ = cross_correlate_backward(second_patches, w["second_weight"], second_delta)
    first_delta = first_back * (first > 0)
    center_route = float(conv2_weight * second_delta[0, r, c, k])
    other_routes = float(first_back[0, r, c, k]) - center_route

    bishop_plane = PLANE_NAMES.index("own_bishop")
    bishop_centers = [
        {"square": chess.square_name(chess.square(col, row)),
         "activation": float(first[0, row, col, k]),
         "contribution": float(first_delta[0, row, col, k])}
        for row, col in zip(*np.nonzero(features.planes[0, :, :, bishop_plane]))
    ]
    bishop_gradient = sum(item["contribution"] for item in bishop_centers)
    actual_gradient = model.gradients(x, labels)["first_weight"][1, 1, bishop_plane, k]
    np.testing.assert_allclose(bishop_gradient, actual_gradient, atol=1e-7)
    return {
        "square": chess.square_name(square), "filter": k, "nonzero_inputs": terms,
        "first_bias": float(w["first_bias"][k]), "first_activation": float(first[0, r, c, k]),
        "second_center_weight": float(conv2_weight), "second_center_contribution": conv2_term,
        "second_bias": float(w["second_bias"][k]),
        "second_other_terms": float(second[0, r, c, k] - conv2_term - w["second_bias"][k]),
        "second_activation": float(second[0, r, c, k]),
        "pooled_squares": ["e1", "f1", "e2", "f2"], "pooled_terms": block.ravel().tolist(),
        "pooled_activation": float(pooled[0, pool_r, pool_c, k]),
        "dense_unit": unit, "dense_pool_weight": float(w["dense_weight"][pool_index, unit]),
        "dense_pool_contribution": float(dense_terms[pool_index]),
        "dense_other_terms": float(dense_terms.sum() - dense_terms[pool_index]),
        "dense_bias": float(w["dense_bias"][unit]), "dense_activation": float(hidden[0, unit]),
        "output_dense_weight": float(w["output_weight"][unit, 0]),
        "output_dense_contribution": float(output_terms[unit]),
        "output_other_terms": float(output_terms.sum() - output_terms[unit]),
        "output_bias": float(w["output_bias"][0]), "logit": float(logits[0]), "risk": risk,
        "output_delta": risk - y, "pool_delta": float(pooled_back[0, pool_r, pool_c, k]),
        "spatial_delta_per_square": float(second_back[0, r, c, k]),
        "early_kernel_gradient": {
            "plane": PLANE_NAMES[bishop_plane], "kernel_row": 1, "kernel_col": 1,
            "weight": float(kernel[1, 1, bishop_plane]),
            "second_center_route": center_route, "other_second_layer_routes": other_routes,
            "bishop_centers": bishop_centers, "gradient": bishop_gradient,
        },
    }


def main():
    case = json.loads((RESULTS / "cases.json").read_text())[0]
    data = pd.read_csv(ROOT / "data" / "processed" / "positions.csv.gz")
    row = data.loc[data["row_id"].eq(case["row_id"])]
    assert len(row) == 1
    turn = row.iloc[0]
    assert turn["split"] == "test"
    y = int(turn["expected_score_loss"] >= 0.10)
    features = build_features(row)
    trace = {"row_id": turn["row_id"], "fen": turn["fen"], "clock_seconds": turn["pre_clock_seconds"],
             "played": turn["move_uci"], "label": y,
             "fully_connected": dense_walkthrough(features.tabular, y), "cnn": cnn_walkthrough(features, y)}
    np.testing.assert_allclose(trace["fully_connected"]["risk"], case["selected_risk"], rtol=1e-6)
    (RESULTS / "model_walkthrough.json").write_text(json.dumps(trace, indent=2) + "\n")


if __name__ == "__main__":
    main()
