"""Fit a hand-written GRU to the completed moves before each risk prediction."""

from argparse import ArgumentParser
from collections import deque
import io
from pathlib import Path

import chess
import chess.pgn
import numpy as np
import pandas as pd

from baseline_features import TABULAR_NAMES, Standardizer, build_features
from baselines import collect_predictions, validate_dataset, validation_average_precision
from data_pipeline import FINAL, SOURCE, TIME_CONTROL, compressed_writer, restore_games, sha256, write_json
from evaluate_risk import bootstrapped_metrics, confidence_interval, game_draws
from manual_models import Adam, ManualMLP, dense_backward, he_weights, logit_prevalence, sigmoid

ROOT = Path(__file__).resolve().parent
HISTORY = 8
SEED = 156
WIDTHS = (8, 16)
EPOCHS = 24
BATCH = 128
PATIENCE = 6
LEARNING_RATE = .002
WEIGHT_DECAY = .03
TRACE_ROW = "187888491336:20"
ORDERED = "Sequence GRU"
SHUFFLED = "Shuffled history GRU"
STATIC = "Fully connected"
TIMING = ("log_elapsed_seconds", "share_of_available_clock_spent", "log_post_clock_seconds")
MOVE_FEATURES = (
    *TIMING, "elapsed_clock_known", "post_clock_known", "my_move",
    *(chess.piece_name(piece) for piece in chess.PIECE_TYPES),
    "origin_file", "origin_rank", "destination_file", "destination_rank", "capture", "check",
)


def move_features(board, move, personal, before, after, increment):
    """Summarize a half-move only after it has been played."""
    elapsed = None
    available = None if before is None else before + increment
    if available is not None and after is not None and available - after >= -1e-6:
        elapsed = max(0., available - after)
    origin, destination = move.from_square, move.to_square
    if personal == chess.BLACK:
        origin, destination = chess.square_mirror(origin), chess.square_mirror(destination)
    piece = board.piece_type_at(move.from_square)
    return (
        np.log1p(elapsed) if elapsed is not None else np.nan,
        elapsed / available if elapsed is not None and available > 0 else np.nan,
        np.log1p(after) if after is not None else np.nan,
        int(elapsed is not None), int(after is not None), int(board.turn == personal),
        *(int(piece == kind) for kind in chess.PIECE_TYPES),
        chess.square_file(origin) / 7, chess.square_rank(origin) / 7,
        chess.square_file(destination) / 7, chess.square_rank(destination) / 7,
        int(board.is_capture(move)), int(board.gives_check(move)),
    )


def read_histories(dataset):
    """Replay each mainline and take a snapshot before visiting the target move."""
    windows = np.zeros((len(dataset), HISTORY, len(MOVE_FEATURES)), dtype=np.float32)
    masks = np.zeros((len(dataset), HISTORY), dtype=bool)
    found = np.zeros(len(dataset), dtype=bool)
    game_rows = dataset.groupby("game_id", sort=False).indices
    trace_moves = []
    archive, _ = restore_games()
    for archive_game in archive:
        game_id = archive_game["url"].rstrip("/").rsplit("/", 1)[-1]
        if game_id not in game_rows:
            continue
        targets = {int(dataset.iloc[i]["ply"]): i for i in game_rows[game_id]}
        personal = archive_game["player_side"] == "white"
        game = chess.pgn.read_game(io.StringIO(archive_game["pgn"]))
        if game is None or game.errors:
            raise ValueError(f"Could not replay {game_id}")
        board = game.board()
        base, increment = TIME_CONTROL.fullmatch(archive_game["time_control"]).groups()
        increment = int(increment or 0)
        clocks = {chess.WHITE: float(base), chess.BLACK: float(base)}
        recent = deque(maxlen=HISTORY)
        for node in game.mainline():
            ply, mover = board.ply(), board.turn
            if ply in targets:
                i = targets[ply]
                row = dataset.iloc[i]
                if mover != personal or board.fen() != row["fen"]:
                    raise ValueError(f"Board mismatch for {row['row_id']}")
                clocks_now = [clocks[personal], clocks[not personal]]
                if not np.allclose(
                    [np.nan if clock is None else clock for clock in clocks_now],
                    row[["pre_clock_seconds", "opponent_pre_clock_seconds"]].to_numpy(dtype=float),
                    equal_nan=True,
                ):
                    raise ValueError(f"Clock mismatch for {row['row_id']}")
                if any(move_ply != ply - len(recent) + offset
                       for offset, (move_ply, _, _, _) in enumerate(recent)):
                    raise ValueError(f"History is not contiguous before {row['row_id']}")
                if recent:
                    windows[i, -len(recent):] = [features for _, _, _, features in recent]
                    masks[i, -len(recent):] = True
                found[i] = True
                if row["row_id"] == TRACE_ROW:
                    trace_moves = [
                        {"ply": prev_ply, "move": san, "uci": uci,
                         "side": "mine" if values[5] else "opponent",
                         "elapsed_seconds": float(np.expm1(values[0])) if values[3] else None,
                         "clock_after": float(np.expm1(values[2])) if values[4] else None}
                        for prev_ply, san, uci, values in recent
                    ]
            move, after = node.move, node.clock()
            features = move_features(board, move, personal, clocks[mover], after, increment)
            san = board.san(move) if game_id == TRACE_ROW.split(":")[0] else ""
            recent.append((ply, san, move.uci(), features))
            board.push(move)
            clocks[mover] = after
    if not found.all():
        raise ValueError(f"Missing histories for {(~found).sum()} prediction rows")
    return windows, masks, trace_moves


def scramble_histories(sequence, mask):
    """Permute the completed moves within each row while keeping the same inputs."""
    random_keys = np.random.default_rng(SEED + 1).random(mask.shape)
    order = np.argsort(np.where(mask, random_keys, -1), axis=1, kind="stable")
    return np.take_along_axis(sequence, order[:, :, None], axis=1)


class ManualSequenceGRU:
    """A hand-written gated sequence encoder plus the same dense risk head."""

    def __init__(self, move_width, static_width, units, prior_logit, seed):
        rng = np.random.default_rng(seed)
        self.units = units
        self.dense = ManualMLP(static_width + units, (24, 12), prior_logit, seed)
        self.parameters = {
            **self.dense.parameters,
            "move_weight": he_weights(rng, (move_width, 3 * units)),
            "move_bias": np.zeros(3 * units, dtype=np.float32),
            "gate_weight": he_weights(rng, (units, 2 * units)),
            "proposal_weight": he_weights(rng, (units, units)),
        }

    def forward(self, inputs):
        static, history, mask = inputs
        p = self.parameters
        projection = history @ p["move_weight"] + p["move_bias"]
        state = np.zeros((len(history), self.units), dtype=history.dtype)
        steps = []
        for fresh, present in zip(projection.swapaxes(0, 1), mask.T):
            carry_reset = sigmoid(fresh[:, :2 * self.units] + state @ p["gate_weight"])
            carry, reset = np.split(carry_reset, 2, axis=1)
            proposal = np.tanh(fresh[:, 2 * self.units:] + (reset * state) @ p["proposal_weight"])
            next_state = carry * state + (1 - carry) * proposal
            steps.append((state, carry, reset, proposal))
            state = np.where(present[:, None], next_state, state)
        joined = np.column_stack((static, state))
        self.dense.parameters = p
        logits, first, second = self.dense.forward(joined)
        return logits, joined, first, second, steps

    def predict_proba(self, inputs):
        probabilities = []
        for start in range(0, len(inputs[0]), 512):
            probabilities.append(sigmoid(self.forward(tuple(item[start:start + 512] for item in inputs))[0]))
        return np.concatenate(probabilities)

    def gradients(self, inputs, labels):
        p = self.parameters
        logits, joined, first, second, steps = self.forward(inputs)
        _, history, mask = inputs
        gradients = {name: np.zeros_like(value) for name, value in p.items()}
        delta = ((sigmoid(logits) - labels) / len(labels))[:, None]
        back, gradients["output_weight"], gradients["output_bias"] = dense_backward(
            second, p["output_weight"], delta,
        )
        back, gradients["second_weight"], gradients["second_bias"] = dense_backward(
            first, p["second_weight"], back * (second > 0),
        )
        back, gradients["first_weight"], gradients["first_bias"] = dense_backward(
            joined, p["first_weight"], back * (first > 0),
        )
        state_delta = back[:, -self.units:]
        projection_delta = np.empty((*history.shape[:2], 3 * self.units), dtype=history.dtype)
        for t in range(history.shape[1] - 1, -1, -1):
            previous, carry, reset, proposal = steps[t]
            present = mask[:, t:t + 1]
            update_delta = state_delta * present
            proposal_delta = update_delta * (1 - carry) * (1 - proposal ** 2)
            reset_state_delta = proposal_delta @ p["proposal_weight"].T
            carry_delta = update_delta * (previous - proposal) * carry * (1 - carry)
            reset_delta = reset_state_delta * previous * reset * (1 - reset)
            gate_delta = np.column_stack((carry_delta, reset_delta))
            gradients["gate_weight"] += previous.T @ gate_delta
            gradients["proposal_weight"] += (reset * previous).T @ proposal_delta
            state_delta = (state_delta * ~present + update_delta * carry
                           + reset_state_delta * reset + gate_delta @ p["gate_weight"].T)
            projection_delta[:, t] = np.column_stack((gate_delta, proposal_delta))
        flat_delta = projection_delta.reshape(-1, 3 * self.units)
        gradients["move_weight"] = history.reshape(-1, history.shape[-1]).T @ flat_delta
        gradients["move_bias"] = flat_delta.sum(axis=0)
        return gradients


def check_gradients():
    """Check the handwritten backward pass against a numerical derivative."""
    rng = np.random.default_rng(SEED)
    model = ManualSequenceGRU(3, 4, 2, -1., SEED)
    model.parameters = {name: weights.astype(np.float64) for name, weights in model.parameters.items()}
    inputs = (rng.normal(size=(3, 4)), rng.normal(size=(3, 4, 3)),
              np.asarray([[False, True, True, True], [True] * 4, [False] * 4]))
    labels = np.asarray([1., 0., 1.])
    gradients = model.gradients(inputs, labels)

    def loss():
        logits = model.forward(inputs)[0]
        return (np.logaddexp(0, logits) - labels * logits).mean()

    for name, weights in model.parameters.items():
        for largest in np.argsort(np.abs(gradients[name].ravel()))[-2:]:
            index = np.unravel_index(largest, weights.shape)
            original = weights[index]
            weights[index] = original + 1e-5
            plus = loss()
            weights[index] = original - 1e-5
            minus = loss()
            weights[index] = original
            np.testing.assert_allclose((plus - minus) / 2e-5, gradients[name][index], atol=1e-8)
    static, history, mask = inputs
    different_padding = np.where(mask[:, :, None], history, history + 100)
    np.testing.assert_array_equal(model.forward(inputs)[0], model.forward((static, different_padding, mask))[0])


def fit_model(inputs, labels, train, validate, formats, variant, widths, history):
    best = None
    training_inputs = tuple(value[train] for value in inputs)
    validation_inputs = tuple(value[validate] for value in inputs)
    training_labels = labels[train]
    for width in widths:
        candidate = ManualSequenceGRU(inputs[1].shape[-1], inputs[0].shape[1], width,
                                      logit_prevalence(training_labels), SEED)
        optimizer = Adam(candidate.parameters, LEARNING_RATE, WEIGHT_DECAY)
        order = np.random.default_rng(SEED)
        best_ap, best_epoch, best_weights = -np.inf, 0, None
        for epoch in range(1, EPOCHS + 1):
            shuffled = order.permutation(len(training_labels))
            for start in range(0, len(training_labels), BATCH):
                batch = shuffled[start:start + BATCH]
                gradients = candidate.gradients(tuple(value[batch] for value in training_inputs),
                                                training_labels[batch])
                optimizer.step(candidate.parameters, gradients)
            probability = candidate.predict_proba(validation_inputs)
            value = validation_average_precision(labels[validate], probability, formats, "pooled")
            history.append({"model": variant, "width": width, "epoch": epoch, "validation_macro_ap": value})
            if value > best_ap:
                best_ap = value
                best_epoch = epoch
                best_weights = {name: weights.copy() for name, weights in candidate.parameters.items()}
            if epoch >= 8 and epoch - best_epoch >= PATIENCE:
                break
        print(f"{variant}, width {width}: validation AP {best_ap:.4f} at epoch {best_epoch}", flush=True)
        if best is None or best_ap > best[1]["validation_macro_ap"]:
            candidate.parameters = best_weights
            best = candidate, {"width": width, "epoch": best_epoch, "validation_macro_ap": best_ap,
                               "parameters": sum(value.size for value in best_weights.values())}
    return best


def test_comparisons(dataset, forecasts, results):
    """Compare probabilities on paired resamples of the same whole test games."""
    reference = pd.read_csv(results / "baseline_predictions.csv.gz", dtype={"row_id": str, "game_id": str})
    static_model = reference.loc[
        reference["model"].eq(STATIC) & reference["training_scope"].eq("pooled") & reference["split"].eq("test")
    ].set_index("row_id")
    test = dataset[dataset["split"].eq("test")].reset_index(drop=True)
    static_model = static_model.reindex(test["row_id"])
    if static_model["probability"].isna().any() or not np.array_equal(
        static_model["substantial_mistake"], test["substantial_mistake"],
    ):
        raise ValueError("Static comparator does not match the test rows and labels")
    all_forecasts = {**forecasts, STATIC: static_model["probability"].to_numpy()}
    rng = np.random.default_rng(SEED)
    comparisons = []
    for mode in ("bullet", "rapid"):
        keep = test["format"].eq(mode).to_numpy()
        labels = test.loc[keep, "substantial_mistake"].to_numpy(dtype=np.int32)
        row_game, multiplicities = game_draws(test.loc[keep, "game_id"].to_numpy(), rng, 4000)
        draws = {
            name: bootstrapped_metrics(labels, probabilities[keep], row_game, multiplicities)
            for name, probabilities in all_forecasts.items()
        }
        point = {
            name: bootstrapped_metrics(labels, probabilities[keep], row_game, np.ones_like(multiplicities[:1]))
            for name, probabilities in all_forecasts.items()
        }
        for reference_model in (STATIC, SHUFFLED):
            for metric in ("ap", "brier"):
                difference = point[ORDERED][metric][0] - point[reference_model][metric][0]
                low, high, valid = confidence_interval(draws[ORDERED][metric] - draws[reference_model][metric])
                comparisons.append({"model": ORDERED, "reference": reference_model, "format": mode,
                                    "metric": metric, "difference": difference, "low": low, "high": high,
                                    "draws": valid, "games": multiplicities.shape[1]})
    return pd.DataFrame(comparisons)


def save_trace(results, dataset, inputs, model, moves):
    indices = np.flatnonzero(dataset["row_id"].eq(TRACE_ROW))
    if len(indices) == 0:
        return
    logit, joined, _, second, steps = model.forward(tuple(value[indices] for value in inputs))
    row = dataset.iloc[indices[0]]
    unit = int(np.argmax(np.abs(joined[0, -model.units:])))
    histories = []
    for i, (move, (state, carry, reset, proposal)) in enumerate(zip(moves, steps[-len(moves):])):
        kept = float(carry[0, unit] * state[0, unit])
        added = float((1 - carry[0, unit]) * proposal[0, unit])
        histories.append(dict(move, sequence_step=i + 1, previous_state=float(state[0, unit]),
                              carry=float(carry[0, unit]), reset=float(reset[0, unit]),
                              proposal=float(proposal[0, unit]), previous_contribution=kept,
                              new_contribution=added, resulting_state=kept + added))
    write_json(results / "sequence_trace.json", {
        "row_id": TRACE_ROW, "split": row["split"], "format": row["format"],
        "prediction_fen": row["fen"], "ply_under_prediction": int(row["ply"]),
        "clock_at_prediction": float(row["pre_clock_seconds"]),
        "actual_label_after_move": int(row["substantial_mistake"]),
        "hidden_unit_zero_based": unit, "recent_moves": histories,
        "readout_input_width": joined.shape[1], "last_dense_state": second[0].tolist(),
        "logit": float(logit[0]), "risk": float(sigmoid(logit)[0]),
    })


def own_recent_pace(history, mask):
    """Summarize observed personal time use without using the upcoming move."""
    mine = mask & (history[:, :, MOVE_FEATURES.index("my_move")] == 1)
    elapsed = np.expm1(history[:, :, MOVE_FEATURES.index("log_elapsed_seconds")])
    known = mine & np.isfinite(elapsed)
    median = np.ma.median(np.ma.array(elapsed, mask=~known), axis=1).filled(np.nan)
    return np.where(known.sum(axis=1) >= 2, median, np.nan)


def save_pace_comparison(dataset, pace, predictions, results):
    """Compare fast recent histories with other histories on held-out turns."""
    evidence = []
    forecasts = predictions.loc[
        predictions["model"].eq(ORDERED) & predictions["split"].eq("test")
    ].set_index("row_id")["probability"]
    for mode in ("bullet", "rapid"):
        same_format = dataset["format"].eq(mode)
        training = same_format & dataset["split"].eq("train")
        threshold = float(np.nanquantile(pace[training], .25))
        tested = (same_format & dataset["split"].eq("test")).to_numpy()
        test = dataset.loc[tested].copy()
        test["group"] = np.select(
            [~np.isfinite(pace[tested]), pace[tested] <= threshold],
            ["insufficient observed time", "recent fast pace"], default="other observed pace",
        )
        test["estimated_risk"] = test["row_id"].map(forecasts)
        if test["estimated_risk"].isna().any():
            raise ValueError(f"Pace audit is missing {mode} predictions")
        for group, rows in test.groupby("group", sort=True):
            evidence.append({"format": mode, "pace_group": group, "training_cutoff_seconds": threshold,
                             "test_turns": len(rows), "test_games": rows["game_id"].nunique(),
                             "mistakes": int(rows["substantial_mistake"].sum()),
                             "mistake_rate": float(rows["substantial_mistake"].mean()),
                             "mean_predicted_risk": float(rows["estimated_risk"].mean())})
    pd.DataFrame(evidence).to_csv(results / "sequence_recent_pace.csv", index=False)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--positions", type=Path, default=FINAL)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    check_gradients()
    dataset = pd.read_csv(args.positions, dtype={"row_id": str, "game_id": str})
    validate_dataset(dataset)
    labels = dataset["substantial_mistake"].to_numpy(dtype=np.float32)
    train = dataset["split"].eq("train").to_numpy()
    validate = dataset["split"].eq("validation").to_numpy()
    test = dataset["split"].eq("test").to_numpy()
    history, mask, trace_moves = read_histories(dataset)
    pace = own_recent_pace(history, mask)
    training_h = history[train]
    observed = training_h[mask[train], :len(TIMING)]
    timing_scaler = Standardizer.fit(observed)
    timing_known = (np.isfinite(history[:, :, :len(TIMING)]) & mask[:, :, None]).sum(axis=(0, 1))
    history[:, :, :len(TIMING)] = timing_scaler.transform(history[:, :, :len(TIMING)])
    history[~mask] = 0.
    tabular = build_features(dataset).tabular
    static_scaler = Standardizer.fit(tabular[train])
    static = static_scaler.transform(tabular)
    formats = dataset.loc[validate, "format"].to_numpy()
    files, metrics, forecasts, learning_curves, selected = [], [], {}, [], {}
    for name, sequence in ((ORDERED, history), (SHUFFLED, scramble_histories(history, mask))):
        inputs = (static, sequence, mask)
        widths = WIDTHS if name == ORDERED else (selected[ORDERED]["width"],)
        model, settings = fit_model(inputs, labels, train, validate, formats, name, widths, learning_curves)
        selected[name] = settings
        probabilities = {
            "validation": model.predict_proba(tuple(value[validate] for value in inputs)),
            "test": model.predict_proba(tuple(value[test] for value in inputs)),
        }
        rows, table = collect_predictions(dataset, labels, (name, "pooled"), probabilities, validate, test)
        files.extend(rows)
        metrics.extend(table)
        forecasts[name] = probabilities["test"]
        if name == ORDERED:
            save_trace(args.results, dataset, inputs, model, trace_moves)
        args.results.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            args.results / ("sequence_ordered.npz" if name == ORDERED else "sequence_shuffled.npz"),
            **model.parameters, **{f"static_{key}": value for key, value in vars(static_scaler).items()},
            **{f"history_{key}": value for key, value in vars(timing_scaler).items()},
        )
    all_predictions = pd.concat(files, ignore_index=True)
    save_pace_comparison(dataset, pace, all_predictions, args.results)
    compressed_writer(args.results / "sequence_predictions.csv.gz",
                      lambda stream: all_predictions.to_csv(stream, index=False))
    pd.DataFrame(metrics).to_csv(args.results / "sequence_metrics.csv", index=False)
    pd.DataFrame(learning_curves).to_csv(args.results / "sequence_history.csv", index=False)
    test_comparisons(dataset, forecasts, args.results).to_csv(args.results / "sequence_comparison.csv", index=False)
    write_json(args.results / "sequence_run.json", {
        "pgn_sha256": sha256(SOURCE), "positions_sha256": sha256(args.positions),
        "recent_half_moves": HISTORY, "feature_names": MOVE_FEATURES, "tabular_features": TABULAR_NAMES,
        "history_timing_fields_observed": dict(zip(TIMING, map(int, timing_known))),
        "half_move_inputs": int(mask.sum()), "width_candidates": WIDTHS, "seed": SEED,
        "training": {"learning_rate": LEARNING_RATE, "weight_decay": WEIGHT_DECAY, "batch": BATCH,
                     "epoch_limit": EPOCHS, "patience": PATIENCE},
        "control": "Same learned width and inputs as ordered model with a fixed seeded permutation within each row",
        "selected": selected,
    })
    print(pd.DataFrame(metrics).to_string(index=False))


if __name__ == "__main__":
    main()
