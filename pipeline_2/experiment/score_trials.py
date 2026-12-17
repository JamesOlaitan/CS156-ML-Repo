"""Score a complete response log against a frozen paired assignment."""
import argparse
import itertools
import json
from collections import Counter
from pathlib import Path

import chess
import chess.engine
import numpy as np

HERE = Path(__file__).resolve().parent


def score_move(engine, board, move, nodes):
    def expected(result):
        wdl = result["wdl"].pov(board.turn)
        return (wdl.wins + wdl.draws / 2) / wdl.total()

    unrestricted = engine.analyse(board, chess.engine.Limit(nodes=nodes), game=object())
    best = unrestricted["pv"][0]
    initial = expected(unrestricted)
    played = initial
    if move != best:
        restricted = engine.analyse(
            board, chess.engine.Limit(nodes=nodes), root_moves=[move], game=object()
        )
        played = expected(restricted)
    return best.uci(), initial, played, max(0.0, initial - played)


def evaluate(engine, protocol, log, nodes):
    if log["protocol"] != protocol["protocol"]:
        raise ValueError("Response log does not match the assignment")
    trials, responses = protocol["trials"], log["responses"]
    if [r["id"] for r in responses] != [t["id"] for t in trials]:
        raise ValueError("Expected exactly one response per trial, in assigned order")
    scored = []
    for trial, response in zip(trials, responses):
        seconds = trial["seconds"]
        elapsed = response["elapsed_ms"]
        status = response["status"]
        if (response["deadline_s"] != seconds or not 0 <= elapsed <= seconds * 1000
                or status not in ("move", "skip", "interrupted", "timeout")
                or (status == "timeout" and elapsed != seconds * 1000)):
            raise ValueError(f"Invalid logged trial {trial['id']}")
        board = chess.Board(trial["fen"])
        uci = response["uci"]
        answered = status == "move"
        move = chess.Move.from_uci(uci) if answered and uci else None
        if (answered and (move is None or move not in board.legal_moves)) or (not answered and uci):
            raise ValueError(f"Inconsistent response {trial['id']}")
        correct = bool(move and uci == trial["solution"])
        if move and not correct:
            position = board.copy(stack=False)
            position.push(move)
            correct = position.is_checkmate()
        result = dict(trial, **response, correct=int(correct), quality_by_deadline=0.0,
                      engine_best=None, best_score=None, selected_score=None, loss=None)
        if move:
            best, initial, played, loss = score_move(engine, board, move, nodes)
            result.update(engine_best=best, best_score=initial, selected_score=played,
                          loss=loss, quality_by_deadline=1 - loss)
        scored.append(result)
    return scored


def matched_statistics(scored, metric):
    pairs = {}
    for row in scored:
        pairs.setdefault(row["pair"], {})[row["seconds"]] = row
    differences = np.array([pair[20][metric] - pair[6][metric] for pair in pairs.values()])
    observed = float(differences.mean())
    # Swapping either member of each pair independently is the randomization actually used.
    null = np.asarray(list(itertools.product((-1.0, 1.0), repeat=len(differences))))
    permuted_means = (null * differences).mean(axis=1)
    p = np.mean(np.abs(permuted_means) >= abs(observed) - 1e-12)
    return {"pairs": len(differences), "mean_difference_long_minus_short": observed,
            "favors_long": int(np.count_nonzero(differences > 0)),
            "favors_short": int(np.count_nonzero(differences < 0)),
            "tied": int(np.count_nonzero(differences == 0)),
            "two_sided_sharp_null_p": float(p)}


def counts_by_theme(scored):
    summary = {}
    for row in scored:
        by_deadline = summary.setdefault(row["theme"], {})
        counts = by_deadline.setdefault(str(row["seconds"]), {"n": 0, "correct": 0, "timeouts": 0})
        counts["n"] += 1
        counts["correct"] += row["correct"]
        counts["timeouts"] += int(row["status"] == "timeout")
    return summary


def response_model(scored, target="correct", penalty=2.0):
    """Small-sample ridge logistic IRLS. Intercept is left unpenalized."""
    themes = sorted({row["theme"] for row in scored})
    contrast_themes = themes[1:]

    def encode(theme, seconds, rating):
        long = int(seconds == 20)
        flags = [int(theme == name) for name in contrast_themes]
        return [1, long, (rating - 1400) / 100, *flags, *(long * flag for flag in flags)]

    x = np.array([encode(r["theme"], r["seconds"], r["rating"]) for r in scored])
    y = np.array([r[target] for r in scored])
    beta = np.zeros(x.shape[1])
    ridge = np.diag([0, *([penalty] * (x.shape[1] - 1))])
    if len(set(y)) < 2:
        return {"status": "only_one_outcome_class"}

    def sigmoid(z):
        return 1 / (1 + np.exp(-np.clip(z, -35, 35)))

    for _ in range(30):
        probability = sigmoid(x @ beta)
        weight = probability * (1 - probability)
        update = np.linalg.solve(x.T @ (weight[:, None] * x) + ridge,
                                 x.T @ (y - probability) - ridge @ beta)
        beta += update
        if np.max(np.abs(update)) < 1e-8:
            break
    adjusted = {}
    for theme in themes:
        common_ratings = [r["rating"] for r in scored if r["theme"] == theme]
        adjusted[theme] = {str(s): float(sigmoid(np.array(
            [encode(theme, s, rating) for rating in common_ratings]
        ) @ beta).mean()) for s in (6, 20)}
    return {"status": "fit", "l2_penalty": penalty, "reference_theme": themes[0],
            "terms": ["intercept", "20_seconds", "rating_per_100", *contrast_themes,
                      *[f"20_seconds_x_{theme}" for theme in contrast_themes]],
            "coef": beta.tolist(), "common_rating_adjusted_accuracy": adjusted}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("responses", type=Path)
    parser.add_argument("--key", type=Path, default=HERE / "trial_key.json")
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--nodes", type=int, default=250_000)
    parser.add_argument("--output", type=Path, default=HERE.parent / "results" / "thinking_time.json")
    parser.add_argument("--details-output", type=Path, default=HERE.parent / ".cache" / "timed_trial_details.json")
    args = parser.parse_args()
    protocol = json.loads(args.key.read_text())
    responses = json.loads(args.responses.read_text())
    with chess.engine.SimpleEngine.popen_uci(str(args.engine.resolve())) as engine:
        engine.configure({"Threads": 1, "Hash": 64, "UCI_ShowWDL": True})
        scored = evaluate(engine, protocol, responses, args.nodes)
        name = engine.id["name"]
    by_deadline = {}
    for seconds in (6, 20):
        group = [r for r in scored if r["seconds"] == seconds]
        submitted = [r for r in group if r["status"] == "move"]
        by_deadline[str(seconds)] = {
            "n": len(group), "status_counts": dict(Counter(r["status"] for r in group)),
            "correct": sum(r["correct"] for r in group),
            "mean_quality_by_deadline": float(np.mean([r["quality_by_deadline"] for r in group])),
            "median_elapsed_seconds_on_submitted_moves": (
                float(np.median([r["elapsed_ms"] / 1000 for r in submitted])) if submitted else None
            ),
            "mean_engine_loss_on_submitted_moves": (
                float(np.mean([r["loss"] for r in submitted])) if submitted else None
            ),
        }
    report = {"protocol": protocol["protocol"], "engine": name, "nodes": args.nodes,
              "deadline": by_deadline, "correctness": matched_statistics(scored, "correct"),
              "quality": matched_statistics(scored, "quality_by_deadline"),
              "themes": counts_by_theme(scored), "response_model": response_model(scored)}
    args.details_output.parent.mkdir(parents=True, exist_ok=True)
    args.details_output.write_text(json.dumps(scored, indent=2) + "\n")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
