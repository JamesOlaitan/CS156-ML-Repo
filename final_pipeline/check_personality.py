"""Exploratory checks of the player's own descriptions on older games only."""

import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import chess

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "pipeline_2/data/processed/positions.csv.gz"


def exposed_targets(board, move):
    """Squares whose attacked occupant loses its only geometric defender."""
    side = board.turn
    if board.is_castling(move):
        return set()  # Castling changes the locations of two pieces.
    targets = {
        sq for sq in board.attacks(move.from_square)
        if board.color_at(sq) == side and board.piece_type_at(sq) != chess.KING
        and board.is_attacked_by(not side, sq)
        and len(board.attackers(side, sq)) == 1
    }
    if not targets:
        return set()
    after = board.copy(stack=False)
    after.push(move)
    return {reply.to_square for reply in after.generate_legal_captures()
            if reply.to_square in targets and not after.is_attacked_by(side, reply.to_square)}


def measure(filtered=False):
    reserved = set(json.loads((HERE / "ghost/split_audit.json").read_text())["reserved_ids_found"]) if filtered else set()
    bullet = defaultdict(list)
    strata = defaultdict(lambda: ([], []))
    rapid = defaultdict(list)
    examples = []
    with gzip.open(DATA, "rt", encoding="utf8") as stream:
        for r in csv.DictReader(stream):
            if r["split"] != "train" or r["game_id"] in reserved:
                continue
            own = float(r["pre_clock_seconds"])
            opp = float(r["opponent_pre_clock_seconds"])
            if r["format"] == "bullet":
                if (r["base_seconds"], r["increment_seconds"]) != ("60", "0"):
                    continue
                board = chess.Board(r["fen"])
                legal = int(r["legal_moves"])
                checks = sum(board.gives_check(m) for m in board.legal_moves)
                if not 0 < checks < legal:
                    continue
                case = (r["game_id"], int(r["played_gives_check"]), checks / legal,
                        int(r["fullmove_number"]))
                bullet["behind" if own < opp else "level_or_ahead"].append(case)
                bullet["opponent_low" if opp <= 10 else "opponent_above_10"].append(case)
                clocks = ("own_low" if own <= 10 else "own_above_10",
                          "opp_low" if opp <= 10 else "opp_above_10")
                bullet["_".join(clocks)].append(case)
                # Group on own clock, phase and opportunities to check.
                key = (int(own // 5), (board.fullmove_number - 1) // 5, checks, legal // 10)
                strata[key][int(opp <= 10)].append(case)
            elif r["format"] == "rapid" and own > 60 and r["thinking_time_seconds"]:
                elapsed = float(r["thinking_time_seconds"])
                if elapsed < 0:
                    continue
                board = chess.Board(r["fen"])
                targets = exposed_targets(board, board.parse_uci(r["move_uci"]))
                continuation = r["played_pv_uci"].split()
                target_hit = (len(continuation) >= 2 and continuation[0] == r["move_uci"]
                              and chess.Move.from_uci(continuation[1]).to_square in targets)
                costly = target_hit and r["substantial_mistake"] == "1"
                rapid["at_most_2s" if elapsed <= 2 else "over_2s"].append(
                    (r["game_id"], bool(targets), costly))
                if costly:
                    examples.append({"row": r["row_id"], "seconds": elapsed,
                                     "move": r["move_san"], "reply": continuation[1]})
    result = {"bullet": {}, "rapid": {}, "rapid_examples": examples}
    # Give the two clock groups the same distribution across overlapping strata.
    overlap = [pair for pair in strata.values() if all(pair)]
    weights = [min(map(len, pair)) for pair in overlap]
    result["clock_comparison"] = {"shared_strata": len(overlap)}
    if overlap:
        for idx, label in enumerate(("opponent_above_10", "opponent_low")):
            observed = [case for pair in overlap for case in pair[idx]]
            total = sum(w * mean(case[1] for case in pair[idx])
                        for pair, w in zip(overlap, weights))
            result["clock_comparison"][label] = {
                "opportunities": len(observed),
                "games": len({case[0] for case in observed}),
                "weighted_percent_chosen": round(100 * total / sum(weights), 1),
            }
    for name, rows in sorted(bullet.items()):
        games, played, share, number = zip(*rows)
        result["bullet"][name] = {
            "games": len(set(games)), "opportunities": len(rows),
            "checks": sum(played), "percent_chosen": round(100 * mean(played), 1),
            "mean_percent_legal_checks": round(100 * mean(share), 1),
            "mean_move_number": round(mean(number), 1),
        }
    for name, rows in sorted(rapid.items()):
        games, exposed, costly = zip(*rows)
        result["rapid"][name] = {
            "games": len(set(games)), "decisions": len(rows),
            "exposed": sum(exposed), "costly_with_capture": sum(costly),
        }
    return result


if __name__ == "__main__":
    result = measure()
    text = json.dumps(result, indent=2)
    (HERE / "personality_screen.json").write_text(text + "\n")
    print(text)
