"""Verify the frozen dataset and re-search one test position per game."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
from datetime import datetime
import gzip
import hashlib
import json
from pathlib import Path
from statistics import median

from data_pipeline import (
    DEFAULT_ENGINE, FINAL, METADATA, MISTAKE_THRESHOLD, PILOT_URLS, PROCESSED,
    SOURCE, Labeler, build_candidates, cell_of, chess, load_pilot_urls, restore_games,
    sha256, write_json,
)

AUDIT = PROCESSED / "engine_audit.json"
TACTICAL_AUDIT = PROCESSED / "tactical_engine_audit.json"
AUDIT_NODES = 250_000


def load_positions():
    with gzip.open(FINAL, "rt", encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def incremental_legal_pv(board, line):
    current = board.copy(stack=False)
    for uci in line.split():
        move = chess.Move.from_uci(uci)
        assert move in current.legal_moves, (board.fen(), line, uci)
        current.push(move)


def expect_from_wdl(value):
    wins, draws, losses = map(int, value.split())
    assert min(wins, draws, losses) >= 0 and wins + draws + losses == 1000
    return 2 * wins + draws


def verify_dataset(rows, candidates, metadata, earlier_pilot):
    by_id = {candidate.row["row_id"]: candidate for candidate in candidates}
    assert len(by_id) == len(rows) == metadata["positions"]
    assert sha256(FINAL) == metadata["positions_sha256"]
    assert sha256(SOURCE) == metadata["selected_games_sha256"]
    time_by_split = defaultdict(list)
    game_splits = defaultdict(set)
    positions_per_game = Counter()
    for row in rows:
        candidate = by_id.pop(row["row_id"])
        assert row["format"] in ("bullet", "rapid")
        end = int(row["end_time"])
        assert row["split"] == cell_of(end)
        time_by_split[row["split"]].append(end)
        game_splits[row["game_id"]].add(row["split"])
        positions_per_game[row["game_id"]] += 1
        if row["split"] == "test" and earlier_pilot:
            assert row["game_url"] not in earlier_pilot

        board = chess.Board(row["fen"])
        assert board.turn == (row["player_color"] == "white")
        move = chess.Move.from_uci(row["move_uci"])
        assert move in board.legal_moves and board.san(move) == row["move_san"]
        assert board.ply() == int(row["ply"])
        assert board.legal_moves.count() == int(row["legal_moves"]) >= 2
        assert board.fen() == candidate.board.fen()
        assert move == candidate.move
        assert row["played_pv_uci"].split()[0] == move.uci()
        assert row["best_pv_uci"].split()[0] == row["best_move_uci"]
        incremental_legal_pv(board, row["played_pv_uci"])
        incremental_legal_pv(board, row["best_pv_uci"])
        board.push(move)
        assert board.fen() == row["post_fen"]
        own_clock = row["pre_clock_seconds"]
        for field in ("pre_clock_seconds", "opponent_pre_clock_seconds", "post_clock_seconds"):
            from_pgn = candidate.row[field]
            assert row[field] == (str(from_pgn) if from_pgn is not None else "")
        if own_clock and row["post_clock_seconds"]:
            delta = float(own_clock) + float(row["increment_seconds"]) - float(row["post_clock_seconds"])
            assert abs(delta - float(row["thinking_time_seconds"])) < 0.001

        best = expect_from_wdl(row["best_wdl"])
        played = expect_from_wdl(row["played_wdl"])
        assert best / 2000 == float(row["best_expected_score"])
        assert played / 2000 == float(row["played_expected_score"])
        delta = max(0, best - played) / 2000
        assert delta == float(row["expected_score_loss"])
        assert int(row["substantial_mistake"]) == (delta >= MISTAKE_THRESHOLD)

    assert not by_id
    assert len(game_splits) == metadata["games"]
    assert all(len(splits) == 1 for splits in game_splits.values())
    assert max(positions_per_game.values()) <= metadata["position_sampling"]["maximum_personal_turns_per_game"]
    assert max(time_by_split["train"]) < min(time_by_split["validation"])
    assert max(time_by_split["validation"]) < min(time_by_split["test"])


def verify_prior_ratings(games):
    for game in games:
        for side in ("player", "opponent"):
            rating = game[f"{side}_elo"]
            source_game = game[f"{side}_elo_source_game"]
            end = game[f"{side}_elo_source_end_utc"]
            if rating is None:
                assert source_game is None and end is None
            else:
                assert source_game and source_game != game["url"]
                assert datetime.fromisoformat(end).timestamp() < game["start_time"]


def one_test_position_per_game(candidates):
    # The row identifier is established before labeling. The hash picks a stable
    # turn per game without preferring difficult, successful, or early moves.
    per_game = defaultdict(list)
    for candidate in candidates:
        if candidate.row["split"] == "test":
            per_game[candidate.row["game_id"]].append(candidate)
    return [
        min(positions, key=lambda pos: hashlib.sha256(f"156:{pos.row['row_id']}".encode()).digest())
        for positions in per_game.values()
    ]


def summarize_audit(rows, deeper_rows):
    old_by_id = {row["row_id"]: row for row in rows}
    records = []
    for deep in deeper_rows:
        shallow = old_by_id[deep["row_id"]]
        records.append({
            "row_id": deep["row_id"],
            "format": shallow["format"],
            "loss_reference": float(shallow["expected_score_loss"]),
            "loss_deep": deep["expected_score_loss"],
            "label_reference": int(shallow["substantial_mistake"]),
            "label_deep": deep["substantial_mistake"],
            "best_reference": shallow["best_move_uci"],
            "best_deep": deep["best_move_uci"],
        })
    cells = {}
    for fmt in ("bullet", "rapid"):
        group = [record for record in records if record["format"] == fmt]
        cells[fmt] = {
            "games": len(group),
            "num_labels_agree": sum(r["label_deep"] == r["label_reference"] for r in group),
            "num_best_moves_agree": sum(r["best_deep"] == r["best_reference"] for r in group),
            "mistakes_at_reference_budget": sum(r["label_reference"] for r in group),
            "mistakes_at_deep_budget": sum(r["label_deep"] for r in group),
            "median_absolute_loss_difference": median(abs(r["loss_deep"] - r["loss_reference"]) for r in group),
        }
    sensitivity = {}
    for fmt in ("bullet", "rapid"):
        group = [row for row in rows if row["format"] == fmt and row["split"] == "test"]
        sensitivity[fmt] = {
            "positions": len(group),
            "counts_above_threshold": {
                str(threshold): sum(float(row["expected_score_loss"]) >= threshold for row in group)
                for threshold in (0.05, 0.10, 0.15, 0.20)
            },
        }
    return cells, sensitivity, records


def audit_tactical_subset(rows, candidates, labeler, metadata):
    from coach_analysis import TACTICS, tactical_flags

    flags_by_id = {}
    eligible = []
    for candidate in candidates:
        row = candidate.row
        if row["split"] != "test":
            continue
        flags = tactical_flags(row["fen"])
        active = [name for name in TACTICS if flags[name]]
        if active:
            flags_by_id[row["row_id"]] = active
            eligible.append(candidate)

    chosen = one_test_position_per_game(eligible)
    print(f"Tactical audit selects {len(chosen)} turns from {len(eligible)} flagged test turns.",
          flush=True)
    cells, _, records = summarize_audit(rows, labeler.run(chosen))
    ordinary_ids = {r.row["row_id"] for r in one_test_position_per_game(candidates)}
    for record in records:
        record["pre_move_tactical_flags"] = flags_by_id[record["row_id"]]
    for fmt, cell in cells.items():
        group = [r for r in records if r["format"] == fmt]
        cell["eligible_test_turns"] = sum(r.row["format"] == fmt for r in eligible)
        cell["overlap_with_unrestricted_audit"] = sum(r["row_id"] in ordinary_ids for r in group)
        cell["label_transitions"] = dict(sorted(Counter(
            f"{r['label_reference']} to {r['label_deep']}" for r in group
        ).items()))
        cell["selected_flag_counts"] = dict(Counter(
            flag for r in group for flag in r["pre_move_tactical_flags"]
        ))

    audit = {
        "sample": "One salted row-ID hash selection per held-out game with a pre-move tactical warning",
        "selection_rule": "Include a candidate if any weakness-map flag is true for the pre-move board",
        "flag_descriptions": TACTICS,
        "reference_nodes": metadata["engine"]["nodes_per_root_search"],
        "audit_nodes": labeler.nodes,
        "cells": cells,
        "selected_positions": records,
    }
    write_json(TACTICAL_AUDIT, audit)
    print(json.dumps({key: value for key, value in audit.items() if key != "selected_positions"}, indent=2))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--engine", default=DEFAULT_ENGINE, type=Path)
    parser.add_argument("--nodes", default=AUDIT_NODES, type=int)
    parser.add_argument("--workers", default=4, type=int)
    parser.add_argument("--pilot", type=Path, default=PILOT_URLS)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify-only", action="store_true")
    mode.add_argument("--tactical", action="store_true", help="Re-search the flagged tactical subset")
    args = parser.parse_args()

    rows = load_positions()
    games, source_metadata = restore_games()
    candidates = build_candidates(games, source_metadata)
    metadata = json.loads(METADATA.read_text())
    pilot = load_pilot_urls(args.pilot)
    assert len(pilot) == metadata["prior_pilot_manifest_games"]
    verify_prior_ratings(games)
    verify_dataset(rows, candidates, metadata, pilot)
    print(f"Verified {len(rows):,} legal move and label records across {metadata['games']:,} games.",
          flush=True)
    if args.verify_only:
        return
    labeler = Labeler(args.engine, args.nodes, args.workers)
    if args.tactical:
        audit_tactical_subset(rows, candidates, labeler, metadata)
        return
    deep = labeler.run(one_test_position_per_game(candidates))
    cells, sensitivity, records = summarize_audit(rows, deep)
    audit = {
        "sample": "One held-out position per game selected by salted row-ID hash before using labels",
        "reference_nodes": metadata["engine"]["nodes_per_root_search"],
        "audit_nodes": args.nodes,
        "cells": cells,
        "threshold_sensitivity": sensitivity,
        "selected_positions": records,
    }
    write_json(AUDIT, audit)
    print(json.dumps({key: value for key, value in audit.items() if key != "selected_positions"}, indent=2))


if __name__ == "__main__":
    main()
