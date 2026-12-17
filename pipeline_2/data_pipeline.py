"""Reconstruct personal Chess.com positions and label them with full Stockfish.

Run from the repo root with python-chess installed. The checked-in PGN subset
can be used directly so that reproducing a fixed dataset never depends on a
live account or on fresh API responses.
"""

from argparse import ArgumentParser
from bisect import bisect_left
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import csv
import gzip
import hashlib
import io
import json
import os
import re
import sqlite3
import shutil
import threading

import chess
import chess.engine
import chess.pgn

ROOT = Path(__file__).resolve().parent


USERNAME = "olaitanjames"
FORMATS = ("bullet", "rapid")
SPLITS = ("train", "validation", "test")
UTC = timezone.utc
TRAIN_END = int(datetime(2026, 8, 1, tzinfo=UTC).timestamp())
TEST_START = int(datetime(2026, 11, 19, tzinfo=UTC).timestamp())
FIRST_MOVE, LAST_MOVE = 6, 45
POSITIONS_PER_GAME = 12
MISTAKE_THRESHOLD = 0.10
ENGINE_THREADS = 1
ENGINE_HASH_MIB = 32
DEFAULT_NODES = 25_000
DEFAULT_ENGINE = Path(os.environ.get("STOCKFISH_EXECUTABLE") or shutil.which("stockfish") or "stockfish")
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
SOURCE = RAW / "selected_games.jsonl.gz"
SELECTION = RAW / "selection.json"
PILOT_URLS = RAW / "prior_pilot_game_urls.json"
FEATURES_ONLY = PROCESSED / "positions_unlabeled.csv.gz"
FINAL = PROCESSED / "positions.csv.gz"
METADATA = PROCESSED / "metadata.json"
CACHE = ROOT / ".cache" / "engine.sqlite3"
NOVEMBER_REFRESH = CACHE.parent / "archive_2026_11.json"

TIME_CONTROL = re.compile(r"([1-9][0-9]*)(?:\+([0-9]+))?\Z")
UTC_START = re.compile(r'^\[UTCDate "([0-9.]+)"\]\s*^\[UTCTime "([0-9:]+)"\]', re.M)

AUDIT_COLUMNS = (
    "row_id", "game_id", "game_url", "game_start_utc", "game_end_utc", "end_time",
    "format", "split", "player_color", "player_elo", "opponent_elo",
    "player_elo_source_game", "opponent_elo_source_game", "fullmove_number", "ply",
    "base_seconds", "increment_seconds", "pre_clock_seconds",
    "opponent_pre_clock_seconds", "pre_clock_available", "opponent_pre_clock_available",
    "fen", "legal_moves", "in_check", "move_uci", "move_san", "post_fen",
    "post_clock_seconds", "thinking_time_seconds", "played_capture", "played_gives_check",
)
ENGINE_COLUMNS = (
    "best_move_uci", "best_move_san", "best_expected_score", "played_expected_score",
    "best_wdl", "played_wdl", "best_cp", "played_cp", "best_mate", "played_mate",
    "best_pv_uci", "played_pv_uci", "best_depth", "played_depth",
    "best_nodes", "played_nodes", "expected_score_loss", "substantial_mistake",
)
FROZEN_PGN_FIELDS = (
    "url", "pgn", "time_class", "time_control", "end_time", "start_time", "player_side",
    "split", "player_elo", "opponent_elo", "player_elo_source_game",
    "opponent_elo_source_game", "player_elo_source_end_utc", "opponent_elo_source_end_utc",
)


@dataclass(frozen=True)
class Candidate:
    row: dict
    board: chess.Board
    move: chess.Move
    cache_key: str


def iso_utc(timestamp):
    return datetime.fromtimestamp(timestamp, UTC).isoformat() if timestamp else ""


def load_json(path):
    return json.loads(path.read_text())


def load_pilot_urls(path):
    return {entry["game_url"] if isinstance(entry, dict) else entry for entry in load_json(path)}


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def compressed_writer(path, callback):
    """Emit deterministic gzip headers and replace only once fully written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as base:
        with gzip.GzipFile(filename="", fileobj=base, mode="wb", mtime=0) as compressed:
            with io.TextIOWrapper(compressed, encoding="utf-8", newline="") as stream:
                callback(stream)
    temporary.replace(path)


def evenly_spaced(items, cap):
    """Keep the endpoints and spread the other picks over the ordered list."""
    if cap is None or len(items) <= cap:
        return items
    if cap == 1:
        return [items[len(items) // 2]]
    denominator = cap - 1
    return [
        items[(index * (len(items) - 1) + denominator // 2) // denominator]
        for index in range(cap)
    ]


def start_of_game(pgn):
    match = UTC_START.search(pgn)
    if not match:
        return None
    try:
        start = datetime.strptime(" ".join(match.groups()), "%Y.%m.%d %H:%M:%S")
    except ValueError:
        return None
    return int(start.replace(tzinfo=UTC).timestamp())


def cell_of(end):
    if end < TRAIN_END:
        return "train"
    if end < TEST_START:
        return "validation"
    return "test"


def side_of(game, username):
    sides = [
        color for color in ("white", "black")
        if game.get(color, {}).get("username", "").casefold() == username.casefold()
    ]
    return sides[0] if len(sides) == 1 else None


def add_prior_ratings(eligible):
    # Chess.com's ratings in these archives update with the current result.
    # A previous completed game, with end < current start, avoids future ratings.
    history = defaultdict(list)
    for game in eligible:
        for side in ("white", "black"):
            player = game[side]
            rating = player.get("rating")
            if isinstance(rating, int) and rating > 0:
                key = (game["time_class"], player["username"].casefold())
                history[key].append((game["end_time"], rating, game["url"]))

    for game in eligible:
        start = start_of_game(game["pgn"])
        game["start_time"] = start
        player_side = game["player_side"]
        player = game[player_side]["username"].casefold()
        other_side = "black" if player_side == "white" else "white"
        opponent = game[other_side]["username"].casefold()
        for label, username in (("player", player), ("opponent", opponent)):
            ratings = history[(game["time_class"], username)]
            count = bisect_left(ratings, start, key=lambda entry: entry[0]) if start else 0
            game[label + "_elo"] = ratings[count - 1][1] if count else None
            game[label + "_elo_source_game"] = ratings[count - 1][2] if count else None
            game[label + "_elo_source_end_utc"] = iso_utc(ratings[count - 1][0]) if count else None


def select_games(archive_dir, refresh, pilot, username):
    # A refresh month replaces the dated snapshot of the same month when matched
    # by game URL. This keeps old games available even if the refresh omits one.
    archive_paths = sorted(archive_dir.glob("20??_??.json"))
    if refresh and refresh.exists():
        archive_paths.append(refresh)
    if not archive_paths:
        raise ValueError(f"No monthly archive snapshots in {archive_dir}")

    raw_games = {}
    format_counts = Counter()
    archive_manifest = []
    for path in archive_paths:
        games = load_json(path)["games"]
        archive_manifest.append({
            "filename": path.name, "games": len(games), "sha256": sha256(path),
        })
        raw_games.update((game["url"], game) for game in games)
    chronology = sorted(raw_games.values(), key=lambda game: (game["end_time"], game["url"]))
    earlier_pilot_urls = load_pilot_urls(pilot)
    eligibility_exclusions = Counter()
    eligible = []
    for game in chronology:
        format_counts[game.get("time_class", "missing")] += 1
        if game.get("time_class") not in FORMATS:
            eligibility_exclusions["non_bullet_or_rapid"] += 1
            continue
        if game.get("rules") != "chess":
            eligibility_exclusions["nonstandard_rules"] += 1
            continue
        if not game.get("rated"):
            eligibility_exclusions["unrated"] += 1
            continue
        if not isinstance(game.get("pgn"), str) or not game["pgn"].strip():
            eligibility_exclusions["missing_pgn"] += 1
            continue
        color = side_of(game, username)
        if color is None:
            eligibility_exclusions["player_not_unique"] += 1
            continue
        if not TIME_CONTROL.fullmatch(game["time_control"]):
            eligibility_exclusions["unsupported_time_control"] += 1
            continue
        game["player_side"] = color
        game["split"] = cell_of(game["end_time"])
        eligible.append(game)

    add_prior_ratings(eligible)
    pools = defaultdict(list)
    earlier_pilot_excluded = Counter()
    for game in eligible:
        if game["split"] == "test" and game["url"] in earlier_pilot_urls:
            earlier_pilot_excluded[game["time_class"]] += 1
            continue
        pools[(game["split"], game["time_class"])].append(game)

    selected = []
    cells = {}
    for split in SPLITS:
        for fmt in FORMATS:
            pool = pools[(split, fmt)]
            cells[f"{split}_{fmt}"] = {
                "eligible_games_after_pilot_exclusion": len(pool),
                "game_cap": None,
                "games_selected_for_replay": len(pool),
                "first_selected_game_end_utc": iso_utc(pool[0]["end_time"]) if pool else None,
                "last_selected_game_end_utc": iso_utc(pool[-1]["end_time"]) if pool else None,
            }
            selected.extend(pool)
    selected.sort(key=lambda game: (game["end_time"], game["url"]))
    metadata = {
        "username": username,
        "archive_api_index": f"https://api.chess.com/pub/player/{username}/games/archives",
        "archive_api_docs": "https://www.chess.com/news/view/published-data-api",
        "archive_manifest": archive_manifest,
        "raw_deduplicated_games": len(chronology),
        "raw_games_by_format": dict(format_counts),
        "eligibility_exclusions_by_reason": dict(eligibility_exclusions),
        "last_raw_game_end_utc": iso_utc(chronology[-1]["end_time"]),
        "training_end_utc_exclusive": iso_utc(TRAIN_END),
        "test_start_utc_inclusive": iso_utc(TEST_START),
        "earlier_pilot_games_excluded_from_test": dict(earlier_pilot_excluded),
        "prior_pilot_manifest_games": len(earlier_pilot_urls),
        "prior_pilot_manifest_sha256": sha256(pilot),
        "cells": cells,
    }
    # Retain the selected games' original PGN and metadata for independent replay.
    def write_games(stream):
        for game in selected:
            replay_record = {field: game[field] for field in FROZEN_PGN_FIELDS}
            stream.write(json.dumps(replay_record, separators=(",", ":")) + "\n")
    compressed_writer(SOURCE, write_games)
    write_json(SELECTION, metadata)
    return selected, metadata


def restore_games():
    with gzip.open(SOURCE, "rt", encoding="utf-8") as stream:
        selected = [json.loads(line) for line in stream]
    return selected, load_json(SELECTION)


def position_rows(archive_game, counts):
    parsed = chess.pgn.read_game(io.StringIO(archive_game["pgn"]))
    if parsed is None or parsed.errors:
        counts["pgn_parse_error"] += 1
        return []
    board = parsed.board()
    if not board.is_valid() or board.chess960:
        counts["invalid_initial_position"] += 1
        return []

    base_text, increment_text = TIME_CONTROL.fullmatch(archive_game["time_control"]).groups()
    base = int(base_text)
    increment = int(increment_text or 0)
    # The first untouched clock starts at base. Later a missing annotation makes
    # that player's next pre-move clock missing. Never reuse an older clock.
    clocks = {chess.WHITE: float(base), chess.BLACK: float(base)}
    player = archive_game["player_side"] == "white"
    game_id = archive_game["url"].rstrip("/").rsplit("/", 1)[-1]
    own_rows = []
    own_turns_in_window = 0
    for node in parsed.mainline():
        mover = board.turn
        move = node.move
        post_clock = node.clock()
        pre_clock = clocks[mover]
        opponent_clock = clocks[not mover]
        if mover == player:
            counts["all_personal_turns_in_replayed_games"] += 1
            move_number = board.fullmove_number
            if FIRST_MOVE <= move_number <= LAST_MOVE:
                own_turns_in_window += 1
                legal_count = board.legal_moves.count()
                if legal_count <= 1:
                    counts["forced_personal_turns_in_move_window"] += 1
                else:
                    think_time = (
                        pre_clock + increment - post_clock
                        if pre_clock is not None and post_clock is not None else None
                    )
                    # Preserve the full legal move history. Repetition depends on it.
                    pre_board = board.copy()
                    played_san = board.san(move)
                    played_capture = int(board.is_capture(move))
                    board.push(move)
                    post_fen = board.fen()
                    played_check = int(board.is_check())
                    board.pop()
                    row = {
                        "row_id": f"{game_id}:{board.ply()}",
                        "game_id": game_id,
                        "game_url": archive_game["url"],
                        "game_start_utc": iso_utc(archive_game["start_time"]),
                        "game_end_utc": iso_utc(archive_game["end_time"]),
                        "end_time": archive_game["end_time"],
                        "format": archive_game["time_class"],
                        "split": archive_game["split"],
                        "player_color": archive_game["player_side"],
                        "player_elo": archive_game["player_elo"],
                        "opponent_elo": archive_game["opponent_elo"],
                        "player_elo_source_game": archive_game["player_elo_source_game"],
                        "opponent_elo_source_game": archive_game["opponent_elo_source_game"],
                        "fullmove_number": move_number,
                        "ply": board.ply(),
                        "base_seconds": base,
                        "increment_seconds": increment,
                        "pre_clock_seconds": pre_clock,
                        "opponent_pre_clock_seconds": opponent_clock,
                        "pre_clock_available": int(pre_clock is not None),
                        "opponent_pre_clock_available": int(opponent_clock is not None),
                        "fen": board.fen(),
                        "legal_moves": legal_count,
                        "in_check": int(board.is_check()),
                        "move_uci": move.uci(),
                        "move_san": played_san,
                        "post_fen": post_fen,
                        "post_clock_seconds": post_clock,
                        "thinking_time_seconds": (
                            round(think_time, 3) if think_time is not None else None
                        ),
                        "played_capture": played_capture,
                        "played_gives_check": played_check,
                    }
                    starting_fen = board.root().fen()
                    history = " ".join(half_move.uci() for half_move in board.move_stack)
                    cache_key = f"{starting_fen}|{history}|{move.uci()}"
                    own_rows.append(Candidate(row, pre_board, move, cache_key))
            else:
                counts["personal_turns_outside_move_window"] += 1
        board.push(move)
        clocks[mover] = post_clock

    counts["eligible_personal_turns"] += len(own_rows)
    if not own_rows:
        counts["games_without_eligible_personal_turns"] += 1
        reason = "games_forced_turns_only" if own_turns_in_window else "games_without_player_turn_in_window"
        counts[reason] += 1
    sampled = evenly_spaced(own_rows, POSITIONS_PER_GAME)
    counts["eligible_personal_turns_not_sampled_due_to_cap"] += len(own_rows) - len(sampled)
    return sampled


def build_candidates(games, metadata):
    rows = []
    replay_counts = defaultdict(Counter)
    for game in games:
        cell = f"{game['split']}_{game['time_class']}"
        game_rows = position_rows(game, replay_counts[cell])
        if game_rows:
            replay_counts[cell]["games_retained"] += 1
            rows.extend(game_rows)
    if len({candidate.row["row_id"] for candidate in rows}) != len(rows):
        raise ValueError("Duplicated row identifiers")
    for cell, values in metadata["cells"].items():
        values.update(dict(replay_counts[cell]))
    metadata["position_sampling"] = {
        "inclusive_fullmove_window": [FIRST_MOVE, LAST_MOVE],
        "excluded_legal_move_counts": [0, 1],
        "maximum_personal_turns_per_game": POSITIONS_PER_GAME,
        "order": "Evenly spaced across ordered eligible turns in each game",
    }
    metadata["time_fields"] = {
        "pre_clock_seconds": "Last post-move annotation by the same player, or base at first turn",
        "opponent_pre_clock_seconds": "Last post-move annotation by the opponent, or base before their first turn",
        "thinking_time_seconds": "Pre clock plus increment minus current post clock; audit only",
    }
    return rows


def export_csv(path, rows, names):
    def write_rows(stream):
        writer = csv.DictWriter(stream, fieldnames=names, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    compressed_writer(path, write_rows)


def start_engine(engine_path):
    engine = chess.engine.SimpleEngine.popen_uci(str(engine_path))
    try:
        engine.configure({
            "Threads": ENGINE_THREADS,
            "Hash": ENGINE_HASH_MIB,
            "Skill Level": 20,
            "UCI_LimitStrength": False,
            "UCI_ShowWDL": True,
        })
        if not engine.id.get("name", "").startswith("Stockfish") or "EvalFile" not in engine.options:
            raise ValueError("Expected full native Stockfish with UCI WDL and embedded NNUE")
    except Exception:
        engine.close()
        raise
    return engine


class Labeler:
    """Reuse one independent UCI process per worker and write cache centrally."""

    def __init__(self, engine_path, nodes, workers):
        self.path = engine_path
        self.nodes = nodes
        self.workers = workers
        self.local = threading.local()
        self.engine_identity = {}
        self.engines = []

    def get_engine(self):
        if not hasattr(self.local, "engine"):
            engine = start_engine(self.path)
            self.engines.append(engine)
            self.local.engine = engine
        return self.local.engine

    def analysis(self, board, forced_move=None):
        # A unique game identifier issues ucinewgame, so the two candidates
        # cannot inherit the other search's transposition table.
        engine = self.get_engine()
        result = engine.analyse(
            board,
            chess.engine.Limit(nodes=self.nodes),
            root_moves=[forced_move] if forced_move is not None else None,
            game=object(),
            info=chess.engine.INFO_BASIC | chess.engine.INFO_PV | chess.engine.INFO_SCORE,
        )
        pov = board.turn
        wdl = result["wdl"].pov(pov)
        score = result["score"].pov(pov)
        line = result["pv"]
        return {
            "wdl": f"{wdl.wins} {wdl.draws} {wdl.losses}",
            "wdl_numerator": 2 * wdl.wins + wdl.draws,
            "cp": score.score(),
            "mate": score.mate(),
            "pv_uci": " ".join(move.uci() for move in line),
            "depth": result["depth"],
            "nodes": result["nodes"],
            "first_move_uci": line[0].uci(),
        }

    def label(self, candidate):
        best = self.analysis(candidate.board)
        if best["first_move_uci"] == candidate.move.uci():
            played = best
        else:
            played = self.analysis(candidate.board, forced_move=candidate.move)
        if played["first_move_uci"] != candidate.move.uci():
            raise ValueError(f"Stockfish did not honor forced move on {candidate.row['row_id']}")

        # Scores are compared at the same board and resulting POV. Integer
        # thousandths from WDL avoid rounding a loss across the label boundary.
        loss_numerator = max(0, best["wdl_numerator"] - played["wdl_numerator"])
        move_uci = best["first_move_uci"]
        result = {
            "best_move_uci": move_uci,
            "best_move_san": candidate.board.san(chess.Move.from_uci(move_uci)),
            "best_expected_score": best["wdl_numerator"] / 2000,
            "played_expected_score": played["wdl_numerator"] / 2000,
            "expected_score_loss": loss_numerator / 2000,
            "substantial_mistake": int(loss_numerator >= round(MISTAKE_THRESHOLD * 2000)),
        }
        for role, values in (("best", best), ("played", played)):
            for key in ("wdl", "cp", "mate", "pv_uci", "depth", "nodes"):
                result[f"{role}_{key}"] = values[key]
        return result

    def run(self, candidates):
        with ExitStack() as stack:
            stack.callback(self.close)
            probe = self.get_engine()
            self.engine_identity = {
                **probe.id,
                "sha256": sha256(self.path),
                "bytes": self.path.stat().st_size,
                "network": probe.options["EvalFile"].default,
                "release": "https://github.com/official-stockfish/Stockfish/releases/tag/sf_19",
            }
            signature = (
                f"native-wdl-v1:{self.engine_identity['sha256']}:{self.nodes}:"
                f"{ENGINE_THREADS}:{ENGINE_HASH_MIB}:{MISTAKE_THRESHOLD}"
            )
            CACHE.parent.mkdir(parents=True, exist_ok=True)
            cache = sqlite3.connect(CACHE)
            stack.callback(cache.close)
            cache.execute("CREATE TABLE IF NOT EXISTS labels (key TEXT PRIMARY KEY, data TEXT)")
            seen_keys = {
                key: json.loads(data) for key, data in cache.execute(
                    "SELECT key, data FROM labels WHERE key LIKE ?", (signature + ":%",)
                )
            }
            missing = {
                signature + ":" + candidate.cache_key: candidate
                for candidate in candidates if signature + ":" + candidate.cache_key not in seen_keys
            }
            print(f"Evaluating {len(missing):,} unique histories with {self.workers} UCI workers"
                  f" at {self.nodes:,} nodes per search.", flush=True)

            with ThreadPoolExecutor(max_workers=self.workers) as pool:
                evaluations = pool.map(self.label, missing.values())
                for count, (key, data) in enumerate(zip(missing, evaluations), 1):
                    cache.execute("INSERT OR REPLACE INTO labels VALUES (?, ?)", (key, json.dumps(data)))
                    seen_keys[key] = data
                    if count % 100 == 0:
                        cache.commit()
                    if count % 500 == 0 or count == len(missing):
                        print(f"  {count:,}/{len(missing):,} newly labeled", flush=True)
                cache.commit()
            return [
                {**candidate.row, **seen_keys[signature + ":" + candidate.cache_key]}
                for candidate in candidates
            ]

    def close(self):
        for engine in self.engines:
            try:
                engine.quit()
            except chess.engine.EngineTerminatedError:
                engine.close()


def finish_metadata(metadata, rows, engine):
    metadata["engine"] = {
        **engine.engine_identity,
        "nodes_per_root_search": engine.nodes,
        "threads_per_search": ENGINE_THREADS,
        "hash_mib_per_search": ENGINE_HASH_MIB,
        "python_chess": chess.__version__,
        "label_loss_threshold": MISTAKE_THRESHOLD,
        "score": "Native UCI Stockfish WDL from the mover's side at the pre-move root",
        "formula": "max(0, (W_best + D_best / 2 - W_played - D_played / 2) / 1000)",
        "comparison": "Unrestricted root versus played move forced at same root, same node budget",
    }
    metadata["player_elo"] = (
        "Last observed rating after a same-format rated standard game, "
        "strictly before the current game's start"
    )
    metadata["opponent_elo"] = (
        "Last observed rating after a same-format rated standard game against the user, "
        "strictly before the current game's start. Missing without such a game"
    )
    for split in SPLITS:
        for fmt in FORMATS:
            group = [row for row in rows if row["split"] == split and row["format"] == fmt]
            controls_by_game = {
                row["game_id"]: f"{row['base_seconds']}+{row['increment_seconds']}"
                for row in group
            }
            player_ratings = [row["player_elo"] for row in group if row["player_elo"] is not None]
            values = metadata["cells"][f"{split}_{fmt}"]
            values.update(
                positions=len(group),
                substantial_mistakes=sum(row["substantial_mistake"] for row in group),
                white_positions=sum(row["player_color"] == "white" for row in group),
                pre_clock_missing=sum(row["pre_clock_seconds"] is None for row in group),
                opponent_pre_clock_missing=sum(row["opponent_pre_clock_seconds"] is None for row in group),
                player_elo_missing=sum(row["player_elo"] is None for row in group),
                opponent_elo_missing=sum(row["opponent_elo"] is None for row in group),
                played_search_outscored_unrestricted=sum(
                    row["played_expected_score"] > row["best_expected_score"] for row in group
                ),
                first_retained_game_end_utc=group[0]["game_end_utc"] if group else None,
                last_retained_game_end_utc=group[-1]["game_end_utc"] if group else None,
                retained_games_by_time_control_seconds=dict(sorted(Counter(controls_by_game.values()).items())),
                observed_player_elo_range=[min(player_ratings), max(player_ratings)] if player_ratings else None,
            )
    metadata["selected_games_sha256"] = sha256(SOURCE)
    metadata["positions_sha256"] = sha256(FINAL)
    metadata["positions"] = len(rows)
    metadata["games"] = len({row["game_id"] for row in rows})


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--username", default=USERNAME)
    parser.add_argument("--archive-dir", type=Path, default=RAW / "monthly_archives")
    parser.add_argument("--refresh", type=Path, default=NOVEMBER_REFRESH)
    parser.add_argument("--pilot", type=Path, default=PILOT_URLS)
    parser.add_argument("--engine", type=Path, default=DEFAULT_ENGINE)
    parser.add_argument("--nodes", type=int, default=DEFAULT_NODES)
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--from-archive", action="store_true", help="Regenerate the fixed source selection")
    parser.add_argument("--extract-only", action="store_true", help="Write replayed positions without labels")
    args = parser.parse_args()
    if args.nodes < 1 or args.workers < 1:
        parser.error("--nodes and --workers must be positive")
    if args.from_archive:
        games, metadata = select_games(args.archive_dir, args.refresh, args.pilot, args.username)
    else:
        games, metadata = restore_games()
    candidates = build_candidates(games, metadata)
    print(f"Replayed {len(candidates):,} eligible sampled turns from {len(games):,} selected games.",
          flush=True)
    if args.extract_only:
        export_csv(FEATURES_ONLY, (candidate.row for candidate in candidates), AUDIT_COLUMNS)
        return
    engine = Labeler(args.engine, args.nodes, args.workers)
    rows = engine.run(candidates)
    export_csv(FINAL, rows, AUDIT_COLUMNS + ENGINE_COLUMNS)
    finish_metadata(metadata, rows, engine)
    write_json(METADATA, metadata)
    print(f"Wrote {len(rows):,} positions from {metadata['games']:,} games to {FINAL}.", flush=True)


if __name__ == "__main__":
    main()
