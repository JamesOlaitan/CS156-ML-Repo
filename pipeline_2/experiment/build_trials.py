"""Select rated matched pairs from a pinned Lichess puzzle release."""
import argparse
import csv
import hashlib
import io
import json
import random
from pathlib import Path
from urllib.parse import urlparse

import chess.pgn
import pyzstd

HERE = Path(__file__).resolve().parent
THEMES = ("fork", "pin", "hangingPiece")
FIRST_RECORDS = 240_000
PROTOCOL = "cs156-thinking-v1"
RATING_LOW, RATING_HIGH = 1250, 1550
PAIR_COUNT = 4
SEED = 1562701


def fen_key(board):
    return " ".join(board.fen().split()[:4])


def personal_fens(folders):
    """Avoid known positions across the available personal archive, in either color."""
    seen = set()
    game_ids = set()
    for folder in folders:
        for path in sorted(folder.glob("*.json")):
            candidate = json.loads(path.read_text())
            if not isinstance(candidate, dict):
                continue
            for item in candidate.get("games", []):
                url = item.get("url")
                if not item.get("pgn") or not url or url in game_ids:
                    continue
                game_ids.add(url)
                result = chess.pgn.read_game(io.StringIO(item["pgn"]))
                if not result or result.errors or type(result.board()) is not chess.Board:
                    continue
                board = result.board()
                for move in result.mainline_moves():
                    board.push(move)
                    if board.fullmove_number >= 14:
                        seen.update((fen_key(board), fen_key(board.mirror())))
    return seen


def load_candidates(archive, personal):
    candidates = {theme: [] for theme in THEMES}
    prefix_hash = hashlib.sha256()
    with pyzstd.open(archive, "rt", encoding="utf-8") as file:
        for offset, row in enumerate(csv.DictReader(file)):
            if offset == FIRST_RECORDS:
                break
            prefix_hash.update(json.dumps(row, sort_keys=True).encode() + b"\n")
            tags = set(row["Themes"].split())
            primary = tags.intersection(THEMES)
            rating = int(row["Rating"])
            if (len(primary) != 1 or "middlegame" not in tags or "mate" in tags
                    or not RATING_LOW <= rating <= RATING_HIGH or int(row["Popularity"]) < 72
                    or int(row["NbPlays"]) < 40):
                continue
            board = chess.Board(row["FEN"])
            moves = row["Moves"].split()
            board.push_uci(moves[0])  # The database FEN precedes the opponent's setup move.
            if board.fullmove_number < 14 or board.is_check() or fen_key(board) in personal:
                continue
            main = moves[1]
            if main not in {move.uci() for move in board.legal_moves}:
                raise ValueError("Database solution is illegal")
            theme = next(iter(primary))
            url_parts = urlparse(row["GameUrl"]).path.strip("/").split("/")
            game_id = url_parts[1] if url_parts[0] == "game" else url_parts[0]
            candidates[theme].append({
                "id": row["PuzzleId"], "fen": board.fen(), "theme": theme,
                "rating": rating, "solution": main, "line": moves[1:],
                "source_game": game_id,
            })
    return candidates, prefix_hash.hexdigest()


def matching(candidates, randomizer):
    """Prioritize close difficulty, matching side to move, and independent source games."""
    used_games, used_fens, pairs = set(), set(), []
    for theme, group in candidates.items():
        randomizer.shuffle(group)
        target_bands = ((1250,1324), (1325,1399), (1400,1474), (1475,1550))
        for lower, upper in target_bands[:PAIR_COUNT]:
            pool = [p for p in group if lower <= p["rating"] <= upper
                    and p["source_game"] not in used_games
                    and fen_key(chess.Board(p["fen"])) not in used_fens]
            for left in pool:
                left_board = chess.Board(left["fen"])
                left_keys = {fen_key(left_board), fen_key(left_board.mirror())}
                options = [right for right in pool
                           if right["source_game"] != left["source_game"]
                           and fen_key(chess.Board(right["fen"])) not in left_keys
                           and right["fen"].split()[1] == left["fen"].split()[1]
                           and abs(right["rating"] - left["rating"]) <= 15]
                if options:
                    right = min(options, key=lambda item: abs(item["rating"] - left["rating"]))
                    pair = f"{theme}-{lower}"
                    times = [6, 20]
                    randomizer.shuffle(times)
                    for item, seconds in zip((left, right), times):
                        board = chess.Board(item["fen"])
                        used_fens.update((fen_key(board), fen_key(board.mirror())))
                        used_games.add(item["source_game"])
                        pairs.append(dict(item, pair=pair, seconds=seconds))
                    break
            else:
                raise ValueError(f"No eligible match for {theme} at {lower}–{upper}")
    randomizer.shuffle(pairs)
    return pairs


def displayable(item):
    board = chess.Board(item["fen"])
    return {**{key: item[key] for key in ("id", "fen", "seconds")},
            "legal": sorted(move.uci() for move in board.legal_moves)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--personal-raw", type=Path, action="append", default=[])
    args = parser.parse_args()
    personal = personal_fens(args.personal_raw)
    candidates, checksum = load_candidates(args.archive, personal)
    trials = matching(candidates, random.Random(SEED))
    for i, item in enumerate(trials, start=1):
        item["source_puzzle"] = item["id"]
        item["id"] = f"T{i:02d}"
    protocol = {"protocol": PROTOCOL, "seed": SEED, "parsed_prefix_sha256": checksum,
                "rows_scanned": FIRST_RECORDS, "personal_keys_checked": len(personal), "trials": trials}
    (HERE / "trial_key.json").write_text(json.dumps(protocol, indent=2) + "\n")
    template = (HERE / "timed_template.html").read_text()
    warmup = {"id": "warmup", "fen": chess.STARTING_FEN, "seconds": 20}
    html = template.replace("__TRIALS__", json.dumps([displayable(item) for item in trials]))
    html = html.replace("__WARMUP__", json.dumps(displayable(warmup))).replace("__PROTOCOL_ID__", PROTOCOL)
    (HERE / "thinking-time-study.html").write_text(html)
    print(f"Generated {len(trials)} trials in {len(trials)//2} pairs. Checked {len(personal):,} archive position keys.")


if __name__ == "__main__":
    main()
