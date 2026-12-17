"""Read full 60+0 PGNs. Take a snapshot immediately after each of James's moves."""
import gzip
import hashlib
import io
import json
from pathlib import Path

import chess
import chess.pgn
import pandas as pd

from final_pipeline.engine.network import EXCLUDED

HERE = Path(__file__).resolve().parent
RUN = HERE / "results"
ARCHIVE = HERE.parents[1] / "pipeline_2/data/raw/selected_games.jsonl.gz"
VALUE = (0, 1, 3, 3, 5, 9, 0)
CLOCK = ["own_s", "opponent_s", "lead_s"]
BOARD = ["own_s", "opponent_s", "lead_s", "move_number", "reply_count", "check", "capture",
         "threat", "pieces", "material_edge", "own_pace", "opp_pace", "own_white"]


def features(before, move, own_s, opponent_s, own_pace, opp_pace):
    """Only observable quantities. Pace is mean seconds per move so far for each side."""
    us = before.turn
    capture = before.is_capture(move)
    previous_attacks = before.attacks_mask(move.from_square)
    after = before.copy(stack=False)
    after.push(move)
    # Geometry only. A pinned attacker can still pass this test.
    hits = after.attacks_mask(move.to_square) & after.occupied_co[not us] & ~previous_attacks
    attacker = VALUE[after.piece_type_at(move.to_square)]
    threat = any(VALUE[after.piece_type_at(sq)] > attacker for sq in chess.scan_forward(hits))
    edge = sum(VALUE[p] * (chess.popcount(after.pieces_mask(p, us)) -
                          chess.popcount(after.pieces_mask(p, not us))) for p in range(1, 6))
    row = dict(own_s=own_s, opponent_s=opponent_s, lead_s=own_s-opponent_s,
                move_number=before.fullmove_number, reply_count=after.legal_moves.count(),
                check=int(after.is_check()), capture=int(capture), threat=int(threat),
                pieces=chess.popcount(after.occupied), material_edge=edge, own_pace=own_pace,
                opp_pace=opp_pace, own_white=int(us))
    # Recreate the exported feature precision in both historical and hypothetical rows.
    # Otherwise an unrounded running average can cross a fitted tree threshold.
    for name in ("own_s", "opponent_s", "lead_s", "own_pace", "opp_pace"):
        row[name] = float(f"{row[name]:.7g}")
    return row


def replay(meta):
    game = chess.pgn.read_game(io.StringIO(meta["pgn"]))
    assert not game.errors and game.headers["TimeControl"] == "60"
    us = meta["player_side"] == "white"
    term = game.headers.get("Termination", "")
    won = game.headers["Result"] == ("1-0" if us else "0-1")
    on_time = term.endswith(" won on time")
    if on_time:
        ending = "won_on_time" if won else "lost_on_time"
    elif term.endswith(" won by checkmate"):
        ending = "checkmate"
    elif term.endswith(" won by resignation"):
        ending = "resignation"
    elif "insufficient material" in term:
        ending = "material_draw"
    else:
        ending = "other"
    gid = meta["url"].rsplit("/", 1)[1]
    summary = dict(game_id=gid, split=meta["split"], included=gid not in EXCLUDED, ending=ending)
    clock, count = [60., 60.], [0, 0]
    board = game.board()
    records = []
    for i, node in enumerate(game.mainline()):
        side = board.turn
        post = node.clock()
        assert post is not None and 0 <= post <= clock[side]
        elapsed = round(clock[side] - post, 3)
        count[side] += 1
        clock[side] = post
        if side == us:
            obs = features(board, node.move, clock[us], clock[not us],
                           (60-clock[us])/count[us], (60-clock[not us])/max(1, count[not us]))
            # A missing reply stays missing unless the next PGN node exists.
            records.append(dict(summary, **obs, row_id=f"{gid}:{i}", uci=node.move.uci(),
                                own_elapsed_s=elapsed, reply_s=None, response="pending",
                                flag_win=int(won and on_time)))
        elif i > 0:
            assert records[-1]["response"] == "pending" and elapsed <= records[-1]["opponent_s"]+1e-6
            records[-1].update(reply_s=elapsed, response="moved")
        board.push(node.move)
    if records and records[-1]["response"] == "pending":
        assert board.turn != us
        records[-1]["response"] = "flag_before_reply" if won and on_time else ending
    return summary, records


def run():
    RUN.mkdir(exist_ok=True, parents=True)
    games, positions = [], []
    with gzip.open(ARCHIVE, "rt") as handle:
        for game in map(json.loads, handle):
            if game["time_class"] == "bullet" and game["time_control"] == "60":
                summary, rows = replay(game)
                games.append(summary)
                positions.extend(rows)
    frame = pd.DataFrame(positions)
    games = pd.DataFrame(games)
    assert games.game_id.is_unique and frame.row_id.is_unique
    assert frame.reply_s.notna().equals(frame.response.eq("moved"))
    audit = {"archive_sha256": hashlib.sha256(ARCHIVE.read_bytes()).hexdigest()}
    for split in ("train", "validation", "test"):
        def counts(base):
            g = games[(games.split == split) & (games.included | base)]
            w = frame[(frame.split == split) & (frame.included | base)]
            r = w[w.reply_s.notna()]
            return dict(games=len(g), turns=len(w), results=g.ending.value_counts().to_dict(),
                        responses=w.response.value_counts().to_dict(),
                        completed_replies=len(r), opponent_at_most_10=int((r.opponent_s <= 10).sum()),
                        excluded_games=sorted(g[~g.included].game_id))
        audit[split] = {"raw":counts(True), "eligible":counts(False)}
        print(split, audit[split], flush=True)
    (RUN/"audit.json").write_text(json.dumps(audit, indent=2)+"\n")
    frame[frame.included].drop(columns=["included"]).to_csv(
        RUN/"turns.csv.gz", compression={"method":"gzip", "mtime":0},index=False,float_format="%.7g")


if __name__ == "__main__":
    run()
