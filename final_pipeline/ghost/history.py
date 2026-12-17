"""Audit temporal separation and remove public examples and cross-split board repeats."""
import gzip
import json
import hashlib

import chess
import numpy as np
import pandas as pd

from .player import HERE, PREVIOUS
from maia_features import load_rows

RAW = PREVIOUS / "data" / "raw" / "selected_games.jsonl.gz"
TABLE = PREVIOUS / "data" / "processed" / "positions.csv.gz"
RESERVED = {
    "149621891317", "78419397331", "172037106276",  # listening and coach demos
    "189258573984", "189259932020", "189770687526",  # Great calibration boards
    "187888491336", "187561403378", "5884418300", "5227098857",  # Pipeline 2 case studies
    "187559924502", "172363261062",  # Pipeline 2 clock and CNN examples
}
SPLITS = ("train", "validation", "test")


def key(fen):
    """Maia's board after color normalization. Move counters and rating bins do not matter."""
    pieces, turn, rights, ep = fen.split()[:4]
    if turn == "b":
        pieces = "/".join(reversed(pieces.swapcase().split("/")))
        rights = "".join(x for x in "KQkq" if x in rights.swapcase()) or "-"
        if ep != "-":
            ep = ep[0] + str(9 - int(ep[1]))
    return " ".join((pieces, rights, ep))


def read(audit=False):
    rows = load_rows(TABLE)
    reserved = rows.game_id.isin(RESERVED)
    rows["use"] = ~reserved
    rows["board_key"] = rows.fen.map(key)
    summary = {"input_sha256": hashlib.sha256(TABLE.read_bytes()).hexdigest(),
               "reserved_ids_found": sorted(set(rows.game_id) & RESERVED),
               "removed_demo_turns": int(reserved.sum()), "splits": {}}
    earlier = set()
    last_end = ""
    for split in SPLITS:
        which = rows.split.eq(split)
        part = rows[which]
        assert part.game_start_utc.min() > last_end, "Temporal overlap between partitions"
        last_end = part.game_end_utc.max()
        repeats = which & ~reserved & rows.board_key.isin(earlier)
        rows.loc[repeats, "use"] = False
        earlier.update(part.board_key)
        kept = rows[which & rows.use]
        summary["splits"][split] = {
            "first_start": part.game_start_utc.min(), "last_end": last_end,
            "input_rows": len(part), "removed_as_seen": int(repeats.sum()),
            "kept_turns": kept.groupby("format").size().to_dict(),
            "kept_games": kept.groupby("format").game_id.nunique().to_dict(),
        }
    if audit:
        archive = [json.loads(line) for line in gzip.open(RAW, "rt")]
        assert len(set(g["url"] for g in archive)) == len(archive)
        for g in archive:
            for side in ("player", "opponent"):
                source = g[side + "_elo_source_end_utc"]
                if source:
                    assert pd.Timestamp(source).timestamp() < g["start_time"], (source, g.keys())
        summary["raw_game_count"] = len(archive)
        summary["rating_source_times_verified"] = True
        (HERE / "split_audit.json").write_text(json.dumps(summary, indent=2) + "\n")
    return rows
