"""Reusable independent same-root Stockfish scores. No moves or WDL enter the model inputs."""
from pathlib import Path
import argparse
import hashlib
import json
import sqlite3
import time

import chess
import chess.engine
import numpy as np
import pandas as pd

from .history import HERE, PREVIOUS, read

ENGINE = PREVIOUS / ".cache" / "stockfish" / "stockfish-macos-universal"
NODES = 25_000
TRIALS = HERE.parent / "practice" / "transfer.json"


class Referee:
    def __init__(self, engine=ENGINE, nodes=NODES):
        self.nodes = nodes
        self.sha = hashlib.sha256(Path(engine).read_bytes()).hexdigest()
        self.cache = sqlite3.connect(HERE / "scores.sqlite", timeout=60)
        self.cache.execute("CREATE TABLE IF NOT EXISTS scores (sha, nodes, fen, move, lines, data, "
                           "PRIMARY KEY(sha, nodes, fen, move, lines))")
        self.engine = chess.engine.SimpleEngine.popen_uci(str(engine))
        self.engine.configure({"Threads": 1, "Hash": 32, "UCI_ShowWDL": True})
        print(self.engine.id["name"], self.sha, self.nodes, flush=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.engine.quit()
        self.cache.close()

    def inspect(self, fen, move="", lines=1):
        key = (self.sha, self.nodes, fen, move, lines)
        hit = self.cache.execute("SELECT data FROM scores WHERE sha=? AND nodes=? AND fen=? AND move=? "
                                 "AND lines=?", key).fetchone()
        if hit:
            return json.loads(hit[0])
        board = chess.Board(fen)
        args = {"game": object()}
        if move:
            args["root_moves"] = [board.parse_uci(move)]
        if lines > 1:
            args["multipv"] = lines
        info = self.engine.analyse(board, chess.engine.Limit(nodes=self.nodes), **args)
        result = {}
        for variation in (info if isinstance(info, list) else [info]):
            wdl = variation["wdl"].pov(board.turn)
            line = [m.uci() for m in variation["pv"]]
            result[line[0]] = {"score": (wdl.wins + 0.5 * wdl.draws) / 1000,
                               "line": line, "nodes": variation["nodes"]}
        self.cache.execute("INSERT OR IGNORE INTO scores VALUES(?,?,?,?,?,?)", (*key,json.dumps(result)))
        self.cache.commit()
        return result

    def score(self, fen, move):
        best, info = next(iter(self.inspect(fen).items()))
        reference = info["score"]
        forced = reference if best == move else self.inspect(fen, move)[move]["score"]
        return {"sf_move": best, "reference": reference, "forced": forced,
                "loss": max(0., reference - forced)}


def style_panels(referee, split, count=240):
    """Unbiased within the specified moderate-evaluation sample. Include first choices."""
    rows = read()
    for fmt in ("bullet", "rapid"):
        group = rows[rows.use & rows["format"].eq(fmt) & rows.split.eq(split) &
                     rows.best_expected_score.between(.2,.8)]
        # Prior WDL used only to concentrate on likely sound turns, before a fresh check.
        pool = group[group.expected_score_loss <= .05]
        chosen = pool.sample(min(count,len(pool)), random_state=156)
        out = []
        for r in chosen.itertuples():
            candidates = set(referee.inspect(r.fen, lines=4)) | {r.move_uci}
            scores = {m:referee.inspect(r.fen, m)[m]["score"] for m in sorted(candidates)}
            first, info = next(iter(referee.inspect(r.fen).items()))
            scores[first] = max(scores.get(first,0),info["score"])
            out.append({"row_id":r.row_id, "game_id":r.game_id, "played":r.move_uci,
                        "max":max(scores.values()),"scores":json.dumps(scores)})
        pd.DataFrame(out).to_csv(HERE / f"style_{split}_{fmt}.csv", index=False)
        print(split, fmt, len(out), "rechecked from", len(pool), "of", len(group), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["train","validation","test"])
    args = parser.parse_args()
    if args.split == "test" and not (HERE / "selection.json").exists():
        raise ValueError("Freeze validation selections before final scoring.")
    with Referee() as sf:
        start = time.monotonic()
        if args.split == "validation":
            for p in json.loads(TRIALS.read_text()):
                if p["split"] == args.split:
                    sf.inspect(p["fen"])
            print("Validation references", round(time.monotonic()-start,1), flush=True)
        style_panels(sf,args.split)
        print("Done in",round(time.monotonic()-start,1))
