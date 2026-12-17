"""Deeper independent searches for the fixed-rule help and harm examples."""
import argparse
import csv
import json

import chess.engine

from .sweep import OUT, STOCKFISH, replay, sample, write_records


def run(sf):
    panel = sample()
    boards = {r["row_id"]:b for r,b in zip(panel,replay(panel))}
    with (OUT/"worked_search.csv").open() as f:
        records = list(csv.DictReader(f))
    out = []
    with chess.engine.SimpleEngine.popen_uci(str(sf)) as engine:
        engine.configure({"Threads":1,"Hash":32,"Skill Level":20,"UCI_ShowWDL":True})
        for r in records:
            b = boards[r["row_id"]]
            for version in ("unrestricted","direct","searched"):
                forced = [b.parse_uci(r[version])] if version!="unrestricted" else None
                info = engine.analyse(b,chess.engine.Limit(nodes=250000),game=object(),root_moves=forced)
                score = info["wdl"].pov(b.turn).expectation()
                if version=="unrestricted":
                    best = score
                out.append(dict(model=r["model"],row_id=r["row_id"],effect=r["effect"],line=version,
                                fen=b.fen(),uci=info["pv"][0].uci(),nodes=info["nodes"],
                                expected=score,loss=max(0.,best-score),pv=b.variation_san(info["pv"][:8])))
    write_records(OUT/"worked_deeper.csv",out)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--sf",default=STOCKFISH)
    run(p.parse_args().sf)
