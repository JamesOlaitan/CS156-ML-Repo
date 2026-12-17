"""Construct legal counterfactual board triplets before querying any model.

From each held-out puzzle's previous position, try different quiet moves of a
single opposing piece. All three boards must permit the same candidate. Two have
the motif and one lacks it. The second positive board acts as a control.
"""
import argparse
from collections import Counter,defaultdict
import csv
import json

import chess
import chess.engine
import pyzstd

from ..engine.sweep import PIPE2, STOCKFISH
from .panel import OUT, describe, digest

THEMES = ("fork","opens","sole")


def previous(panel):
    by_id = {r["row_id"]:r for r in panel}
    found = {}
    with pyzstd.open(PIPE2/".cache/lichess_db_puzzle.csv.zst","rt") as f:
        for i,r in enumerate(csv.DictReader(f)):
            if i>=800000 or len(found)==len(by_id):
                break
            if r["PuzzleId"] in by_id:
                found[r["PuzzleId"]] = (r["FEN"],r["Moves"].split()[0])
    assert len(found)==len(by_id)
    return found


def possibilities(record, parent, last):
    """Preserve the candidate's origin, capture and checking status and material."""
    b = chess.Board(parent)
    move = chess.Move.from_uci(record["uci"])
    original = chess.Board(record["fen"])
    groups = defaultdict(list)
    for m in b.legal_moves:
        if b.is_capture(m) or b.is_castling(m) or m.promotion or b.gives_check(m):
            continue
        c = b.copy(stack=False)
        c.push(m)
        if (not c.is_legal(move) or c.gives_check(move)!=original.gives_check(move)
            or c.piece_at(move.to_square)!=original.piece_at(move.to_square)
            or c.piece_at(move.from_square)!=original.piece_at(move.from_square)):
            continue
        after = describe(c,move)
        groups[(m.from_square,c.castling_rights,c.fen().split()[3])].append(
            dict(setup=m.uci(),fen=c.fen(),**after))
    choices = []
    for siblings in groups.values():
        for theme in THEMES:
            positives = [r for r in siblings if r[theme]]
            negatives = [r for r in siblings if not r[theme]]
            if len(positives)<2 or not negatives:
                continue
            other = [k for k in THEMES if k!=theme]
            for base in positives:
                controls = [r for r in positives if r is not base and
                            all(r[t]==base[t] for t in other)]
                changed = [r for r in negatives if all(r[t]==base[t] for t in other)]
                if not controls or not changed:
                    continue
                control = min(controls,key=lambda r:digest(r["fen"]))
                alternative = min(changed,key=lambda r:digest(r["fen"]))
                choices.append(dict(row_id=record["row_id"],game=record["game"],parent=parent,
                                    candidate=record["uci"],theme=theme,original=last,
                                    positive=base,negative=alternative,control=control))
    if choices:
        return min(choices,key=lambda row:(row["positive"]["setup"]!=last,
                   digest(row["positive"]["fen"]+row["theme"])))


def make():
    pool = [r for r in json.loads((OUT/"tactics.json").read_text()) if r["split"]=="validation"]
    source = previous(pool)
    panel = []
    for record in sorted(pool,key=lambda r:digest(r["row_id"])):
        row = possibilities(record,*source[record["row_id"]])
        if row:
            panel.append(row)
    print(len(panel),Counter(r["theme"] for r in panel),"original setup",
          sum(r["original"]==r["positive"]["setup"] for r in panel))
    path = OUT/"triplets.json"
    blob = json.dumps(panel,indent=1)
    if path.exists() and path.read_text()!=blob:
        raise RuntimeError("Triplet panel is already fixed")
    path.write_text(blob)


def audit(sf):
    panel = json.loads((OUT/"triplets.json").read_text())
    path = OUT/"triplets_sf.jsonl"
    seen = {(r["row_id"],r["condition"]) for r in
            map(json.loads,path.read_text().splitlines())} if path.exists() else set()
    with chess.engine.SimpleEngine.popen_uci(str(sf)) as engine,path.open("a") as f:
        engine.configure({"Threads":1,"Hash":32,"Skill Level":20,"UCI_ShowWDL":True})
        for item in panel:
            for key in ("positive","negative","control"):
                if (item["row_id"],key) in seen:
                    continue
                b = chess.Board(item[key]["fen"])
                out = dict(row_id=item["row_id"],condition=key,theme=item["theme"],
                           fen=b.fen(),candidate=item["candidate"])
                for label in ("best","forced"):
                    moves = [b.parse_uci(item["candidate"])] if label=="forced" else None
                    line = engine.analyse(b,chess.engine.Limit(nodes=25000),game=object(),
                                          root_moves=moves)
                    out[label] = dict(score=line["wdl"].pov(b.turn).expectation(),
                                      pv=b.variation_san(line["pv"][:6]),nodes=line["nodes"])
                out["loss"] = max(0.,out["best"]["score"]-out["forced"]["score"])
                print(json.dumps(out),file=f,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--audit",action="store_true")
    p.add_argument("--sf",default=STOCKFISH)
    opts = p.parse_args()
    if opts.audit:
        audit(opts.sf)
    else:
        make()
