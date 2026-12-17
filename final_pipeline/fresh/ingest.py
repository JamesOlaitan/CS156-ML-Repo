"""Restore earlier rating histories and score the new sample without editing Pipeline 2."""
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import re

import pandas as pd
from ..ghost.history import RAW, TABLE, key
from ..ghost.referee import ENGINE
import data_pipeline as old

HERE = Path(__file__).resolve().parent
LOCAL = HERE.parent/".local"
CACHE = HERE/"cache"
CUTOFF = 1795589965
REVIEWED = {"189258573984","189259932020","189770687526"}
HEADERS = re.compile(r'^\[(White|Black|WhiteElo|BlackElo) "([^"]*)"\]',re.MULTILINE)


def previous():
    """The snapshot retains PGNs but drops the Chess.com per-side rating dictionaries."""
    archive = {}
    with gzip.open(RAW,"rt") as f:
        for record in map(json.loads,f):
            headers = dict(HEADERS.findall(record["pgn"]))
            for color in ("White","Black"):
                elo = headers.get(color+"Elo","")
                record[color.lower()] = {"username":headers[color],"rating":int(elo) if elo.isdigit() else None}
            archive[record["url"]] = record
    assert max(r["end_time"] for r in archive.values())==CUTOFF
    return archive


def fresh_games():
    earlier = previous()
    combined = earlier.copy()
    added,skipped,reviews = {},Counter(),[]
    eligibility = []
    fingerprints = {}
    for path in [LOCAL/"nov.json",LOCAL/"dec.json"]:
        fingerprints[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        for g in json.loads(path.read_text())["games"]:
            if g["rules"]!="chess" or not g["rated"] or g["time_class"] not in ("bullet","rapid"):
                skipped["format_or_rules"]+=1
                continue
            g["player_side"] = old.side_of(g,"olaitanjames")
            assert g["player_side"] and old.TIME_CONTROL.fullmatch(g["time_control"])
            if g["url"].rsplit("/",1)[-1] in REVIEWED:
                start = old.start_of_game(g["pgn"])
                if not (start and CUTOFF < start < g["end_time"] and g["url"] not in earlier):
                    raise ValueError("A music review did not qualify as a later game")
                reviews.append(g["url"])
                eligibility.append(dict(url=g["url"],format=g["time_class"],time_control=g["time_control"],
                                        rated=g["rated"],rules=g["rules"],eligible_before_review_filter=True,
                                        start_utc=old.iso_utc(start),end_utc=old.iso_utc(g["end_time"])))
                continue
            combined[g["url"]] = g
            if g["end_time"]>CUTOFF:
                assert g["url"] not in earlier
                added[g["url"]] = g
    assert len(set(reviews))==len(reviews)==3 and len(added)==100
    all_games = sorted(combined.values(),key=lambda g:(g["end_time"],g["url"]))
    old.add_prior_ratings(all_games)
    audit = {"sources":fingerprints,"after_timestamp":CUTOFF,"removed_music_reviews":reviews,
             "review_eligibility":eligibility,"eligible_before_review_filter":len(added)+len(reviews),
             "old_snapshot":len(earlier),"recent_games":len(added),"splits":{}}
    ordered = []
    for fmt in ["bullet","rapid"]:
        games = [g for g in all_games if g["url"] in added and g["time_class"]==fmt]
        n = len(games)
        assert n=={"bullet":27,"rapid":73}[fmt]
        x,y = int(n*.60),int(n*.75)
        last = CUTOFF
        for split,group in [("train",games[:x]),("validation",games[x:y]),("test",games[y:])]:
            assert min(g["start_time"] for g in group)>last
            last = max(g["end_time"] for g in group)
            for g in group:
                g["split"] = split
                for side in ["player","opponent"]:
                    origin = g[side+"_elo_source_game"]
                    if origin:
                        assert combined[origin]["end_time"]<g["start_time"] and origin not in reviews
                assert g["player_elo"] is not None
            audit["splits"][fmt+"_"+split] = {"games":len(group),
                "start_utc":old.iso_utc(min(g["start_time"] for g in group)),
                "end_utc":old.iso_utc(last)}
            ordered.extend(group)
    return ordered,audit


def run():
    CACHE.mkdir(exist_ok=True)
    old.CACHE = CACHE/"labels.sqlite"
    games,audit = fresh_games()
    counts = Counter()
    candidates = [c for g in games for c in old.position_rows(g,counts)]
    audit["replay"] = dict(counts)
    pd.DataFrame([{k:g[k] for k in ["url","start_time","end_time","time_control","time_class","split",
                                   "player_elo","opponent_elo","player_elo_source_game","opponent_elo_source_game"]}
                  for g in games]).to_csv(HERE/"games.csv",index=False)
    label = old.Labeler(ENGINE,25000,1)
    frame = pd.DataFrame(label.run(candidates))
    audit["binary_sha256"] = label.engine_identity["sha256"]
    frozen = set(pd.read_csv(TABLE,usecols=["fen"]).fen.map(key))
    assert frame.row_id.is_unique
    frame["novel"] = False
    for split in ["train","validation","test"]:
        keep = frame.split.eq(split)
        frame.loc[keep,"novel"] = ~frame.loc[keep,"fen"].map(key).isin(frozen)
        frozen.update(frame.loc[keep,"fen"].map(key))
        for fmt in ["bullet","rapid"]:
            part = frame[keep&frame["format"].eq(fmt)]
            audit["splits"][fmt+"_"+split].update({
                "sampled_games":part.game_id.nunique(),"sampled_turns":len(part),
                "novel_turns":int(part.novel.sum()), "earlier_opponent_rating":int(part.opponent_elo.notna().sum())})
    frame.to_csv(HERE/"positions.csv.gz",index=False)
    (HERE/"audit.json").write_text(json.dumps(audit,indent=2)+"\n")
    print(audit["splits"])


if __name__=="__main__":
    run()
