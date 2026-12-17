"""Read-only checks on the published archives and forecasts. No model, network or refit.

Run python final_pipeline/fresh/verify_independent.py from the unpacked project.
The release records eligibility for excluded games. Monthly retrieval completeness
and the full top-three probability vectors cannot be reconstructed from these files.
"""
from datetime import datetime, timezone
import gzip
from hashlib import sha256
import json
from pathlib import Path

import chess
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "pipeline_2/data"
SPLITS = ("train", "validation", "test")
DEMOS = {149621891317, 78419397331, 172037106276, 187888491336, 187561403378,
         5884418300, 5227098857, 187559924502, 172363261062}
REVIEWS = {189258573984, 189259932020, 189770687526}
FIELDS = ["top1", "top3", "nll"]


def check(ok, label):
    if not ok:
        raise ValueError(label)


def utc(t):
    return datetime.fromtimestamp(int(t), timezone.utc).isoformat()


def board_key(fen):
    # Independently use python-chess to put the mover on White's side.
    board = chess.Board(fen)
    if not board.turn:
        board = board.mirror()
    return " ".join(board.fen().split()[:4])


def historical(cutoff):
    with gzip.open(DATA/"raw/selected_games.jsonl.gz", "rt") as f:
        records = list(map(json.loads, f))
    previous = {g["url"]: g for g in records}
    check(len(records) == len(previous) == 3543 and max(g["end_time"] for g in records) == cutoff,
          "historical URLs or cutoff")
    pilot_file = DATA/"raw/prior_pilot_game_urls.json"
    meta = json.loads((DATA/"processed/metadata.json").read_text())
    check(sha256(pilot_file.read_bytes()).hexdigest() == meta["prior_pilot_manifest_sha256"], "pilot digest")
    pilot = set(json.loads(pilot_file.read_text()))
    check(len(pilot) == 389 and len(pilot & previous.keys()) == 386, "pilot overlap")
    for g in records:
        check(g["split"] != "test" or g["url"] not in pilot, "prior pilot in test")
        for side in ("player", "opponent"):
            src = g[side+"_elo_source_game"]
            if src:
                stamp = g[side+"_elo_source_end_utc"]
                check(src in previous or src in pilot, "unknown prior rating")
                check(stamp < utc(g["start_time"]), "historical rating from the future")
                if src in previous:
                    check(stamp == utc(previous[src]["end_time"]) and
                          g["time_class"] == previous[src]["time_class"], "historical rating source")

    table = DATA/"processed/positions.csv.gz"
    audit = json.loads((HERE.parent/"ghost/split_audit.json").read_text())
    check(sha256(table.read_bytes()).hexdigest() == audit["input_sha256"], "position digest")
    cols = ["game_id", "game_url", "format", "split", "fen", "game_start_utc", "game_end_utc"]
    x = pd.read_csv(table, usecols=cols)
    check(len(x) == 40254 and set(x.game_url) <= previous.keys(), "historical sample")
    check(set(x.game_id) & (DEMOS | REVIEWS) == DEMOS and x.game_id.isin(DEMOS).sum() == 108,
          "historical demonstrations")
    seen, last = set(), ""
    for split, repeats in zip(SPLITS, [0, 55, 33]):
        part = x[x.split == split]
        check(last < part.game_start_utc.min(), "historical time overlap")
        last = part.game_end_utc.max()
        keys = part.fen.map(board_key)
        ok = ~part.game_id.isin(DEMOS)
        check((ok & keys.isin(seen)).sum() == repeats, "historical board overlap")
        kept = part[ok & ~keys.isin(seen)].groupby("format").game_id
        info = audit["splits"][split]
        check(kept.size().to_dict() == info["kept_turns"] and kept.nunique().to_dict() == info["kept_games"],
              "historical split totals")
        seen.update(keys)
    return previous, pilot, seen


def sample():
    audit = json.loads((HERE/"audit.json").read_text())
    cutoff = audit["after_timestamp"]
    previous, pilot, old = historical(cutoff)
    games = pd.read_csv(HERE/"games.csv", dtype={"time_control": str}).sort_values("end_time")
    removed = {r["url"]: r for r in audit["review_eligibility"]}
    check({int(x.rsplit("/", 1)[1]) for x in removed} == REVIEWS and
          set(removed) == set(audit["removed_music_reviews"]), "wrong review exclusions")
    for url, record in removed.items():
        check(record["rated"] and record["rules"] == "chess" and record["format"] == "rapid" and
              record["time_control"] == "600" and record["eligible_before_review_filter"] and
              utc(cutoff) < record["start_utc"] < record["end_utc"], "review eligibility")
        pgn = HERE.parent/"music/detector"/(url.split("/")[-1]+".pgn")
        header = pgn.read_text().split("\n\n", 1)[0]
        check(url.split("/")[-1] in header and '[Event "Rapid"]' in header, "review ID")
    check(len(games) == games.url.nunique() == audit["recent_games"] == 100 and
          len(set(games.url) | removed.keys()) == audit["eligible_before_review_filter"] == 103 and
          not (set(games.url) | removed.keys()) & (previous.keys() | pilot), "new game IDs")
    by_format = {fmt: max((g for g in previous.values() if g["time_class"] == fmt),
                          key=lambda g:g["end_time"])["url"] for fmt in ("bullet", "rapid")}
    for g in games.to_dict("records"):
        fmt = g["time_class"]
        check(cutoff < g["start_time"] < g["end_time"], "new game time")
        check(g["player_elo_source_game"] == by_format[fmt], "active rating is not the last available")
        for side in ("player", "opponent"):
            src = g[side+"_elo_source_game"]
            check(pd.isna(src) == pd.isna(g[side+"_elo"]), "missing rating or source")
            if pd.notna(src):
                check(src in previous and previous[src]["end_time"] < g["start_time"] and
                      previous[src]["time_class"] == fmt, "future, excluded or wrong-format rating")
        previous[g["url"]] = g
        by_format[fmt] = g["url"]

    x = pd.read_csv(HERE/"positions.csv.gz").set_index("row_id", verify_integrity=True)
    check(len(x) == 1153 and set(x.game_url) == set(games.url) and x.groupby("game_id").size().max() <= 12,
          "sample size or game cap")
    parents = games.set_index("url").loc[x.game_url].reset_index(drop=True)
    for field in ["end_time", "split", "player_elo", "opponent_elo", "player_elo_source_game", "opponent_elo_source_game"]:
        check(x[field].reset_index(drop=True).equals(parents[field]), "game metadata "+field)
    check((x.game_start_utc.values == parents.start_time.map(utc).values).all() and
          (x.game_end_utc.values == parents.end_time.map(utc).values).all() and
          (x.base_seconds.astype(str).values == parents.time_control.values).all() and
          x.increment_seconds.eq(0).all(), "fresh time fields")
    x["key"] = x.fen.map(board_key)
    for r in x.itertuples():
        b = chess.Board(r.fen)
        check(r.Index == f"{r.game_id}:{b.ply()}" and r.game_url.endswith("/"+str(r.game_id)) and
              6 <= b.fullmove_number == r.fullmove_number <= 45 and b.legal_moves.count() == r.legal_moves > 1 and
              b.turn == (r.player_color == "white") and r.format == previous[r.game_url]["time_class"], r.Index)
        b.push_uci(r.move_uci)
        check(b.fen() == r.post_fen, "played move "+r.Index)
    seen = old.copy()
    for split in SPLITS:
        part = x[x.split == split]
        check((part.novel == ~part.key.isin(seen)).all(), "fresh board overlap "+split)
        seen.update(part.key)
        for fmt, group in part.groupby("format"):
            entry = audit["splits"][fmt+"_"+split]
            check(group.game_id.nunique() == entry["games"] == entry["sampled_games"] and
                  group.game_start_utc.min() == entry["start_utc"] and group.game_end_utc.max() == entry["end_utc"] and
                  len(group) == entry["sampled_turns"] and group.novel.sum() == entry["novel_turns"] and
                  group.opponent_elo.count() == entry["earlier_opponent_rating"], "audit split metadata")
    print("Verified 3,543 historical games and 103 later games, with 3 reviews excluded and 1,153 turns retained.")
    return x, games, old


def windows(x, games, old):
    info = json.loads((HERE/"update.json").read_text())["extension"]
    epochs = pd.read_csv(HERE/"epochs.csv")
    folds = pd.read_csv(HERE/"rolling_folds.csv").set_index(["format", "window"], verify_integrity=True)
    expected = {}
    for fmt, n in (("bullet", 27), ("rapid", 73)):
        group = games[games.time_class == fmt]
        check(len(group) == n, "game mix")
        for step in (0, 2, 3, 4):
            a, b, c = 3*n//5, 3*n//4, n
            if step:
                b, c = n*step//5, n*(step+1)//5
                a = 3*b//4
            chunks = [group.iloc[:a], group.iloc[a:b], group.iloc[b:c]]
            check(all(l.end_time.max() < r.start_time.min() for l,r in zip(chunks, chunks[1:])), "window chronology")
            train, val, test = [x[x.game_url.isin(p.url)] for p in chunks]
            windows_seen = old | set(train.key)
            if step:
                name = f"{step*20}–{step*20+20}%"
                fold = folds.loc[(fmt, name)]
                check((fold.train_games,fold.validation_games,fold.test_games,fold.test_turns) ==
                      (a, b-a, c-b, len(test)), "rolling fold")
                before_test = windows_seen | set(val.key)
                check(not expected.keys() & set(test.index), "reused rolling test rows")
                expected.update({i:(name, k not in before_test) for i,k in test.key.items()})
                train_n, val_n = (~train.key.isin(old)).sum(), (~val.key.isin(windows_seen)).sum()
            else:
                for split, part in zip(SPLITS, chunks):
                    check(part.split.eq(split).all(), "fixed split")
                fold = info[fmt]
                curve = epochs[epochs.format == fmt].set_index("epoch")
                check(set(curve.index) == set(range(13)) and curve.drop(0).nll.idxmin() == fold["epoch"],
                      "selected epoch")
                np.testing.assert_allclose([curve.at[0, "nll"], curve.at[fold["epoch"], "nll"]],
                                           [fold["validation_original"], fold["validation_updated"]], atol=1e-12)
                train_n, val_n = train.novel.sum(), val.novel.sum()
            check((train_n,val_n) == (fold["train_turns"],fold["validation_turns"]), "training counts")
    return expected


def metrics(data):
    summary = pd.read_csv(HERE/"metrics.csv")
    check(len(summary) == 40, "summary rows")
    for r in summary.itertuples():
        group = data[(data.format == r.format) & (data.model == r.model)]
        if r.period == "last_quarter":
            group = group[group.split == "test"]
        if r.scope == "novel":
            group = group[group.novel]
        if r.subset == "mistake":
            group = group[group.substantial_mistake == 1]
        check(len(group) == r.n and group.game_id.nunique() == r.games, "summary counts")
        np.testing.assert_allclose(group[FIELDS].mean(), [r.top1, r.top3, r.nll], atol=1e-10, rtol=0)


def comparisons(x, expected):
    for prefix in ("", "rolling_"):
        data = pd.read_csv(HERE/(prefix+"forecasts.csv.gz"))
        check(not data.duplicated(["model","row_id"]).any(), "repeated forecast")
        if not prefix:
            metrics(data)
        indices = set(expected) if prefix else set(x.index)
        models = {"original","updated"} if prefix else {"generic","original","updated"}
        check(set(data.model) == models, "forecast models")
        for model, part in data.groupby("model"):
            ids = indices if prefix or model != "updated" else set(x.index[x.split == "test"])
            check(set(part.row_id) == ids, "forecast coverage")
        for r in data.itertuples():
            check((r.game_id,r.format) == (x.at[r.row_id,"game_id"], x.at[r.row_id,"format"]) and
                  np.isfinite(r.nll) and r.nll >= 0 and (not r.top1 or r.top3), "invalid score")
            if prefix:
                check((r.window,r.novel) == expected[r.row_id], "rolling split")
            else:
                board = chess.Board(x.at[r.row_id,"fen"])
                check(r.split == x.at[r.row_id,"split"] and r.novel == x.at[r.row_id,"novel"] and
                      r.substantial_mistake == x.at[r.row_id,"substantial_mistake"] and
                      r.move_uci == x.at[r.row_id,"move_uci"] and (r.top_uci == r.move_uci) == r.top1 and
                      chess.Move.from_uci(r.top_uci) in board.legal_moves, "forecast move")
        pairs = pd.read_csv(HERE/(prefix+"paired.csv"))
        check(len(pairs) == (48 if prefix else 36), "contrast count")
        for r in pairs.itertuples():
            sub = data[data.format == r.format]
            if r.scope == "novel":
                sub = sub[sub.novel]
            if prefix and r.window != "pooled":
                sub = sub[sub.window == r.window]
            elif not prefix and r.period == "last_quarter":
                sub = sub[sub.split == "test"]
            vals = sub.pivot(index="row_id",columns="model",values=r.field).astype(float)
            diff = vals[r.model] - vals["original"]
            grouped = diff.groupby(x.loc[diff.index,"game_id"]).agg(["sum","size"]).to_numpy()
            draws = np.random.default_rng(156).integers(len(grouped),size=(4000,len(grouped)))
            total, count = grouped[draws].sum(axis=1).T
            lo, hi = np.quantile(total/count, [.025,.975])
            check((len(diff), len(grouped)) == (r.n,r.games), "paired sample")
            np.testing.assert_allclose([vals[r.model].mean(), vals.original.mean(), diff.mean(), lo, hi],
                                       [r.value, r.baseline, r.difference, r.low, r.high], atol=1e-10, rtol=0)
            if r.model == "updated" and r.scope == "sampled" and r.field == "nll" and (not prefix or r.window=="pooled"):
                print(f"{prefix or 'fixed_'}{r.format} {len(grouped)} games, {len(diff)} turns, "
                      f"log loss change {diff.mean():+.6f} [{lo:+.6f}, {hi:+.6f}]")


if __name__ == "__main__":
    frame, archive, prior = sample()
    comparisons(frame, windows(frame, archive, prior))
