"""Read-only tournament replay. Run with --complete once the main schedule is done.

Reads only closed *.json.gz match records, the public schedule, play.py, saved
weights (as bytes), and the published aggregate tables. Does not import play.py,
load a network, run the tournament driver or inspect personal game archives.
"""
import argparse
from collections import Counter, defaultdict
import csv
from functools import lru_cache
import gzip
from hashlib import sha256
from itertools import combinations, product
import json
from math import isfinite
from pathlib import Path
import re
from statistics import median

import chess

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
FAMILIES = [("A", "A400", "B", "B400"), ("encoder", "decoder")]
MAIN = ("qualify", "before", "field", "deep", "after")
FORMATS = {"bullet": 60., "rapid": 600.}
STUDENTS = ("A", "B", "combined", "transformer", "practical")
# The file stores per-game time in milliseconds to five decimal places.
HALF_UNIT_MS = .000005001


def require(ok, message):
    if not ok:
        raise ValueError(message)


@lru_cache(None)
def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def weights(name, stage):
    base = HERE.parent
    if name in FAMILIES[1]:
        return base / "transformers/results/primary" / (name+".pt")
    if name.startswith("g-"):
        return base / "ghost/weights" / (name[2:]+".pt")
    directory = base / "engine/results"
    if name == "S400":
        return directory / "supervised.pt"
    if name == "R400":
        return directory / "anchored/r024.pt"
    return directory / name[0] / ("r001.pt" if stage == "pilot" else "r024.pt")


def terminal(b):
    # The tournament auto-claims on the third occurrence itself, never one ply early.
    if not any(b.generate_legal_moves()):
        return (float(not b.turn), "checkmate") if b.is_check() else (.5, "stalemate")
    if b.is_insufficient_material():
        return .5, "insufficient_material"
    if b.is_repetition(3):
        return .5, "threefold"
    if b.halfmove_clock >= 100:
        return .5, "fifty_moves"
    return None


def openings():
    panel = json.loads((HERE/"openings.json").read_text())
    pots, boards, seen, ids = defaultdict(list), {}, set(), set()
    for op in panel:
        key = op["opening"]
        b = chess.Board()
        for uci in op["moves"].split():
            m = chess.Move.from_uci(uci)
            require(b.is_legal(m), f"{key} illegal setup move {uci}")
            b.push(m)
            require(not terminal(b), f"{key} terminal setup")
        fingerprint = min((p.board_fen(), p.turn) for p in (b, b.mirror()))
        require(key not in boards and op["game"] not in ids and fingerprint not in seen,
                f"{key} duplicate opening, source or mirrored board")
        require(b.ply()==12 and b.turn and not b.is_check() and b.fen()==op["fen"],
                f"{key} wrong setup, turn or FEN")
        pots[op["format"],op["split"]].append(key)
        boards[key] = b
        seen.add(fingerprint)
        ids.add(op["game"])
    require(len(boards)==84, "Wrong panel size")
    for fmt in FORMATS:
        require(len(pots[fmt,"test"])==26 and len(pots[fmt,"validation"])==16,
                f"{fmt} wrong panel allocation")
    return boards, pots


def pairs(stage, fmt, champs):
    if stage in ("qualify", "field"):
        return list(combinations(FAMILIES[0]+FAMILIES[1], 2))
    if stage == "pilot":
        return [("encoder","decoder"),("g-original","encoder"),("A400","B")]
    if stage == "deep":
        return [("A800","B800"),("A400","A800"),("B400","B800")]
    if stage == "drift":
        return [("S400","B400"),("R400","B400"),("R400","S400")]
    people = STUDENTS if stage=="after" else ("original",)
    return list(product(["g-"+p for p in people], ("encoder","decoder",champs[fmt]["engine"])))


def game(record, start, base, batches, player_times, counts):
    # Copy with the opening history intact. Using its final FEN would miss a repetition.
    b = start.copy(stack=True)
    turns = record["log"]
    require(len(turns)==record["plies"] and turns, "wrong logged length")
    clocks = {True:base, False:base}
    outcome = None
    for i,(uci,ms,raw,repair) in enumerate(turns):
        side = b.turn
        label = record["white" if side else "black"]
        require(outcome is None, f"continued after {outcome} at ply {i}")
        require(b.is_legal(chess.Move.from_uci(uci)), f"illegal move {uci} at ply {i+1}")
        require(isfinite(ms) and ms>0, f"invalid charge at ply {i+1}")
        if label in FAMILIES[1]:
            require(re.fullmatch("[a-h][1-8][a-h][1-8][qrbn]?",raw) and isfinite(repair) and repair>=0,
                    f"invalid raw action or repair time at ply {i+1}")
            ok = raw[:2]!=raw[2:4] and b.is_legal(chess.Move.from_uci(raw))
            require(ok==(raw==uci), f"raw action inconsistent with repair at ply {i+1}")
            counts["repaired"] += int(not ok)
            counts["transformer_turns"] += 1
        else:
            require(raw is None and repair is None, f"unexpected repair at ply {i+1}")
        player_times[label].append(ms)
        batches[i,label].append((ms,repair or 0.))
        clocks[side] -= ms / 1000
        # If the rounded charges straddle zero, consult the saved unrounded balance.
        tol = (i//2+1)*HALF_UNIT_MS/1000 + 1e-9
        if abs(clocks[side]) <= tol:
            counts["borderline_clocks"] += 1
            flagged = record["clock_white" if side else "clock_black"] < 0
        else:
            flagged = clocks[side]<0
        if flagged:
            outcome = (.5 if b.has_insufficient_material(not side) else float(not side), "flag")
            counts["flag_attempts"] += 1
        else:
            b.push_uci(uci)
            outcome = terminal(b)
    for side,key in ((True,"clock_white"),(False,"clock_black")):
        tol = ((len(turns)+int(side))//2)*HALF_UNIT_MS/1000 + 1e-9
        require(abs(record[key]-clocks[side])<=tol, f"{key} differs from cumulative charge")
    require(outcome==(record["white_pts"],record["reason"]), f"actual outcome {outcome}")
    counts[record["reason"]] += 1
    counts["over_512"] += int(len(turns)>512)
    counts["under_10"] += int(len(turns)<10)
    counts["below_1s"] += int(min(clocks.values())<1)


def audit_file(path, stage, fmt, boards, pots, champs, scores, portable=None):
    with gzip.open(path,"rt") as handle:
        data = json.load(handle)
    config, games = data["settings"], data["games"]
    matchups = pairs(stage, fmt, champs)
    split = "validation" if stage in ("qualify","pilot") else "test"
    limit = 4 if stage=="pilot" else None
    hashes={}
    for p in {player for pair in matchups for player in pair}:
        file=weights(p,stage)
        if portable is not None and p.startswith("g-"):
            hashes[p]=portable[p]
            if file.exists():require(digest(file)==hashes[p], f"{p} differs from adapter manifest")
        else:
            hashes[p]=digest(file)
    expected = dict(pairs=[list(p) for p in matchups], hashes=hashes, format=fmt, split=split,
                    code=digest(HERE/"play.py"), openings=digest(HERE/"openings.json"),
                    limit=limit, round=1 if stage=="pilot" else 24, device=config["device"])
    require(config==expected, "restart configuration mismatch in "+
            str([k for k in set(config)|set(expected) if config.get(k)!=expected.get(k)]))
    slots = [(w,b,op) for pair in matchups for op in pots[fmt,split][:limit]
             for w,b in (pair, pair[::-1])]
    require(len(games)==len(slots)==len(set(slots)), "missing, duplicate or extra games")
    counts, charges, batches = Counter(), defaultdict(list), defaultdict(list)
    for index,(g,slot) in enumerate(zip(games,slots)):
        w,b,op = slot
        require((g["white"],g["black"],g["opening"])==slot and g["format"]==fmt,
                f"wrong color, player, opening or order at game {index+1}")
        try:
            game(g,boards[op],FORMATS[fmt],batches,charges,counts)
        except (ValueError, TypeError, KeyError) as error:
            raise ValueError(f"game {index+1} {slot} {error}") from error
        scores[stage,fmt,w,b].append(g["white_pts"])
        scores[stage,fmt,b,w].append(1-g["white_pts"])
    for key,group in batches.items():
        for offset in range(0,len(group),128):
            chunk = group[offset:offset+128]
            require(len({ms for ms,_ in chunk})==1, f"inconsistent batch debit {key}")
            require(sum(r for _,r in chunk)<=sum(t for t,_ in chunk)+len(chunk)*2*HALF_UNIT_MS,
                    f"sum of repair times exceeds total batch time {key}")
    n = sum(map(len,charges.values()))
    debit = sum(map(sum,charges.values()))/1000
    seconds = data["seconds"]
    require(isfinite(seconds) and seconds>=debit-n*HALF_UNIT_MS/1000, "debits exceed run time")
    lengths = [g["plies"] for g in games]
    print(f"{stage:8} {fmt:6} {len(games)} games, {n} attempts, plies min/median/max "
          f"{min(lengths)}/{median(lengths):g}/{max(lengths)}, charged {debit:.2f}/{seconds:.2f} s")
    print("  "+", ".join(f"{k}={v}" for k,v in sorted(counts.items()) if v))
    print("  ms per decision (median/max) "+"  ".join(
        f"{p} {median(t):.2f}/{max(t):.2f}" for p,t in sorted(charges.items())))
    slow = sum(t>1000 for values in charges.values() for t in values)
    if slow or counts["below_1s"] or counts["borderline_clocks"]:
        print(f"  REVIEW {slow} debits over one second, {counts['below_1s']} games with "
              f"under one second left. Least time remaining "
              f"{min(min(g['clock_white'],g['clock_black']) for g in games):.5f} s.")
    if counts["threefold"]*3>=len(games) or counts["over_512"] or counts["under_10"]:
        print("  REVIEW repeated positions or extreme lengths. The arena has no ply cap.")
    if counts["repaired"]*2>counts["transformer_turns"]:
        print("  REVIEW a majority of raw transformer actions needed legal replacement.")
    return charges, seconds, len(games), config["device"]


def tiebreak(name, fmt):
    if name in FAMILIES[1]:
        with (HERE.parent/"transformers/results/comparison.csv").open() as handle:
            return 1-float(next(r for r in csv.DictReader(handle) if r["split"]=="validation"
                           and r["format"]==fmt and r["model"]==name+"_primary")["top1"])
    variant = "direct" if len(name)==1 else "learned_400_d32"
    with (HERE.parent/f"engine/results/sweep/{name[0]}_summary.csv").open() as handle:
        return float(next(r for r in csv.DictReader(handle) if r["format"]==fmt
                          and r["variant"]==variant)["loss"])


def ranking(fmt, times, scores):
    points = {p:sum(sum(values) for (k,f,w,_),values in scores.items()
                    if (k,f,w)==("qualify",fmt,p)) for p in times}
    selected = {}
    for title,family in zip(("engine","transformer"),FAMILIES):
        top = max(points[p] for p in family)
        leaders = [p for p in family if points[p]==top]
        selected[title] = leaders[0] if len(leaders)==1 else min(
            leaders,key=lambda p:(tiebreak(p,fmt),sum(times[p])/len(times[p]),p))
    print("  qualification points out of 160",points,"leaders",selected)
    return selected


def check_summary(scores, path, stages):
    expected = {key for key in scores if key[0] in stages}
    with path.open() as handle:
        for r in csv.DictReader(handle):
            k = (r.get("stage","drift"),r["format"],r["player"],r["opponent"])
            require(k in expected, f"{path.name} extra or duplicate pairing {k}")
            expected.remove(k)
            v = scores[k]
            wdl = tuple(int(r[x]) for x in ("wins","draws","losses"))
            require(len(v)==int(r["games"]) and wdl==(v.count(1.),v.count(.5),v.count(0.))
                    and abs(float(r["score"])-sum(v)/len(v))<1e-10
                    and abs(float(r["win"])-wdl[0]/len(v))<1e-10,
                    f"summary mismatch {path.name} {k}")
    require(not expected, f"missing {len(expected)} rows in {path.name}")
    print(f"Verified all ordered pair results in {path.name}")


def run(complete=False, drift=False, portable=False):
    # Snapshot closed files once. Never inspect *.part, wait for a job or modify a result.
    files = {p.name:p for p in OUT.iterdir() if p.is_file()}
    closed = {(stage,fmt):files[name] for stage,fmt in product(("pilot",)+MAIN+("drift",),FORMATS)
              if (name:=f"{stage}_{fmt}.json.gz") in files}
    require(closed,"No closed tournament logs to audit")
    boards,pots = openings()
    refs=None
    if portable:
        refs=json.loads((HERE/"adapter_digests.json").read_text())
        require(set(refs)=={"g-"+p for p in STUDENTS+("original",)}, "adapter list")
        print("Portable audit checks excluded personal adapters against reference hashes only.")
    print("84 distinct legal starts, 16 validation and 26 test per format")
    champs = json.loads(files["champions.json"].read_text()) if "champions.json" in files else {}
    scores, totals, devices = defaultdict(list), Counter(), set()
    for (stage,fmt),path in closed.items():
        if stage in ("before","after"):
            require(fmt in champs, f"{path.name} needs champions.json")
        try:
            times,seconds,n,device = audit_file(path,stage,fmt,boards,pots,champs,scores,refs)
        except Exception as error:
            raise ValueError(f"{path.name} {error}") from error
        if stage in MAIN:
            devices.add(device)
        totals[stage]+=n
        if stage=="qualify":
            best = ranking(fmt,times,scores)
            if champs:
                require(champs.get(fmt)==best, f"{fmt} wrong champions")
        # Completion times are a weak diagnostic only. Copied logs can have new timestamps.
        required = []
        if stage in ("before","after"):
            required.append("champions.json")
        if stage in ("after","drift"):
            required.append(f"before_{fmt}.json.gz")
        if stage=="after":
            required.extend(f"{k}_{fmt}.json.gz" for k in ("field","deep"))
        for name in required:
            require(name in files, f"{path.name} missing prerequisite {name}")
            if not portable and files[name].stat().st_mtime>path.stat().st_mtime-seconds+1:
                print(f"  WARNING {name} timestamp later than estimated start of {path.name}")
    if champs:
        for fmt in FORMATS:
            require(("qualify",fmt) in closed, f"champions without {fmt} qualification")
            if not portable and closed["qualify",fmt].stat().st_mtime>files["champions.json"].stat().st_mtime+1:
                print(f"WARNING {fmt} qualifier timestamp later than champions")
    if len(devices)>1:
        print("WARNING device changed across main stages",devices)
    if complete:
        require("pairs.csv" in files and champs, "final pair table or champions not present")
        check_summary(scores,files["pairs.csv"],MAIN)
    if drift:
        require("drift.csv" in files and totals["drift"]==312,"incomplete drift schedules or summary")
        check_summary(scores,files["drift.csv"],("drift",))
    absent = [f"{k}_{fmt}" for k,fmt in product(MAIN,FORMATS) if (k,fmt) not in closed]
    if absent:
        print("Not yet committed",", ".join(absent))
    require(not complete or not absent,"incomplete main schedule")
    print(f"PASS for closed files only. Main games {sum(totals[k] for k in MAIN)}/4704, "
          f"pilot {totals['pilot']}, separate drift {totals['drift']}")
    print("Times are amortized per batch.", "File chronology unavailable in extracted archives." if portable else
          "Chronology uses split membership and file times, not recorded per-game timestamps.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--complete",action="store_true",help="Require all ten main logs and pairs.csv")
    parser.add_argument("--drift",action="store_true",help="Also require both drift logs and drift.csv")
    parser.add_argument("--portable",action="store_true",help="Use published adapter digests for missing personal weights and skip file times")
    args=parser.parse_args()
    run(args.complete,args.drift,args.portable)
