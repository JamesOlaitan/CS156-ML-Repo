"""Select 60 full-clock games and attach Stockfish flags to every note-producing ply."""
import sys
# Calling a script named select.py directly would otherwise shadow Python's select module.
if not __package__:
    import os
    if sys.path and os.path.abspath(sys.path[0])==os.path.dirname(os.path.abspath(__file__)):
        sys.path.pop(0)
    sys.path.insert(0,os.path.abspath(os.path.join(os.path.dirname(__file__),"../../..")))

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import random
from statistics import mean
from time import monotonic

import chess
import chess.engine
import chess.pgn

from final_pipeline.music.score_game import ARCHIVE, measure
from final_pipeline.music.detector.calibration import DEFAULT_ENGINE
from final_pipeline.music.detector.score_moves import great_move, SEARCH

HERE = Path(__file__).resolve().parent
SCORES = HERE/"scores"
POSITIONS = ARCHIVE.parents[1]/"processed"/"positions.csv.gz"
SEED = 1561216
EXCLUDE = {"149621891317","189258573984","189259932020","189770687526",
           "78419397331","172037106276","187888491336","187561403378",
           "5884418300","5227098857","187559924502","172363261062"}


def write_csv(path,rows):
    tmp = path.with_suffix(".part")
    with tmp.open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def archive():
    with gzip.open(ARCHIVE,"rt") as archive_file:
        return {g["url"].rstrip("/").rsplit("/",1)[-1]:g for g in map(json.loads,archive_file)}


def candidates(files,min_plies=48,max_plies=140):
    proxy = defaultdict(list)
    with gzip.open(POSITIONS,"rt") as f:
        for row in csv.DictReader(f):
            proxy[row["game_id"]].append(float(row["expected_score_loss"]))
    eligible = []
    for gid,meta in files.items():
        if gid in EXCLUDE or gid not in proxy or meta["time_control"] not in ("60","600"):
            continue
        game = chess.pgn.read_game(io.StringIO(meta["pgn"]))
        plies = list(game.mainline())
        if game.errors or not min_plies<=len(plies)<=max_plies or any(node.clock() is None for node in plies):
            continue
        if game.headers["Result"] not in ("1-0","0-1"):
            continue
        if game.board().fen()!=chess.STARTING_FEN:
            continue
        side = meta["player_side"]
        won = (side=="white")== (game.headers["Result"]=="1-0")
        eligible.append(dict(game_id=gid,format=meta["time_class"],side=side,outcome="win" if won else "loss",
                             plies=len(plies),base=int(meta["time_control"]),split=meta["split"],
                             sampled_turns=len(proxy[gid]),sampled_loss=mean(proxy[gid]),
                             result=game.headers["Result"],url=meta["url"]))
    return eligible


def select(files):
    rows = candidates(files)
    rng = random.Random(SEED)
    sampled = []
    audit = {}
    for fmt in ["bullet","rapid"]:
        for result in ["win","loss"]:
            subset = [r for r in rows if r["format"]==fmt and r["outcome"]==result]
            # Within each format and result, balance the five sorted loss quintiles.
            ordered = sorted(subset,key=lambda r:(r["sampled_loss"],r["game_id"]))
            assert len(ordered)>=15
            audit[fmt+"_"+result] = len(ordered)
            for j in range(5):
                block = ordered[len(ordered)*j//5:len(ordered)*(j+1)//5]
                sampled.extend(dict(r,loss_quintile=j+1) for r in rng.sample(block,3))
    rng.shuffle(sampled)
    assert len(set(r["game_id"] for r in sampled))==60
    print("Eligible",audit,"selected",len(sampled),"plies",sum(r["plies"] for r in sampled),flush=True)
    (HERE/"selection_audit.json").write_text(json.dumps({
        "seed":SEED,"eligible_by_group":audit,"exclude":sorted(EXCLUDE),
        "raw_sha256":hashlib.sha256(ARCHIVE.read_bytes()).hexdigest(),
        "table_sha256":hashlib.sha256(POSITIONS.read_bytes()).hexdigest(),
        "selection":"3 seeded games per format, result and within-group quintile of sampled pre-study personal loss",
        "error_threshold":.10,"error_nodes":25000,"great_threshold":.25,"great_nodes":SEARCH
    },indent=2)+"\n")
    return sampled


def gap(e,board,move):
    """Equivalent flag to detector.top_pair. The alternative is unnecessary on a mismatch."""
    def choice(pool=None):
        info = e.analyse(board,chess.engine.Limit(nodes=SEARCH),root_moves=pool,game=object())
        return info["pv"][0],info["wdl"].pov(board.turn).expectation()
    best,top = choice()
    if best!=move:
        return False
    alternatives = [m for m in board.legal_moves if m!=best]
    if not alternatives:
        return False
    second,other = choice(alternatives)
    return great_move(board.san(move),board.san(best),board.san(second),round(top-other,5))


def summary(row,score):
    move_rows = score["moves"]
    assert int(row["plies"])==len(move_rows) and score["nodes"]==25000 and score["engine"]=="Stockfish 19"
    own = row["side"]=="white"
    result = dict(row)
    for label,group in [("own",[r for r in move_rows if r["white"]==own]),
                        ("opponent",[r for r in move_rows if r["white"]!=own]),("all",move_rows)]:
        assert all(type(r["great"]) is bool and type(r["error"]) is bool for r in group)
        errors = sum(r["error"] for r in group)
        great = sum(r["great"] for r in group)
        category = ("both" if great else "errors") if errors else ("great" if great else "neither")
        result.update({label+"_moves":len(group), label+"_mean_loss":mean(r["loss"] for r in group),
                       label+"_great":great,label+"_errors":errors,label+"_category":category})
    return result


def score_one(row,meta,exe):
    out = SCORES/(row["game_id"]+".json")
    if out.exists():
        return summary(row,json.loads(out.read_text()))
    game = chess.pgn.read_game(io.StringIO(meta["pgn"]))
    assert not game.errors
    data = measure(game,str(exe),25000)
    board = game.board()
    with chess.engine.SimpleEngine.popen_uci(str(exe)) as e:
        e.configure({"Threads":1,"Hash":32,"UCI_ShowWDL":True})
        assert e.id["name"]=="Stockfish 19"
        for event,m in zip(data["moves"],game.mainline_moves(),strict=True):
            assert event["uci"]==m.uci() and event["white"]==board.turn
            event["error"] = event["loss"]>=.10
            event["great"] = gap(e,board,m) and not event["error"]
            board.push(m)
    completed = summary(row,data)
    tmp = out.with_suffix(".part")
    tmp.write_text(json.dumps(data,indent=2)+"\n")
    tmp.replace(out)
    return completed


def verify(rows,source,manifest_path=HERE/'manifest.csv'):
    """Replay every saved event and compare its notation, clocks and flags with the PGN."""
    count = 0
    with manifest_path.open() as f:
        manifest = {r["game_id"]:{k:v for k,v in r.items() if k!="selected"} for r in csv.DictReader(f)}
    assert len(manifest)==len(rows)
    schema = set(json.loads((HERE.parent/"149621891317.json").read_text())["moves"][0]) | {"great","error"}
    for row in rows:
        gid = row["game_id"]
        score = json.loads((SCORES/(gid+".json")).read_text())
        assert set(score)=={"engine","nodes","moves"}
        scanned = summary(row,score)
        assert {k:str(v) for k,v in scanned.items()}==manifest[gid]
        game = chess.pgn.read_game(io.StringIO(source[gid]["pgn"]))
        assert not game.errors and row["side"]==source[gid]["player_side"]
        clocks = [int(row["base"])]*2
        board = game.board()
        for i,(event,node) in enumerate(zip(score["moves"],game.mainline(),strict=True),start=1):
            assert set(event)==schema
            assert event["ply"]==i and event["uci"]==node.move.uci() and event["san"]==board.san(node.move)
            assert event["white"]==board.turn and event["check"]==board.gives_check(node.move)
            assert event["capture"]==board.is_capture(node.move) and event["piece"]==board.piece_at(node.move.from_square).symbol().upper()
            assert event["elapsed"]==round(clocks[board.turn]-node.clock(),3)
            clocks[board.turn] = node.clock()
            assert event["w"]==clocks[chess.WHITE] and event["b"]==clocks[chess.BLACK]
            assert event["loss"]==round(max(0,event["best_score"]-event["played_score"]),5)
            assert event["error"]==(event["loss"]>=.1) and not (event["great"] and event["error"])
            board.push(node.move)
            count+=1
    print("Verified",len(rows),"games and",count,"plies",flush=True)


def run(args):
    start = monotonic()
    SCORES.mkdir(parents=True,exist_ok=True)
    source = archive()
    path = HERE/"selection.csv"
    if not path.exists():
        write_csv(path,select(source))
    with path.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows)==60 and not any(r["game_id"] in EXCLUDE for r in rows)
    if args.select_only:
        return
    if args.verify_only:
        return verify(rows,source)
    done = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(score_one,r,source[r["game_id"]],args.engine) for r in rows]
        for job in as_completed(jobs):
            result = job.result()
            done[result["game_id"]] = result
            write_csv(HERE/"manifest.csv",[done[r["game_id"]] for r in rows if r["game_id"] in done])
            print(len(done),"of",len(rows),result["game_id"],result["format"],result["plies"],
                  result["own_category"],"elapsed seconds",round(monotonic()-start,1),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--engine",type=Path,default=DEFAULT_ENGINE)
    p.add_argument("--select-only",action="store_true")
    p.add_argument("--verify-only",action="store_true")
    run(p.parse_args())
