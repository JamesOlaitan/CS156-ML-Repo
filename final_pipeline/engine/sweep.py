"""Paired validation curves for training checkpoints and test-time search budgets.

The only annotation reuse is the original archived 25k-node *same root* score.
New calls also use full PGN history, the same node limit and reset UCI state.
"""
import argparse
import csv
from collections import defaultdict
import gzip
import hashlib
import io
import json
from pathlib import Path
import time

import chess
import chess.engine
import chess.pgn
import numpy as np
import torch

from .network import HERE, RUN, SEED, load_model
from .search import search, policies
from .selfplay import fresh_ids
from .supervise import rows

PIPE2 = HERE.parents[1] / "pipeline_2"
RAW = PIPE2 / "data/raw/selected_games.jsonl.gz"
STOCKFISH = PIPE2 / ".cache/stockfish/stockfish-macos-universal"
OUT = RUN/"sweep"
TOLERANCE = 0.01
BUDGETS = [(0,0,False)] + [(s,32,False) for s in (25,50,100,200,400,800)] + [
    (400,d,False) for d in (2,4,8,16)] + [(s,32,True) for s in (400,800)]
FIXED = [(400,32,False)]


def write_records(path, records):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp = path.with_suffix(".tmp")
    with temp.open("w") as f:
        writer = csv.DictWriter(f, list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    temp.replace(path)


def digest(key):
    return hashlib.sha256(f"policy-156-{key}".encode()).hexdigest()


def sample(per_format=96):
    valid = set(fresh_ids("validation"))
    by_game = defaultdict(list)
    for i, row in enumerate(rows("validation")):
        if i in valid:
            by_game[row["game_id"]].append(row)
    pool = defaultdict(list)
    for game, candidates in by_game.items():
        chosen = min(candidates, key=lambda r: digest(r["row_id"]))
        pool[chosen["format"]].append(chosen)
    sample_rows = []
    for fmt in ("bullet","rapid"):
        sample_rows.extend(sorted(pool[fmt],key=lambda r:digest(r["game_id"]))[:per_format])
    return sample_rows


def replay(panel):
    by_game = {r["game_id"]:r for r in panel}
    boards = {}
    with gzip.open(RAW,"rt") as f:
        for line in f:
            game = json.loads(line)
            gid = game["url"].rsplit("/",1)[-1]
            if gid not in by_game:
                continue
            r = by_game[gid]
            pgn = chess.pgn.read_game(io.StringIO(game["pgn"]))
            b = pgn.board()
            for move in pgn.mainline_moves():
                if b.ply()==int(r["ply"]):
                    break
                b.push(move)
            assert b.fen()==r["fen"] and not b.is_game_over(), r["row_id"]
            boards[gid] = b
    return [boards[r["game_id"]] for r in panel]


class Judge:
    """Cache new forced searches by archive row and UCI. A row fixes full history."""
    def __init__(self, path, sf):
        self.cache = {}
        for source in dict.fromkeys([path.parent/"forced.jsonl",path]):
            if source.exists():
                with source.open() as f:
                    for row in map(json.loads,f):
                        self.cache[(row["row_id"],row["move"])] = row["expected"]
        self.log = path.open("a")
        self.engine = chess.engine.SimpleEngine.popen_uci(str(sf))
        self.engine.configure({"Threads":1,"Hash":32,"Skill Level":20,
                               "UCI_LimitStrength": False,"UCI_ShowWDL": True})

    def close(self):
        self.engine.quit()
        self.log.close()

    def score(self, r, b, move):
        if move == r["best_move_uci"]:
            return float(r["best_expected_score"])
        if move == r["move_uci"]:
            return float(r["played_expected_score"])
        key = (r["row_id"], move)
        if key not in self.cache:
            line = self.engine.analyse(b,chess.engine.Limit(nodes=25000),
                                       root_moves=[b.parse_uci(move)],game=object())
            assert line["pv"][0].uci()==move
            wdl = line["wdl"].pov(b.turn)
            point = (2*wdl.wins+wdl.draws)/2000
            record = dict(row_id=r["row_id"], fen=r["fen"], move=move, expected=point,
                          wdl=[wdl.wins,wdl.draws,wdl.losses], nodes=line["nodes"],
                          depth=line["depth"], engine=self.engine.id["name"],
                          pv=" ".join(m.uci() for m in line["pv"]))
            print(json.dumps(record), file=self.log, flush=True)
            self.cache[key] = point
        return self.cache[key]


def choose(model, boards, sims, depth, uniform, batch=64):
    predictions = []
    for start in range(0,len(boards),batch):
        batch_boards = boards[start:start+batch]
        then = time.perf_counter()
        if sims:
            results = search(model, batch_boards, sims=sims, depth=depth, uniform=uniform)
            probs = [r.policy for r in results]
        else:
            probs = policies(model,batch_boards)
        ms = (time.perf_counter()-then)*1000/len(batch_boards)
        for i,p in enumerate(probs):
            m = max(p,key=p.get)
            item = dict(move=m, probability=p[m], ms=ms, breadth=0, mean_depth=0., max_depth=0,
                        cap_hits=0, leaves=0, terminal_hits=0)
            if sims:
                r = results[i]
                item.update(breadth=sum(v>0 for v in r.visits.values()),
                            mean_depth=r.mean_depth,max_depth=r.max_depth,cap_hits=r.cap_hits,
                            leaves=r.inputs,terminal_hits=r.terminal_hits)
            predictions.append(item)
    return predictions


def bootstrap(x, idx):
    return np.quantile(x[idx].mean(1),[.025,.975]).tolist()


def summarize(group, label):
    table = []
    for fmt in ("bullet","rapid","pooled"):
        entries = defaultdict(list)
        for r in group:
            if fmt=="pooled" or r["format"]==fmt:
                entries[r["variant"]].append(r)
        n = len(next(iter(entries.values())))
        idx = np.random.default_rng(SEED).integers(n,size=(5000,n))
        losses = {k:np.array([r["loss"] for r in v]) for k,v in entries.items()}
        winning = min(losses,key=lambda k:losses[k].mean())
        means = {k:np.mean([r["ms"] for r in v]) for k,v in entries.items()}
        cheapest = min([k for k in losses if losses[k].mean()<=losses[winning].mean()+TOLERANCE],
                       key=means.get)
        for k,v in entries.items():
            x = losses[k]
            low,high = bootstrap(x,idx)
            gap = x-losses[winning]
            lo,hi = bootstrap(gap,idx)
            relative = x-losses[next(iter(entries))]
            rlo,rhi = bootstrap(relative,idx)
            table.append(dict(model=label,format=fmt, variant=k,n=n,loss=x.mean(),lo=low,hi=high,
                              fastest_within_001=int(k==cheapest), lowest_loss=int(k==winning),
                              delta_best=gap.mean(),gap_lo=lo,gap_hi=hi,
                              delta_first=relative.mean(),delta_lo=rlo,delta_hi=rhi,
                              better_than_first=int((relative<0).sum()),
                              worse_than_first=int((relative>0).sum()),
                              top1=np.mean([r["move"]==r["best_move_uci"] for r in v]),
                              ms=means[k],breadth=np.mean([r["breadth"] for r in v]),
                              mean_depth=np.mean([r["mean_depth"] for r in v]),
                              max_depth=max(r["max_depth"] for r in v),
                              cap_rate=sum(r["cap_hits"] for r in v)/(n*max(1,v[0]["sims"]))))
    return table


def run(label, settings, device, sf, per_format=96):
    OUT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    panel = sample(per_format)
    boards = replay(panel)
    fields = ("row_id","game_id","format","fen","best_move_uci","best_expected_score",
              "move_uci","played_expected_score")
    selected = [{k:r[k] for k in fields} for r in panel]
    write_records(OUT/f"panel_{per_format}.csv",selected)
    assert not any(b.is_repetition(3) or b.is_fifty_moves() for b in boards)
    cache = "supplement.jsonl" if label in ("supervised","anchored") else "forced.jsonl"
    judge = Judge(OUT/cache,sf)
    data = []
    try:
        for variant, path, (sims,depth,uniform) in settings:
            model = load_model(path, device=device)
            # Warm the same batch shape before measuring throughput for this setting.
            choose(model, boards[:64], min(sims,8), depth, uniform)
            predicted = choose(model, boards, sims, depth, uniform)
            for r, b, pred in zip(selected, boards, predicted):
                score = judge.score(r,b,pred["move"])
                data.append(dict(model=label, variant=variant, sims=sims, depth=depth,
                                 uniform=uniform, device=device, expected=score,
                                 loss=max(0.,float(r["best_expected_score"])-score), **r, **pred))
            print(label,variant,"mean loss",np.mean([r["loss"] for r in data[-len(panel):]]),flush=True)
        write_records(OUT/f"{label}_decisions.csv",data)
        write_records(OUT/f"{label}_summary.csv",summarize(data,label))
    finally:
        judge.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models",nargs="+",default=["A","B"])
    p.add_argument("--device",default="cpu")
    p.add_argument("--per-format",type=int,default=96)
    p.add_argument("--sf",type=Path,default=STOCKFISH)
    opts = p.parse_args()
    for name in opts.models:
        if name=="epochs":
            settings = [(path.stem,path,(0,0,False)) for path in sorted((RUN/"epochs").glob("*.pt"))]
        elif name=="forks":
            settings = [(name,RUN/"forks"/(name+".pt"),FIXED[0])
                        for name in ("base","s200","s800","cap2","cap4","cap8")]
        elif name in ("A_curve","B_curve"):
            initial = "init" if name[0]=="A" else "supervised"
            settings = [("r000",initial,(0,0,False))]
            settings.extend((path.stem,path,(0,0,False)) for path in sorted((RUN/name[0]).glob("r*.pt")))
        else:
            settings = [(("uniform" if u else "learned")+f"_{s}_d{d}" if s else "direct",
                         name,(s,d,u)) for s,d,u in BUDGETS]
        run(name,settings,opts.device,opts.sf,opts.per_format)


if __name__=="__main__":
    main()
