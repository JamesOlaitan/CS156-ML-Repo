"""Compare a transparent top-two rule against the three transcribed reviews."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import threading

import chess.engine
import chess.pgn

ROOT=Path(__file__).resolve().parent
DEFAULT_ENGINE=ROOT.parents[2]/"pipeline_2/.cache/stockfish/stockfish-macos-universal"
BUDGETS=(25000,125000,500000)
GRID=(.05,.10,.15,.20,.25,.30,.35,.40,.45,.50)
SCORES=ROOT/"review_gaps.csv"


def positions():
    with (ROOT/"reviewed_moves.csv").open() as f:
        for r in csv.DictReader(f):
            if r["ply"]=="1":
                with (ROOT/(r["game"]+".pgn")).open() as src:
                    g=chess.pgn.read_game(src)
                assert not g.errors
                board=g.board()
                moves=list(g.mainline_moves())
            m=moves[int(r["ply"])-1]
            assert board.san(m)==r['san'] and (board.turn==(r["side"]=="White"))
            if r['badge']!="Excluded":
                yield r,board.copy()
            board.push(m)


def top_pair(e,b,budget):
    def search(options=None):
        info=e.analyse(b,chess.engine.Limit(nodes=budget),root_moves=options,game=object())
        return info["pv"][0],info["wdl"].pov(b.turn).expectation()
    first,s1=search()
    pool=[m for m in b.legal_moves if m!=first]
    if not pool:
        return dict(best=b.san(first),second="",top_score=s1,second_score="",gap="")
    second,s2=search(pool)
    return dict(best=b.san(first),second=b.san(second),top_score=s1,second_score=s2,gap=round(s1-s2,5))


def collect(exe,workers):
    pool_local=threading.local()
    engines=[]
    def evaluate(job):
        r,b,budget=job
        if not hasattr(pool_local,"engine"):
            e=chess.engine.SimpleEngine.popen_uci(str(exe))
            engines.append(e)
            e.configure({'Threads':1,'Hash':32,'UCI_ShowWDL':True})
            assert e.id['name']=='Stockfish 19'
            pool_local.engine=e
        return dict(**r,nodes=budget,**top_pair(pool_local.engine,b,budget))
    try:
        with SCORES.open("w") as f,ThreadPoolExecutor(max_workers=workers) as pool:
            header=None
            for budget in BUDGETS:
                for row in pool.map(evaluate,((r,b,budget) for r,b in positions())):
                    if not header:
                        header=csv.DictWriter(f,fieldnames=list(row))
                        header.writeheader()
                    header.writerow(row)
                    if row['badge']=='Great':
                        print(row['game'],row['ply'],row['san'],budget,row['best'],row['second'],row['gap'],flush=True)
                f.flush()
    finally:
        for engine in engines:
            engine.quit()


def summary(rows,threshold):
    marked=[x for x in rows if x['san']==x['best'] and x['second'] and float(x['gap'])>=threshold]
    true=sum(x['badge']=='Great' for x in marked)
    n=sum(x['badge']=='Great' for x in rows)
    fp=len(marked)-true
    return dict(moves=len(rows),great=n,found=true,missed=n-true,other_marked=fp,
                precision=round(true/max(1,len(marked)),4),recall=round(true/max(1,n),4),
                f1=round(2*true/max(1,len(marked)+n),4))


def grid():
    with SCORES.open() as f:
        table=list(csv.DictReader(f))
    reports=[]
    for budget in BUDGETS:
        for group in ("new","prior","all","personal"):
            rows=[r for r in table if int(r['nodes'])==budget and
                  (group=="all" or group=="personal" and r["side"]=="White"
                   or group=="new" and r['game']!="189770687526"
                   or group=="prior" and r['game']=="189770687526")]
            for t in GRID:
                reports.append(dict(sample=group,nodes=budget,cutoff=t,**summary(rows,t)))
    return reports


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--engine",type=Path,default=DEFAULT_ENGINE)
    a.add_argument("--workers",type=int,default=4)
    a.add_argument("--rebuild",action="store_true")
    opts=a.parse_args()
    if opts.rebuild:
        collect(opts.engine,opts.workers)
    results=grid()
    with (ROOT/"thresholds.csv").open("w") as f:
        writer=csv.DictWriter(f,fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
        for r in results:
            if r['sample']=='all': print(r['nodes'],r['cutoff'],r['found'],r['other_marked'],r['f1'])
