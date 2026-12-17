"""Batched, deterministic chess matches. All competitors play legal moves from the same openings."""
import json, time, argparse, hashlib, gzip
from collections import Counter,defaultdict
from pathlib import Path
from itertools import combinations, product
import numpy as np
import chess, torch
from .. import engine,transformers
from ..ghost import Ghost
from .panel import HERE
OUT=HERE/'results'
OUT.mkdir(parents=True,exist_ok=True)
PLAYERS=['A','A400','B','B400','encoder','decoder']
GHOSTS=['original','A','B','combined','transformer','practical']
BASE={'bullet':60.,'rapid':600.}
PANEL=json.loads((HERE/'openings.json').read_text())
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def checkpoint(name,round_no):
    if name.startswith('g-'):return HERE.parent/'ghost/weights'/(name[2:]+'.pt')
    if name in ('encoder','decoder'):return HERE.parent/'transformers/results/primary'/(name+'.pt')
    return HERE.parent/'engine/results'/name[0]/f'r{round_no:03d}.pt'
def agent(name,round_no,device):
    if name.startswith('g-'):return Ghost(name[2:],device=device)
    if name in ('encoder','decoder'):return transformers.load_model(name,device)
    return engine.load_model(checkpoint(name,round_no),device)
def choose(model,name,boards,fmt,own,opp):
    if name in ('encoder','decoder'):
        items=transformers.decisions(model,boards)
        return [(r['uci'],r['raw_uci'],round(r['repair_ms'],5)) for r in items]
    if name.startswith('g-'):policies=model.policies(boards,fmt,own,opp)
    else:policies=engine.policies(model,boards,sims=int(name[1:] or '0'),depth=32)
    return [(max(p,key=p.get),None,None) for p in policies]
class Game:
    def __init__(self,pair,op,swap):
        self.white,self.black=pair[::(-1 if swap else 1)]
        self.op=op;self.fmt=op['format'];self.b=chess.Board()
        for m in op['moves'].split():self.b.push_uci(m)
        assert self.b.fen()==op['fen']
        self.seen=Counter()
        for b in [self.b.copy()]:
            while True:
                self.seen[b._transposition_key()]+=1
                if not b.move_stack:break
                b.pop()
        self.clocks=[BASE[self.fmt]]*2
        self.log=[];self.outcome=None
    def player(self):return self.white if self.b.turn else self.black
    def add(self,result,ms):
        move,raw,repair=result; turn=self.b.turn
        assert self.b.is_legal(chess.Move.from_uci(move))
        self.clocks[turn]-=ms/1000
        self.log.append([move,round(ms,5),raw,repair])
        if self.clocks[turn]<0:
            self.outcome=(.5 if self.b.has_insufficient_material(not turn) else float(not turn),'flag')
            return
        self.b.push_uci(move)
        self.seen[self.b._transposition_key()]+=1
        outcome=self.b.outcome()
        if outcome:
            self.outcome=(.5 if outcome.winner is None else float(outcome.winner),outcome.termination.name.lower())
        elif self.seen[self.b._transposition_key()]>=3:self.outcome=(.5,'threefold')
        elif self.b.halfmove_clock>=100:self.outcome=(.5,'fifty_moves')
    def encode(self):
        return dict(white=self.white,black=self.black,format=self.fmt,opening=self.op['opening'],white_pts=self.outcome[0],
                    reason=self.outcome[1],plies=len(self.log),clock_white=self.clocks[1],clock_black=self.clocks[0],log=self.log)
def run(pairs,fmt,split,name,round_no=24,device='mps',limit=None):
    openings=[p for p in PANEL if p['format']==fmt and p['split']==split][:limit]
    models=sorted(set(m for pair in pairs for m in pair))
    hashes={m:digest(checkpoint(m,round_no)) for m in models}
    config={'pairs':[list(p) for p in pairs],'openings':digest(HERE/'openings.json'),'hashes':hashes,
            'split':split,'device':device,'format':fmt,'round':round_no,'limit':limit,'code':digest(__file__)}
    path=OUT/f'{name}_{fmt}.json.gz'
    if path.exists():
        with gzip.open(path,'rt') as f:old=json.load(f)
        if old['settings']!=config:raise ValueError(f'Config changed: {path}')
        return old['games']
    # No sampling or stochastic opening changes. Reverse each color exactly once.
    games=[Game(pair,op,swap) for pair,op,swap in product(pairs,openings,[False,True])]
    active=games[:];start=time.perf_counter();turn=0
    agents={m:agent(m,round_no,device) for m in models}
    for m,model in agents.items():choose(model,m,[games[0].b]*4,fmt,[BASE[fmt]]*4,[BASE[fmt]]*4)
    print(name,fmt,len(games),'starting',round(time.perf_counter()-start,1),flush=True)
    while active:
        groups=defaultdict(list)
        for g in active:groups[g.player()].append(g)
        for label,group in groups.items():
            for pos in range(0,len(group),128):
                batch=group[pos:pos+128]
                bs=[g.b for g in batch]
                own=[g.clocks[g.b.turn] for g in batch];opp=[g.clocks[not g.b.turn] for g in batch]
                t=time.perf_counter()
                moves=choose(agents[label],label,bs,fmt,own,opp)
                elapsed=1000*(time.perf_counter()-t)/len(batch)
                for g,m in zip(batch,moves,strict=True):g.add(m,elapsed)
        active=[g for g in active if not g.outcome]
        turn+=1
        if turn%20==0:print(name,fmt,turn,len(active),round(time.perf_counter()-start,1),flush=True)
    records=[g.encode() for g in games]
    elapsed=time.perf_counter()-start
    print(name,fmt,len(records),sum(r['plies'] for r in records),round(elapsed,2),Counter(r['reason'] for r in records),flush=True)
    with gzip.open(path.with_suffix('.part'),'wt') as f:json.dump(dict(settings=config,games=records,seconds=elapsed),f)
    path.with_suffix('.part').replace(path)
    return records
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('stage',choices=['pilot','qualify','field','before','after','deep'])
    ap.add_argument('--device',default='mps')
    ap.add_argument('--formats',nargs='+',default=['bullet','rapid'])
    args=ap.parse_args()
    torch.set_num_threads(1)
    for fmt in args.formats:
        k=args.stage
        if k=='pilot':
            run([('encoder','decoder'),('g-original','encoder'),('A400','B')],fmt,'validation','pilot',round_no=1,device=args.device,limit=4)
        elif k in ['qualify','field']:
            run(list(combinations(PLAYERS,2)),fmt,'validation' if k=='qualify' else 'test',k,device=args.device)
        elif k=='deep':
            run([('A800','B800'),('A400','A800'),('B400','B800')],fmt,'test',k,device=args.device)
        else:
            pick=json.loads((OUT/'champions.json').read_text())[fmt]
            if k=='after':assert (OUT/f'before_{fmt}.json.gz').exists()
            players=GHOSTS[1:] if k=='after' else GHOSTS[:1]
            opps=['encoder','decoder',pick['engine']]
            run(list(product(['g-'+p for p in players],opps)),fmt,'test',k,device=args.device)
if __name__=='__main__':main()
