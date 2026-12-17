"""Hold the same 16 validation openings and 26 new pairs per format for everyone."""
from pathlib import Path
import csv, gzip, json, random, io, hashlib
import chess, chess.pgn
from ..engine.network import EXCLUDED
HERE=Path(__file__).resolve().parent
P2=HERE.parents[1]/'pipeline_2'
def key(b):
    return min(x.board_fen()+' '+str(x.turn) for x in (b,b.mirror()))
def choose():
    seen=set()
    with gzip.open(P2/'data/processed/positions.csv.gz','rt') as f:
        for r in csv.DictReader(f):seen.add(key(chess.Board(r['fen'])))
    for r in json.loads((HERE.parent/'practice/transfer.json').read_text()):seen.add(key(chess.Board(r['fen'])))
    out=[]
    sample=[json.loads(line) for line in gzip.open(P2/'data/raw/selected_games.jsonl.gz')]
    rng=random.Random(156064);rng.shuffle(sample)
    for stage,n in [('test',26),('validation',16)]:
        for fmt in ['bullet','rapid']:
            eligible=[r for r in sample if r['time_class']==fmt and r['split']==stage and r['url'].split('/')[-1] not in EXCLUDED]
            taken=0
            for r in eligible:
                g=chess.pgn.read_game(io.StringIO(r['pgn']))
                moves=list(g.mainline_moves())
                if len(moves)<12:continue
                b=g.board()
                for m in moves[:12]:b.push(m)
                if key(b) in seen or b.is_game_over() or b.is_check():continue
                # At most one point of material difference. Restrict imbalance before any player acts.
                if abs(sum(w*(len(b.pieces(i,True))-len(b.pieces(i,False))) for i,w in enumerate([0,1,3,3,5,9,0]) if i))>1:continue
                seen.add(key(b))
                out.append(dict(game=r['url'].split('/')[-1],opening=stage[:1]+fmt[:1]+f'{taken:02d}',split=stage,format=fmt,fen=b.fen(),moves=' '.join(m.uci() for m in moves[:12])))
                taken+=1
                if taken==n:break
            print(stage,fmt,taken,'out of',len(eligible))
            assert taken==n
    path=HERE/'openings.json'
    if path.exists():assert json.loads(path.read_text())==out
    path.write_text(json.dumps(out,indent=1)+'\n')
    print(hashlib.sha256(path.read_bytes()).hexdigest())
if __name__=='__main__':choose()
