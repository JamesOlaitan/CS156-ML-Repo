"""Assign new source games to matched practice blocks and disjoint teaching sets."""
from pathlib import Path
import csv, gzip, hashlib, json, io, random
from collections import Counter,defaultdict
import chess,chess.pgn,pyzstd
HERE=Path(__file__).resolve().parent
P2=HERE.parents[1]/'pipeline_2'
ARCHIVE=P2/'.cache/lichess_db_puzzle.csv.zst'
CACHE=HERE.parents[1]/'tmp/practice'
SEED=1561216
TAGS={'fork':{'fork'},'defender':{'deflection','capturingDefender'},'clearance':{'discoveredAttack','clearance','discoveredCheck'},'kingside':{'kingsideAttack'},'pin':{'pin'}}
THEMES=list(TAGS)
X=chess
SLIDERS=(X.ROOK,X.QUEEN,X.BISHOP)
def key(b):
    # Piece placement and player, ignoring clocks, castling and en passant.
    return min(b.board_fen()+str(b.turn),b.mirror().board_fen()+str(not b.turn))
def history():
    seen=set(); games=set()
    def walk(obj):
        if isinstance(obj,list):
            for t in obj:walk(t)
        if not isinstance(obj,dict):return
        if 'fen' in obj:seen.add(key(X.Board(obj['fen'])))
        if 'source_game' in obj:games.add(obj['source_game'])
        for v in obj.values():
            if isinstance(v,(dict,list)):walk(v)
    for f in list((P2/'.cache/curriculum').glob('*/plan.json'))+[P2/'experiment/trial_key.json']:
        walk(json.loads(f.read_text()))
    with gzip.open(P2/'data/processed/positions.csv.gz','rt') as file:
        for row in csv.DictReader(file):
            seen.add(key(X.Board(row['fen'])))
    for f in (HERE.parent/'music').rglob('*.pgn'):
        g=X.pgn.read_game(io.StringIO(f.read_text()))
        b=g.board()
        for m in g.mainline_moves():
            b.push(m);seen.add(key(b))
    return seen,games

def classify(b,m,theme):
    us=b.turn
    enemy=not us
    before=b.copy(stack=False)
    b.push(m)
    try:
        dest=m.to_square
        targets=lambda bd,sq,col: {s for s in bd.attacks(sq) if bd.color_at(s)==col}
        attacks=targets(b,dest,enemy)
        if theme=='fork':
            strong=[s for s in attacks if b.piece_type_at(s)!=X.PAWN]
            return len(strong)>=2
        if theme=='clearance':
            for s in X.scan_forward(b.occupied_co[us]):
                if s==dest or b.piece_type_at(s) not in SLIDERS:continue
                for q in targets(b,s,enemy)-targets(before,s,enemy):
                    if X.between(s,q)&X.BB_SQUARES[m.from_square]:return True
            return False
        if theme=='defender':
            if before.is_capture(m) and before.piece_type_at(dest)!=X.KING:
                if any(before.is_attacked_by(us,sq) for sq in targets(before,dest,enemy)):
                    return True
            return False
        if theme=='kingside':
            king=b.king(enemy)
            return X.square_file(king)>=5 and (b.is_check() or X.square_distance(dest,king)<=2)
        if theme=='pin':
            return any(b.is_pinned(enemy,s) for s in X.scan_forward(b.occupied_co[enemy]))
        return False
    finally:b.pop()

def pool():
    items=defaultdict(list)
    with pyzstd.open(ARCHIVE,'rt') as f:
        for i,r in enumerate(csv.DictReader(f)):
            if i>=800000:break
            tags=set(r['Themes'].split())
            if 'middlegame' not in tags or 'mate' in tags or not 1150<=int(r['Rating'])<=1800:continue
            if int(r['Popularity'])<72 or int(r['NbPlays'])<40:continue
            themes=[t for t in TAGS if tags&TAGS[t]]
            if len(themes)>1:continue
            theme=themes[0] if themes else 'general'
            if len(items[theme])>4200:continue
            b=X.Board(r['FEN']);ms=r['Moves'].split()
            b.push_uci(ms[0])
            if b.is_check() or b.fullmove_number<11 or len(ms)<4 or b.legal_moves.count()<8:continue
            line=ms[1:]
            if any(len(m)>4 for m in line):continue
            m=X.Move.from_uci(line[0])
            if not b.is_legal(m):continue
            direct=classify(b,m,theme)
            game=r['GameUrl'].split('/')[-1].split('#')[0]
            if game in ('black','white'):game=r['GameUrl'].split('/')[-2]
            items[theme].append(dict(id=r['PuzzleId'],source_game=game,theme=theme,fen=b.fen(),
               line=line,solution=line[0],rating=int(r['Rating']),direct=direct,tags=sorted(tags),key=key(b)))
    return items

def generate():
    CACHE.mkdir(exist_ok=True,parents=True)
    f=CACHE/'pool.json'
    data=json.loads(f.read_text()) if f.exists() else pool()
    if not f.exists():f.write_text(json.dumps(data))
    seen,games=history()
    print('prior positions',len(seen),'prior games',len(games))
    for theme,a in data.items():
        print(theme,len(a),Counter((p['direct'],p['fen'].split()[1]) for p in a if 1250<=p['rating']<=1550))
    rng=random.Random(SEED)
    used=set();chosen=[]
    def available(p):
        return p['key'] not in seen and p['source_game'] not in games and p['id'] not in used
    def save(p,split,**kw):
        assert available(p)
        games.add(p['source_game']);seen.add(p['key']);used.add(p['id'])
        u=dict(p,split=split,**kw);u.pop('key')
        chosen.append(u)
    for theme in THEMES:
        grp=data[theme];rng.shuffle(grp)
        for i,level in enumerate([1275,1325,1375,1425,1475,1525]):
            direct=i not in (2,3)
            side='wb'[i%2]
            eligible=[p for p in grp if available(p) and p['fen'].split()[1]==side and p['direct']==direct and 1250<=p['rating']<=1550]
            # Triplets from same puzzle length bucket and similar rating.
            opts=[]
            for j in [3,5,7]:
                batch=sorted((p for p in eligible if min(7,len(p['line']))==j),key=lambda p:p['rating'])
                for k in range(len(batch)-2):
                    tri=batch[k:k+3]
                    if len({p['key'] for p in tri})<3 or len({p['source_game'] for p in tri})<3:continue
                    width=tri[-1]['rating']-tri[0]['rating']
                    opts.append((abs(tri[1]['rating']-level)+width*2,rng.random(),tri))
            if not opts:raise RuntimeError((theme,i,len(eligible)))
            tri=min(opts)[-1]
            rng.shuffle(tri)
            for p,phase in zip(tri,['baseline','immediate','retention']):
                save(p,'human',phase=phase,triplet=f'{theme}-{i+1}')
        if theme!='pin':
            for i in range(16):
                pool_i=[p for p in grp if available(p) and p['direct'] and len(p['line'])<=5
                        and 1250<=p['rating']<=1600 and p['fen'].split()[1]=='wb'[i%2]]
                if not pool_i:raise RuntimeError((theme,'lesson'))
                save(pool_i[0],'lesson')
    for theme in THEMES+['general']:
        grp=data[theme];rng.shuffle(grp)
        for split,n in [('test',64),('validation',64),('train',256)]:
            for i in range(n):
                sel=next((p for p in grp if p['fen'].split()[1]=='wb'[i%2] and available(p)),None)
                if sel is None:raise RuntimeError(theme)
                save(sel,split)
    tests=[p for p in chosen if p['split']=='human']
    assert len(tests)==90
    print(Counter((p['theme'],p['phase']) for p in tests))
    print('max spread',max(max(p['rating'] for p in tests if p['triplet']==t)-min(p['rating'] for p in tests if p['triplet']==t) for t in {p['triplet'] for p in tests}))
    for p in chosen:
        b=X.Board(p['fen'])
        for mv in p['line']:b.push_uci(mv)
    for name,records in [('transfer',[p for p in chosen if p['split']!='lesson']),('examples',[p for p in chosen if p['split']=='lesson'])]:
        out=HERE/(name+'.json');blob=json.dumps(records,sort_keys=True,indent=1)+'\n'
        if out.exists() and out.read_text()!=blob:raise RuntimeError('Frozen file changed')
        out.write_text(blob)
        print(out,hashlib.sha256(blob.encode()).hexdigest())
if __name__=='__main__':generate()
