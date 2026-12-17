"""Find the first different move in each original/combined rematch, then hold clocks fixed.

This is a descriptive post-match check on the two selected opponents. The inputs
are recorded tournament moves and charges only. No personal trial is read.
"""
from pathlib import Path
import json,gzip
import numpy as np
import pandas as pd
import chess

HERE=Path(__file__).resolve().parent
OUT=HERE/'results'
def games(fmt,stage,player,opponents):
    with gzip.open(OUT/f'{stage}_{fmt}.json.gz','rt') as log:
        matches=json.load(log)['games']
    keep={}
    for g in matches:
        for main,opp in [('white','black'),('black','white')]:
            if g[main]==player and g[opp] in opponents:
                key=(g['opening'],main,g[opp])
                assert key not in keep
                keep[key]=g
    assert len(keep)==104
    return keep

def compare(fmt):
    # Both games start with the same opening and full clocks.
    pool=json.loads((OUT/'champions.json').read_text())[fmt].values()
    orig=games(fmt,'before','g-original',pool)
    trained=games(fmt,'after','g-combined',pool)
    fen={r['opening']:r['fen'] for r in json.loads((HERE/'openings.json').read_text())}
    assert set(orig)==set(trained)
    rows=[]
    for key in sorted(orig):
        code,col,opp=key
        a,b=orig[key],trained[key]
        board=chess.Board(fen[code])
        base=60. if fmt=='bullet' else 600.
        timing=[np.array([base,base]) for _ in range(2)]
        val=lambda g: g['white_pts'] if col=='white' else 1-g['white_pts']
        r=dict(format=fmt,opening=code,color=col,opponent=opp,before=val(a),after=val(b),
               first='identical',turn=0)
        for i,(m,n) in enumerate(zip(a['log'],b['log'])):
            if m[0]!=n[0]:
                actor='ghost' if board.turn==(col=='white') else 'opponent'
                r.update(first=actor,turn=board.fullmove_number,fen=board.fen(),original=m[0],combined=n[0],
                         original_san=board.san(board.parse_uci(m[0])),combined_san=board.san(board.parse_uci(n[0])),
                         own_old=timing[0][int(board.turn)],opp_old=timing[0][int(not board.turn)],
                         own_new=timing[1][int(board.turn)],opp_new=timing[1][int(not board.turn)])
                break
            for clock,turn in zip(timing,[m,n]):clock[int(board.turn)]-=turn[1]/1000
            board.push_uci(m[0])
        if r['first']=='identical' and (len(a['log'])!=len(b['log']) or val(a)!=val(b)):
            assert 'flag' in [a['reason'],b['reason']]
            r['first']='clock'
        rows.append(r)
    return pd.DataFrame(rows)

def fixed_clocks(data):
    from ..ghost import Ghost
    import torch
    torch.set_num_threads(1)
    check=data[data['first']=='ghost'].copy()
    for player in ('original','combined'):
        model=Ghost(player,device='cpu')
        for fmt,g in check.groupby('format'):
            for at in range(0,len(g),64):
                rows=g.iloc[at:at+64]
                boards=[chess.Board(fen) for fen in rows.fen]
                for clock in ['old','new']:
                    policies=model.policies(boards,fmt,rows['own_'+clock].to_list(),rows['opp_'+clock].to_list())
                    check.loc[rows.index,player+'_'+clock]=[max(p,key=p.get) for p in policies]
                    if clock=='old':
                        for move in ['original','combined']:
                            check.loc[rows.index,'p_'+player+'_'+move]=[p[m] for p,m in zip(policies,rows[move])]
    check['stable']=(check.original_old==check.original)&(check.original_new==check.original)&(
                     check.combined_old==check.combined)&(check.combined_new==check.combined)
    return check

def grade(check):
    from ..ghost.referee import Referee
    with Referee(nodes=25_000) as sf:
        for i,r in check.iterrows():
            for player in ('original','combined'):
                move=r[player]
                info=sf.inspect(r.fen,move)[move]
                check.loc[i,'sf_'+player]=info['score']
                check.loc[i,'line_'+player]=' '.join(info['line'][:8])
    check['change']=check.sf_combined-check.sf_original
    return check

def main():
    raw=pd.concat([compare(fmt) for fmt in ['bullet','rapid']],ignore_index=True)
    raw.to_csv(OUT/'divergences.csv',index=False)
    checked=grade(fixed_clocks(raw))
    checked.to_csv(OUT/'fixed_clocks.csv',index=False)
    print(raw.groupby(['format','opponent','first']).size())
    print(checked.groupby(['format','opponent']).agg(n=('stable','size'),stable=('stable','sum'),gain=('change','mean')))
    print(checked[checked.stable].sort_values('change',key=abs,ascending=False).head(6).to_string(index=False))
if __name__=='__main__':main()
