"""Summarize matches from each side. Bootstrap whole openings (the two colors stay paired)."""
from pathlib import Path
import json,gzip,time
import pandas as pd
import numpy as np
import chess
from .play import HERE,OUT,PLAYERS,GHOSTS,PANEL,digest
from ..ghost.referee import Referee
from .. import transformers
def load(label,fmt):
    path=OUT/f'{label}_{fmt}.json.gz'
    with gzip.open(path,'rt') as f:payload=json.load(f)
    lookup={p['opening']:p for p in PANEL}
    assert payload['settings']['openings']==digest(HERE/'openings.json')
    rows=[]
    for g in payload['games']:
        b=chess.Board(lookup[g['opening']]['fen'])
        for mv in g['log']:b.push_uci(mv[0])
        if g['reason']=='checkmate':assert b.is_checkmate() and float(not b.turn)==g['white_pts']
        for color,other,offset in [('white','black',0),('black','white',1)]:
            turns=g['log'][offset::2];t=[r[1] for r in turns]
            score=g['white_pts'] if color=='white' else 1-g['white_pts']
            rows.append(dict(stage=label,format=fmt,opening=g['opening'],player=g[color],opponent=g[other],color=color,
               score=score,win=int(score==1),loss=int(score==0),draw=int(score==.5),reason=g['reason'],
               seconds_left=g['clock_'+color],n=len(t),millis=sum(t),repairs=sum(r[2]!=r[0] for r in turns if r[2]),
               repair_ms=sum(r[3] or 0 for r in turns)))
    frame=pd.DataFrame(rows)
    assert (frame.groupby(['player','opponent','opening']).size()==2).all()
    return frame
def interval(x):
    a=np.asarray(x)
    return np.quantile(a[np.random.default_rng(156).integers(len(a),size=(10000,len(a)))].mean(axis=1),[.025,.975])
def summary(frame,fields):
    stats=[]
    for keys,d in frame.groupby(fields):
        b=d.groupby('opening')[['win','score']].mean()
        obj={**dict(zip(fields,keys)),'games':len(d),'wins':int(d.win.sum()),'draws':int(d.draw.sum()),'losses':int(d.loss.sum()),
             'flags':int(((d.reason=='flag')&(d.loss==1)).sum()),'moves':d.n.sum(),'ms':d.millis.sum()/d.n.sum(),
             'repairs':d.repairs.sum(),'repair_ms':d.repair_ms.sum()/d.n.sum()}
        for metric in ('win','score'):
            lo,hi=interval(b[metric]);obj.update({metric:d[metric].mean(),metric+'_lo':lo,metric+'_hi':hi})
        stats.append(obj)
    return pd.DataFrame(stats)
def qualify():
    both=pd.concat([load('qualify',fmt) for fmt in ('bullet','rapid')])
    scores=summary(both,['format','player'])
    rates=pd.read_csv(HERE.parent/'transformers/results/comparison.csv')
    def tiebreak(r):
        # Use the same evaluation positions for every tie within its competing family.
        if r.player in ('encoder','decoder'):
            s=rates[(rates.split=='validation')&(rates.model==r.player+'_primary')&(rates.format==r.format)]
            return 1-float(s.top1.iloc[0])
        sweep=HERE.parent/'engine/results/sweep'/f'{r.player[0]}_summary.csv'
        if sweep.exists():
            try:
                s=pd.read_csv(sweep)
                match=s[(s.format==r.format)&(s.variant==('direct' if len(r.player)==1 else 'learned_400_d32'))]
                if len(match):return float(match.loss.iloc[0])
            except (KeyError,pd.errors.EmptyDataError,pd.errors.ParserError):pass
        return np.nan
    scores['validation_cost']=scores.apply(tiebreak,axis=1)
    result={}
    for fmt,sel in scores.groupby('format'):
        pick={}
        for family,group in [('transformer',sel[sel.player.isin(PLAYERS[-2:])]),('engine',sel[sel.player.isin(PLAYERS[:4])])]:
            cand=group[group.score==group.score.max()]
            while len(cand)>1 and cand.validation_cost.isna().any():
                print('Waiting for validation loss to break a tie',fmt,family,flush=True)
                time.sleep(15)
                cand=cand.copy()
                cand['validation_cost']=cand.apply(tiebreak,axis=1)
                scores.loc[cand.index,'validation_cost']=cand.validation_cost
            pick[family]=cand.sort_values(['validation_cost','ms','player']).iloc[0].player
        result[fmt]=pick
    scores.to_csv(OUT/'qualifiers.csv',index=False)
    dest=OUT/'champions.json'
    if dest.exists():assert result==json.loads(dest.read_text())
    dest.with_suffix('.tmp').write_text(json.dumps(result,indent=1)+'\n')
    dest.with_suffix('.tmp').replace(dest)
    print(result,flush=True)
def final():
    champs=json.loads((OUT/'champions.json').read_text())
    stages=['qualify','before','after','field','deep']
    long=pd.concat([load(k,fmt) for fmt in ['bullet','rapid'] for k in stages])
    long.to_csv(OUT/'matches.csv.gz',index=False)
    vs=summary(long,['stage','format','player','opponent'])
    vs.to_csv(OUT/'pairs.csv',index=False)
    summary(long[long.stage=='field'],['format','player']).to_csv(OUT/'league.csv',index=False)
    ghost=long[long.stage.isin(['before','after'])&long.player.str.startswith('g-')]
    results=[]
    for (fmt,opp),block in ghost.groupby(['format','opponent']):
        for metric in ['win','score']:
            scores=block.pivot(index=['opening','color'],columns='player',values=metric)
            assert not scores.isna().any().any()
            for name in GHOSTS[1:]:
                d=scores['g-'+name]-scores['g-original']
                lo,hi=interval(d.groupby(level=0).mean())
                results.append(dict(format=fmt,opponent=opp,champion=opp in champs[fmt].values(),metric=metric,
                     student=name,n=len(d),before=scores['g-original'].mean(),after=scores['g-'+name].mean(),delta=d.mean(),lo=lo,hi=hi))
    pd.DataFrame(results).to_csv(OUT/'changes.csv',index=False)
    suff=[]
    for fmt,pick in champs.items():
        pair=long[(long.stage=='field')&(long.format==fmt)&(long.player==pick['transformer'])&(long.opponent==pick['engine'])]
        win=pair.groupby('opening').score.mean()
        lo,hi=interval(win)
        suff.append(dict(format=fmt,transformer=pick['transformer'],engine=pick['engine'],score=win.mean(),lo=lo,hi=hi,margin=.05,
           verdict='within margin' if lo>=.45 else 'outside margin' if hi<.45 else 'inconclusive'))
    contrasts=pd.read_csv(HERE.parent/'clocks/results/panel_contrasts.csv')
    for row in suff:
        fmt=row['format']
        e=row['engine']; ref='engine_'+e[0]+'_'+(e[1:] or '0')
        t=row['transformer']+'_primary'
        hit=contrasts[(contrasts.group==('all_bullet' if fmt=='bullet' else 'rapid'))&(contrasts.field=='loss')]
        pair=hit[(hit.model==t)&(hit.reference==ref)]
        sign=1.
        if not len(pair):
            pair=hit[(hit.model==ref)&(hit.reference==t)];sign=-1.
        block=vs[(vs.stage=='field')&(vs.format==fmt)]
        a=block[(block.player==e)&(block.opponent==row['transformer'])].ms.iloc[0]
        b=block[(block.player==row['transformer'])&(block.opponent==e)].ms.iloc[0]
        row.update(engine_ms=a,transformer_ms=b)
        row['game_verdict']=row.pop('verdict')
        row['joint']='pending move comparison'
        if len(pair):
            x=pair.iloc[0];lo,hi=sorted([sign*x.low,sign*x.high])
            row.update(loss_gap=sign*x.mean_change,loss_lo=lo,loss_hi=hi,loss_margin=.02)
            row['joint']=('meets all' if row['lo']>=.45 and hi<=.02 and b<a else
                          'misses a condition' if row['hi']<.45 or lo>.02 or b>=a else 'inconclusive')
    pd.DataFrame(suff).to_csv(OUT/'sufficiency.csv',index=False)
    print('Games by phase and format',long.groupby(['stage','format']).size()/2)
if __name__=='__main__':
    import sys
    (qualify if 'qualify' in sys.argv else final)()
