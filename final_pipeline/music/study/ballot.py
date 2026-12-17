"""A hidden, balanced schedule, a randomised cue experiment, and a listener analysis."""
from .arrange import *
import itertools
from scipy.stats import spearmanr,rankdata
from scipy.optimize import minimize
LOCAL=MUSIC.parent/'.local'
KEY=HERE/'plan.json'
LOG=LOCAL/'votes.json'
def songs():
    a=pd.read_csv(CAT/'manifest.csv')
    a['source']='main'
    if (CAT/'supplement.csv').exists():
        x=pd.read_csv(CAT/'supplement.csv')
        x['source']='extra'
        a=pd.concat([a,x],ignore_index=True)
    a.game_id=a.game_id.astype(str)
    return a
def rankings():
    table=pd.read_csv(HERE/'frozen.csv',dtype={'game_id':str})
    table=table.merge(songs(),on=['game_id','format'],validate='many_to_one')
    return table
def catalog_report():
    d=rankings();d=d[d.source=='main'].copy()
    d['chess']=-d.own_mean_loss
    d['rank']=d.groupby(['genre','format']).whole_prediction.rank(ascending=False)
    d.to_csv(HERE/'full_ranking.csv',index=False)
    rows=[];rng=np.random.default_rng(156)
    for fmt,g in d.groupby('format'):
        piv=g.pivot(index='game_id',columns='genre',values='whole_prediction')
        x=g.drop_duplicates('game_id').set_index('game_id').loc[piv.index].chess.to_numpy()
        idx=rng.integers(len(x),size=(5000,len(x)))
        def rho(x,y):
            a=rankdata(x,axis=-1);b=rankdata(y,axis=-1)
            a=a-a.mean(-1,keepdims=True);b=b-b.mean(-1,keepdims=True)
            return (a*b).sum(-1)/np.sqrt((a*a).sum(-1)*(b*b).sum(-1))
        for name in NAMES:
            y=piv[name].to_numpy()
            vals=rho(x[idx],y[idx]);lo,hi=np.quantile(vals,[.025,.975])
            if name=='Cinematic':ref=vals
            dlo,dhi=np.quantile(vals-ref,[.025,.975])
            rows.append(dict(format=fmt,genre=name,games=len(x),chess_rho=rho(x,y),lo=lo,hi=hi,change_from_piano=rho(x,y)-rho(x,piv.Cinematic.to_numpy()),
                     change_lo=dlo,change_hi=dhi,rho_with_piano=rho(y,piv.Cinematic.to_numpy())))
    pd.DataFrame(rows).to_csv(HERE/'associations.csv',index=False)
def accents_for(game):
    """Select a steady six-second window covering a rise and percussion from James."""
    row=songs().set_index('game_id').loc[game]
    events=[json.loads((AUDIO/f'{game}_{name}.json').read_text()) for name in NAMES]
    for a in events[0]:
        if not a['great'] or a['white']!=(row.side=='white'):continue
        for b in events[0]:
            if not b['error'] or b['white']!=a['white']:continue
            at=[]
            for events_g in events:
                x,y=sorted(events_g[p['ply']-1]['t'] for p in (a,b))
                t0=max(.1,min((x+y)/2-3,events_g[-1]['t']-5.3))
                if t0+.35>x or y>t0+5.35:break
                at.append(t0)
            if len(at)!=3:continue
            variant=[]
            for name,t0,events_g in zip(NAMES,at,events):
                key=game+'_'+name
                r,s=wavfile.read(AUDIO/(key+'.wav'));assert r==R
                base=s.astype(float)/32767
                good=np.zeros_like(base);bad=np.zeros_like(base)
                counts=[0,0]
                for e in events_g:
                    if e['white']!=a['white'] or not t0+.03<=e['t']<=t0+5.55:continue
                    t=round(R*e['t'])
                    if e['great']:
                        pitches=tuple(k+36 for k in e['chord'])
                        cue=accents(pitches)[name]*.71
                        good[t:t+len(cue)]+=cue;counts[0]+=1
                    if e['error']:
                        cue=CUES[name]*.73
                        bad[t:t+len(cue)]+=cue;counts[1]+=1
                assert min(counts)>0
                for code in range(4):
                    x=base+(bad if code&1 else 0)+(good if code&2 else 0)
                    clip=window(x,t0)
                    f=key+f'_cue{code}.wav'
                    wavfile.write(AUDIO/f,R,pcm(clip))
                    variant.append(dict(format=row.format,game=game,genre=name,code=code,audio=[f],at=t0,counts=counts))
            return variant
    return None
def schedule():
    if LOG.exists():raise ValueError('Cannot modify the study after votes.')
    rng=random.Random(1562026)
    frame=songs()
    blocks=[]
    for fmt in ['bullet','rapid']:
        pool=frame[frame.format==fmt]
        chosen=[]
        for cat in ['neither','great','errors','both']:
            part=pool[pool.own_category==cat].sort_values('own_mean_loss')
            if len(part):chosen.append(part.iloc[0].game_id)
            if len(part)>1:chosen.append(part.iloc[-1].game_id)
        rest=pool[~pool.game_id.isin(chosen)].sort_values('own_mean_loss')
        for k in np.linspace(0,len(rest)-1,8-len(chosen),dtype=int):chosen.append(rest.iloc[k].game_id)
        assert len(set(chosen))==8
        rng.shuffle(chosen)
        blocks.extend([(fmt,chosen[k-1],chosen[k]) for k in range(8)])
    rng.shuffle(blocks)
    pairs=[]
    for k in range(3):
        for j,(fmt,x,y) in enumerate(blocks):
            name=NAMES[(j+k)%3]
            if rng.random()<.5:x,y=y,x
            pairs.append(dict(left=x,right=y,format=fmt,genre=name,audio=[g+'_'+name+'_clip.wav' for g in [x,y]]))
    used={p[k] for p in pairs for k in ('left','right')}
    extra=[]
    for fmt in ['bullet','rapid']:
        pool=frame[(frame.format==fmt)&(frame.own_category=='both')&~frame.game_id.isin(used)]
        for game in pool.game_id:
            clips=accents_for(game)
            if clips:
                extra+=clips;break
    assert len(extra)==24
    rng.shuffle(extra)
    plan=pairs+extra
    for p in plan:
        p['hashes']=[hashlib.sha256((AUDIO/f).read_bytes()).hexdigest() for f in p['audio']]
    assert all(AUDIO.joinpath(f).exists() for p in plan for f in p['audio'])
    assert len(used)==16
    out={'frozen':hashlib.sha256((HERE/'frozen.csv').read_bytes()).hexdigest(),'trials':plan}
    if KEY.exists():assert out==json.loads(KEY.read_text())
    KEY.write_text(json.dumps(out,indent=1)+'\n')
    print('Ready',len(pairs),len(extra),hashlib.sha256(KEY.read_bytes()).hexdigest())
def bradley(ids,group):
    # A unit-variance normal prior keeps undefeated pieces at finite ratings.
    mat=[];ys=[]
    for r in group:
        if r['vote']=='skip':continue
        row=np.zeros(len(ids));row[ids.index(r['left'])]=1;row[ids.index(r['right'])]=-1
        mat.append(row);ys.append({'a':1.,'b':0.,'tie':.5}[r['vote']])
    if not mat:return np.zeros(len(ids))
    mat=np.array(mat);ys=np.array(ys)
    def loss(s):
        diff=mat@s
        return (np.logaddexp(0,diff)-ys*diff).sum()+.5*(s@s)
    return minimize(loss,np.zeros(len(ids)),method='BFGS').x
def analysis():
    plan=json.loads(KEY.read_text())
    assert hashlib.sha256((HERE/'frozen.csv').read_bytes()).hexdigest()==plan['frozen']
    log=json.loads(LOG.read_text())
    assert log['plan']==hashlib.sha256(KEY.read_bytes()).hexdigest()
    rec=[dict(p,vote=v['vote']) for p,v in zip(plan['trials'],log['answers'])]
    if len(log['answers'])!=72:raise ValueError('Finish the listening study before scoring.')
    table=rankings()
    scores=[];d=[]
    for (fmt,genre),chunk in table.groupby(['format','genre']):
        group=[r for r in rec[:48] if r['format']==fmt and r['genre']==genre]
        ids=sorted({r[k] for r in group for k in ('left','right')})
        assert len(ids)==len(group)==8 and all(sum(s in (q['left'],q['right']) for q in group)==2 for s in ids)
        model=bradley(ids,group)
        rows=chunk.set_index('game_id').loc[ids].copy()
        rows['preference']=model
        d.append(rows.reset_index())
        scores+=group
    tab=pd.concat(d);tab.to_csv(HERE/'preferences.csv',index=False)
    table2=tab.set_index(['genre','game_id'])
    stats=[]
    for (fmt,genre),g in tab.groupby(['format','genre']):
        stat={'format':fmt,'genre':genre}
        for var in ['prediction','similarity','own_mean_loss']:
            v=g[var].values*(-1 if var=='own_mean_loss' else 1)
            stat[var+'_rho']=spearmanr(g.preference,v).statistic if g.preference.nunique()>1 else None
        stats.append(stat)
    pd.DataFrame(stats).to_csv(HERE/'preference_ranks.csv',index=False)
    dec=[s for s in scores if s['vote'] in ['a','b']]
    report={'decisive':len(dec),'ties':sum(s['vote']=='tie' for s in scores),'skips':sum(s['vote']=='skip' for s in scores)}
    # Secondary descriptive check on the same decisive pairs. Use the lower
    # mean loss on my turns as the prediction, without fitting anything to votes.
    tested=tab.assign(better_chess=-tab.own_mean_loss)
    for criterion in ['prediction','similarity','better_chess']:
        if not dec:continue
        rng=np.random.default_rng(156);out=np.zeros(10001)
        for fmt in ['rapid','bullet']:
            g=tested[tested.format==fmt].pivot(index='game_id',columns='genre',values=criterion)
            order=np.stack([np.arange(8)]+[rng.permutation(8) for _ in range(10000)])
            for trial in dec:
                if trial['format']!=fmt:continue
                vals=g[trial['genre']].to_numpy()
                a,b=[vals[order[:,g.index.get_loc(trial[k])]] for k in ('left','right')]
                out+=.5+.5*np.sign(a-b)*(1 if trial['vote']=='a' else -1)
        report[criterion]={'hits':out[0],'accuracy':out[0]/len(dec),'permutation_p':float((out>=out[0]).mean())}
    # Publish group totals only. The same two predictions can succeed on the
    # same pairs, so the difference in hits can rest on very few disagreements.
    checks=[]
    for trial in dec:
        chosen,other=(('left','right') if trial['vote']=='a' else ('right','left'))
        x,y=[table2.loc[(trial['genre'],trial[k])] for k in (chosen,other)]
        agree={name:.5+.5*np.sign((x[col]-y[col])*scale) for name,col,scale in [
            ('prediction','prediction',1),('similarity','similarity',1),('better_chess','own_mean_loss',-1)]}
        opposite=abs(agree['prediction']-agree['similarity'])==1
        checks.append(dict(genre=trial['genre'],decisive=1,**agree,opposite=int(opposite),
                           similarity_wins=int(opposite and agree['similarity']==1)))
    fields=['genre','decisive','prediction','similarity','better_chess','opposite','similarity_wins']
    by_genre=pd.DataFrame(checks,columns=fields).groupby('genre',as_index=False).sum()
    if dec:
        assert all(by_genre[k].sum()==report[k]['hits'] for k in ('prediction','similarity','better_chess'))
    by_genre.to_csv(HERE/'pair_choices.csv',index=False)
    for by in ['own_category','all_category']:
        tab.groupby(['genre',by]).preference.agg(['size','mean']).to_csv(HERE/f'preference_{by}.csv')
    if len(rec)==72:
        effects=[]
        for (game,name),d in pd.DataFrame(rec[48:]).groupby(['game','genre']):
            if 'skip' in set(d.vote):continue
            none,err,great,both=map(int,d.sort_values('code').vote)
            effects.append(dict(game=game,genre=name,neither=none,error=err,great=great,both=both,interaction=both-err-great+none))
        pd.DataFrame(effects,columns=['game','genre','neither','error','great','both','interaction']).to_csv(HERE/'effects.csv',index=False)
    (HERE/'listener.json').write_text(json.dumps(report,indent=1)+'\n')
if __name__=='__main__':
    if '--results' in sys.argv:analysis()
    else:catalog_report();schedule()
