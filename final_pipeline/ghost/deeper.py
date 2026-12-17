"""A post-analysis check. Regrade all disagreements at ten times the original node budget.

Two identical choices have exactly zero paired difference at either budget. They stay
in the denominator and need no additional engine call. Only the 256 independent test
puzzles enter this check. The participant study is separate.
"""
import json
import numpy as np
import pandas as pd
from .referee import Referee, HERE, TRIALS

def main():
    topics=['fork','defender','clearance','kingside']
    keys=['format','theme','id']
    df=pd.read_csv(HERE/'transfer_rows.csv.gz',dtype={'id':str})
    df=df[(df.split=='test')&df.theme.isin(topics)]
    sel=pd.read_csv(HERE/'selector_rows.csv.gz',dtype={'id':str})
    sel=sel[(sel.split=='test')&sel.theme.isin(topics)]
    selection=json.loads((HERE/'selection.json').read_text())['assignments']
    fen={r['id']:r['fen'] for r in json.loads(TRIALS.read_text()) if r['id'] in set(df.id)}
    assert len(fen)==256
    cache={}
    moves=[]
    estimates=[]
    def evaluate(item,move):
        if (item,move) not in cache:
            check=sf.score(fen[item],move)
            line=sf.inspect(fen[item],move)[move]['line']
            cache[item,move]=check['loss']
            moves.append(dict(id=item,move=move,line=' '.join(line[:8]),**check))
        return cache[item,move]
    def compare(group,fmt,model,ref,theme='all_taught'):
        active=group[group['format']==fmt]
        if theme!='all_taught':active=active[active.theme==theme]
        sample=active[active.model==model].merge(active[active.model==ref],on=keys,suffixes=('_new','_ref'),validate='1:1')
        assert len(sample)==(256 if theme=='all_taught' else 64)
        d=sample.loss_ref-sample.loss_new
        v=np.array([0. if r.move_new==r.move_ref else evaluate(r.id,r.move_ref)-evaluate(r.id,r.move_new) for r in sample.itertuples()])
        assert np.allclose(d[sample.move_new.eq(sample.move_ref)],0.)
        boot=np.random.default_rng(156).integers(len(v),size=(4000,len(v)))
        lo,hi=np.quantile(v[boot].mean(1),[.025,.975])
        estimates.append(dict(format=fmt,theme=theme,model=model,reference=ref,decisions=len(sample),
                              changed=int(sample.move_new.ne(sample.move_ref).sum()),gain_25k=d.mean(),gain_250k=v.mean(),
                              low_250k=lo,high_250k=hi))
    with Referee(nodes=250000) as sf:
        for fmt in ['bullet','rapid']:
            for model in ['combined','general','A','B','transformer','practical']:compare(df,fmt,model,'original')
            for model,ref in [('A','B'),('combined','general'),('transformer','combined')]:compare(df,fmt,model,ref)
            for tag in topics:
                who=selection[fmt][tag]
                for ref in ['original','general_'+who]:compare(df,fmt,who+'_'+tag,ref,tag)
            compare(sel,fmt,'probe','random')
            compare(sel,fmt,'probe','rules')
            print(fmt,len(cache),'forced moves',flush=True)
    pd.DataFrame(estimates).to_csv(HERE/'deeper.csv',index=False)
    pd.DataFrame(moves).to_csv(HERE/'deeper_moves.csv',index=False)
if __name__=='__main__':main()
