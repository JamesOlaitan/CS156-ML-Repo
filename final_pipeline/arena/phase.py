"""Diagnostic on qualifying winners in the held-out field. Never used to tune a model."""
import csv, gzip, json
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent/'results'
def summarize():
    winners=json.loads((ROOT/'champions.json').read_text())
    counts=[]
    for fmt,d in winners.items():
        with gzip.open(ROOT/('field_'+fmt+'.json.gz'),'rt') as f:
            dataset=json.load(f)['games']
        selected=[g for g in dataset if {g['white'],g['black']}==set(d.values())]
        assert len(selected)==52
        for g in selected:
            role='white' if g['white']==d['transformer'] else 'black'
            for j,(uci,ms,raw,_) in enumerate(g['log'][int(role=='black')::2],7):
                assert raw is not None
                phase='7–15' if j<=15 else '16–45' if j<=45 else '46+'
                counts.append(dict(format=fmt,model=d['transformer'],opening=g['opening'],color=role,
                                   phase=phase,turn=j,repair=int(raw!=uci)))
    df=pd.DataFrame(counts)
    assert not df.duplicated(['opening','color','turn']).any()
    table=df.groupby(['format','model','phase'],sort=False).agg(moves=('turn','size'),repairs=('repair','sum'),
            rate=('repair','mean'),openings=('opening','nunique')).reset_index()
    table.to_csv(ROOT/'phase.csv',index=False)
    return table
if __name__=='__main__':print(summarize().round(4).to_string(index=False))
