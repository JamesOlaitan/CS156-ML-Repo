"""Diagnostics only. Neither the fixed ballot nor the scoring function is changed."""
from .benchmark import HERE, CACHE, fit
import hashlib
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import RandomForestRegressor
from threadpoolctl import threadpool_limits

AUDIO=['danceability','valence','energy','acousticness','instrumentalness','liveness','speechiness']
CLOCK=['bpm','major']
def save_inputs():
    source=CACHE/'original.csv'
    assert hashlib.sha256(source.read_bytes()).hexdigest()==json.loads((HERE/'benchmark.json').read_text())['source']['sha256']
    df=pd.read_csv(source,encoding='latin-1').drop_duplicates(['track_name','artist(s)_name']).reset_index(drop=True)
    clean=pd.read_csv(HERE/'chart_inputs.csv')
    assert np.array_equal(clean.streams,df.streams)
    inputs=df[['released_year']+[n+'_%' for n in AUDIO]].copy()
    inputs.columns=['year']+AUDIO
    assert inputs.notna().all().all()
    inputs.to_csv(HERE/'chart_extras.csv',index=False)
def compare():
    table=pd.read_csv(HERE/'chart_inputs.csv')
    data=pd.concat([table,pd.read_csv(HERE/'chart_extras.csv')],axis=1)
    target=np.log1p(data.streams.to_numpy())
    scores=[]
    for name,cols in [('Tempo and mode',CLOCK),('With audio descriptors',CLOCK+AUDIO),('Year only',['year']),('All with year',CLOCK+AUDIO+['year'])]:
        pred=np.zeros(len(data))
        for train,test in GroupKFold(n_splits=5).split(data,groups=data.group):
            forest=RandomForestRegressor(n_estimators=150,min_samples_leaf=15,random_state=156,n_jobs=1)
            forest.fit(data.loc[train,cols],target[train])
            pred[test]=forest.predict(data.loc[test,cols])
        scores.append(dict(inputs=name,mae=np.abs(target-pred).mean(),rho=spearmanr(target,pred).statistic))
    return pd.DataFrame(scores)
def mode():
    chart=pd.read_csv(HERE/'chart_inputs.csv')
    songs=pd.read_csv(HERE/'full_ranking.csv')
    frozen, _=fit(chart,songs.assign(bpm=songs.full_bpm))
    assert np.allclose(frozen,songs.whole_prediction)
    scores=[]
    for name,m in [('as composed',songs.major),('reverse mode',1-songs.major),('major only',np.ones(len(songs))),('minor only',np.zeros(len(songs)))]:
        values,_=fit(chart,songs.assign(bpm=songs.full_bpm,major=m))
        for (fmt,genre),d in songs.assign(value=values).groupby(['format','genre']):
            scores.append(dict(format=fmt,genre=genre,rule=name,rho=spearmanr(-d.own_mean_loss,d.value).statistic))
    return pd.DataFrame(scores)
if __name__=='__main__':
    with threadpool_limits(1):
        if not (HERE/'chart_extras.csv').exists():save_inputs()
        result=compare()
        result.to_csv(HERE/'extensions.csv',index=False)
        sensitivity=mode()
        sensitivity.to_csv(HERE/'sensitivity.csv',index=False)
        print(result.to_string(index=False))
        print(sensitivity.pivot(index=['format','genre'],columns='rule',values='rho').round(3))
