"""Two disjoint data sources. One supports stream prediction, the other chord counts."""
from pathlib import Path
import tarfile,hashlib,re,json,unicodedata,urllib.request,collections
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold
from sklearn.kernel_ridge import KernelRidge
HERE=Path(__file__).resolve().parent
CACHE=HERE.parents[2]/'tmp/benchmark'
RAW='https://raw.githubusercontent.com/ditzaa/spotify-2023-data-insights/main/spotify-2023.csv'
CHORD='https://www.dropbox.com/s/2lvny9ves8kns4o/billboard-2.0-salami_chords.tar.gz?dl=1'
def source(name,url):
    path=CACHE/name
    if not path.exists():
        CACHE.mkdir(parents=True,exist_ok=True)
        urllib.request.urlretrieve(url,path)
    return path
def groups(artists):
    # A collaboration ties its artists together, including indirect connections.
    parent={}
    def root(z):
        parent.setdefault(z,z)
        if z!=parent[z]:parent[z]=root(parent[z])
        return parent[z]
    members=[]
    for s in artists:
        tokens=[unicodedata.normalize('NFKC',a).strip().casefold() for a in s.split(',') if a.strip()]
        for x in tokens[1:]:parent[root(x)]=root(tokens[0])
        members.append(tokens)
    return np.array([root(row[0]) for row in members])
def design(df):
    return np.c_[df.bpm/20,df.major.astype(float)]
def chart():
    f=source('original.csv',RAW);file=f.read_bytes()
    assert hashlib.sha1(('blob %s\0'%len(file)).encode()+file).hexdigest()=='1f778ac30fa632422be20745b99ec00d5e8c6e8a'
    data=pd.read_csv(f,encoding='latin-1')
    clean=data.drop_duplicates(['track_name','artist(s)_name']).copy().reset_index(drop=True)
    clean['major']=(clean['mode']=='Major').astype(int)
    clean['group']=pd.factorize(groups(clean['artist(s)_name']))[0]
    clean[['bpm','major','group','streams']].to_csv(HERE/'chart_inputs.csv',index=False)
    return dict(original=len(data),missing_key=int(data.key.isna().sum()),dropped=int(len(data)-len(clean)),sha256=hashlib.sha256(file).hexdigest())
def fit(src,test):
    # Smooth changes over 20 BPM. Mode contributes one unit of distance.
    target=np.log1p(src.streams.to_numpy())
    offset=target.mean()
    reg=KernelRidge(alpha=2.,kernel='rbf',gamma=.5).fit(design(src),target-offset)
    pred=offset+reg.predict(design(test))
    top=src.nlargest(len(src)//4,'streams')
    delta=design(test)[:,None,:]-design(top)[None,:,:]
    similarity=np.exp(-.5*(delta**2).sum(axis=2)).mean(axis=1)
    return pred,similarity
def evaluate():
    df=pd.read_csv(HERE/'chart_inputs.csv')
    rec=[]
    for j,(src,test) in enumerate(GroupKFold(n_splits=5).split(df,groups=df.group)):
        a=df.iloc[src];b=df.iloc[test].copy()
        assert not set(a.group)&set(b.group)
        b['pred'],b['similarity']=fit(a,b)
        b['null']=np.log1p(a.streams).median()
        b['fold']=j
        rec.append(b)
    held=pd.concat(rec)
    held.to_csv(HERE/'chart_oof.csv',index=False)
    out={'songs':len(df),'unique_groups':df.group.nunique(),'largest_group':int(df.group.value_counts().max())}
    out['folds']=[]
    for i,b in list(held.groupby('fold'))+[('pooled',held)]:
        y=np.log1p(b.streams)
        out['folds'].append(dict(fold=str(i),n=len(b),mae=float(np.abs(b.pred-y).mean()),median_mae=float(np.abs(b.null-y).mean()),
              rho=float(spearmanr(y,b.pred).statistic),similarity_rho=float(spearmanr(y,b.similarity).statistic)))
    for label,pop in [('all',df),('top_quarter',df.nlargest(len(df)//4,'streams'))]:
        out[label]=dict(n=len(pop),bpm=pop.bpm.quantile([.25,.5,.75]).tolist(),major=float(pop.major.mean()))
    return out
def chords():
    # Reduce symbols to pitch-class roots. Unknown/silent spans break the chain.
    def pitch(token):
        m=re.match(r'^([A-G])([b#]*)(?=:|/|$)',token)
        if m is None:return None
        return (dict(C=0,D=2,E=4,F=5,G=7,A=9,B=11)[m[1]]+m[2].count('#')-m[2].count('b'))%12
    f=source('billboard.tgz',CHORD)
    songs={}
    with tarfile.open(f,'r:gz') as arc:
        for entry in arc:
            if not entry.name.endswith('/salami_chords.txt'):continue
            s=arc.extractfile(entry).read().decode('utf-8',errors='replace')
            title=tuple(re.findall(r'^# (?:artist|title): (.*)',s,re.M))
            if len(title)!=2 or title in songs:continue
            tonic=None;phrase=[];count=collections.Counter()
            def finish():
                if len(phrase)>=2:
                    u,v=phrase[-2:]
                    if v==0:
                        count['ends_on_tonic']+=1
                        count['V_I']+=int(u==7)
                        count['IV_I']+=int(u==5)
                    count['endings']+=1
                phrase.clear()
            for line in s.splitlines():
                if line.startswith('# tonic:'):
                    finish(); tonic=pitch(line.split(':')[-1].strip())
                if '|' not in line or tonic is None:
                    if 'silence' in line:finish()
                    continue
                if re.search(r'(?i)\b(verse|intro|chorus|outro|bridge|solo|interlude|instrumental|refrain|coda|transition)\b',line.split('|')[0]):finish()
                for segment in line.split('|')[1:-1]:
                    for sym in segment.split():
                        if sym=='.' or sym.startswith('('):continue
                        k=pitch(sym)
                        if k is None:
                            phrase.clear();continue
                        rel=(k-tonic)%12
                        if not phrase or phrase[-1]!=rel:phrase.append(rel)
            finish()
            if count['endings']:songs[title]=count
    d=pd.DataFrame(songs.values()).fillna(0).astype(int)
    d.to_csv(HERE/'cadences.csv',index=False)
    return dict(distinct_titles=len(d),**{k:int(v) for k,v in d.sum().items()},sha256=hashlib.sha256(f.read_bytes()).hexdigest())
if __name__=='__main__':
    out={'source':chart(),'evaluation':evaluate(),'billboard':chords()}
    (HERE/'benchmark.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=1))
