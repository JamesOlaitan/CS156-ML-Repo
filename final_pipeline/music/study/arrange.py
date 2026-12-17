"""Original compositions from whole games. The backing never reads an engine score."""
import sys, json, os, random, hashlib
from pathlib import Path
import pandas as pd
import numpy as np
from scipy import signal
from scipy.io import wavfile
from functools import lru_cache
from .benchmark import HERE,fit
MUSIC=HERE.parent
CAT=MUSIC/'catalog'
ASSETS=MUSIC.parents[1]/'tmp/benchmark'
AUDIO=ASSETS/'recordings'
AUDIO.mkdir(parents=True,exist_ok=True)
sys.path.extend([str(MUSIC),str(ASSETS/'packages')])
import pyloudnorm as loud
from listening import RATE as R, percussion, pcm
from highlights import accents
from render_sketch import sample
NAMES=['Cinematic','Jazz','Electronic']
METER=loud.Meter(R)
CUES=percussion()
# Tonic, submediant, predominant and dominant functions. Give every final bar a homecoming.
CHANGES=[(0,5,3,4),(0,3,5,4),(0,2,3,4),(0,3,1,4)]
def score(moves,base,genre):
    first=moves[0]['uci'];last=moves[-1]['uci']
    # A king-side destination sets major. Other first moves set minor.
    major=int(first[2]>='e')
    scale=(0,2,4,5,7,9,11) if major else (0,2,3,5,7,8,10)
    tonic=36+(ord(first[2])-97+int(first[3]))%6
    def pitch(n):return tonic+12*(n//7)+scale[n%7]
    events=[];t=.10;barcount=(len(moves)+7)//8
    for i,m in enumerate(moves):
        bar,j=divmod(i,8)
        if j==0:
            lead=(i//32)*32
            ix=(ord(moves[lead]['uci'][2])-97+int(moves[lead]['uci'][3]))%4
            deg=CHANGES[ix][bar%4]
            if bar==barcount-2:deg=4 if last[2]>='e' else 3
            if bar==barcount-1:deg=0
            notes=[pitch(deg+a) for a in [0,2,4,6]]
            if deg==4 and not major:notes[1]+=1
            bass=notes[0] if notes[0]<=43 else notes[0]-12
            triad=[p+(bass-notes[0]) for p in notes]
        pressure=np.clip(1-(m['w']+m['b'])/(2*base),0,1)
        race=max(0.,1-max(m['w'],m['b'])/(.2*base))
        bpm=(72+52*pressure**1.4+31*race)*{'Cinematic':1,'Jazz':1.16,'Electronic':1.34}[genre]
        duration=(30/bpm)*((1.23 if m['white'] else .77) if genre=='Jazz' else 1.)
        sq=m['uci'][2:4]
        rank=int(sq[1]) if m['white'] else 9-int(sq[1])
        choice=(ord(sq[0])-97+rank+'PNBRQK'.index(m['piece']))%3
        mel=triad[choice]+(24 if m['white'] else (12 if genre=='Cinematic' else 0))
        if m['check'] or len(m['uci'])==5:mel+=12
        events.append(dict(ply=i+1,t=float(t),dt=float(duration),pitch=mel,root=deg,
            chord=triad,major=major,tonic=tonic,bpm=float(bpm),power=float(pressure),
            white=m['white'],capture=m['capture'],check=m['check'],uci=m['uci'],san=m['san']))
        t+=duration
    return events
@lru_cache(None)
def piano(p,pch):
    wav=sample(p,pch).mean(axis=1)
    y=signal.resample_poly(wav,1,2)
    if p:y=signal.sosfilt(signal.butter(2,3900,fs=R,output='sos'),y)
    return y
def backing(events,name):
    rng=np.random.default_rng(156)
    y=np.zeros(round(R*(events[-1]['t']+2.9)))
    def note(s,p,d,v,voice):
        i=round(s*R);n=min(len(y)-i,round(R*d))
        if n<=0:return
        if voice in ('strings','piano'):n=min(n,len(piano(voice=='piano',p)))
        t=np.arange(n)/R
        ph=t*(2*np.pi*440*2**((p-69)/12))
        attack=.007;tail=min(.13,d/3)
        if voice in ('strings','piano'):
            z=piano(voice=='piano',p)[:n]
            attack=.002 if voice=='piano' else .064
            tail=min(.39,t[-1]*.48)
        if voice=='keys':
            z=np.sin(ph+1.12*np.sin(2.001*ph)*np.exp(-10*t))+.28*np.sin(1.004*ph)+.15*np.sin(2*ph)*np.exp(-4*t)
            z*=np.exp(-2.65*t)
        if voice=='bass':
            z=np.sin(ph)+.56*np.sin(2*ph)*np.exp(-4*t)+.36*np.sin(3*ph)*np.exp(-7*t)+.30*rng.normal(size=n)*np.exp(-110*t)
            z*=np.exp(-3.7*t)
        if voice=='brush':
            z=signal.sosfilt(signal.butter(2,[2300,7200],btype='bandpass',fs=R,output='sos'),rng.normal(size=n))*np.exp(-10*t)
            attack=.017
        if voice=='lead':
            z=(.64*np.sin(ph)+.4*np.sin(ph*1.006)+.3*np.sin(ph*.996)+.24*np.sin(2*ph)*np.exp(-8*t))*np.exp(-4*t)
        if voice=='sub':z=np.tanh(1.4*np.sin(ph)+.39*np.sin(2*ph))*np.exp(-4*t)
        if voice=='pad':
            z=(.6*np.sin(ph*.997)+.6*np.sin(ph*1.004))*np.exp(-.29*t)
            attack=.13;tail=min(.3,d/3)
        if voice=='kick':
            z=np.sin(2*np.pi*(54*t+1.1*(1-np.exp(-50*t))))*np.exp(-17*t);attack=.002
        y[i:i+n]+=z*v*np.minimum(1,t/attack)*np.clip((t[-1]-t)/max(.001,tail),0,1)**1.4
    for i,e in enumerate(events):
        j=i%8;s=e['t'];p=e['pitch'];d=e['dt'];ch=e['chord'];w=e['white'];power=e['power']
        v=(.65+.45*power)*(1+.09*e['capture']+.12*e['check'])
        if name=='Cinematic':
            note(s,p,d*2.4+.38,v*(.50 if w else .26),'piano' if w else 'strings')
            if j==0:
                note(s,ch[0],d*6+.5,v*.47,'piano')
                note(s+.02,ch[1]+12,d*4+.4,v*.17,'strings')
            if not w:note(s+.01,ch[[0,2,1,2][j//2]]+12,d*2+.25,.25*v,'piano')
            if power>.30:note(s+.5*d,ch[(j+1)%3]+12,d*1.45+.12,.22*v,'piano')
            if power>.66 and j in [1,3,5,7]:note(s+.014,ch[(j+1)%3]+24,.7,.18*v,'piano')
        if name=='Jazz':
            note(s,p,d*2.4+.20,v*(.43 if w else .44),'keys' if w else 'bass')
            if j in (0,5):
                for a,pch in enumerate(ch[1:]):note(s+.24*d+.013*a,pch+12,d*2.7,.17*v,'keys')
            if j in (2,6):note(s,0,.30,.11*v,'brush')
            if j in (3,7):note(s+.27*d,0,.2,.065*v,'brush')
        if name=='Electronic':
            note(s,p,2*d,.39*v,'lead' if w else 'sub')
            if j==0:
                for a in ch[:3]:note(s,a+12,8*d+.26,.11*v,'pad')
            if w:note(s,0,.34,.33*v,'kick')
            if j in [3,7] or power>.38:note(s+d/2,ch[(j//2)%3]+24,1.4*d,.14*v,'lead')
    if name=='Cinematic':
        t=np.arange(2*R)/R
        ir=signal.sosfilt(signal.butter(2,5500,fs=R,output='sos'),rng.normal(size=len(t))*np.exp(-2.7*t)*np.minimum(1,t/.075))
        ir[t<.027]=0
        y+=.32*signal.fftconvolve(y,ir/np.linalg.norm(ir))[:len(y)]
    else:
        lag=int(R*(.092 if name=='Jazz' else .216))
        y[lag:]+=(.095 if name=='Jazz' else .17)*y[:-lag].copy()
    return .70*np.tanh(.175*y/y.std())
def normalize(x):
    y=x*10**((-22.-METER.integrated_loudness(x))/20)
    for _ in range(4):
        if abs(y).max()>=.99:y=.85*np.tanh(y/.85)
        y*=10**((-22.-METER.integrated_loudness(y))/20)
        if abs(y).max()<1 and abs(METER.integrated_loudness(y)+22)<.01:break
    assert abs(y).max()<1 and abs(METER.integrated_loudness(y)+22)<.02,(abs(y).max(),METER.integrated_loudness(y))
    return y
def window(sound,at,seconds=6):
    start=int(round(at*R));n=R*seconds
    x=sound[start:start+n].copy();assert len(x)==n
    tau=np.arange(n)/R
    return normalize(x*np.minimum(1,tau/.07)*np.minimum(1,(seconds-tau)/.23))
def tempo(events,at,length):
    beats=0.;total=0.
    for e in events:
        overlap=max(0.,min(at+length,e['t']+e['dt'])-max(at,e['t']))
        beats+=.5*overlap/e['dt'];total+=overlap
    return beats*60/total
def render(row):
    game=str(row.game_id)
    moves=json.loads((CAT/'scores'/(game+'.json')).read_text())['moves']
    for name in NAMES:
        events=score(moves,row.base,name)
        d=events[-1]['t']+events[-1]['dt']-.1
        at=max(.1,min(d-6.,events[int(.66*len(moves))]['t']-3))
        key=game+'_'+name
        f=AUDIO/(key+'.wav')
        if not f.exists():
            sound=normalize(backing(events,name))
            wavfile.write(f,R,pcm(sound))
        sr,s=wavfile.read(f);assert sr==R
        clip=window(s/32767.,at)
        wavfile.write(AUDIO/(key+'_clip.wav'),R,pcm(clip))
        for e,m in zip(events,moves):
            e.update(error=m['error'],great=m['great'])
        (AUDIO/(key+'.json')).write_text(json.dumps(events))
        yield dict(game_id=game,genre=name,format=row.format,major=events[0]['major'],chord_before_end=events[-9]['root'],
            bpm=tempo(events,at,6),full_bpm=tempo(events,.1,d),at=at,seconds=d,lufs=METER.integrated_loudness(clip),
            sha256=hashlib.sha256(pcm(clip).tobytes()).hexdigest())
def main():
    m=pd.read_csv(CAT/'manifest.csv')
    if len(m)<60:raise RuntimeError('Scoring is still running')
    if (CAT/'supplement.csv').exists():
        ext=pd.read_csv(CAT/'supplement.csv')
        ext=ext[ext.own_category.isin(['great','neither'])].groupby(['format','own_category']).head(4)
        m=pd.concat([m,ext])
    m.drop_duplicates('game_id',inplace=True)
    rows=[]
    for i,r in enumerate(m.itertuples()):
        rows.extend(render(r))
        if i%5==0:print(i,len(rows),flush=True)
    df=pd.DataFrame(rows)
    assert df.sha256.is_unique
    chart=pd.read_csv(HERE/'chart_inputs.csv')
    df['prediction'],df['similarity']=fit(chart,df)
    df['whole_prediction'],df['whole_similarity']=fit(chart,df.assign(bpm=df.full_bpm))
    df.to_csv(HERE/'frozen.csv',index=False)
    print('Complete',df.shape)
if __name__=='__main__':main()
