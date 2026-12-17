"""Two independent musical choices for one recorded phrase from White's game."""
import json
from pathlib import Path

import numpy as np
from scipy import signal
from scipy.io import wavfile

from listening import RATE, arrangements, score, percussion, excerpt, pcm

HERE = Path(__file__).resolve().parent
TIMBRES = {"Cinematic": "Rising harp", "Jazz": "Brushed cymbal and high keys",
           "Electronic": "Rising synth arpeggio"}
ORDER = ("Neither", "Errors only", "Great only", "Both")


def accents(pitches=(70,74,76,79)):
    """Short rising gestures in the local harmony for the chosen passage."""
    t = np.arange(round(.46*RATE))/RATE
    harp, jazz, synth = np.zeros((3,len(t)))
    noise = np.random.default_rng(156).standard_normal(len(t))
    air = signal.sosfilt(signal.butter(2,[3800,8800],btype="bandpass",fs=RATE,
                                      output="sos"),noise)
    for i, midi in enumerate(pitches):
        u = np.maximum(0,t-.047*i)
        phase = (2*np.pi*440*2**((midi-69)/12))*u
        shape = np.sin(phase)+(.48*np.sin(2.002*phase)+.21*np.sin(3.006*phase))*np.exp(-16*u)
        harp += shape * (1-np.exp(-u*510))*np.exp(-9*u)
        harp += .20*air*(1-np.exp(-u*900))*np.exp(-85*u)
        u = np.maximum(0,t-.073*i)
        phi = 2*np.pi*440*2**((midi-81)/12)*u
        synth += np.tanh(1.55*np.sin(phi)+.25*np.sin(3*phi))*np.exp(-14*u)*(1-np.exp(-430*u))
    # Two rising electric piano chords over a brief brush on a cymbal.
    for offset, notes in [(0,(pitches[2]-12, *pitches[:2])),(.115,pitches[:3])]:
        u=np.maximum(0,t-offset)
        env=(1-np.exp(-330*u))*np.exp(-14*u)
        jazz += 1.25*air*env
        for midi in notes:
            phase=2*np.pi*440*2**((midi-69)/12)*u
            jazz += np.sin(phase+.72*np.sin(phase*2)*np.exp(-17*u))*env
    def level(x, peak):
        return peak*x/np.abs(x).max()*np.clip((.46-t)/.105,0,1)
    return {"Cinematic": level(harp,.32), "Jazz": level(jazz,.32),
            "Electronic": level(synth,.25)}


def example_events(moves):
    rows = json.loads((HERE/"detector/149621891317_labels.json").read_text())
    times = {m["ply"]:m["start"]-10*RATE for m in moves
             if m["white"] and 10*RATE <= m["start"] < 15*RATE}
    return [r for r in rows if r["ply"] in times],times


def versions(backing, positive, negative, good_at, bad_at):
    """Hold the accompaniment sample-for-sample constant in the four mixes."""
    base = excerpt(backing,10,15)
    # Fade before the next high note so the excerpt finishes on the phrase.
    base *= np.clip((4.89 - np.arange(len(base))/RATE)/.32, 0, 1)
    def stem(cue, starts):
        y=np.zeros_like(base)
        for start in starts:
            length=min(len(cue),len(y)-start)
            y[start:start+length]+=cue[:length]
        return y
    high, low = stem(positive,good_at), stem(negative,bad_at)
    mixes = (base,base+low,base+high,base+high+low)
    assert max(np.abs(x).max() for x in mixes) < 1
    assert np.allclose(mixes[3]-mixes[1],mixes[2]-mixes[0])
    assert np.allclose(mixes[3]-mixes[2],mixes[1]-mixes[0])
    return dict(zip(ORDER,mixes))


def join_clips(clips):
    """Play each five-second example on a six-second grid."""
    return np.concatenate([np.pad(x,(0,RATE)) for x in clips])


def scored_tracks(moves, backings, rows):
    """Render the Great-move rule and the error rule on White’s moves."""
    from last_tenth import BARS
    assert [(m["ply"],m["san"],m["white"]) for m in moves] == [
        (r["ply"],r["san"],r["white"]) for r in rows]
    cues=percussion()
    out={}
    for name, base in backings.items():
        bad=[m["start"] for m,r in zip(moves,rows) if r["white"] and r["error"]]
        from listening import mark
        x=mark(base,bad,cues[name])
        for m,r in zip(moves,rows):
            if not r["white"] or not r["great"]:
                continue
            assert not r["error"]
            # Keep the upward gesture while following each bar's harmony.
            _,arp=BARS[(m["ply"]-1)//8]
            pitches=tuple(n+12 for n in arp[2:6])
            cue=accents(pitches)[name]
            s=m["start"]
            x[s:s+len(cue)] += cue
        assert np.max(np.abs(x)) < 1
        out[name]=x
    return out


def export():
    moves = score()
    rows, times = example_events(moves)
    good = [times[r["ply"]] for r in rows if r["great"]]
    bad = [times[r["ply"]] for r in rows if r["loss"] >= .1]
    assert len(good)==len(bad)==1
    out = HERE/"audio"
    out.mkdir(exist_ok=True)
    both = []
    for name,base in arrangements(moves).items():
        mixes=versions(base,accents()[name],percussion()[name],good,bad)
        both.append(mixes["Both"])
        wavfile.write(out/(name.lower()+"_four.wav"),RATE,pcm(join_clips(mixes.values())))
        print(name, list(mixes), [round(np.max(np.abs(x)),3) for x in mixes.values()])
    wavfile.write(out/"both.wav",RATE,pcm(join_clips(both)))
    rows=json.loads((HERE/"detector/149621891317_labels.json").read_text())
    for name,x in scored_tracks(moves,arrangements(moves),rows).items():
        wavfile.write(out/(name.lower()+"_scored.wav"),RATE,pcm(x))


if __name__=="__main__":
    export()
