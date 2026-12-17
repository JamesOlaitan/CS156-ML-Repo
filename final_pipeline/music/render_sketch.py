"""Render the preview using locally installed Logic and GarageBand instruments.

The portable score is the MIDI file. No instrument banks are bundled.
"""
import json
from functools import lru_cache
from pathlib import Path
import wave

import numpy as np
from scipy import signal
from scipy.io import wavfile

from last_tenth import HERE, INPUT, compose

R = 44100
BANK = Path('/Library/Application Support/Logic/EXS Factory Samples/01 Acoustic Pianos/Steinway Piano_consolidated.caf')
STRINGS = Path('/Library/Application Support/GarageBand/Instrument Library/Sampler/Sampler Files/String Ensemble')
STRING_KEYS = {40:'05n7aE2',43:'08n7aG2',45:'10n7aA2',48:'13n7aC3',51:'16n7aD#3',
               54:'19n7aF#3',57:'22n7aA3 M',60:'25n7aC4 M',63:'28n7aD#4 M',
               66:'31n7aF#4 M',70:'35n7aA#4 M'}
# Piano layer offsets for Apple's 2013 consolidated CAF (frames, stereo 16 bit).
PIANO = dict(zip([24,30,36,42,45,48,51,54,57,60,63,66,72,75,78,81,84],
                 [38917120,39097344,39277568,39457792,39638016,39818240,39954432,
                  40134656,40270848,40407040,40543232,40676352,40986624,41119744,
                  41252864,41385984,41519104]))
rng = np.random.default_rng(156)


@lru_cache(None)
def sample(piano, pitch):
    keys = PIANO if piano else STRING_KEYS
    root = min(keys,key=lambda i:abs(i-pitch))
    if piano:
        if BANK.stat().st_size < 183959552:
            raise ValueError('Unexpected instrument version, use the portable MIDI instead')
        raw = np.memmap(BANK, '>i2', 'r', offset=4096+4*keys[root], shape=(round(R*1.9),2))
    else:
        with wave.open(str(STRINGS / (keys[root]+'.wav'))) as w:
            raw = np.frombuffer(w.readframes(R*6),'<i2').reshape(-1,2)
    rate = 2**((pitch-root-(.048 if piano else 0))/12)
    cursor = np.arange(0,len(raw)-1,rate)
    x = np.stack([np.interp(cursor,np.arange(len(raw)),col) for col in raw.T],axis=1)
    return x / max(np.sqrt(np.mean(x[:int(.46*R)]**2)),1)


def drum(pitch,t):
    if pitch == 49:
        noise = rng.normal(size=(len(t),2))
        x = signal.sosfilt(signal.butter(3,5400,btype='high',fs=R,output='sos'),noise,axis=0)
        return .41*x*np.exp(-4*t[:,None])
    f = 46 if pitch == 36 else 60
    x = np.sin(2*np.pi*(f*t+1.33*(1-np.exp(-37*t))))
    return (x*(1-np.exp(-340*t))*np.exp(-6.1*t)*2.7)[:,None]


def render():
    tempo, notes = compose(json.loads(INPUT.read_text())['moves'])
    times = np.cumsum([0]+[30/bpm for _,bpm in tempo]+[30/tempo[-1][1]]*12)
    sec = lambda beat: np.interp(beat*2,np.arange(len(times)),times)
    audio = np.zeros((int((times[len(tempo)]+4.7)*R),2))
    for voice,beat,pitch,duration,velocity,tag in notes:
        start = round(R*(.08 + sec(beat)))
        length = sec(beat+duration)-sec(beat)
        release = .57 if voice=='piano' else .32
        size = int((length+release)*R)
        if voice=='drums':
            x = drum(pitch,np.arange(size)/R)
        else:
            piano = voice=='piano'
            x = sample(piano,pitch)[:size].copy()
            t = np.arange(len(x))/R
            attack = .001 if piano else (.18 if voice=='pad' else .035)
            env = np.minimum(1,t/attack)*np.clip((t[-1]-t)/min(release,t[-1]*.58),0,1)**1.65
            if piano:
                cutoff = 1500 + 4500*(velocity/100)**2
                x = signal.sosfilt(signal.butter(2,cutoff,fs=R,output='sos'),x,axis=0)
                x *= [1.08,.86]
            else:
                x *= [.50,.66] if voice=='strings' else [.5,.5]
            x *= env[:,None]
        audio[start:start+len(x)] += x*(velocity/80)**1.35
    for ch in range(2):
        t = np.arange(R*3)/R
        impulse = rng.normal(size=len(t))*np.exp(-2.65*t)*np.minimum(1,t/.075)
        impulse[:int(.027*R)] = 0
        impulse = signal.sosfilt(signal.butter(2,5700,fs=R,output='sos'),impulse)
        wet = signal.fftconvolve(audio[:,ch],impulse/np.linalg.norm(impulse))[:len(audio)]
        audio[:,ch] += wet*.33
    audio[-R:] *= np.linspace(1,0,R)[:,None]
    audio = np.tanh(audio/(np.percentile(abs(audio),99.93)*1.06))
    audio *= .94/abs(audio).max()
    print('RMS by quarter (dBFS)',[round(10*np.log10(np.mean(x*x)),2) for x in np.array_split(audio,4)])
    # Ship the unmarked mix with the notebook so it plays on other computers.
    mono = signal.resample_poly(audio.mean(axis=1), 1, 2)
    wavfile.write(HERE/'cinematic_backing.wav',R//2,(mono*32767).astype(np.int16))


if __name__ == '__main__':
    render()
