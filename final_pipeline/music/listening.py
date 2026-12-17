"""Three settings of the same chess score. The engine signal is a separate track."""
import json
from pathlib import Path

import numpy as np
from scipy import signal
from scipy.io import wavfile

from last_tenth import BARS, INPUT, compose

ROOT = Path(__file__).resolve().parent
RATE = 22050
NAMES = ("Cinematic", "Jazz", "Electronic")


LABELS = {"Cinematic": "Timpani strike", "Jazz": "Snare cross-stick",
          "Electronic": "808 bass slide"}


def percussion():
    """Reserve one drum sound per arrangement for errors by either side."""
    t = np.arange(round(.32 * RATE)) / RATE
    rng = np.random.default_rng(156)
    def tap(lo, hi, decay):
        filt = signal.butter(2, [lo, hi], btype="bandpass", fs=RATE, output="sos")
        return signal.sosfilt(filt, rng.normal(size=len(t))) * np.exp(-decay*t)

    def finish(y, peak, attack):
        y *= (1 - np.exp(-t/attack)) * np.clip((.32-t)/.060, 0, 1)
        return peak * y / np.max(np.abs(y))

    # Timpani. A soft mallet excites a low D and several drumhead modes.
    phase = 2*np.pi*(73.42*t + .28*(1-np.exp(-52*t)))
    drum = sum(a*np.sin(f*phase)*np.exp(-d*t) for a, f, d in
               [(1,1,5), (.85,1.504,7), (.70,2.01,7), (.51,2.46,10),
                (.48,3.01,12), (.26,4.14,16), (.14,5.75,26)])
    drum += 2.0*tap(90, 670, 22) + .6*tap(650, 2600, 53)

    # Cross-stick. A stick laid against the snare head clicks against the rim.
    wood = sum(a*np.sin(2*np.pi*f*t)*np.exp(-d*t) for a, f, d in
               [(.48,418,19), (.95,820,31), (.63,1223,42), (.34,2460,68)])
    wood += 1.25*tap(950, 5800, 125) + .18*tap(2400,6900,24)

    # 808. A punch, a sliding bass note, then saturation for small speakers.
    phase = 2*np.pi*(36.71*t + 9.2*(1-np.exp(-11*t)) + .75*(1-np.exp(-220*t)))
    bass = np.tanh(1.65*np.sin(phase) + .55*np.sin(2*phase) + .31*np.sin(3*phase))
    bass = bass * np.exp(-4.2*t) + .31*tap(1300,3900,150)
    return {"Cinematic": finish(drum, .56, .0025),
            "Jazz": finish(wood, .49, .0005),
            "Electronic": finish(bass, .42, .001)}


def mark(backing, starts, cue):
    """Lower the backing briefly, then mix in the reserved percussion part."""
    volume = np.ones(len(backing))
    alert = np.zeros_like(volume)
    for start in starts:
        start = int(start)
        left, right = max(0, start - int(.024 * RATE)), start + len(cue)
        time = (np.arange(left, right) - start) / RATE
        dip = np.interp(time, [-.024, 0, .06, .24], [1, .50, .50, 1])
        volume[left:right] = np.minimum(volume[left:right], dip)
        alert[start:right] += cue
    mixed = backing * volume + alert
    assert np.max(np.abs(mixed)) < 1, "Clipping would distort the percussion."
    return mixed


def score():
    moves = json.loads(INPUT.read_text())["moves"]
    tempo, notes = compose(moves)
    duration = np.array([30 / bpm for _, bpm in tempo])
    starts = np.rint(RATE*(.08 + np.r_[0, duration.cumsum()[:-1]])).astype(int)
    players = {int(tag.split()[0]): pitch for _, _, pitch, _, _, tag in notes
               if tag[0].isdigit()}
    assert len(moves) == len(players) == len(starts)
    return [{**m, "start": int(s), "pitch": players[m['ply']], "length": dt}
            for m, s, dt in zip(moves, starts, duration)]


def instrumental(events, n, jazz):
    """Keep the move pitches and timing. Change voicing, groove and timbre."""
    rng = np.random.default_rng(156)
    audio = np.zeros(n)
    # Compact jazz voicings in the same key, including sevenths and ninths.
    chords = [[53,60,64], [57,62,65], [57,60,64], [52,58,62],
              [53,58,62], [53,57,60], [53,57,62], [55,61,65],
              [53,60,64], [52,57,60], [57,60,62], [52,58,62],
              [53,58,62], [53,57,62], [55,61,64], [53,57,64]]

    def note(start, pitch, seconds, volume, voice):
        t = np.arange(min(int(seconds*RATE), n-start)) / RATE
        phase = 2*np.pi*440 * 2**((pitch-69)/12) * t
        attack, decay = .008, 3.
        if voice == "keys":
            y = np.sin(phase + 1.05*np.sin(phase*2.001)*np.exp(-10*t))
            y += .23*np.sin(phase*1.004) + .12*np.sin(phase*2)*np.exp(-6*t)
            decay = 2.5
        elif voice == "bass":
            phase += .16*(1-np.exp(-75*t))
            y = np.sin(phase) + .52*np.sin(2*phase)*np.exp(-3*t)
            y += .41*np.sin(3*phase)*np.exp(-5*t) + .25*rng.normal(size=len(t))*np.exp(-135*t)
            attack, decay = .004, 4.3
        elif voice == "brush":
            y = signal.sosfilt(signal.butter(2,[2200,5500],btype="bandpass",fs=RATE,
                                            output="sos"), rng.normal(size=len(t)))
            attack, decay = .025, 12
        elif voice == "lead":
            y = .57*np.sin(phase) + .35*np.sin(phase*1.006) + .35*np.sin(phase*.996)
            y += (.3*np.sin(2*phase) + .15*np.sin(3*phase))*np.exp(-8*t)
            attack, decay = .013, 5
        elif voice == "sub":
            y = np.tanh(1.6*np.sin(phase) + .4*np.sin(2*phase))
            attack, decay = .008, 5.5
        elif voice == "pad":
            y = .5*np.sin(phase*.997) + .5*np.sin(phase*1.004)
            attack, decay = .18, .36
        elif voice == "pulse":
            y = np.sin(2*np.pi*(48*t + 1.22*(1-np.exp(-41*t))))
            attack, decay = .002, 15
        env = (1-np.exp(-t/attack))*np.exp(-t*decay)*np.clip((seconds-t)/.085,0,1)
        audio[start:start+len(t)] += volume*y*env

    for i, event in enumerate(events):
        bar, step = divmod(i, 8)
        s, p, dt = event["start"], event["pitch"], event["length"]
        intensity = 1 - (event["w"]+event["b"])/120
        v = (.61 + .42*intensity)*(1+.08*event["capture"]+.12*event["check"])
        root, arp = BARS[bar]
        if jazz:
            if event["white"]:
                note(s,p,3*dt,.29*v,"keys")
            else:
                note(s,p-12 if p >= 48 else p,2.1*dt,.32*v,"bass")
            if step in (0,5):
                for k, pitch in enumerate(chords[bar]):
                    note(s+int((.29*dt+.009*k)*RATE),pitch,2.4*dt,.117*v,"keys")
            if step in (2,6):
                note(s,0,.28,.068*v,"brush")
            if step in (3,7):
                note(s+int(.32*dt*RATE),0,.19,.042*v,"brush")
        else:
            if event["white"]:
                note(s,p,1.85*dt,.25*v,"lead")
            else:
                note(s,p-12 if p >= 48 else p,1.66*dt,.32*v,"sub")
            if step == 0:
                for pitch in (root+12,arp[2],arp[3]):
                    note(s,pitch,dt*8.5,.071*v,"pad")
            if step in (0,2,4,6):
                note(s,0,.38,.23*v,"pulse")
            if step in (3,7) or (intensity>.67 and step in (1,5)):
                note(s+int(.5*dt*RATE),arp[3+step//3],dt,.11*v,"lead")
            if bar >= 2 and step in (0,2,4,6):
                note(s+int(.5*dt*RATE),arp[step//2+1],.64*dt,.12*v,"lead")
    delay = int((.090 if jazz else .218)*RATE)
    audio[delay:] += (.085 if jazz else .19)*audio[:-delay].copy()
    return audio


def arrangements(events):
    sr, piano = wavfile.read(ROOT / "cinematic_backing.wav")
    assert sr == RATE and piano.ndim == 1
    tracks = [piano.astype(float)/32768, instrumental(events,len(piano),True),
              instrumental(events,len(piano),False)]
    # Match RMS over the active passage. Leave ample headroom for the percussion.
    end = events[-1]["start"]
    mixes = {}
    for name, track in zip(NAMES, tracks):
        x = track / np.sqrt(np.mean(track[:end]**2))
        x = .69*np.tanh(.139*x)
        x *= .093 / np.sqrt(np.mean(x[:end]**2))
        mixes[name] = x
    return mixes


def pcm(x):
    assert np.max(np.abs(x)) <= 1
    return np.rint(x*32767).astype(np.int16)


def excerpt(x, start=10, end=16):
    """Isolate one passage with soft edges at the two cuts."""
    clip = x[start*RATE:end*RATE].copy()
    edge = RATE//10
    clip[:edge] *= np.linspace(0,1,edge)
    clip[-edge:] *= np.linspace(1,0,edge)
    return clip


def detect(samples, cue):
    """Match the portion containing the first 90% of the drum sound’s energy."""
    power = np.cumsum(cue*cue)
    cue = cue[:1 + np.searchsorted(power, .90*power[-1])]
    x = np.asarray(samples, dtype=float)
    sums = np.r_[0., np.cumsum(x*x)]
    energy = np.maximum(sums[len(cue):] - sums[:-len(cue)], 1e-12)
    dot = signal.correlate(x, cue, mode="valid", method="fft")
    similarity = dot / np.sqrt(energy * (cue @ cue))
    return signal.find_peaks(similarity, height=.70, distance=int(.27*RATE))[0]


def export():
    events = score()
    cues = percussion()
    starts = [e["start"] for e in events if e["loss"] >= .10]
    out = ROOT / "audio"
    out.mkdir(exist_ok=True)
    clips = []
    for name, backing in arrangements(events).items():
        cue = cues[name]
        x = mark(backing, starts, cue)
        wavfile.write(out/(name.lower()+".wav"), RATE, pcm(x))
        isolated = np.zeros(RATE)
        isolated[RATE//5:RATE//5+len(cue)] = cue
        # Each preview lasts 18 seconds. The raw hit comes first, then move 15,
        # then the last ten seconds of action with neither side triggering a hit.
        demo = np.concatenate([isolated, excerpt(x), np.zeros(RATE//2),
                               excerpt(x,34,44), np.zeros(RATE//2)])
        clips.append(demo)
        wavfile.write(out/(name.lower()+"_preview.wav"), RATE, pcm(demo))
        found = detect(pcm(x)/32767, cue)
        print(name, "peak", round(np.max(np.abs(x)),3),
              "hits", np.round(found / RATE, 4),
              "unmarked", np.round(detect(pcm(backing)/32767, cue)/RATE, 3))
        assert len(detect(pcm(backing)/32767, cue)) == 0
        assert len(found) == len(starts)
        assert np.max(np.abs(found-starts)) <= .001*RATE
        assert np.array_equal(excerpt(x,34,44), excerpt(backing,34,44))
    wavfile.write(out/"listen.wav", RATE, pcm(np.concatenate(clips)))


if __name__ == "__main__":
    export()
