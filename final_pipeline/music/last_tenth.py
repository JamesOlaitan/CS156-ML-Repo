"""The Last Tenth. An original, hand-arranged 16-bar sketch for a single Bullet game.

Run after score_game.py. The MIDI file includes a cue for each half-move.
The arrangement, including its chord progression, is fixed for this demonstration.
"""
import json
from pathlib import Path
from struct import pack

HERE = Path(__file__).resolve().parent
INPUT = HERE / "149621891317.json"
TICKS = 480
# Bass note, then a rising arpeggio including the upper melody choices.
BARS = [
    (38, [50,57,62,65,69,74,76]), (34, [46,53,58,62,65,69,74]),
    (33, [48,53,57,60,65,69,72]), (36, [48,55,60,62,67,72,76]),
    (31, [46,50,55,58,62,65,69]), (29, [45,50,57,62,65,69,74]),
    (34, [46,53,58,62,65,69,74]), (33, [45,52,57,61,64,67,73]),
    (38, [50,57,62,65,69,74,77]), (29, [48,53,57,60,65,69,76]),
    (34, [46,53,58,62,65,69,74]), (36, [48,55,60,64,67,72,74]),
    (31, [50,55,58,62,67,70,74]), (34, [46,53,58,62,65,69,74]),
    (33, [45,52,57,61,64,67,73]), (38, [50,57,62,65,69,74,76]),
]


def compose(moves):
    assert len(moves) == 8 * len(BARS)
    notes, tempo = [], []
    def add(voice, start, pitch, duration, force, tag="backing"):
        notes.append((voice, start, pitch, duration, round(min(force, 119)), tag))
    for i, r in enumerate(moves):
        bar, step = divmod(i, 8)
        beat = i * 0.5
        bass, arp = BARS[bar]
        pressure = 1 - (r['w'] + r['b']) / 120
        sprint = max(0, 1 - max(r['w'], r['b']) / 12)
        bpm = round(64 + 47 * pressure**1.4 + 41 * sprint)
        tempo.append((beat, bpm))
        square = r["uci"][2:4]
        file = ord(square[0]) - ord('a')
        rank = int(square[1]) if r['white'] else 9 - int(square[1])
        identity = "PNBRQK".index(r["piece"])
        choice = (file + rank + identity) % 3
        level = 46 + 23*pressure + 13*sprint + 7*r["capture"] + 10*r["check"]
        tag = str(r['ply']) + " " + r['san']
        if r['white']:
            melody = arp[3 + choice + int(r["check"])]
            add("piano", beat, melody, 1.65 if step != 6 else .97, level, tag)
            if pressure > .56:
                add("piano", beat + .016, melody - 12, .81, level*.68)
            if sprint > .25 or r['check']:
                add("piano", beat + .25, arp[4 + (choice+1)%3], .63, level*.69)
        else:
            pitch = arp[choice + 1]
            if len(r["uci"]) > 4:  # Promotion with check
                pitch = arp[5]
            add("strings", beat, pitch, 1.25 if i < 127 else 2.2,
                level*(.42+.35*pressure), tag)
            if r["check"] or r["capture"]:
                add("piano", beat, pitch+12, .76, level*.76)
        if step == 0:
            add("piano", beat, bass, 3.85, level*.91)
            add("piano", beat+.028, arp[0], 3.3, level*.73)
            if bar > 1:
                add("pad", beat, bass+12, 3.94, 19+pressure*19)
            if bar > 5:
                add("pad", beat+.012, arp[2], 3.92, 14+pressure*13)
        if step in (1, 3, 5, 7):
            add("piano", beat+.013, arp[[1,2,1,3][step//2]], 1.14, level*.59)
        if pressure > .36 and i < 127:
            add("piano", beat+.25, arp[[1,2,0,2,1,3,1,2][step]], .72, level*(.41+.22*sprint))
        if pressure > .64 and i < 125 and step in (1,3,5,7):
            add("piano", beat+.01, arp[3+(step//2)%3]+12, 1.21, level*(.42+.32*sprint))
        if step == 4 and pressure > .35:
            add("piano", beat, bass+12, 1.8, level*.81)
        # The listening exercise adds a single fixed error signal after mixing.
        # Keep this backing independent of the engine labels for blind ranking.
        if sprint > 0 and step in (0, 2, 4, 6):
            add("drums", beat, 41, .45, 33+45*sprint)
        if len(r["uci"]) > 4:
            add("drums", beat, 49, .65, 71)
            for k in (62, 69, 74, 77, 81):
                add("piano", beat+(k-62)*.008, k, 2.5, 86)
    return tempo, notes


def variable(n):
    result = [n & 127]
    while n >= 128:
        n >>= 7
        result.insert(0, 128 | (n & 127))
    return bytes(result)


def write_midi(tempo, notes, path):
    events = []
    channels = {"piano": 0, "strings": 1, "pad": 2, "drums": 9}
    for channel, program in enumerate([0, 48, 49]):
        events.append((0, 0, bytes([192+channel, program])))
    for beat, bpm in tempo:
        us = round(60000000 / bpm)
        events.append((round(beat*TICKS), 1, bytes([255,81,3]) + us.to_bytes(3, 'big')))
    last = {}
    for voice, beat, pitch, duration, vel, tag in sorted(notes, key=lambda x:x[1], reverse=True):
        ch = channels[voice]
        start = round(beat*TICKS)
        end = min(round((beat+duration)*TICKS),last.get((ch,pitch),10**9)-1)
        if end > start:
            events.extend([(start, 4, bytes([144+ch,pitch,vel])), (end, 2, bytes([128+ch,pitch,0]))])
            last[ch,pitch] = start
        if tag[0].isdigit():
            label = tag.encode()
            events.append((start, 3, bytes([255,6])+variable(len(label))+label))
    data, previous = bytearray(), 0
    for tick, _, message in sorted(events):
        data.extend(variable(tick-previous) + message)
        previous = tick
    data.extend(bytes([0,255,47,0]))
    path.write_bytes(b'MThd'+pack('>IHHH',6,0,1,TICKS)+b'MTrk'+pack('>I',len(data))+data)


if __name__ == '__main__':
    tempo, notes = compose(json.loads(INPUT.read_text())['moves'])
    assert len([n for n in notes if n[-1][0].isdigit()]) == len(tempo)
    write_midi(tempo, notes, HERE / "the_last_tenth.mid")
    print("BPM", tempo[0], tempo[-1], "duration before release", sum(30/bpm for _,bpm in tempo))
