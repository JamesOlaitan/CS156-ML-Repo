"""Build the portable music section. Keep M1–M11 stable in the final notebook."""
import inspect
import os
from pathlib import Path
import sys
import tempfile

import nbformat as nb
from nbclient import NotebookClient

from listening import LABELS, detect, mark, percussion
from highlights import versions
from detector.score_moves import great_move

BASE = Path(__file__).resolve().parent


def build():
    cells = []
    def md(text):
        cells.append(nb.v4.new_markdown_cell(text.strip()))
    def code(label, title, body):
        c = nb.v4.new_code_cell(f"# {label} | {title}\n" + body.strip() + "\n")
        c["id"] = "music-" + label.lower()
        c["metadata"]["tags"] = [label]
        cells.append(c)

    md("""
# The Last Tenth
**CS156 · Final Pipeline · James Olaitan**

The first piece I thought of was Andy Morris’s *Interstellar on Piano*. I love how calmly
it starts. By the end, the notes seem to be racing each other. That last part feels familiar.

In [this Bullet game](https://www.chess.com/game/live/149621891317), I played White.
The last recorded clock readings were 0.2 seconds for me and 0.1 for Black. I lost on time.
I wrote a score for the game and let our clocks set the pace.

**Can you hear a chess mistake?** Both players can trigger a particular drum sound.
I reserve one sound per arrangement for mistakes and blunders. Its timing tells you
when to look at the board. M6 shows who moved and how much the move cost.
M7 adds a second sound for a critical move. M8 compares four versions of one phrase.
M9 compares ten cutoffs and M10 plays the full game with both kinds of accents.
M11 compares real examples from three Game Reviews.

The audio is saved here. To regenerate it, extract the whole ZIP, open this notebook
beside listening.py and run M1 through M11 in order. The labels stay the same if
Jupyter renumbers the cells.
""")
    md("""
## M1 · Learn the three sounds
Start at a comfortable volume. Listen for the **low thump** of a timpani strike,
the **dry knock** of a drumstick on the snare rim, and the **downward slide** of an 808 bass hit.
Each is synthesized here and used only in its own arrangement.
""")
    code("M1","Play each percussion sound alone", '''import numpy as np
from scipy import signal
from IPython.display import Audio, Markdown, display
RATE = 22050
''' + f"labels = {LABELS!r}\n\n" + inspect.getsource(percussion) + '''
def play(title, samples):
    display(Markdown(title))
    display(Audio(samples, rate=RATE, normalize=False))

cues = percussion()
for name, cue in cues.items():
    play(f"**{name} · {labels[name]}**", np.pad(cue, (RATE//5, RATE//2)))''')
    md(r"""
## M2 · Does the sound stand out when the band is playing?
Pick one arrangement. Play **A** to learn the phrase. Play **B** to hear it again
with one accent **2.84 seconds in**. Then play **C**. The clocks push the tempo up
to 151 beats per minute, and neither player triggers the accent.

The two six-second excerpts start ten seconds into the soundtrack. At 12.84 seconds
I moved my knight from f3 to e5. Stockfish preferred castling. Using a win as one
point, a draw as half and a loss as zero, it estimated 0.4985 points for castling
and 0 for my move. Stockfish 19 evaluated both options at 25,000 nodes per search,
once with a free choice and once with my move forced, always from my perspective
on this turn.

For each player, I measure the expected points they gave up on their turn.
I keep the 0.10 threshold from Pipeline 2. Mistakes and blunders get the same sound.

$$L(s,a)=\max(0, E_{\rm best}(s)-E_{\rm played}(s,a)),\qquad b=\mathbf{1}[L(s,a)\ge 0.10].$$
""")
    code("M2", "Compare the original, the accent and the clock race", '''from listening import arrangements, excerpt, score

moves = score()
loss = np.array([max(0, m["best_score"] - m["played_score"]) for m in moves])
loss = np.round(loss, 5)
assert np.array_equal(loss, [m["loss"] for m in moves])
flagged = [m for m, drop in zip(moves, loss) if drop >= 0.10]
starts = [m["start"] for m in flagged]
backings = arrangements(moves)

''' + inspect.getsource(mark) + '''
tracks = {name: mark(x, starts, cues[name]) for name, x in backings.items()}
assert [m["san"] for m in flagged if 10 <= m["start"]/RATE < 16] == ["Ne5"]
for name, x in tracks.items():
    assert np.array_equal(excerpt(x,34,44), excerpt(backings[name],34,44))
    display(Markdown(f"### {name}"))
    play("**A · Original**  ·  10–16 s", excerpt(backings[name]))
    play(f"**B · {labels[name]} at +2.84 s**  ·  10–16 s", excerpt(x))
    play("**C · Race to the finish**  ·  34–44 s  ·  No errors flagged", excerpt(x,34,44))''')
    md("""
## Three complete versions of the same game
Each half-move gets an eighth note. Its piece and destination help choose pitch.
Both clocks set the tempo, which rises from 64 to 151 beats per minute in this game.
I kept the timing of all 128 moves and the underlying melody, changing the
instruments, register and accompaniment. The piano and strings recording is included.
I synthesized the other arrangements in Python. The first error occurs at
**12.84 seconds** in each version.
""")
    for label, name, desc in [
            ("M3","Cinematic","White plays piano. Black answers with strings. Listen for a low timpani strike."),
            ("M4","Jazz","White plays electric piano. Black answers with plucked bass. Listen for a sharp knock above the brushes."),
            ("M5","Electronic","White plays the higher synth. Black answers with low pulses. Listen for the bass sliding down in pitch.")]:
        md(f"### {label} · {name}\n{desc}")
        code(label, name + " | full game", f'display(Audio(tracks["{name}"], rate=RATE, normalize=False))')
    md("""
## M6 · Do the sounds match the move log?
I slide each recorded drum sound over the mix and measure the similarity of the waveforms
by normalized cross-correlation. I use the first 90% of the sound’s energy. The snare
knock decays quickly, so including its silent tail would give the piano too much weight.

I look for peaks above 0.70 at least 0.27 seconds apart. I require zero matches in the
unmarked music and one match within a millisecond of every flagged move in the final mix.
This checks placement. It cannot tell me whether someone recognizes the sound or likes the music.
""")
    code("M6", "Check the unmarked and marked audio", inspect.getsource(detect) + '''
def audio_samples(x):
    # IPython Audio converts the samples to signed 16-bit PCM.
    return (x * 32767).astype(np.int16).astype(float) / 32767

for name, track in tracks.items():
    original = detect(audio_samples(backings[name]), cues[name])
    found = detect(audio_samples(track), cues[name])
    assert len(original) == 0 and len(found) == len(starts)
    offset = np.max(np.abs(found - starts)) * 1000 / RATE
    assert offset <= 1
    print(f"{name:11}  {len(original)} before    {len(found)} after    Largest offset {offset:.3f} ms")

print("\\nSeconds   Side    Move       Points lost")
for m in flagged:
    side = "White" if m["white"] else "Black"
    turn = str((m["ply"] + 1)//2) + ("." if m["white"] else "...") + m["san"]
    print(f'{m["start"]/RATE:7.2f}   {side:7} {turn:10} {m["loss"]:.4f}')''')
    md("""
## M7 · Can I hear a Great move followed by a mistake?
The previous mixes marked both players’ errors. This time I listen only to my
moves as White. I use a rising musical gesture when I pick Stockfish’s first choice
and the best alternative costs at least **0.25 expected points**. There must be a
second legal move. M9 explains how I picked the cutoff.

In the original game I took back a bishop with **14.Qxd3**. Stockfish estimated
0.5015 points for that move and zero for the runner-up. An ordinary recapture
can meet my rule, even if a person finds it obvious. My next move was **15.Ne5**.

**Press Play.** Each arrangement lasts five seconds, with a one-second pause.
The rising gesture comes **1.97 seconds in**, followed by the error sound at
**2.84 seconds**. The same two events play with different instruments in each genre.
""")
    code("M7", "Two consecutive decisions", '''from highlights import TIMBRES, ORDER, accents, example_events, join_clips, versions
from detector.score_moves import GREAT_GAP, SEARCH
rows, times = example_events(moves)

''' + inspect.getsource(great_move) + '''
good = [times[r["ply"]] for r in rows if not r["error"] and
        great_move(r["san"],r["best"],r["second"],r["gap"])]
bad = [times[r["ply"]] for r in rows if r["error"]]
assert good == [times[27]] and bad == [times[29]]
for r in rows:
    if r["great"] or r["error"]:
        print(r["san"], "at", round(times[r["ply"]]/RATE,2), "s",
              "· gap" if r["great"] else "· loss", r["gap"] if r["great"] else r["loss"])
rises = accents()
examples = {name: versions(x, rises[name], cues[name], good, bad)
            for name, x in backings.items()}
play("**0 s · Harp / 6 s · Brushed cymbal and keys / 12 s · Rising synth**",
     join_clips([v["Both"] for v in examples.values()]))''')
    md("""
## M8 · Which version of the same game would I replay?
Pick an arrangement. Each player below repeats one phrase four times.

| Start | What changes |
| --- | --- |
| 0 s | Just the two players and the backing |
| 6 s | Only the error gets an accent |
| 12 s | Only the critical move gets an accent |
| 18 s | Both get an accent |

The notes, tempo and backing level are identical throughout. The two accent parts
are independent, so I can switch either one on and off. This labeled demonstration
shows the four versions. It stays out of my blind preference test.
""")
    code("M8", "Switch the two accents on and off", inspect.getsource(versions) + '''
for name, x in backings.items():
    mixes = versions(x, rises[name], cues[name], good, bad)
    assert tuple(mixes) == ORDER
    assert all(np.array_equal(mixes[k], examples[name][k]) for k in ORDER)
    play(f"**{name} · {TIMBRES[name]} and {labels[name].lower()}**",
         join_clips(mixes.values()))''')
    md(r"""
## M9 · How far ahead must the best move be?

[Chess.com’s public guide](https://support.chess.com/en/articles/8572705-how-are-moves-classified-what-is-a-blunder-or-brilliant-etc)
gives numerical thresholds for errors. For Great moves it describes several kinds
of turning points and takes the player’s strength into account. I found no single
official cutoff. I chose to measure one specific idea. If I passed up the best
move, how much would even the best remaining choice cost me?

$$G=E_1-E_2, \quad E=P(\mathrm{win})+\tfrac12P(\mathrm{draw}).$$

I use the moving player’s perspective. I run Stockfish 19 twice with the same
node budget, first with all legal moves, then with the top move excluded. I call
my move Great for the music if I play the first choice, a second legal move
exists and $G\geq t$. A sole legal move cannot qualify. Finite searches can
disagree, including a negative gap. That never triggers an accent.

I transcribed three Rapid reviews and checked the recorded moves by legal replay.
There were 177 half-moves. I excluded the two Brilliant labels and one Tricky
label. No sacrifice detector is needed. The remaining **174 decisions** included
**nine Great labels**. I kept all the other decisions for testing false alarms.

I tested ten gap thresholds between 0.05 and 0.50 at three search budgets.
I used F1 to balance finding Great moves and avoiding extra accents.
With $H$ matches, $F$ extra accents and $M$ missed Great moves,
$F_1=2H/(2H+F+M)$. When scores tied I preferred the cheaper search.
""")
    code("M9","Compare thresholds against the actual review labels",'''import csv, json
from pathlib import Path
from detector.calibration import grid, SCORES, positions, BUDGETS

reports = grid()
pooled = [r for r in reports if r["sample"] == "all"]
print("Gap      F1 at 25k     125k     500k")
for gap in sorted({r["cutoff"] for r in pooled}):
    scores = [r["f1"] for r in pooled if r["cutoff"] == gap]
    print(f"{gap:.2f}       " + "    ".join(f"{s:.3f}" for s in scores))
winner = max(pooled, key=lambda r:(r["f1"], -r["nodes"], -r["cutoff"]))
assert (winner["nodes"],winner["cutoff"]) == (SEARCH,GREAT_GAP)
print("Sample      Hits / Great    Extra flags")
for r in reports:
    if r["nodes"] == SEARCH and r["cutoff"] == GREAT_GAP:
        print(f'{r["sample"]:10} {r["found"]:4} / {r["great"]:<5} {r["other_marked"]:8}')
with SCORES.open() as f:
    scored = [r for r in csv.DictReader(f) if int(r["nodes"])==SEARCH]
assert len(scored) == len(list(positions())) == 174
print("Game          Turn        Best    Next    Gap")
for r in scored:
    if r["badge"] == "Great":
        turn = str((int(r["ply"])+1)//2) + ("." if r["side"]=="White" else "...") + r["san"]
        print(f'{r["game"]}  {turn:10}  {r["best"]:6}  {r["second"]:6}  {float(r["gap"]):.4f}')''')
    md("""
At **125,000 nodes** per search the **0.25** cutoff matched seven of nine Great
moves and flagged eight other moves. The 0.10 threshold matched the same seven
and added twelve others. My chosen cutoff tied the highest F1 achieved at
500,000 nodes. The three games informed the choice, so this is a small calibration
exercise. These numbers cannot establish performance on new games.

Of the seven matches, five came from the two new games and two came from the
first review. Restricting all three games to my own moves, I matched six of
seven Great labels with five extra accents. A threshold can select an obvious
capture just because the alternatives are costly.

## M10 · Listen to the full game
Run this cell to hear only my decisions accented. The melodic rise at 11.97
seconds comes before the error hit at 12.84 seconds. I used the 125,000-node
gap rule for Great moves and retained the original 25,000-node losses for
mistakes and blunders. The two rules never conflicted in this game.
""")
    code("M10","Play the Great and error accents",'''from highlights import scored_tracks
review = json.loads(Path("detector/149621891317_labels.json").read_text())
for r,m in zip(review,moves,strict=True):
    assert r["nodes"] == SEARCH and not r["conflict"]
    assert great_move(r["san"],r["best"],r["second"],r["gap"]) == r["great"]
    if r["white"] and (r["error"] or r["great"]):
        flag = "Error" if r["error"] else "Great by gap"
        print(f'{m["start"]/RATE:6.2f} s   {(r["ply"]+1)//2}.{r["san"]:<7}  {flag}')
for name, track in scored_tracks(moves,backings,review).items():
    play(f"**{name} · White’s moves**",track)''')
    md("""
## M11 · Where does my rule work, and where does it fail?

* [The short game](https://www.chess.com/analysis/game/live/189258573984/review).
  Chess.com called **7.O-O** Great. My engine gave castling and 7.Be3 the same
  expected score at 125,000 nodes. The gap was zero at all three budgets.
* [The long game](https://www.chess.com/analysis/game/live/189259932020/review).
  My rule found all five of my Great moves, including **25.Nc6**. Black’s
  13...Nxe5 fell below the cutoff. The same rule also picked out routine captures.
* [The earlier Rapid game](https://www.chess.com/analysis/game/live/189770687526/review).
  **12.Bd3** scored only 0.045 more than the next choice at 25,000 nodes. That
  margin reached 0.3125 at 125,000 and 0.3045 at 500,000. Both deeper searches
  agree with the Great label.

The diagrams compare the move I played in green and the engine’s next option in red.
""")
    code("M11","Replay a match and an exception",'''import chess.svg
from IPython.display import SVG
boards = {(r["game"],r["ply"]):board for r,board in positions()}
for gid,ply in [("189259932020","49"),("189258573984","13")]:
    r = next(r for r in scored if r["game"]==gid and r["ply"]==ply)
    b = boards[gid,ply]
    arrows = []
    for san,color in [(r["san"],"green"), (r["second"],"red")]:
        m = b.parse_san(san)
        arrows.append(chess.svg.Arrow(m.from_square,m.to_square,color=color))
    print(f'{r["san"]} vs {r["second"]}   Gap {float(r["gap"]):.4f}')
    display(SVG(chess.svg.board(b, size=325, arrows=arrows)))''')
    md("""
## Would I pick the same songs as the model?
In Pipeline 1 I asked whether a model could predict my preferences. Here I can
freeze the model’s ranking, hide it, and see how often it predicts which song
I would rather hear again.

Two questions go together. Which games make my favorite songs when I group them
by the moves I actually played? And if I keep the game fixed, do I prefer to hear
the Great moves, the mistakes, both, or neither? A mistake that cuts through a quiet
piano phrase could land exactly where a jazz drummer would put an accent. Would
the same games still come out on top if I changed the band?

I chose this game for its ending, so it stays out of the ranking. The accompanying
files include the move scores (`149621891317.json`), three reviewed games and their scores
(`detector/review_gaps.csv`), score generation (`last_tenth.py`), arrangements and mixing
(`listening.py`, `highlights.py`) and the piano and strings (`cinematic_backing.wav`).
""")
    return nb.v4.new_notebook(cells=cells,metadata={
        "kernelspec":{"name":"python3","display_name":"Python 3","language":"python"}})


if __name__ == "__main__":
    os.environ["PATH"] = str(Path(sys.executable).parent)+os.pathsep+os.environ['PATH']
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    notebook = build()
    with tempfile.TemporaryDirectory() as temp:
        os.environ["IPYTHONDIR"] = temp
        os.environ["JUPYTER_RUNTIME_DIR"] = temp
        NotebookClient(notebook, kernel_name="python3", timeout=90,
                       resources={"metadata":{"path":str(BASE)}}).execute()
    nb.validate(notebook)
    for cell in notebook.cells:
        if cell.cell_type == "code":
            print(cell.id, cell.execution_count,len(cell.outputs))
    nb.write(notebook,BASE / "The_Last_Tenth.ipynb")
