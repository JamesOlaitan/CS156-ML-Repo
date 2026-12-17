# The Last Tenth

This listening demonstration follows [one Bullet game](https://www.chess.com/game/live/149621891317) across three arrangements. Open the extracted folder in Jupyter and select **The_Last_Tenth.ipynb**. The twenty-two audio players are saved in the notebook. If your viewer hides embedded audio, run all eleven code cells in order.

Run M1 to hear the low timpani strike, the knock of a stick on a snare rim and the sliding 808 bass hit. Run M2 and choose a genre. Play A for the unmarked phrase. Replay it in B and listen for the extra percussion at 2.84 seconds. Play C for the race to the finish with no flagged errors.

M3 through M5 play the complete game. M6 checks the mixes against the move log. A loss of at least 0.10 expected points by either side triggers the same percussion sound within each genre. The first example is 15.Ne5 at 12.84 seconds.

M7 introduces a rising musical gesture for a critical move. It plays the same passage in each genre, starting at 0, 6 and 12 seconds. M8 compares four versions per genre, starting at 0, 6, 12 and 18 seconds. The order is neither cue, error only, Great move only and both. M7 and M8 focus on White’s decisions. The same backing plays throughout these comparisons.

The two accents are at 1.97 and 2.84 seconds in each M7 example. The rising cue marks 14.Qxd3, followed by percussion for 15.Ne5. The first move clears the project’s 0.25 gap threshold. A recapture can qualify even if it looks obvious.

M9 compares ten cutoffs and three Stockfish budgets using three actual Rapid reviews. M10 plays the complete arrangements with Great and error accents for White. M11 illustrates a match and an exception on two boards. See [the scoring notes](detector/README.md) for the method and reproduction commands.

## Run locally

The listening notebook was tested with Python 3.12, NumPy, SciPy and IPython. Keep the files together when extracting the ZIP. In a Jupyter environment with a Python kernel, install the dependencies if needed.

```sh
python -m pip install -r requirements.txt
```

The game, scores and the recording of the piano and strings are included. The notebook runs offline without Stockfish or Apple instruments. To also export standalone WAV files to an audio folder, run `python listening.py`. The combined preview in `audio/listen.wav` starts a new genre every 18 seconds. Each section plays the isolated hit, B and C. Run `python highlights.py` to export M7 as `audio/both.wav`, M8 as the three `*_four.wav` files and M10 as the three `*_scored.wav` files.

## Reproducing the inputs

- The PGN preserves the moves and clocks. The headers identify the players by role. The JSON contains Stockfish 19 evaluations at 25,000 nodes per search, including each side's played move and the best move found. To regenerate that file with the matching engine, run `python score_game.py --engine /path/to/stockfish`.
- `last_tenth.py` composes the fixed 16-bar demonstration and can export an unmarked MIDI arrangement. `cinematic_backing.wav` is the recorded backing. The optional `render_sketch.py` rebuilds it using the original Mac's Logic and GarageBand instrument versions. The instrument libraries are not included.
- `listening.py` makes the jazz and electronic arrangements, briefly lowers the backing, and adds the reserved percussion sound for that genre at each flagged move. The notebook displays the marking code. The audio match in M6 tests timing and placement. It does not measure listener preferences.
- `highlights.py` adds independent musical accents and checks that the same backing is present in all four versions. All of these examples are labeled listening guides. A separate study will ask for blind comparisons of other songs.

The composition uses explicit rules for this example. This game was selected for its clock finish and is excluded from the ranking study.
