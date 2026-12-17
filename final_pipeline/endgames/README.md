# Can a player keep an exact win or save a draw?

I tested one decision at a time in king and pawn against king. An exact answer lets me give credit to every move that preserves the best outcome. If three king moves win, all three get the same credit. A move that loses a win or a draw costs half a point in this ending. The test is about choosing one move with perfect continuation assumed. It does not show that the same player would finish the game correctly.

## What happened

| Player | Simulations | Wins kept / 128 | Draws saved / 128 | Both / 256 | Retention |
|---|---:|---:|---:|---:|---:|
| Uniform legal, expected | 0 | 74.46 | 52.14 | 126.60 | 49.5% |
| A | 0 | 90 | 99 | 189 | 73.8% |
| A | 400 | 106 | 104 | 210 | 82.0% |
| A | 800 | 107 | 105 | 212 | 82.8% |
| B | 0 | 107 | 93 | 200 | 78.1% |
| B | 400 | 103 | 109 | 212 | 82.8% |
| B | 800 | 106 | 114 | 220 | 85.9% |
| B before self-play | 0 | 105 | 100 | 205 | 80.1% |
| B before self-play | 400 | 111 | 105 | 216 | 84.4% |
| B before self-play | 800 | 113 | 104 | 217 | 84.8% |
| Mixed replay | 400 | 116 | 77 | 193 | 75.4% |
| Encoder | 0 | 106 | 76 | 182 | 71.1% |
| Encoder–decoder | 0 | 104 | 95 | 199 | 77.7% |

B with 800 simulations kept the optimal result on 220 boards. Looking ahead repaired 29 of B’s original errors and introduced nine, a net gain of 7.8 percentage points [3.5, 12.1]. Nearly all the gain came from defending. The number of saved draws rose from 93 to 114 while the number of wins kept fell from 107 to 106. Its advantage over the supervised starting point at 800 simulations was 1.2 points [−3.5, 5.5]. This panel does not separate their performance clearly.

At 400 simulations, mixed replay kept 13 more wins than B but saved 32 fewer draws. Looking at only the positions with the pawn would have reversed that comparison. In follow-up checks, B with 800 simulations kept the optimal result on 51 of 62 boards with only one correct move and 159 of 195 without an immediate promotion. It got all 61 with an immediate promotion right.

![The first sampled win and draw](examples.png)

I chose the first board of each kind before reading the players’ answers. On the left, moving the king to e4 wins and moving the pawn to the same square draws after ...Ke7. All twelve tested configurations missed the win. A’s direct choice was Kg3, B’s was Kf2 and the rest played e4. On the right, only the encoder played ...Ka7. Every other configuration found ...Kb7. The [illustrated lines](examples.pdf) are checked against the tables by the generator.

## Freezing the sample

I generated [256 legal, nonterminal positions](positions.json) from scratch with seed 156259 before scoring any player. I used no personal games, private exercises or model predictions to choose the boards. Every position has more than one legal move and at least two possible outcomes under best play. In 128 positions the side with the pawn can keep a win or drop to a draw. In the other 128 the lone king can save a draw or lose. White and Black each move in 64 positions of each type.

I normalized each position to a white pawn and compared it with every earlier position and its horizontal reflection. I rejected a candidate whenever all three corresponding pieces were within a king step of their counterparts, regardless of turn. The half-move clock starts at zero and there is no prior history. The [generator](panel.py) checks ordinary chess legality, without trying to reconstruct an opening for each placement. These are deliberately selected decisions, so the results describe this panel rather than the natural frequency of such positions.

## What counts as correct?

I used the regular-chess Syzygy tables distributed in the [official python-chess 1.11.2 source release](https://pypi.org/project/chess/1.11.2/). I verified the archive against PyPI’s published SHA-256 before extracting just the five three-piece win/draw/loss tables and their distance-to-zeroing companions into temporary storage. The [manifest](sources.json) records each file’s size and hash and the hash of the frozen sample. The pawn, queen, rook, bishop and knight tables cover all promotion choices.

For each move I probed the resulting position and negated the result because the opponent moves next. The [Syzygy probe API](https://python-chess.readthedocs.io/en/stable/syzygy.html) returns +2 for a win, 0 for a draw and −2 for a loss. None of these choices required a special fifty-move interpretation. The largest absolute distance to a pawn move, capture or mate recorded for a successor was 32 half-moves. For each of the 256 roots, the best successor outcome exactly matched the root probe. The probes cover 1,882 legal actions.

The measured retention rate is the fraction of positions on which the selected move keeps that best outcome. The uniform baseline averages the number of optimal moves divided by the number of legal moves on each board. This is its exact expected score for this sample. The reported intervals resample positions with replacement 5,000 times within the four task and side-to-move groups. Comparisons use the same draws for both players. The intervals describe variation across these boards. They do not measure uncertainty about a tablebase answer or variation from retraining the networks.

## Running the check

Use the repository root. [Benchmarking](benchmark.py) needs the trained checkpoints and the included sample. It runs on one CPU thread with no model updates or GPU and no network requests. Search uses the ordinary depth cap of 32, batch size 32, eight pending paths per board and no noise. Each position has a fresh tree. The 800-path run continues the first 400 paths. On the first batch for each eligible player I check that an independent fresh 800-path search has exactly the same root visits. The two direct transformers rank only legal moves at play time. No model receives any probe result.

```sh
pipeline_2/.venv/bin/python -B -m final_pipeline.endgames.benchmark
pipeline_2/.venv/bin/python -B -m final_pipeline.endgames.summarize
pipeline_2/.venv/bin/python -B -m final_pipeline.endgames.illustrate
pipeline_2/.venv/bin/python -B -m pytest -q final_pipeline/endgames/test_endgames.py
```

The [offline tests](test_endgames.py) check the board allocation and spacing, all 3,072 recorded choices and the six checkpoint hashes. They compare every saved tensor from A, B and mixed replay with each player’s round-24 archive. The short filenames include an extra metadata field, so their file hashes differ from those of the corresponding round archives even though the model tensors agree.

To verify the sample itself, [panel.py](panel.py) fetches the pinned public source archive and requires a byte-for-byte match to the stored manifest and positions. Use `--archive /path/to/chess-1.11.2.tar.gz` to supply an existing copy instead.

```sh
pipeline_2/.venv/bin/python -B -m final_pipeline.endgames.panel
```

The [player hashes](run.json), [choices and root probabilities or visit counts](choices.csv), [rates](summary.csv), [paired differences](contrasts.csv) and [first two examples](examples.json) are saved separately. “Only one” means that exactly one legal action preserves the best outcome. “Promotion” means a promotion is legal immediately, regardless of which action was selected. I looked at these extra subsets after fixing the sample. None of the results were used for training or model selection.
