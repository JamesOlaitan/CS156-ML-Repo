# Which moves earn a rising accent?

The soundtrack uses one rule for Great moves. A player must have alternatives, must play the engine's top choice, and the best remaining move must score at least 0.25 expected points lower. The error rule from Pipeline 2 stays fixed at 0.10 points lost. Mistakes and blunders share a percussion hit. A conflict would retain the error and suppress the positive accent. No conflict occurred in the demonstration.

## Data

I transcribed three Rapid games from the signed-in Safari Game Review and verified the sequences by legal replay. The shorter of the two added games is [189258573984](https://www.chess.com/analysis/game/live/189258573984/review). The longer is [189259932020](https://www.chess.com/analysis/game/live/189259932020/review). The first review was [189770687526](https://www.chess.com/analysis/game/live/189770687526/review). The labels and moves are in reviewed_moves.csv. The complete moves remain in the PGNs so later positions are legal. The two Brilliant decisions and one Tricky decision are excluded from the comparison. There is no separate sound or model for them. The original Bullet PGN has no review labels, so only the gap and the error rule determine its accents.

The [Chess.com guide](https://support.chess.com/en/articles/8572705-how-are-moves-classified-what-is-a-blunder-or-brilliant-etc) describes several ways to earn a Great label. The site also considers strength. This project focuses on the case of one clearly superior choice. No universal official threshold was found.

## Methods and results

In calibration.py each position has a fresh Stockfish 19 search with all moves allowed. The next search excludes the leading move and can consider every remaining legal choice. Both use the same budget, 32 MiB of hash and one thread. The expected score is the native Stockfish win probability plus half the draw probability for the mover. Independently searched scores can disagree. A missing second move or nonpositive gap never triggers a Great accent.

The 174 included decisions comprised nine Great moves. In thresholds.csv, new refers to the two added reviews, prior to the first and personal to White in all three games. Across all 174 decisions, compare ten thresholds from 0.05 through 0.50 and three search budgets. Maximize F1, a balance of precision and recall, then prefer the cheaper budget in a tie. This comparison is exploratory. Several decisions belong to the same game and these games supplied the calibration labels. Agreement on new games remains unmeasured.

At 125,000 nodes the cutoff of 0.25 matched seven Great labels with eight extra flags. At 500,000 nodes the same cutoff gave the same totals. Lowering the 125,000-node cutoff to 0.10 found no additional Great moves and gave four more extra flags. In the two new games alone, the 0.25 rule matched five of seven, with eight extra flags. All eight were Best moves on the site. A large gap often occurs on routine captures, while several paths can be winning at a turning point.

## Reproduce

From the extracted notebook directory with requirements installed, run the following to check the saved results and recompute the grid offline.

```sh
python -m unittest detector.test_rules
python detector/calibration.py
```

To rebuild the searches using Stockfish 19 with the same network, run the following. The second command computes the positive cues for the Bullet game. Its original error scores are in 149621891317.json.

```sh
python detector/calibration.py --rebuild --engine /path/to/stockfish
python detector/score_moves.py --engine /path/to/stockfish
python highlights.py
```
