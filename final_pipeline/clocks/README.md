# Can a check buy time in Bullet?

With a few seconds left, I sometimes check my opponent just to make them think. The record gives me two ways to see whether that helped. I can measure how much time the reply took, and I can look up who eventually ran out of time. The second question is harder because either of us could also win by checkmate.

![A costly queen check and a close rook choice](results/checks.png)

In the [queen game](https://www.chess.com/game/live/187564465838), I spent 1.3 seconds moving my queen to a8 with check. Black had only one legal reply and spent two seconds on it. That sounds like a good trade until I look at what I left on the board. I could have taken a bishop on d1 with my rook. Stockfish rated the capture as winning and my check as losing. I eventually ran out of time.

In the [rook game](https://www.chess.com/game/live/187584201078), both choices left me close to a draw according to Stockfish. I played the check, my opponent spent 0.7 seconds replying and I won on time. The model predicted a longer reply to my check than to the alternative. It still gave me the same chance of winning on time either way. These examples were selected after computing the results and rechecked at 250,000 nodes. [Lines and scores](results/examples.json)

## Reconstructing the clocks

I used the complete records of the one-minute games where neither side gets bonus time after a move, often written 60+0. This includes short games and turns omitted from the earlier sample of positions. In 1,215 of the 2,110 earliest games one side won on time. I won 786 of those games and lost 429. After checking these totals against the raw archive I excluded the illustrated games used elsewhere in the project. The [audit](results/audit.json) records each exclusion and ending.

The clock printed beside a move gives the time left **after** that move. On my turn I saved both clocks, the board after my move and the previous pace of each player. A reply that changed my opponent's clock from 6.7 to 4.7 seconds took 2.0 seconds. I used that new reading only to calculate the answer. If I played Black, I skipped White's opening move because it was never a reply to me.

A missing reply has no duration. I kept an opponent running out of time before replying separate from checkmate and resignation. For the outcome model I included decisions that left a legal reply even when the opponent failed to play it. A positive label means I eventually won that game on time. Several turns can share the same game outcome, which is why I resampled entire games in the uncertainty calculation.

## What the models learned

After removing earlier illustrated examples, there were 70,049 completed replies for training, 2,385 for validation and 3,150 in the later test games. I treated each eligible position equally. Longer games therefore contribute more observations. The timing baseline looks up the training median in one of six opponent-clock ranges, divided at 2, 5, 10, 20 and 40 seconds. Finer ranges near zero distinguish the closing scramble from the rest of the game.

I fit boosted trees with a median target because the absolute error in seconds matters and an unusually long pause can pull a mean upward. A clock model gets the two remaining times and their difference. The larger model adds move number, number of replies, checks, captures, new attacks on a more valuable piece, material, side and each player's mean pace up to that turn. The threat indicator uses the moving piece's geometry. It can count attacks that would be unsafe to carry out. The legal reply count, unlike the actual reply, can be computed immediately.

For the chance of winning on time I used the same two input sets to train classifiers. A logistic fit on the validation predictions recalibrates each classifier. The Brier score averages the squared difference between each probability and the eventual zero-or-one outcome, so a confident wrong prediction costs more than a cautious one. All four fits use 90 boosting iterations, up to 15 leaves per tree, at least 60 positions per leaf and a learning rate of 0.08. These are fixed small model settings. The [implementation](predict.py) uses the same inputs for recorded and hypothetical moves.

| Error on the later games | Clock range median | Two clocks | Board, clocks and pace |
| --- | ---: | ---: | ---: |
| Mean absolute error, 3,150 replies | 0.782 s | 0.746 s | 0.704 s |
| Median absolute error | 0.500 s | 0.476 s | 0.440 s |
| Mean absolute error, 388 replies with at most 10 seconds left | 0.531 s | 0.543 s | 0.484 s |
| Median absolute error in those 388 replies | 0.400 s | 0.432 s | 0.361 s |
| Brier score, 3,184 decisions | — | 0.211 | 0.194 |

![Paired forecast differences by clock and stage](results/clock_errors.png)

Board and pace information reduced the two-clock model's average time error by 42 milliseconds. A 95% interval from 4,000 paired draws of whole games put the reduction between 31 and 54 milliseconds. The Brier change was less certain, from −0.041 to +0.001. Across decisions, the larger classifier predicted a 44.0% chance of winning on time while the observed frequency was 37.1%. This is an important limit when interpreting small differences between proposed moves. [Metrics by game stage](results/metrics.json) · [Probability calibration](results/reliability.csv) · [Recorded outcomes and forecasts](results/predictions.csv.gz)

### Which features helped?

I refit the forecasting model with smaller sets of inputs to see whether it mostly learned the players’ usual pace. On the same 3,150 replies, adding move number, color and pace to the clocks lowered mean absolute error from 0.746 to 0.727 seconds. Adding piece count, material difference and the capture indicator brought it to 0.713. With legal reply count it was 0.708, and with checks and threats too it was 0.704. The last two indicators together reduced the average error by about four milliseconds, with a paired game interval from two to six milliseconds.

## Comparing checks and other threats

I first compared moves from **different** positions with similar clock readings, game stage and capture status. Within each overlapping group I weighted both sides by the smaller number of observations. The 266 checks in those groups drew replies averaging 1.33 seconds, compared with 1.40 for the 2,458 other moves. Nonchecking attacks on a more valuable piece averaged 1.69 seconds, compared with 1.48 for their comparison moves. The boards still differ, and these means include only replies that were played.

Could I have made a different move on the **same** board? For each actual check, I asked Stockfish to pick its favorite nonchecking move. For an attack on a more valuable piece I also excluded that kind of attack from the alternatives. I compared unrestricted play and both forced first moves at 25,000 nodes per search. I kept an alternative if it scored within 0.02 expected game points of the best score found. This uses the same tolerance as the personal style comparison. The [sensitivity table](results/alternatives.json) also reports 0.01 and 0.05.

Across 232 checks from 63 games with a viable alternative, the predicted median reply took **0.103 seconds longer** on average after the check. The 95% game interval was 0.068 to 0.135 seconds. For the 74 checks with my opponent at ten seconds or less, the predicted difference grew to 0.184 seconds. The separate group of 197 nonchecking attacks gave a predicted difference of 0.067 seconds. These are changes in model predictions holding both clocks fixed. They differ from the observed comparison because the boards, sample and target statistic all changed.

The checks gave up 0.039 expected game points on average compared with the alternatives. Only 33 of 232 boards had a reference score between 0.20 and 0.80. In the others the engine frequently saw a likely win or loss either way, making differences harder to detect. The estimated change in my chance of winning on time was −0.44 percentage points, with a game interval from −1.25 to +0.39. These intervals condition on the fitted models. Nobody played the alternatives, so I cannot tell which individual games would have ended differently. [Paired decisions](results/pairs.csv)

The forecasts depend on how I describe the move. In a follow-up check I refit the model without the check and threat indicators. It could still see how many legal replies my opponent had. The forecast difference for checks fell from 103 to 44 milliseconds. For nonchecking threats it went from +67 to −36 milliseconds. The range makes me particularly cautious about claiming a time advantage for threatening moves. [Feature comparisons and predicted contrasts](results/controls.json)

## Comparing the players on my recorded turns

The [matched panel](results/panel_means.csv) returns to the earlier sample of turns. It contains 1,097 Bullet positions and 347 Rapid positions after removing demonstrations and repeated earlier boards. I compared each move to the unrestricted Stockfish search from that position with its complete game history. The same 25,000-node rule applies to previously scored and newly proposed moves. A higher forced search score counts as zero loss.

The 1,044 one-minute positions from 91 games also receive forecasts at the time remaining after my actual move. This asks how a human opponent might respond if each player spent exactly as long as I did. The forecasts cannot measure machine inference latency or account for time a different choice might have cost me. A terminal board has no predicted reply duration. Each paired comparison of durations requires legal replies after both candidates. [Row-level results](results/panel.csv.gz) · [Paired differences](results/panel_contrasts.csv)

## Reproduce the study

Start from the repository root with the Pipeline 2 dependencies, the PGN archive and Stockfish 19 installed. Replace the engine path with the local executable. The last panel command uses the completed A and B checkpoints and the saved predictions for the transformers and ghosts. The analysis of my recorded decisions is independent of those models.

```sh
python -m pytest -q final_pipeline/clocks/test_clocks.py
python -m final_pipeline.clocks.replay
python -m final_pipeline.clocks.evaluate
python -m final_pipeline.clocks.options --engine /path/to/stockfish
python -m final_pipeline.clocks.examples --engine /path/to/stockfish
python -m final_pipeline.clocks.controls
python -m final_pipeline.clocks.panel --engine /path/to/stockfish --direct --engines
```

The code accepts any legal candidate on a standard 60+0 position. The first call fits models from the retained table and caches them in memory. For many positions, pass a list of board, move and clock tuples to `score_batch`.

```python
import chess
from final_pipeline.clocks.predict import score_options
board = chess.Board("8/r7/2k5/PR6/1K6/8/8/8 w - - 1 52")
moves = [board.parse_san("Rb6+"), board.parse_san("Re5")]
forecasts = score_options(board, moves, own_s=15.3, opponent_s=1.6)
```
