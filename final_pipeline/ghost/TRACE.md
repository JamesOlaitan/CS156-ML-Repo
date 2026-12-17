# Two moves, two objectives

## What the ghost predicts on the reserved Rapid example

White has 544.0 seconds and Black has 554.7. The earlier same-format rating was 1506. Black's earlier rating is unknown, so both ratings map to Maia-2 category 5. [The forward trace](forward_trace.json) records the entire clock transform and both recapture scores in [game 187888491336](https://www.chess.com/game/live/187888491336). This illustrated game was excluded from training, teacher choice and evaluation.

For move index j, let h be the 1,024-number board vector after the last feed-forward block, u the ten clock and phase features, and W the pretrained output layer including its bias. Each personal score uses a fitted temperature T and the rank-16 correction r.

```text
r = tanh([h, u] A) B
z_j = W(h)_j / T + r_j
log Z = log sum exp(z_k) over legal k
p_j = exp(z_j − log Z)
```

Of the 1,880 output slots, 30 are legal here. For generic Maia-2, T is 1 and r is zero. Fitting the ghost also changes h, which accounts for a difference before temperature scaling.

| Policy | Move | W(h) | T | Correction | Final score | log Z | Probability |
|---|---|---:|---:|---:|---:|---:|---:|
| Generic | 11.Bxf3 | 19.93610 | 1 | 0 | 19.93610 | 19.98831 | 94.913% |
| Generic | 11.gxf3 | 16.98615 | 1 | 0 | 16.98615 | 19.98831 | 4.968% |
| Original | 11.Bxf3 | 20.10451 | 0.972752 | +0.29160 | 20.95927 | 20.98308 | 97.647% |
| Original | 11.gxf3 | 16.99944 | 0.972752 | −0.26617 | 17.20945 | 20.98308 | 2.297% |

James played 11.Bxf3. The original ghost assigns a move log loss of −ln(0.976472) = 0.02381. On this board Stockfish gives that move 0.4905 expected points and 11.gxf3 0.8685, a loss of 0.3780. An imitation gradient would increase the bishop recapture's score further. Its derivative for the move-only loss is p − 1 = −0.02353. The pawn recapture's derivative is p = +0.02297. These are hypothetical derivatives on the excluded diagram. No update uses this board.

### Does any lesson change that decision?

Every [saved student](recapture.csv) still chose the bishop. The probabilities use all 30 legal moves. The practical Rapid policy retained the original after validation. A single reserved example illustrates how stubborn a prediction can be, even when the average score changes on other boards.

| Rapid policy | Choice | 11.Bxf3 | 11.gxf3 |
|---|---|---:|---:|
| Generic Maia-2 | Bxf3 | 94.913% | 4.968% |
| Original | Bxf3 | 97.647% | 2.297% |
| A student | Bxf3 | 98.007% | 1.922% |
| B student | Bxf3 | 98.237% | 1.704% |
| Combined | Bxf3 | 98.111% | 1.826% |
| Transformer student | Bxf3 | 98.261% | 1.668% |
| General | Bxf3 | 97.793% | 2.119% |
| Practical | Bxf3 | 97.647% | 2.297% |

## The combined Rapid student's first update

The [reconstructed first batch](combined_step.json) starts with puzzle `4g6Yo`, a defender lesson from teacher A. Of 400 visits, 363 went to 19...Qxc4 and none to the puzzle solution 19...Re1+. The teacher therefore pushes the student toward a move that misses the solution. The replay row is from a separate historical training game.

| Example | Choice | Target | Before | Unscaled derivative | Batch derivative | After |
|---|---|---:|---:|---:|---:|---:|
| Defender lesson | 19...Qxc4 | 0.907500 | 0.736573 | −0.170927 | −0.002671 | 0.739133 |
| Defender lesson | 19...Re1+ | 0.000000 | 0.000767 | +0.000767 | +0.000012 | 0.000765 |
| Personal replay | 9...Be7 | 1.000000 | 0.795258 | −0.204742 | −0.003199 | 0.799255 |

For this batch the personal correction at row 0, column 749 moves from −0.0406926 to −0.0401924. The derivative of the full loss with respect to that parameter was −0.0022268. The batch mean falls from 2.77431 to 2.75719. Only the separate test games tell us whether following the teacher helps.

## The same batch with the transformer

Use the first Rapid batch from seed 156. Thirty-two external training positions and 32 personal replay positions share an update. [This diagnostic step](encoder_step.json) uses the frozen encoder transformer on a disposable copy of the original ghost. Its predictions include 47 legal actions on the first teaching position, puzzle `4g6Yo` from Lichess source game `dCxmnjjI`. This position is disjoint from every participant exercise and assessment. Black is to move, so the model internally reflects ranks. The tables convert predictions back to the displayed board.

Let q be a teacher distribution, p the student's legal policy and y the one-hot move on a separate personal replay board. The two cross-entropies have equal weight. Each row's contribution to the gradient of its own legal score is (p − q)/64 on a lesson and (p − y)/64 on replay.

| Example | Choice | Target | Before | Unscaled derivative | Batch derivative | After |
|---|---|---:|---:|---:|---:|---:|
| Defender lesson | 19...Qxc4 | 0.423411 | 0.736573 | +0.313162 | +0.004893 | 0.732824 |
| Defender lesson | 19...Qd6 | 0.107759 | 0.056222 | −0.051538 | −0.000805 | 0.057200 |
| Personal replay | 9...Be7 | 1.000000 | 0.795258 | −0.204742 | −0.003199 | 0.799422 |

The same shared parameters receive all 64 contributions. AdamW changes the entry at row 0, column 749 of the Rapid correction matrix from −0.0406926 to −0.0411923 after a parameter gradient of +0.0036134. This is a parameter derivative, distinct from a single move-score derivative. The largest disagreement between the analytic logit derivatives and PyTorch's gradients is below 1.5 × 10⁻⁹.

The average lesson cross-entropy falls from 3.71932 to 3.70635 and replay cross-entropy from 1.19919 to 1.18156. Their mean falls from 2.45925 to 2.44395 on the same batch. The puzzle solution, 19...Re1+, had a teacher probability of only 0.000537. Better agreement with the teacher can still leave the key idea undiscovered. Independent held-out Stockfish scores answer whether the lessons help.

Run `python -m final_pipeline.ghost.trace preview` after preparing the original ghost and encoder policy, or `python -m final_pipeline.ghost.trace full` after the student runs. The full run adds the trained copies to the forward trace and emits matching A, B and combined update traces. All demonstration updates use fresh in-memory copies.
