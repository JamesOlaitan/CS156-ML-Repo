# A chess player trained to imitate James

**Can it guess the moves James makes, even when it would be better to play something else?** On 1,097 later Bullet turns, the personalized player placed the recorded move in its top three 73.3% of the time. Generic Maia-2 reached 71.4%. The difference was most visible on the 177 turns where James lost at least a tenth of an expected point. On those turns the rates were 58.2% and 48.6%. Imitating mistakes can help forecast a person and hurt a chess player.

On 347 Rapid turns, the personalized model reached 79.5% top-three accuracy and generic Maia-2 reached 78.7%. Top-one accuracy and log loss moved slightly in the other direction. All three Rapid intervals contained zero. See [the comparison by format](imitation.csv) and [paired uncertainty](imitation_contrasts.csv).

## Check a result immediately

Run the short example from the project root. It uses Python's standard library to reconstruct the six imitation metrics from recorded forecasts and verifies that both players saw exactly the same boards.

```sh
python3 final_pipeline/ghost/demo.py
```

## What changed since Pipeline 2

[Pipeline 2](../../pipeline_2/data/README.md) replayed the Chess.com PGNs and sampled up to twelve personal turns in moves 6–45 per game. The previous assignment already used these historical test games. These numbers are a new analysis of old games. The external puzzle study uses disjoint game sources.

[history.py](history.py) checks whole games, disjoint dates, earlier rating source timestamps and unique raw URLs. It excludes illustrated games and compares piece placement, side to move, castling and en passant after normalizing Black to move as White. Removing an additional 55 validation and 33 test positions found in earlier partitions leaves 31,782 training turns, 6,832 validation turns and 1,444 test turns. The [audit](split_audit.json) identifies the input and exclusions. The same repeated training positions may appear within a split. Predicting moves in this sample is more difficult than predicting the first move from memory.

The [Maia-2 authors](https://github.com/CSSLab/maia2) supply a pretrained Rapid network with an Elo-conditioned policy. The fixed base weights have SHA-256 `65aae8465eed5e65df66a24ea7370715579f9e5435098d06fe18bdb1e267e997`. [Pipeline 2's feature code](../../pipeline_2/maia_features.py) caches eight frozen 1,024-dimensional tokens per distinct input. [Its adaptation code](../../pipeline_2/maia_transfer.py) supplies the two heads and last feed-forward block. This study fits and saves a new player. It uses separate transforms, optimization and epoch selection per format, filters earlier examples, compares nested training sets, reloads the fitted adapters for games and tests strategy-specific student copies.

Before a move the model can use the board, earlier Elo estimates, time control, clocks and half-move number. The clock features use log(1+x), training-only standardization, clipping and missing indicators. The archive's first personal rating falls back to the training median and an unknown opponent defaults to the active estimate. Stockfish and the actual move provide training or evaluation targets only. A fitted final residual block feeds a temperature-scaled Maia policy with a rank-16 personal correction. Illegal logits are excluded. Training minimizes mistake classification loss plus 0.30 times the negative log probability of the recorded move. Personal ratings and replay strength are fixed in a live game unless supplied explicitly.

Each nested set adds successively older complete eligible games while keeping the validation and test turns fixed. [The nested results](nested.csv) use separate refits and [twelve validation epochs](epochs.csv) per size. The original ghost for transfer uses all 2,597 Bullet and 123 Rapid training games, with epochs 5 and 8 selected by validation log loss. The Bullet curve is nonmonotonic. Its best validation loss occurs at 1,024 games. Adding older games changes both sample size and how closely the training period resembles the test period. The full-history player was the prespecified starting point for teaching.

![Validation learning and held-out imitation by sample size](learning.svg)

[Verification](verification.json) compares live and cached estimates on 48 positions per format. It also checks legal masks for both colors in promotion, castling and en passant positions. At play time the [loader](player.py) requires the verified Maia base and the corresponding saved adapter. It calls no teacher or Stockfish.

```python
import chess
import torch
from final_pipeline.ghost import Ghost

torch.set_num_threads(1)
player = Ghost("original")
board = chess.Board()
move = player.play(board, "bullet", own=60, opp=60)
print(board.san(move))
```

## Personal tendencies and recurring costs

[behavior.py](behavior.py) compares the recorded action, uniform legal choice, policy mass and greedy choice on the same positions where both action types are available. A buildup move is a non-capturing, non-checking move that increases the number of distinct non-king attackers on the enemy king or its adjacent squares. A threat means the moved piece newly attacks a more valuable non-king piece without checking. A sole-defender lapse allows an immediate capture of a previously protected friendly piece. The definitions are geometric. Neither intent nor soundness follows from the geometry. Phase, time pressure and a subsequent check in the recorded game are separate descriptive strata. Future moves never enter the model.

[Opening reuse](opening_reuse.csv) compares the first one to five personal moves with earlier same-format, same-color sequences. It ignores the opponent's moves. More available prior Bullet games increase opportunities for a match. On test games with five personal moves, the five-move sequence recurred in 79/96 Bullet games and 12/31 Rapid games.

[Recurring costs](recurrence.csv) use only the older training split. For a recorded loss of at least 0.10 expected points, [costs.py](costs.py) checks the next three plies of the stored 25,000-node principal variations. A missed tactic must appear on the preferred line and be absent from the played line. A conceded tactic must appear in the opponent's reply line and be absent after the preferred move. Forks require a subsequent capture, defender removal requires the newly undefended target to be taken, clearance requires a newly opened check or slider capture, and a kingside attack requires linked forcing moves. Pin is a separate control. [Matched examples](cost_examples.csv) may meet more than one condition. These conservative screens miss longer sequences and cannot establish why a player erred.

## The four lessons

The original personal player is immutable. The external [Lichess puzzle split](../practice/transfer.json) and [additional general boards](../practice/extra_general.json) provide 256 training examples per taught concept, 1,024 general examples and 64 validation plus 64 test boards per topic. Pin and general are evaluation controls. No training uses the 90 human assessment positions, their answers or any participant responses. The training and scoring scripts check file hashes and game, puzzle and mirrored-position uniqueness. External puzzles use the format-specific training median rating for both players and a full 60- or 600-second clock because no historical game clock is available.

The A and B teachers supply visit proportions from 400 simulations, a depth cap of 32 and width 8, without root noise. Transformer probabilities include all legal moves and promotion tokens. Each lesson batch uses 32 targets and 32 sampled personal replay turns. Copies start from identical weights with seed 156. The mean objective is (teacher cross-entropy + w × personal cross-entropy) / (1 + w). Four passes produce 32 updates for a single theme and 128 for a combined student. The default weight w is 1.0. Replay uses observed sound personal choices with at least one sound alternative. Teachers, lesson order, replay and optimizer budgets are matched across the main arms.

1. The validation selection compares separate A and B students per theme and format. The lower student loss wins. Exact ties use a fixed seeded draw. Improvement over the original and the corresponding 256-example general control is required for a practice recommendation. A theme also needs recurrence in at least two games. The recommendation averages percentile ranks of recurring cost and advantage over general instruction. All four topics receive equal practice independent of this later recommendation.
2. Before training tournament students, the code checks the original ghost's completed tournament, frozen transformer and engine identities, and weight hashes. New copies learn from A, B, the validation-selected teacher by theme or the validation-winning transformer. A general student gets the same number of distinct examples and the same number of recommendations from each selected teacher. Each model plays on its own.
3. A separate comparison varies w over 0, 0.25, 1 and 4. The original is also eligible. The practical version minimizes validation loss while allowing at most one percentage point below the original's personal preference score. Tighter and looser thresholds are tested with the same validation-only rule.
4. The held-out comparison uses the greedy legal move. Stockfish 19 scores an unrestricted root and forces the selected move from the same board unless it was already first. Each search uses a fresh game, one thread, 32 MB hash and 25,000 nodes. The mover's expected score is wins plus half of draws divided by 1,000. Loss is the reference minus the forced score, floored at zero. Cached scores are keyed by binary checksum, node budget, FEN, move and line count. Gain is the paired reduction in loss. Intervals resample whole games 4,000 times. Uncertainty is conditional on this fitted model, puzzle sampling and seed.
5. The ghost-only ranking uses the original and combined Rapid policies on every member of the 30 assessment triplets. Bullet is a sensitivity analysis. The pin set is reported separately. Leaving one board out checks ranking stability. This script never reads human responses.

The personal preference panel first restricts to archived expected scores between 0.20 and 0.80 and recorded losses at most 0.05, sampling up to 240 turns per format and split. A fresh four-line Stockfish search supplies alternatives. Each candidate and the actual move are independently checked, with the unrestricted reference included. At least two candidates and the actual choice must be within 0.02 expected points of the highest new score, itself in the competitive range. The conditional score is the probability assigned to James's move divided by the summed probability on these checked sound alternatives. Total sound probability and the full move log loss are also retained. The checked alternatives can miss other sound choices. Sensitivity uses 0.01 and 0.05.

The optional selector experiment compares 128 examples per theme chosen by random order, a rule applied to the teacher's move, or a probe of the teacher's hidden features. All groups have matched counts by theme, rating band and side. Out-of-fold logistic probes use global means and maxima of the teacher's final residual block. The probe selector combines high-confidence and near-threshold examples. One further student receives an auxiliary soft concept target with weight 0.25, compared with the exact same probe-selected positions. The head is discarded after training. A trap check separates indirect solutions from positions where the engine's strongest immediate use of the geometric tactic still loses at least 0.10 expected points.

## What changed on the 256 held-out tactical games?

The combined Bullet student lost 0.0345 fewer expected points per puzzle than the original. Its advantage disappeared against the equal-sized general curriculum. Rapid showed no clear improvement against either comparison. [The paired contrasts](transfer_contrasts.csv) measure the change on the same positions. Each format uses the same 256 distinct source games. The 95% intervals below condition on one training run.

| Format | Original loss | Combined loss | General loss | Gain over original | Gain over general |
|---|---:|---:|---:|---:|---:|
| Bullet | 0.4216 | 0.3871 | 0.3839 | +0.0345 [0.0035, 0.0663] | −0.0032 [−0.0212, 0.0137] |
| Rapid | 0.4042 | 0.4078 | 0.4038 | −0.0036 [−0.0245, 0.0173] | −0.0040 [−0.0196, 0.0123] |

![Expected points saved across held-out games](gains.svg)

In 54 [trap positions](trap_scores.csv), the Bullet ghost took an immediate tactical option 11 times before training and 9 times after combined training. The corresponding Rapid counts were 9 and 7. Those small differences offer limited evidence of learning when to resist a tactic. On the separate [bishop recapture example](TRACE.md), every main student still made the costly recorded choice.

The one-percentage-point style constraint selected a replay weight of 4 in Bullet. Against the unrestricted validation choice, this cost 0.0157 expected points per test puzzle, with a paired 95% interval from −0.0131 to 0.0458. Rapid validation selected the original under every tolerance. These settings alone cannot establish an unavoidable cost to preserving the player's style.

![Performance of the validation choices as the style constraint changes](frontier.svg)

## Are the smaller selector results stable?

An [exploratory replication](replication_summary.csv) reused the same test games. It kept seed 156's recorded predictions and reran all four methods at seeds 157–160. The probe folds, matches within side and rating groups, lesson order and replay draws changed across seeds. Within each seed, all methods shared a replay stream and the auxiliary student used the probe student's exact training boards. Every selector had five distinct sets of 512 examples. Each 95% interval resamples source games after averaging over seeds, keeping the five versions of each game together.

The probe beat random sampling in all five runs for each format. Mean gains were small and the paired intervals included zero, with 0.00545 [−0.00142, 0.01306] for Bullet and 0.00208 [−0.00585, 0.00825] for Rapid. Against simple geometric rules, the probe won three of five Bullet runs and none of the Rapid runs. These overlapping comparisons help check sensitivity to training draws.

The auxiliary concept head changed no greedy moves in the original seed. Across all five runs it changed 0 of 1,280 Bullet decisions and 1 of 1,280 Rapid decisions on taught topics. Only on puzzle `1DTec` at seed 159 did the Rapid choice change from `g5f6` to `g5f4`, lowering the loss from 1.000 to 0.523. The mean total variation distance between the two policies, half the sum of absolute probability differences over legal moves, was 0.000190 for Bullet and 0.000176 for Rapid. [Per-run scores](replication.csv), [individual choices](replication_rows.csv.gz) and [training draws](replication_samples.csv.gz) allow the comparisons to be checked.

## Reproduction order

Use the pinned [requirements](requirements.txt) and the repository-root working directory. The full run also requires Pipeline 2's raw and processed data, the verified Maia Rapid base, Stockfish 19, the local C++ compiler for search and the engine and transformer checkpoints described by the surrounding project. The supplied Python environment here is `pipeline_2/.venv/bin/python`. Run the heavy steps on a clean copy. Training and evaluation can recreate local caches and checkpoints.

```sh
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m final_pipeline.ghost.fit
python -m final_pipeline.ghost.verify
python -m final_pipeline.ghost.choices baseline
python -m final_pipeline.ghost.costs
python -m final_pipeline.ghost.referee train
python -m final_pipeline.ghost.referee validation
python -m final_pipeline.ghost.prepare
python -m final_pipeline.ghost.teachers encoder decoder
python -m final_pipeline.ghost.teachers A B
python -m final_pipeline.ghost.calibrate --stage isolated
python -m final_pipeline.ghost.validation_audit
python -m final_pipeline.ghost.trace preview
```

The arena must complete validation and the original matchup in both formats before the next block. Run the final arena matchups only after training the students. The teacher selections and human ranking refuse changes once frozen.

```sh
python -m final_pipeline.ghost.calibrate --stage combined
python -m final_pipeline.ghost.calibrate --stage transformer
python -m final_pipeline.ghost.trace full
python -m final_pipeline.ghost.prepare --final
python -m final_pipeline.ghost.teachers A B encoder decoder --final
python -m final_pipeline.ghost.referee test
python -m final_pipeline.ghost.choices generate
python -m final_pipeline.ghost.evaluate
python -m final_pipeline.ghost.choices score
python -m final_pipeline.ghost.behavior
python -m final_pipeline.ghost.controls
python -m final_pipeline.ghost.replication
python -m final_pipeline.ghost.traps
python final_pipeline/ghost/figures.py
```

For Apple GPU batching the teacher commands accept `--device mps`. A CPU run may differ at tied or nearly tied decisions. Caches, machine-local logs, large model weights and the response database stay outside source control.
