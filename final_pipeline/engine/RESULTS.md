# What the search and training runs changed

**A head start survived, but much of its value disappeared.** B still made better moves than A after equal self-play. The same network made better moves with search before it started playing against itself. Mixing supervised examples back into replay preserved more of that advantage.

These results use a validation panel of [192 games](results/sweep/panel_96.csv), with one turn from each of 96 Bullet and 96 Rapid games. They measure move quality at fixed positions. The [tournament](../arena/README.md) asks what happens over whole games. The [methods](README.md) explain the separate sample for early stopping and how I estimated the cost of a move.

## What really ran

I [timed the search](results/pilot.json) before choosing 64 concurrent boards with eight paths pending per board. A 400-simulation pilot on those boards reached about 60,900 simulations per second on the laptop GPU. The sustained training runs took longer per position. Generating play, batching new leaves, writing targets and fitting weights all cost time.

Each engine made 147,456 decisions over 24 rounds, selected 58,982,400 new search paths and took 2,304 optimizer steps. The [main audit](results/selfplay_audit.json) and [mixed replay audit](results/anchored_audit.json) replayed all decisions with python-chess. They checked legal actions, positions, counts and outcomes.

| Player | Completed games | Checkmates | Cut at 512 plies | Games still active | Positions without a final result | Self-play and fitting time |
|---|---:|---:|---:|---:|---:|---:|
| A | 857 | 491 | 0 | 64 | 7,161 | 27.5 min |
| B | 870 | 699 | 6 | 64 | 10,655 | 25.5 min |
| Mixed replay | 860 | 719 | 3 | 64 | 7,852 | 30.4 min |

All decisions trained the move policy when sampled. Only examples whose outcomes were known at the time of the update trained the value head. Some positions left the replay buffer before a result was available. The final counts above describe unresolved outcomes at the end of the run.

B first fit 31,782 training examples. Validation legal cross-entropy plus value MSE fell from 3.994 at initialization to 2.942 at epoch four. The [supervised run](results/supervised.jsonl) stopped after ten more epochs without a new minimum. Epoch seven had the smallest [mean direct move loss](results/sweep/epochs_summary.csv) on the smaller panel, 0.114. The stopping rule used the joint objective on 6,887 validation positions, so I kept epoch four. Its [learning curve](results/figures/supervision.png) shows why the choice of measure matters.

The [equal-time table](results/equal_seconds.csv) takes the last finished snapshot within each limit. Charging B for all 14 epochs, 1,200 seconds bought 20 self-play rounds for each engine. A matched Stockfish’s first move on 11.26% of 6,832 validation turns and B on 21.44%. This timing omits the earlier cost of producing the archived labels, which only B used. Training and evaluation ran on a shared laptop.

## Did the engines improve?

I used the [fixed final checkpoints](results/sweep/checkpoint_selection.csv) for the main comparison. Top choice is agreement with Stockfish on the 6,832 validation positions left after removing repeated board views. The remaining columns measure mean expected points lost on the 192-game panel. Lower loss is better. The final column replaces learned move priors throughout search with equal legal probabilities while keeping each engine’s own value estimates.

| Player | Top choice | Direct | 50 paths | 400 paths | 800 paths | Uniform, 400 paths |
|---|---:|---:|---:|---:|---:|---:|
| [A after 24 rounds](results/sweep/A_summary.csv) | 12.53% | 0.2422 | 0.2526 | 0.2509 | 0.2380 | 0.2731 |
| [B after 24 rounds](results/sweep/B_summary.csv) | 21.12% | 0.1818 | 0.1484 | 0.1711 | 0.1859 | 0.2398 |
| [B before self-play](results/sweep/supervised_summary.csv) | 28.81% | 0.1447 | 0.1084 | 0.0814 | 0.0738 | 0.1782 |
| [Mixed replay, post hoc](results/sweep/anchored_summary.csv) | 28.69% | 0.1438 | 0.1273 | 0.1031 | 0.1046 | 0.1624 |

At 400 paths B lost 0.0799 fewer points than A, with a [paired 95% interval](results/sweep/checkpoint_differences.csv) from 0.0353 to 0.1264. B also lost 0.0897 more than its own starting checkpoint [0.0486, 0.1321]. A’s loss fell by 0.0126 relative to its random initial weights [−0.0351, 0.0600]. I have stronger evidence for a difference between the two final players than for a gain from self-play itself.

I found no pair of similarly strong A and B snapshots on the pooled panel. Across the [25 stages](results/sweep/checkpoint_quality.csv), direct loss ranged from 0.233 to 0.334 for A and 0.143 to 0.192 for B. At 400 paths the ranges were 0.248–0.320 and 0.081–0.190. These are ranges of sample means. Uncertainty remains, and a [difference in representations](../interpretation/FINDINGS.md) could reflect playing strength as well as training history.

After seeing the decline in B, I tried replacing half of each update with supervised examples. This [additional run](anchored.py) began with the same 6,144 self-play decisions as B. At 400 paths its final loss was 0.0679 below B’s [0.0289, 0.1076] and 0.0217 above the supervised start [−0.0100, 0.0544]. The [best retrospective checkpoint](results/figures/checkpoint_quality.png) was round 14, at 0.0768. Inspecting many snapshots on one panel can make that minimum optimistic. The original B remained unchanged.

## When was search worth its cost?

Turning on 400-path search at B’s supervised start changed 93 of 192 choices. It [reduced loss](results/sweep/transitions.csv) on 39 boards, increased it on 15 and left the score unchanged on 138. Its mean gain was 0.0634 [0.0301, 0.0996]. After 24 rounds the mean gain was 0.0107 [−0.0279, 0.0482]. The [two worked boards](results/figures/search_stories.pdf) show one rescue and one costly mistake, with [250,000-node rechecks](results/sweep/worked_deeper.csv) on the same candidate moves.

The [budget curves](results/figures/budgets.png) differ by player and format. Among the settings within 0.01 of the smallest observed loss, the lowest measured batch cost for B was at 50 paths in Bullet and 25 in Rapid. For B before self-play it was 100 in Bullet and 800 in Rapid. Cost per item in a large batch and response time for one decision answer different questions. On [16 Bullet positions](results/sweep/latency_by_format.csv) a single CPU thread took a median 0.64 ms for A and 0.55 ms for B directly, 168 and 119 ms at 400 paths, and 305 and 231 ms at 800. I measured A and B sequentially, so machine load can influence these differences.

Finally, I changed the search **during training** from the supervised start. Every [short run](results/forks/training.csv) got 4,915,200 paths and 192 updates, then the same 400-path evaluation. With training budgets of 200, 400 and 800, [losses](results/sweep/forks_summary.csv) were 0.099, 0.190 and 0.109. With 400 paths and caps of 2, 4, 8 and 32 plies, they were 0.157, 0.115, 0.129 and 0.190. The reference appears in both comparisons. Larger path budgets produced fewer positions, while shallow caps reused more evaluations. These [short training experiments](results/figures/training_forks.png) had one seed and unequal elapsed times. They cannot identify the best long-run setting.

All paired intervals here use 5,000 resamples of games. They describe each comparison without adjustment for the number of settings explored. For a calculation from the board all the way through a real training update, see the [numerical walkthrough](TRACE.md).
