# What I could read from the two networks

I could tell when a moving piece was under attack more reliably from B’s last block than from A’s. I had much less success detecting that it was the only defender of a threatened piece. Neither observation tells me whether the engine will choose a move for that reason. I checked what changed in its policy and in a 400-simulation search when I varied a board or edited a specific activation.

## One move with opposite consequences

In [my Bullet game](https://www.chess.com/game/live/78419397331), 16. Bxh7+ could uncover my rook’s attack on Black’s queen. I replayed my preceding turn with the rook one file farther away and repeated Black’s reply. A [250,000-node check](../engine/results/trace/stockfish.json) assigned the bishop capture 1.000 expected points with the rook on c1 and 0.000 on b1. [A](../engine/results/trace/examples.csv) spent five of 400 visits on the winning check and 243 on the losing one. B spent one on each. This [example](results/figures/sacrifice.pdf) was held out for explanation and chosen because the contrast is striking.

## Reading a fixed layer

I fit a separate linear reader to each of nine properties in 1,536 puzzle games and evaluated it on 384 others. The table shows AUROC for the last residual block at round 24 and three comparison inputs. The random network is the shared initialization. The raw reader gets the original input features at the source and destination and their spatial averages. Every reader sees the move coordinates and promotion.

| Property | Positive | Move alone | Raw | Random | A | B |
|---|---:|---:|---:|---:|---:|---:|
| Mover is attacked | 198 | 0.658 | 0.769 | 0.686 | 0.759 | 0.845 |
| Mover is the only defender | 35 | 0.546 | 0.711 | 0.641 | 0.518 | 0.633 |
| A check opens another line | 50 | 0.708 | 0.773 | 0.725 | 0.812 | 0.759 |

For an attacked mover, B’s gain was 0.086 over A and 0.076 over the raw inputs. [Paired 95% intervals](results/tactics_contrasts.csv) were 0.041 to 0.136 and 0.034 to 0.118. The sole-defender comparison with raw inputs gave −0.078 [−0.183, +0.017]. Shuffling training labels on the checking-line question gave 0.498 for A and 0.511 for B. Some properties are predictable even from the candidate alone. In particular, puzzle solutions give me highly selected moves to ask about.

The [personal panel](results/personal_probes.csv) uses one recorded move per game, with 2,720 earlier games to train the readers and 593 later games to evaluate them. For an attacked mover, B scored 0.832 against A’s 0.768, a [paired difference](results/personal_contrasts.csv) of 0.065 [0.028, 0.100]. Only five of the 593 moves gave check while opening a line. I would put little weight on that estimate.

See the [full puzzle table](results/tactics_probes.csv) and the checkpoint heatmaps for [puzzle tactics](results/figures/tactics_heatmap_1.png), [puzzle king safety and forks](results/figures/tactics_heatmap_2.png), [personal tactics](results/figures/personal_heatmap_1.png) and [personal king safety and forks](results/figures/personal_heatmap_2.png) for every stage, including both starting checkpoints. The intervals summarize individual comparisons without adjusting for all the properties, layers and rounds inspected.

## Similarity between layers

[Linear centered kernel alignment](results/figures/alignment.pdf) compares which boards activated similar features. The [last-block comparison](results/tactics_cka.csv) went from 1.000 for the same initial weights to 0.431 after B’s supervised training and 0.788 after both engines played 24 rounds. Permuting the boards in one network gave 0.212 at the end. A [second seed](results/seeds_cka.csv) yielded 0.849 at round two versus 0.541 originally. B compared against itself across those seeds scored 0.741 at that point. The final run has one seed. The early repeat shows how sensitive the comparison can be.

## Changing a position or an activation

The final direct policies picked the same move on 99 of the original 384 puzzle boards. In this [subset](results/agreement.csv) B’s last-block AUROC advantage for an attacked mover was 0.085 [−0.002, 0.170]. CKA rose to 0.889, but even its shuffled control rose to 0.534. These games were selected for agreement. That selection and the smaller sample can both affect the comparison.

I found [93 games](results/triplets.json) where I could vary the previous legal move and change one of three properties, with a second version that preserved it. The sample includes 51 forks, 26 sole defenders and 16 newly opened lines. In the [first triplet](results/figures/fork_trio.pdf) Black checks and forks a rook that can take the checking piece. The [independent score](results/triplets_sf.jsonl) goes from zero for Black with the fork to one without it. Both engines spent zero visits on this check across all three versions.

On the first cue-present board of each modified group, the engines agreed before search 30 times, and after search 20 times. The next table measures what the candidate loses when the cue is removed, minus the loss on the second cue-preserving board. This simplifies to control minus cue-absent. A negative change means the candidate did better without the cue.

| Initial direct choice | Groups | A probability, percentage points | B probability, percentage points | A visits | B visits | B minus A visits, 95% interval |
|---|---:|---:|---:|---:|---:|---:|
| Same | 30 | −0.20 | −2.10 | −11.9 | −24.2 | −12.3 [−45.5, 17.3] |
| Different | 63 | −0.39 | −0.41 | −9.4 | −1.6 | +7.8 [−12.7, 28.9] |
| All | 93 | −0.33 | −0.95 | −10.2 | −8.9 | +1.3 [−16.4, 19.1] |

[The paired results](results/effects_summary.csv) give little evidence of a systematic difference in how the engines respond. On all 93 games the unadjusted B minus A difference was +22.5 visits. A comparison that merely moved the piece while keeping the cue already gave +21.2 visits. That is why I needed the control.

In [exploratory subsets](results/sensitivity.csv), the independently measured cost of the candidate fell by at least 0.10 expected points on **both** cue-present boards in 12 groups and rose by that amount on both in 14 groups. Among the 12 beneficial changes B gained 13.3 more visits than A [−13.1, 43.1]. The 11 groups where the candidate gave check and the new line appeared give an independent version of the bishop question. The B minus A difference was −0.57 percentage points before search [−2.74, 0.88] and +17.0 visits [−8.8, 56.9]. These samples are small.

Finally I held the board fixed, removed the probe’s direction at the candidate’s source and destination in block two and measured its additional effect over a random orthogonal edit of identical length. Across [all 93 games](results/effects.csv), the mean extra drop in the candidate’s margin was −0.019 [−0.041, 0.002] for A and −0.006 [−0.029, 0.017] for B. The mean extra drop in visits was −0.82 [−2.18, 0.33] for A and +0.08 [−0.78, 1.25] for B. For the position value both mean changes were below 0.001 in magnitude and the intervals included zero.

On the [first board](results/interventions.csv) removing the fork direction increased A’s probability from 0.71% to 0.78%. The random edit raised it to 0.80%. Neither edit earned the check a visit. A small average effect could mean the concept is represented elsewhere, that the probe measures a correlated feature or that responses in different directions cancel. This experiment did not isolate a uniquely useful signal to pass to the ghost.

## Can four questions explain a choice?

I fit [one tree per model](surrogate.py) to approximate direct move scores on 59,849 legal moves. The 384 validation games contained 14,711 legal moves. Giving equal credit to each tied first choice, the [trees](results/surrogate.csv) matched A 37.0% of the time and B 33.7%. A uniform legal choice would match 2.7%. The trees explained 22.5% and 20.9% of the variation in log scores after weighting each board equally.

For A, whether a move captured anything accounted for 69.3% of the tree’s reduction in training error. For B, the largest [shares](results/importances.csv) came from what it captured (31.8%) and whether its destination was attacked (31.5%). In the [first validation puzzle](results/B_explanation.json), B chose 33...Nxc3 and the tree chose 33...Qxf1+. The [four questions](results/figures/tree_path.pdf) explain the tree’s estimate for the knight move. Frequent disagreement limits how literally I can read that explanation as advice from B.

The [methods and rerun commands](README.md) include the exact labels, controls and uncertain comparisons. The [report section](../report/interpret.tex) walks through the boards and calculations.
