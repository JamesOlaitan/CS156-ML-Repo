# What the engines represent and what changes a move

The [findings](FINDINGS.md) summarize the measured effects and examples.

A network can encode a useful fact about a position while its choice barely responds to that fact. I tested those two questions separately. First I tried to read a chess property from the saved network activations. Then I measured the change in the engine's own scores and visits after changing a board or an activation.

## Which boards and which moves?

I used two [fixed panels](panel.py). One contains 2,720 earlier and 593 later games by James. Each game contributes one recorded move selected by hashing its row ID. The [exclusions](../engine/network.py) and [duplicate-position screen](../engine/selfplay.py) apply before selection. The other panel contains 1,536 training and 384 validation games from [the Lichess puzzle allocation](../practice/prepare.py). Here the candidate is the supplied first solution move, and the model sees the position after the opponent's setup move. Games assigned to the human exercises, lessons and final test are outside these panels. Every probe uses the same training and validation games as every other probe on its panel.

The candidate is known to the researcher asking a question about a move. The model choosing what to play has no access to the recorded or solution move. A probe can exploit regularities in those selected candidates. I report controls using only the candidate, a local readout of the input planes, all input planes, the random initial network and a fixed shuffle of the probe training labels.

## What gets a positive label?

I calculate [nine binary properties](panel.py) from piece geometry, independently of the neural engines and Stockfish.

| Property | Exact rule |
|---|---|
| Knight moves | The piece on the source square is a knight. |
| Origin attacked | An enemy piece attacks the moving piece's square. |
| Sole defender | The mover is the only defender of at least one attacked friendly piece other than the king. |
| Line opens | After the move another friendly bishop, rook or queen newly attacks an enemy through the vacated square. |
| Check | The candidate gives check. |
| Fork | After the move, the moved piece attacks at least two opposing non-pawns, counting the king. |
| Pawn cover | At least two opposing pawns occupy squares adjacent to their king. |
| King-zone pawn captured | The move lands on one of those enemy pawns. |
| Line opens with check | A line opens and the candidate gives check. |

Attacks include geometrically attacking pieces that may be pinned. A sole defender can still guard the target after moving. Giving check while opening a line can lose the game. These definitions let me score a recognizable feature without assuming its practical value. I check a candidate's consequences separately.

## Reading a layer

At each saved training stage I hold the engine fixed. [The probe](probes.py) reads the 32 activations at the candidate's source, the 32 at its destination and the mean of each channel across the board. I append the same one-hot coordinates and promotion code to each baseline and all learned features. I standardize each input using the training games only. Each concept gets its own ridge regression with an intercept, minimizing mean squared error plus 0.02 times the squared coefficient norm. Computing several right-hand sides in one solve gives the same coefficient vectors as separate fits.

The score is held-out AUROC. It is the probability that a random positive example receives a higher score than a random negative, with ties worth half. It gives the same weight to each class when a concept is rare. The positive counts beside the heatmaps matter because a small class makes the estimate uncertain. The [probe contrasts](results/tactics_contrasts.csv) include 1,000 paired game bootstrap draws. Intervals exclude resamples with a missing class and make no multiple-testing adjustment. A high score after training can still fall below the score from raw input features.

## Comparing whole representations

For each layer, flatten each board's activation tensor into a row of a matrix $X$. Subtract each column mean and form $K=XX^\top$. Do the same for a second layer to obtain $L$. Linear centered kernel alignment is $\langle K,L\rangle_F/(\lVert K\rVert_F\lVert L\rVert_F)$. This compares which boards look alike to each representation. I also permute the rows and columns of $L$ together, breaking board correspondence while preserving its internal structure. The diagonal of the shared-initialization comparison is one. A shuffle can score above zero on a finite panel. See [Kornblith et al.](https://proceedings.mlr.press/v97/kornblith19a.html).

I repeated the first two rounds with a second initialization and different game seed. The [seed table](results/seeds_cka.csv) compares the same methods across seeds and A against B within and across seeds. This is an early variability check. Only one pair of runs covers the full 24 rounds.

## Changing the board

[Triplet construction](pairs.py) uses each validation puzzle's actual parent position. I replay three alternative legal, quiet moves of the same opponent piece. The candidate must stay legal, have the same checking status and land on the same destination contents. The three variants share en passant and castling rights. I require a fork, an opened line or a sole defender in two variants and its absence in one. The other two measured properties must stay the same. I favor the recorded setup when eligible, breaking remaining ties by a salted hash. Each game supplies at most one triplet.

There are 93 source games, with 51 forks, 26 sole defenders and 16 opened lines. In 14 cases the first board uses the original setup. Most boards are legal alternatives. These criteria use the geometry of a move, independently of whether a model likes it. [The panel](results/triplets.json) is fixed before evaluating the models. A changed placement can also affect other threats and legal alternatives. The second positive board is a control for that sensitivity.

I run Stockfish 19 twice per board at 25,000 nodes, once unrestricted and once forcing the candidate. I use one thread, 32 MiB hash and fresh game state for each call. I record the nonnegative difference in expected points and keep negative or null evidence for the cue. The neural metric is the candidate's logit minus its best alternative. I also report its direct probability, value from the mover's perspective and share of 400 root visits. For preference scores, the primary change is positive minus negative. The control is positive minus control. Their difference is control minus negative. For points **lost**, the order reverses, so a positive result also favors the cue. I report all games and the subsets where the players agree and disagree on the first positive board. Agreement means the same top move, which can differ from the candidate.

## Changing a representation

[The intervention](intervene.py) uses residual block 2 so that a final block and both heads can respond. Take the probe coefficients on the two queried squares, convert them to activation units, and normalize the resulting 64-vector $d$. In the original board's activation vector $h$, remove the centered projection $((h-\bar h)^\top d)d$, with the center from the training panel. Compare that with an equal-size edit along a seeded random orthogonal direction. The whole board, candidate, allowed moves and all model weights stay fixed. Only the root forward pass receives the edit. Descendants use the ordinary network.

For each outcome I record unmodified minus edited. Subtracting the analogous random-direction change tests whether the probe direction has a different effect from a generic perturbation. Effects are summaries of 93 paired games with 5,000 game-level bootstrap draws. The intervention affects shared activations and may move them outside the normal range. A change in output cannot prove that a concept has one unique location in the network. A null result also allows redundant encodings or an ineffective linear direction.

## Can a short rule explain a decision?

I fit a separate [depth-four regression tree](surrogate.py) for each model. It sees the legal moves of the training puzzle boards and predicts $\log(p_m n)$, the teacher's direct log probability relative to a uniform choice among $n$ legal actions. Each board has equal total weight. Inputs include captures, piece values, checks, target counts, protection and distance. A leaf must contain 60 candidate moves. I report the fraction of validation boards where the tree's favorite is the teacher's favorite, credit divided across tied favorites, rank correlations within each board and weighted prediction $R^2$. Global importance comes from reductions in squared error. The local explanation follows the teacher's move through the tree on the first validation board in hash order. When agreement is weak, this explanation describes the tree's approximation only.

## Agreement and follow-up comparisons

The [agreement script](agreement.py) reuses the original frozen readers on puzzle validation games split by whether the two direct policies chose the same move. It recomputes centered kernels within each subset and reports paired 95% game bootstrap intervals from 2,000 draws for groups with at least five positives and five negatives. One-class draws are omitted. Selection by agreement can change the distribution and the precision of the comparison.

The script also summarizes exploratory subsets of the 93 legal triplets. A cue counts as beneficial or costly only if the loss on **both** cue-present boards differs by at least 0.10 from the cue-absent board in the same direction. The checking-line subset cuts across these groups. Effects use the original interventions and 5,000 draws.

## Reproduction

From the repository root, use the environment and completed training runs described in the [engine guide](../engine/README.md). The supplied panel and [Stockfish scores](results/triplets_sf.jsonl) allow a rerun of the model analyses without a puzzle download. Regenerating triplets from scratch requires the same local Lichess archive used by the practice pipeline. The audit skips completed rows.

```sh
source pipeline_2/.venv/bin/activate
python -m final_pipeline.interpretation.panel
python -m final_pipeline.interpretation.pairs
python -m final_pipeline.interpretation.pairs --audit
python -m final_pipeline.interpretation.probes
python -m final_pipeline.interpretation.seeds
python -m final_pipeline.interpretation.intervene
python -m final_pipeline.interpretation.surrogate
python -m final_pipeline.interpretation.agreement
python -m final_pipeline.interpretation.figures
```

The report illustrations use the same board templates as the transformer walkthrough. After all the final tables exist, run `python -m final_pipeline.interpretation.story_art` to draw them. The first legal triplet follows the salted order in the fixed panel. The local tree illustration uses the first held-out candidate in the same deterministic order.
