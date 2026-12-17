# Two chess engines and one search rule

Can learning from a stronger player give a small chess program a head start? I saved the weights of one random network, copied them twice, then trained the copies in different ways. A learned from games it played against itself. B first predicted a stronger engine's choices, then played against itself with the same rules as A.

A *checkpoint* is a copy of the weights at a particular stage. I saved both the initial weights and B's best supervised weights. After that I saved each player every 6,144 decisions. This lets me switch search on or off while holding the weights fixed. I can also compare players that learned with different amounts of search, while using exactly the same search rule to evaluate them.

The [results](RESULTS.md) compare the runs at equal amounts of self-play, equal training time and several search budgets. The [numerical walkthrough](TRACE.md) follows one board through the model.

## How a position becomes a choice

1. The [encoder](network.py) reads one position from the mover's viewpoint. Black's ranks and piece colors reverse so that the player to move always advances toward rank 8. Channels 0–5 indicate our pawns, knights, bishops, rooks, queens and king. Channels 6–11 show the opponent. Plane 12 is the constant mover indicator. Planes 13–16 encode each side's two castling rights. Plane 17 marks the en passant target. Chess history is available to search for draws. The network sees this single board.
2. A 3×3 convolution maps those planes to 32 features at each square. Three residual blocks each apply two more 3×3 convolutions. Every block adds its input back before applying ReLU. Batch normalization uses saved running statistics at inference. This small width and depth were engineering choices aimed at batching many leaves on the laptop. They were held fixed across players.
3. The policy head assigns each square two vectors of length 8, one for starting a move and one for ending it. For move $a\to b$, its logit is $q_a^\top k_b/\sqrt{8}+s_a+t_b+u_{ab}$. The final bias distinguishes promotions. I divide the exponentials of these scores by their sum over the legal moves. The 1,880 move indices follow the installed Maia-2 ordering. A separate value head reduces the shared representation to four planes, then 32 hidden activations, then one number in $[-1,1]$. Positive favors the mover.
4. [Search](tree.cpp) starts at the current board. At each visited node it selects the edge with largest $Q+1.6P\sqrt{1+N}/(1+n)$. Here $P$ is the legal prior, $N$ is the number of previous selections from this node, $n$ counts selections of this edge, and $Q$ is the mean result from this player's perspective. Before visiting an edge I use the parent value minus 0.15. Eight paths are selected at once, temporarily counting each as a loss to encourage exploration of other paths. One batched neural call evaluates the new leaves of all active games. The search removes each temporary loss, adds the returned value and reverses its sign at every ply. Terminal positions use the rules. An already expanded node at the depth cap reuses its value.
5. The decision goes to the most visited legal move. A stored distribution divides each count by the sum of visits. In self-play, sampling from this distribution supplies variety. During the first 30 decisions of a game, counts are used directly. Later, raising counts to 2.5 concentrates probability on the favorites. The training root prior mixes 75% learned prior with 25% Dirichlet noise with concentration 0.30 per action. Evaluation adds no noise. During self-play the selected subtree survives to the next move. Each move receives 400 **new** selections in addition to inherited visits. Trees are rebuilt after changing network weights.

## How the weights change

**Supervision.** The input archive is [Pipeline 2's labeled table](../../pipeline_2/data/processed/positions.csv.gz). Whole games follow the previous chronological split. [The exclusion list](network.py) reserves previously discussed games, including the two worked examples. There are 31,782 remaining training decisions. Stockfish 19 at 25,000 nodes supplies the best move and the expected point score $E=(2W+D)/2000$ from its win, draw and loss counts. B predicts that move and the target $z=2E-1$. I used batches of 256 and AdamW with a learning rate of 0.0025 halved after each 8 epochs. I retained the lowest validation legal cross-entropy plus value MSE, stopping after 10 unimproved epochs or 60 epochs. This stopping rule used 6,887 eligible validation decisions. The separate comparison panel removes 55 repeated board views, leaving 6,832.

**Self-play.** Both runs reset AdamW and use the same game seed, rules, opening distribution and number of updates. Each of 64 slots starts at the initial board or after 2, 4 or 6 uniformly drawn legal moves with equal probability for the four lengths. Slots restart immediately after a game ends. The same slot and game index give the same opening in A and B. No human choices, Stockfish evaluations or puzzles enter A's training games or targets. Checkmate supplies a win or loss, and legal draws including automatic threefold and 50-move claims give zero. A game reaching 512 generated plies is cut. An unfinished game continues into the next round unless training ends.

For each decision the policy target $\pi$ is the normalized visit count. The loss is the batch average of legal cross-entropy plus 0.10 times unmasked cross-entropy, with mean squared error over rows with known outcomes added separately. A pilot using only legal scores often placed its highest unmasked score on an illegal move. The auxiliary term gives the model a training signal about those other output slots too. During supervision the target is one-hot. The self-play value target is the eventual game result from the player's perspective. A cut or still-active game contributes to the policy objective only. When a game finishes, earlier positions still in replay receive its result. A complete game can outlast the buffer.

Each round plays 96 plies per slot, then takes 96 AdamW steps using batches of 128 sampled with replacement from at most the latest 24,576 decisions. The learning rate is 0.00035, weight decay is 0.001, and the global gradient norm is clipped at 2. The stored game records include every legal index and visit count, position, chosen action, depth, number of neural inputs and inherited visits. [The audit](audit.py) replays them with python-chess and checks the recorded outcomes and legal sets.

## What each comparison measures

- [Training forks](forks.py) start at the same supervised checkpoint. The 400-simulation, 32-ply reference is B's second round. Other arms change the training budget to 200 or 800 selections, or the depth to 2, 4 or 8 plies. Each arm gets 4,915,200 new traversals and 192 updates. Holding those fixed changes the number of generated positions. A cap can reduce inference calls, so the [table](results/forks/training.csv) also reports elapsed time and neural inputs. All six weights are compared using 400 simulations and depth 32.
- [Inference sweeps](sweep.py) reuse one salted-hash-selected position per validation game, 96 games in each format. They compare direct play and learned priors at 25–800 simulations, four additional caps at 400, and uniform priors at 400 and 800. Search always uses the same network for the value. The uniform condition replaces priors throughout the tree. Unrestricted and previously played scores come from the labeled archive. For a new candidate I replay the full PGN and call Stockfish from that same board, restricting its root to the candidate, with 25,000 nodes, one thread, 32 MiB and fresh game state. Loss is $\max(0,E_{best}-E_{candidate})$. The move may score above the unrestricted move in finite searches.
- I use the smallest measured batched time within 0.01 mean expected points lost of the best validation setting. This project-specific tolerance is equivalent to one point per hundred equally weighted choices. A separate [single-board timing study](latency.py) measures practical response time with one CPU thread. The two formats and their equal-weight pool appear separately. Each interval uses 5,000 bootstrap resamples of the same independent games. Intervals after selecting the best configuration are descriptive and unadjusted for the number of settings.
- [Equal time](results/equal_seconds.csv) uses the last completed checkpoint within each budget. I charge B both ways, once up to the chosen epoch and once for the whole early-stopping run. Times include generation and fitting, and exclude validation, serialization, earlier annotation and feature preparation. The original 25,000-node labels were already available in Pipeline 2. They required additional work. The elapsed times reflect shared laptop use.
- [Checkpoint analysis](../interpretation/README.md) tests whether frozen representations reveal particular geometry and how legal changes affect choices. [The arena](../arena/README.md) measures actual games in its own opening pools.

## Running the code

Use the repository root and the Pipeline 2 Python environment. The native search library builds on first use with a C++17 compiler. Set `CXX` to another compiler executable if necessary. CPU inference requires no downloaded network. Apple GPU runs use `--device mps` on an MPS-capable installation. For CPU runs use `--device cpu`. The full pipeline needs the data described in [Pipeline 2](../../pipeline_2/data/README.md) and a local Stockfish 19 binary. No program downloads or publishes anything.

A small offline check uses fresh random weights and python-chess as the legal-move reference.

```sh
pipeline_2/.venv/bin/python -m pytest -q final_pipeline/engine/test_search.py
pipeline_2/.venv/bin/python -m final_pipeline.engine.test_search
```

An example using the saved B weights is below.

```python
import chess, torch
from final_pipeline.engine import load_model, policies, search

torch.set_num_threads(1)
model = load_model("B")
board = chess.Board("rn1q1rk1/pp2ppbp/3p2p1/2pPn3/2P1P3/2N2b2/PP2BPPP/R1BQR1K1 w - - 0 11")
before, = policies(model, [board])
after, = search(model, [board], sims=400, depth=32)
for move in ("e2f3", "g2f3"):
    print(move, before[move], after.visits[move], after.q[move])
```

The following commands reproduce the training and analysis from a clean copy. A self-play rerun resumes completed rounds with the same settings. To compare a new run, preserve the original results separately. Numerical order, search choices and elapsed times can differ across platforms.

```sh
source pipeline_2/.venv/bin/activate
python -m final_pipeline.engine.pilot
python -m final_pipeline.engine.supervise --device mps
python -m final_pipeline.engine.selfplay --device mps
python -m final_pipeline.engine.forks --device mps
python -m final_pipeline.engine.replicate --device mps
python -m final_pipeline.engine.sweep --models epochs
python -m final_pipeline.engine.progress --device mps --sweep
python -m final_pipeline.engine.latency
python -m final_pipeline.engine.audit
python -m final_pipeline.engine.trace
python -m final_pipeline.engine.details
python -m final_pipeline.engine.update --device mps
```

The [worked update](results/trace/update.json) reconstructs B's first batch from its replay file. The [network trace](results/trace/network.json) follows two recaptures through the actual convolution and output heads. [Stockfish's independent lines](results/trace/stockfish.json) use 250,000 nodes for the illustrations. All decision and score tables retain the source row so the reader can reconstruct the board.

## Additional replay check

The primary comparison keeps A and B unchanged through round 24. After seeing B lose validation strength in the early rounds, I tried an additional player, [mixed replay](anchored.py). It begins at the same supervised checkpoint. Its first 6,144 recorded decisions match B's exactly. Half of each update now uses the usual self-play buffer and half uses a fresh uniform sample with replacement from the original 31,782 training examples. The optimizer sees a single mixed batch with 64 examples of each kind. The two sources receive equal weight for policy and equal weight for value. Self-play value loss still omits examples without a result.

This changes the amount of practice on each source. Across 2,304 updates the new player sees 147,456 sampled supervised examples and 147,456 sampled self-play records. The original B uses 294,912 sampled self-play records over these same updates. The replay test is exploratory because the validation trend motivated it. It does not replace B in the original experiment.

```sh
python -m final_pipeline.engine.anchored --device mps
python -m final_pipeline.engine.audit --anchored
python -m final_pipeline.engine.sweep --models supervised --device mps
python -m final_pipeline.engine.progress --device mps --anchored --sweep
python -m final_pipeline.engine.comparison
python -m final_pipeline.engine.replay_figures
```

Use [the worked example](TRACE.md) for a numerical calculation from one input pixel through search, followed by one real optimizer step. The [checkpoint table](results/sweep/checkpoint_selection.csv) records the fixed final round and the best retrospective validation scores separately. An apparent gain from choosing the best of 25 snapshots on that same panel can be optimistic.

The help and harm examples use the first salted row ID whose loss falls or rises by at least 0.10. To regenerate the paired comparisons and the deeper 250,000-node rechecks, run the following after the main and supplemental sweeps.

```sh
python -m final_pipeline.engine.transitions
python -m final_pipeline.engine.recheck
python -m final_pipeline.engine.stories
```
