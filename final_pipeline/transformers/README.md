# Can a network pick the move without looking ahead?

On move 11 of a Rapid game, I could take back a bishop with either my pawn or my bishop. Both pieces would land on f3. The important difference was on the other side of the board, where my bishop had been protecting a pawn. I wanted to know whether a network could learn that kind of distinction just by looking at the position.

![How the decoder chose the bishop capture](results/decoder_board.png)

The decoder put 35.05% of its starting-square probability on the bishop and only 4.95% on the pawn. Once it chose either piece, it was nearly certain where to go. For the bishop, multiplying 0.3505 by 0.9113 gives 0.3194. Only 0.3724 of the initial probability fell on legal moves, so that one capture got 0.3194 / 0.3724, or about 86% of the probability after filtering. It was the move I made. It also let my opponent take my pawn on c4.

Both models missed the stronger pawn capture. This example is excluded from model development and evaluation. [Reproducible numbers for the example](results/bishop.json)

I could also look inside the encoder. [One connection from c4 to the bishop on e2](attention.md) follows a square through attention, traces its influence on the move, then tests what happens if I cut that connection.

## Two ways to describe a move

The [model code](model.py) reads the same 18 board planes as engine B. I turn the board so the side to move always advances toward the eighth rank in the model's coordinates. Each of the 64 squares gets a vector of 40 numbers, including its learned position. With four attention heads, each head compares two squares using ten numbers. Three layers give the model several chances to combine information from distant squares. I chose this small width and depth to keep the networks in roughly the same parameter range as B. I did not tune the size on the final games.

For square i, the attention score for square j is the dot product of i's query and j's key divided by the square root of ten, plus a learned bias for their horizontal and vertical separation. The division keeps a sum of ten products from dominating simply because it has ten terms. The bias lets the same relative direction matter in different places. A softmax converts the 64 scores to weights for averaging the squares' value vectors. Each layer adds its attention output and then its nonlinear feed-forward output to the incoming representation.

- The **encoder** scores a complete move in one of 1,880 slots. It compares an eight-number vector at the origin with one at the destination and adds biases for the two squares and the move. This matches the form of B's classifier.
- The **encoder–decoder** scores a starting square, a destination given that start, and a promotion choice where needed. The start token and the possible starting squares query the same encoded board. Evaluating all 64 possible prefixes in parallel gives the exact joint scores without trying any future chess positions. It allows all 4,096 start–destination pairs, plus 88 explicit promotions. For the 22 ambiguous pairs there are five suffixes, including ordinary moves. That matters when a rook can legally move from a7 to a8 without promoting. The model can also assign weight to a nonsense pair such as a1 to a1. Its unrestricted output space is wider than the encoder's.

In both cases I record the highest-scoring unrestricted move before applying any rules. I then keep the best legal move and divide the probabilities by their legal total. This costs one pass through the model. The rank of the first playable move counts one plus the number of strictly higher unrestricted scores. Ties retain a legal raw winner when possible. The exported latency includes encoding, inference, transfers and the per-board legality step. It is amortized over a batch of up to 256 boards with two CPU threads.

## What happened when I taught the rules indirectly?

I used the 31,782 earlier positions, the same inputs, Stockfish targets, loss and learning-rate schedule as B's supervised stage. The two transformers use the same shuffled batches. For the target move a, the loss adds three terms.

1. Minus the log of the probability of a among legal moves. The model pays more for assigning a smaller share to the recommended move.
2. The squared difference between the value estimate and twice Stockfish's expected game points minus one. This maps the original zero-to-one scale to the network's negative-one-to-one output.
3. One tenth of minus the log of the unrestricted probability of a. Without this term a network can rank every illegal move above the correct one without paying a penalty.

In the first run I omitted that third term. After seeing how rarely the unfiltered choices were legal on validation boards, I repeated training with the same 0.10 coefficient as B. Both runs use seed 156, AdamW with weight decay .001, batches of 256, and a learning rate of .0025 halved every eight epochs. I chose saved weights using the first two terms on 6,887 validation positions. Training stopped after ten passes without improvement, with a maximum of 60. The primary encoder has 54,699 parameters and reached its best validation loss on pass 25 of 35. The decoder has 68,726 and reached its lowest loss on pass 20 of 30. Elapsed times include other work on the GPU, so the time axis describes this run.

![Validation quality against exposure and time](results/learning.png)

I removed earlier exact board repeats from the comparison using the [same split audit as the ghost](../ghost/split_audit.json). That left 1,097 Bullet turns and 347 Rapid turns. The numbers below are agreement with Stockfish's first choice after applying the rules. They describe move selection. A different move can still be just as good.

| Training | Legal before filtering, both formats | Bullet agreement | Rapid agreement |
| --- | ---: | ---: | ---: |
| Encoder, legal choices only | 1 / 1,444 | 31.9% | 30.3% |
| Encoder with extra loss | 456 / 1,444 | 30.6% | 29.1% |
| Decoder, legal choices only | 0 / 1,444 | 29.2% | 28.2% |
| Decoder with extra loss | 239 / 1,444 | 29.9% | 29.1% |
| B before self-play, with extra loss | 407 / 1,444 | 29.6% | 27.4% |

The most revealing mistakes were at the starting square. In the legal-only runs the encoder tried to move from a square with no friendly piece 1,392 times. The decoder did so 1,417 times. With the extra loss both counts fell to zero. The networks could still ask a piece to move in a way the rules forbid.

How much did the larger set of possible moves hurt the decoder? I rescored it using the encoder’s 1,880 slots, still without consulting the legal moves on each board. The decoder then offered a legal move 352 times. Its gap from the encoder shrank from 15.0 to 7.2 percentage points. Once I enforced the rules, the models differed by only 0.55 percentage points in agreement with Stockfish, with a paired 95% interval from −1.58 to +2.61 across 127 games. [Raw legality](results/legality.csv) · [Paired results](results/legality_contrasts.csv)

The extra loss made both networks much more likely to suggest a playable move. That gain did not guarantee better chess. On Bullet turns the encoder with the extra term gave up 0.015 more expected points per decision after filtering than the legal-only version. The paired game interval was +0.003 to +0.027 for this run. I kept the same training objective as supervised B for the primary comparison. [Quality comparisons](../clocks/results/panel_contrasts.csv) · [Per-epoch training records](results/learning.csv) · [Comparison by format](results/comparison.csv) · [Individual choices](results/moves.csv.gz) · [Checkpoint hashes](results/checkpoints.json)

## Reproduce the comparison

Run the commands from the repository root in the [Pipeline 2 Python environment](../../pipeline_2/requirements.txt). The checked-in weights support inference without retraining. Recreating the figures requires the supervised B training log and the clock example results. The drawing code uses vector outlines adapted from my lightning talk, with fallbacks if Georgia or Bradley Hand is unavailable.

```sh
python -m pytest -q final_pipeline/transformers/test_models.py
python -m final_pipeline.transformers.train --auxiliary 0 --folder final_pipeline/transformers/results/masked
python -m final_pipeline.transformers.train
python -m final_pipeline.transformers.audit
python -m final_pipeline.transformers.attention
python -m final_pipeline.transformers.attention_figures
python -m final_pipeline.transformers.legality
python -m final_pipeline.transformers.figures
python -m final_pipeline.transformers.diagrams
```

I added `--device mps` to the training commands on this Mac. The default is CPU. Rebuilding weights on another device may change numerical results.

```python
import chess
from final_pipeline.transformers import load_model, decisions, policies
player = load_model("decoder")
predictions = decisions(player, [chess.Board()])
move = predictions[0]["uci"]
distribution = policies(player, [chess.Board()])[0]
```

The model names are `encoder` and `decoder`. The optional `best` alias uses the lowest supervised validation objective. Tournament qualifiers choose competitors separately, so use the actual selected model name for any match or teaching run. Supply `variant="masked"` to load the earlier legal-only control.
