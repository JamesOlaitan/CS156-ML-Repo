# Why the trained network still chose 11.Bxf3

White can take back a bishop on f3 with either the bishop on e2 or the pawn on g2. The bishop currently protects c4. If it leaves, Black can take that pawn with a knight. The legal move filter allows both captures, so the network and search have to tell them apart. This familiar board is reserved for explanation.

I use B's saved weights after four passes over the Stockfish examples, before any self-play. The network has 71,795 trainable parameters. The [input-to-output record](results/trace/network.json) contains the individual terms for this board under `B_0`. All array indices below start at zero.

## One bishop in one convolution

White's bishop on e2 contributes a one in channel 2, row 1, column 4 of the 18×8×8 input. The first convolution uses a 3×3 patch across all 18 planes. At e2 the largest active output channel is 14. Its center weight on the bishop plane is 0.352556, so that one pixel contributes 0.352556 to the sum. The center pixel on the constant mover plane contributes 0.131480. Adding the remaining active positions gives 0.465784 in total. Inactive pixels contribute zero.

With the network in evaluation mode, the saved normalization statistics and learned scale and offset give

$$
\max\left(0,1.145717\frac{0.465784-0.044401}{\sqrt{0.014490+0.000010}}+0.124910\right)=4.13427.
$$

The three residual branches add 2.38649, 0.35139 and 0.64461 at this square and channel. The successive activations are 6.52077, 6.87215 and 7.51677. Each addition combines information from other channels and neighboring squares. A single large activation does not establish what the feature represents.

## Two captures, one destination

At each square the policy head applies learned linear combinations of all 32 final channels. For the first component of the source vector at e2, the weighted sum plus bias −0.097770 gives −0.542791. At f3, the first destination component is −0.947023. The [full vectors](results/trace/supervised.json) give a dot product of 4.636330 for the bishop move. The pawn has a different source vector but the same destination vector.

| Quantity | Bishop takes, index 313 | Pawn takes, index 373 |
|---|---:|---:|
| Source and destination dot product | 4.636330 | 1.380545 |
| Source bias | 1.503011 | 1.378471 |
| Destination bias | 2.486029 | 2.486029 |
| Move bias | 0.041937 | 0.007406 |
| Logit after dividing the dot product by √8 and adding the biases | 5.670168 | 4.360003 |
| Probability over 30 legal moves | 70.86% | 19.12% |

The log of the sum of the 30 exponentiated scores is 6.014571. The first probability is therefore $\exp(5.670168-6.014571)=0.708643$. The separate value head combines 32 hidden activations and adds a bias of 0.175928. The resulting −0.365341 becomes −0.349910 after applying tanh. This side-to-move value is the network's assessment of the board.

## Does looking ahead repair the mistake?

Before the first selection every move is unvisited. B uses a starting estimate of $-0.349910-0.15=-0.499910$. For Bxf3 the exploration term is $1.6\times0.708643=1.133829$, giving a score of 0.633919. This is the largest initial score. The board after Bxf3 has Black to move. B predicts −0.207219 for Black, so the first return to White is +0.207219. Five paths in the first eight-path batch use Bxf3. The counts include these correlated choices while the network evaluates their leaves together.

| Search | Bxf3 visits | gxf3 visits | Other visits | Black's Nxc4 visits after Bxf3 |
|---|---:|---:|---:|---:|
| 400 simulations | 366 | 31 | 3 | 135 |
| 800 simulations | 710 | 87 | 3 | 384 |

The search explores the knight reply and still favors the bishop capture. At 400 selections, the mean returns for White are 0.1900 on Bxf3 and 0.0301 on gxf3. At 800 the gap narrows to 0.1535 versus 0.1409. The independent [250,000-node searches](results/trace/stockfish.json) favor gxf3. The forced expected scores are 0.405 for Bxf3 and 0.8995 for gxf3. The unrestricted search scores 0.873, so under the project's scoring rule Bxf3 costs 0.468 expected points. Forced and unrestricted estimates can differ because both searches have finite budgets.

## What an actual training step changes

The bishop example stayed out of training. To show the update I used the first row in B's first self-play batch whose game had finished, batch index 9, replay row 2,032. [The reconstructed update](results/trace/update.json) uses the original saved game and the same 128-example batch.

Black played 18...Nxd5. Mirroring the ranks gives f3d4, action 593. Search inherited 199 visits from the previous move and added 400. The knight capture received 373, giving target $373/599=0.622705$. The completed game was a White checkmate, so the value target for Black is −1. With batch normalization in training mode, the value at this row is −0.035729. Its squared error is 0.929819. Only 12 of these 128 rows have completed-game outcomes. Their errors are averaged separately.

The training probability for this move was 0.032558 among 39 legal choices and 0.003331 among all 1,880 outputs. The mover's choice and search target can differ because the game samples a move. The full distribution supplies the policy loss. In this example the legal cross-entropy is 3.296239 and the unmasked cross-entropy is 5.575984. The latter gets weight 0.10. For the action bias, the row's contribution before averaging is

$$
(0.032558-0.622705)+0.1(0.003331-0.622705)=-0.652084.
$$

The negative sign pushes the bias up. Dividing by 128 gives −0.0050944. Adding contributions from the other examples gives −0.00112156. The joint gradient norm is 11.6892, so clipping at 2 reduces this coordinate to −0.000191897. For the first AdamW step the bias-corrected first and second moments are $g$ and $g^2$. With learning rate $\eta=0.00035$, decay 0.001 and $g$ the clipped gradient, the update is

$$
b'=(1-0.001\eta)b-\eta\frac{g}{|g|+10^{-8}}.
$$

The calculation gives 0.046917517 from an initial 0.046567552. PyTorch returned 0.046917520. All model weights changed together, so a single increase in a bias cannot tell us how the resulting network would play the board.
