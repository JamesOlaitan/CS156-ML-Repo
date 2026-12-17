# Did the model notice my pawn on c4?

When I took back with my bishop on f3, I left the pawn on c4 undefended. The encoder made the same mistake. I wanted to see whether information from c4 even reached the bishop’s square before the model chose a move.

I followed one connection through the first of three encoder blocks. Each block makes four separate comparisons across the board, called attention heads. I chose the head that gave c4 the largest share of e2’s attention, before I tested what would happen if I removed the connection. That was the third head, index 2 in the [code](attention.py). The arrow shows information flowing from c4 to e2. Both pieces stay put.

![The first block, from a bishop flag to an updated square](results/attention_board.png)

## How does the bishop become a row of numbers?

A **token** here means the 40 numbers representing one square. To construct it, I start with 18 yes-or-no inputs. Twelve describe which piece occupies the square, four record which players can still castle on each side, and one marks the square where an en passant capture is possible. The last input is always one. The model has a learned vector for each input, a common bias and one learned vector for each board location.

On e2 only my bishop and the constant turn on. For the first of the 40 numbers I add the corresponding two weights, the bias and the entry for e2. That gives −0.316993 + 0.028740 − 0.135498 + 0.158343 ≈ −0.265408. The pawn on c4 has a different piece and location, so its first entry comes out to −0.383699.

Before comparing squares I normalize the 40 entries **within each square**. At e2 the mean is −0.028025 and the variance is 0.073767. Subtracting that mean, dividing by the standard deviation with a small stabilizer, then applying a learned scale and shift gives the first normalized entry.

```text
0.930789 × (−0.265408 + 0.028025) / √(0.073767 + 0.000010) + 0.003161 ≈ −0.810307
```

## How much does c4 contribute?

Each head learns three linear maps. The **query** at e2 describes what this square is comparing. Each other square, and e2 itself, has a **key** to compare with that query and a **value** carrying the information to combine. Each map turns the 40 normalized entries into ten numbers. The first query entry at e2 is the sum of 40 products, beginning −0.055968 + 0.018016 + 0.001122 and ending at 0.889625. At c4 the key starts at −0.058628 and the value starts at −0.763749.

The two rows in the figure give the query and key rounded to two places. Multiplying matching entries and adding with full precision gives 4.243500. With ten products, the scale of the sum can grow just from having more terms. Dividing by √10 keeps it in a useful range. This head also learned to add 0.438886 when the square it reads lies two files left and two ranks above. That gives c4 a score of 1.780798.

```python
scores = (query @ key.transpose(-1,-2))/math.sqrt(DIM) + offset
weights = scores.softmax(-1)
context = weights @ value
```

To turn that score into a share, I exponentiate each of the 64 scores for e2 and divide by their sum. For c4 this gives 5.934590 / 90.19485 ≈ 0.065797. The pawn therefore contributes 0.065797 × (−0.763749) ≈ −0.050253 to the first of the ten outputs. The other 63 squares together add 0.009272, leaving −0.040980.

## How does that reach the move?

The model joins the four ten-number answers and learns how to mix them back into 40 entries. For the first entry at e2, the four heads contribute −0.080897, −0.011797, +0.053473 and +0.014573 after that mixing. Adding the learned bias of 0.084854 gives +0.060205.

The block keeps the original entry and adds that correction, taking it from −0.265408 to −0.205203. Then a small feed-forward network normalizes the whole row, expands it to 80 entries, applies a smooth nonlinear activation called GELU and maps it back to 40. Its first correction of +0.135953 leaves −0.069249 for the next block. The same operations update every square in parallel.

Two more blocks and a final normalization produce the board used to score moves. At each square the encoder makes one eight-number vector for moves starting there and a second for moves ending there. Their dot product rewards combinations that fit together. To compute the score for the bishop capture, I also add the learned start, end and move terms.

```text
Bxf3    11.977225 / √8 − 1.422765 + 0.180574 + 0.004627 ≈ 2.997024
gxf3    11.118188 / √8 − 1.856699 + 0.180574 − 0.074018 ≈ 2.180730
```

Both moves end on f3, so both get the same destination term. I normalize over the 30 legal moves, giving the bishop exp(2.997024) / 31.187016 ≈ 64.21% and the pawn 28.39%. The model plays the highest-scoring legal move, Bxf3.

## What if I cut the connection?

I left all the pieces in place, kept the trained parameters fixed and set just the score from e2 to c4 in this head to negative infinity. Its exponential becomes zero, so the remaining 63 squares split the full weight. I then reran the rest of the model. The first head output I followed above became 0.009272 / (1 − 0.065797) ≈ 0.009925. The bishop capture became **more** likely.

| Multiplier on the c4 numerator | New attention share | Bxf3 | gxf3 |
| ---: | ---: | ---: | ---: |
| 0 | 0.00% | 70.72% | 23.62% |
| ½ | 3.40% | 67.59% | 25.90% |
| 1 | 6.58% | 64.21% | 28.39% |
| 2 | 12.35% | 56.81% | 33.84% |

I repeated the removal for each of 64 locations, four heads and two starting squares. The figure includes the c4 example and the connections with the largest weights or largest changes in Bxf3 for each starting square.

![Attention weights compared with the effect of removing a connection](results/attention_changes.png)

The largest attention weight for the bishop pointed to d1, my queen’s square. Removing it barely changed the chance of Bxf3, while removing the much smaller weight on f3 lowered it by 17.53 percentage points. Of the 512 single removals, only the connection from g2 to d1 in the first head changed which move won.

I can say that information reaching the bishop from c4 through this head reduced the model’s preference for the bishop capture in this position. The other squares took on more weight when I removed that connection, and c4 still reached the model through other routes. The experiment leaves open whether the model recognized that my pawn needed protection.

## How would a training example correct this mistake?

I kept this game outside training. To show the direction of learning, I computed the score gradients **without taking an optimizer step**, using gxf3 as the target. Each cross-entropy term contributes the predicted probability minus one for the target or the predicted probability alone for every other move. I combined the legal and unrestricted terms with the same weights used in training.

```text
Bxf3     0.642122       + 0.1 ×  0.251581        ≈ +0.667280
gxf3    (0.283860 − 1)  + 0.1 × (0.111216 − 1)   ≈ −0.805018
```

A step directly down these gradients would lower the bishop score and raise the pawn score. During training, the optimizer updates the shared parameters using gradients from an entire batch, including a separate error for the predicted game value. That makes the size of the next score change depend on the other examples too.

The [numerical trace](results/attention.json) saves the intermediate terms at full precision. The [intervention table](results/attention_edges.csv) includes all 512 removals and three partial or unchanged controls for c4. The [move trace](results/bishop.json) includes the gradients, and the [code](attention.py) checks the reconstructed forward pass against the trained model.
