# Chess game data and Stockfish labels

The study uses rated standard bullet and rapid games from the public Chess.com account `olaitanjames`. The raw snapshot contains game records and PGN notation for reconstructing the position, player color, chosen move and clock annotations. The archive combines the locally retained monthly snapshots from an earlier pilot with a refreshed November 2026 archive. The snapshots span December 2019 to November 2026. The first retained game ended December 6, 2019 at 23:22:18 UTC, and the last recorded game ended November 25, 2026 at 06:59:25 UTC. [Chess.com Published-Data API](https://www.chess.com/news/view/published-data-api)

## Included game records and outputs

- [Selected games](raw/selected_games.jsonl.gz) contains the original PGN and replay fields for each of the 3,543 games selected for replay. The stored rating features identify the source game and its end time when an earlier rating is available.
- [Selection manifest](raw/selection.json) records the input file checksums, exclusion counts, time boundaries and selected game counts.
- [Prior pilot game URLs](raw/prior_pilot_game_urls.json) records the 389 unique game URLs used in the earlier pilot. The audit uses it to check that the test games are new to this study.
- [Processed positions](processed/positions.csv.gz) contains 40,254 rows from the 3,449 games that provided at least one eligible turn. Each `row_id` combines the game ID and the zero-based number of half-moves already played.
- [Processed data manifest](processed/metadata.json) records the engine version, network, binary checksum, label formula and split-level counts for the fixed dataset.
- [Engine audit](processed/engine_audit.json) records the deeper-search check on one held-out turn from each game and the label counts under four different cutoffs.
- [Tactical engine audit](processed/tactical_engine_audit.json) repeats the search on one flagged turn from each held-out game that has a pre-move tactical warning.

## Which turns entered the dataset

Games were deduplicated by public URL and split by completion time, with the same boundaries for both formats. Training games ended before August 1, 2026 UTC. Validation games ended from August 1 through November 18 UTC. Test games ended on or after November 19 UTC. Three games already used in the pilot, two bullet and one rapid, were removed from the test pool. The snapshot contains 3,551 Bullet and Rapid records. Four standard games were unrated and one game used Chess960. After these five eligibility exclusions and the three prior-pilot exclusions, all 3,543 eligible games were selected for replay.

The parser replayed each PGN from its initial board, including the opponent’s moves. From my turns at full moves 6 through 45 it retained positions with at least two legal moves. The window lowers the influence of opening sequences and very long endgames. Each game could contribute up to 12 eligible turns, evenly spaced across its sequence, to limit the influence of longer games. Ninety-four selected games ended before my sixth turn. The final test has 1,145 positions from 98 bullet games and 368 positions from 32 rapid games. The training-size experiment fixes those test positions and all validation games across its training subsets.

The replay contains 119,871 personal turns. The window excludes 23,343 and the forced-move filter excludes another 1,242. Of the 95,286 eligible turns, the per-game sampling rule retains 40,254.

| Split | Bullet games | Bullet turns | Rapid games | Rapid turns |
| --- | ---: | ---: | ---: | ---: |
| Training | 2,600 | 30,417 | 125 | 1,425 |
| Validation | 119 | 1,403 | 475 | 5,496 |
| Test | 98 | 1,145 | 32 | 368 |

The retained test games include 93 one-minute bullet games, five 30-second bullet games and 32 ten-minute rapid games, all with zero increment. Bullet test games occurred on November 19 UTC. Rapid test games ran from November 19 to 25 UTC. My earlier recorded rapid ratings ranged from 770 to 1259 in training and 1481 to 1553 in test. This gap makes it harder to separate a format effect from changes in opposition, skill or playing habits over time.

## Information at the start of a turn

`fen` is the original-color board state before my move. `player_color`, `format`, `base_seconds`, `increment_seconds`, `ply`, `fullmove_number`, and both pre-move clocks are available then. A side’s first clock starts at the time control’s base. Each PGN clock annotation replaces only the clock of the player who just moved. If that annotation is missing, that side’s next pre-move clock is missing too. The sample has both clocks documented in all retained rows.

The Chess.com ratings attached to current game records change with the game result. I use the latest observed rating after an earlier completed game in the same format, strictly before the current game starts. For opponents, the archive can supply this value only when the opponent previously played me in the same format. Maia uses a fallback documented in the notebook.

The recorded move, SAN notation, updated board, post-move clock, elapsed thinking time, Stockfish outputs and mistake label are outcomes or scoring information. The models use explicit feature lists. A move model uses the recorded move as its training target.

## Follow one black move through the parser

In one held-out one-minute game, I played Black. This excerpt shows my previous clock, White’s just-recorded clock and the move about to be scored. [Chess.com game](https://www.chess.com/game/live/187559924502)

```pgn
19... Nec6 {[%clk 0:00:33.7]}
20. Nxc6   {[%clk 0:00:39.2]}
20... Rxc6 {[%clk 0:00:33]}
```

Replay applies the first two moves before creating the row for Black’s 20th turn. The pre-move board has a white knight on c6 and a black rook on c8. My clock at the start of my turn is 33.7 seconds and White’s is 39.2. Then I play `c8c6`, written `Rxc6` in SAN. Replay replaces the white knight with the black rook and makes White the side to move. With zero increment, the final annotation of 33.0 implies 0.7 seconds elapsed on the move. The model could use 33.7 and 39.2 at prediction time. The 33.0 reading and the elapsed time enter the record after the move.

## Defining a substantial mistake

Full native Stockfish 19 evaluates the position twice from the same root board with the same search budget and the mover’s color as the score perspective. In the first search it chooses its own move. In the second, the recorded move is the only allowed first move. If both searches would start with the same move, I reuse the first evaluation. Both searches use a 25,000-node budget, one engine thread and the standard embedded NNUE network. A PV is Stockfish’s principal variation, the continuation it currently recommends under best play. [Stockfish 19 release](https://github.com/official-stockfish/Stockfish/releases/tag/sf_19)

Stockfish reports wins, draws and losses as three integers that add to 1,000. I convert the first two to expected game points, \((W+D/2)/1000\), because a win is one point and a draw is half a point. The mistake loss is the expected points of the engine’s recommended move minus the expected points of the move I played, with negative values clipped to zero. A drop of at least 0.10 expected points is a substantial mistake. This fixed operational cutoff can capture meaningful missed opportunities and shifts toward a loss. The audit also shows how counts change at 0.05, 0.15 and 0.20. Stockfish’s WDL calibration comes from engine self-play. Its scores measure the engine’s assessment and are distinct from an estimate of my personal chance of winning. [Stockfish WDL model](https://official-stockfish.github.io/docs/stockfish-wiki/Useful-data.html)

Each search prioritizes different continuations with the finite node budget. In 42 of 1,513 held-out positions the forced move’s expected score was higher than the unrestricted score. The zero floor assigns no loss to those rows. With 250,000 nodes per search, the binary label agreed on 124 of 130 audited test positions, while the exact recommended move agreed on 98.

A complementary check started from the 412 held-out boards with at least one weakness-map warning. It chose one turn per eligible game by the same row-ID hash, yielding 120 turns with no selection based on labels. At 250,000 nodes, the binary label stayed the same on 116 of those 120, and the exact recommended move stayed the same on 96. The two samples share 33 positions. These figures compare search budgets under the same engine and label rule. An individual coaching line can still change when the label holds.

On the Black turn above, Stockfish recommended taking the knight with `Nxc6` from a7. Its best-search WDL was 1 win, 878 draws and 121 losses in units of one thousand. That gives ((1+878/2)/1000=0.44) expected points. Forcing `Rxc6` gave 0 wins, 0 draws and 1,000 losses, or 0.00 expected points. The 0.44 point loss exceeds the 0.10 cutoff. An 800,000-node re-search of this example still recommended `Nxc6` and gave a 0.4195 point loss.

## Recreate the labels

Install `python-chess==1.999` and obtain the full Stockfish 19 release binary. Run the following from the repository root.

```sh
python pipeline_2/data_pipeline.py --engine /path/to/stockfish
PYTHONPATH=pipeline_2 python -m unittest pipeline_2/test_data_pipeline.py -v
python pipeline_2/audit_data.py --engine /path/to/stockfish
python pipeline_2/audit_data.py --tactical --engine /path/to/stockfish
```

The default input is the included set of Chess.com PGNs. It reproduces the dataset from a checkout containing this project, with no account connection or previous assignment directory. Regenerating the selection itself requires the complete historical monthly downloads and refresh file listed in the [selection manifest](raw/selection.json). Supply those paths with `--from-archive --archive-dir /path/to/monthly-snapshots --refresh /path/to/november-refresh.json`. The data pipeline caches engine evaluations by binary checksum, search settings, starting board, exact legal history and chosen move. The full native macOS binary used here has 105,458,632 bytes. The dataset includes no engine executable.


## Rated puzzle timing snapshot

[Web attempts](raw/recent_puzzles_web.csv) were transcribed from the signed-in Chess.com Rated Recent Puzzles table on November 25, 2026 Pacific time. The table displayed 25 attempts across six dates from October 20 to November 25. It records the puzzle ID, displayed difficulty, correct and required moves, web Avg Time and My Time. Each row is an attempt with its eventual outcome. The [phone screenshot transcription](raw/recent_puzzles_mobile.csv) contains the 12 visible matching attempts and preserves the phone's `mm:ss` fields. The source screenshot stays outside the project. [Recent puzzles page](https://www.chess.com/member/OlaitanJames/stats/puzzles/recent-puzzles)

The timing script joins on displayed date, puzzle rating and the two move counts, with a one-to-one check. It then verifies that mobile and web My Time agree. Mobile Target is a suggested benchmark based on the user's puzzle rating, while web Avg Time is the reference used for the whole web cohort. The matched rows verify that the displayed benchmarks differ. The rated puzzle history does not enter the move-risk training data. [Chess.com timing documentation](https://support.chess.com/en/articles/8608686-how-do-puzzles-work-on-chess-com)
