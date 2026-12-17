# Does a recent update help?

The original personal player and generic Maia-2 faced 1,153 sampled turns from 100 newly archived games. The personal model assigned more probability to James's moves on average, especially in Bullet.

| Format | Games | Turns | Generic top one | Original top one | Generic top three | Original top three | Generic log loss | Original log loss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Bullet | 27 | 322 | 43.8% | 45.3% | 73.0% | 76.1% | 1.843 | 1.726 |
| Rapid | 73 | 831 | 53.2% | 54.2% | 77.6% | 78.2% | 1.505 | 1.494 |

To test the value of updating the ghost, I copied the original and adapted each format separately. In chronological order by game, the first 60% were available for training, the next 15% for choosing the update epoch, and the last quarter for comparison. Rounding down the first two boundaries gave 16/4/7 games in Bullet and 43/11/19 in Rapid. All Bullet games occurred on December 16 UTC, so the evidence covers a narrow time window.

| Later games | Turns | Top one before → after | Top three before → after | Change in log loss, with a 95% paired interval |
|---|---:|---:|---:|---:|
| 7 Bullet | 84 | 47.6% → 47.6% | 79.8% → 81.0% | −0.0007 [−0.0086, 0.0082] |
| 19 Rapid | 211 | 55.9% → 55.9% | 79.1% → 78.7% | −0.0061 [−0.0107, −0.0018] |

Lower log loss means better probability forecasts. The Rapid update modestly helped that measure and placed one fewer recorded move in the top three. The gain persisted on 208 Rapid test turns after excluding three earlier board matches. There is little evidence of a benefit for choosing a single move. The primary teaching and tournament study retains the original. The update has a separate checkpoint at `fresh/weights/updated.pt` and its own [hashes and settings](update.json).

## What entered the update

[The source audit](audit.json) records SHA-256 checksums for two locally held [Chess.com archive snapshots](https://www.chess.com/news/view/published-data-api). The cutoff is the previous archive's last game at November 25, 2026, 06:59:25 UTC. Restricting to later rated standard Bullet and Rapid games yielded 103. Three Rapid games previously used in the music calibration are excluded, including as rating sources.

[Ingestion](ingest.py) reconstructs earlier same-format ratings from historical PGN headers, supersedes overlapping records with the monthly archive, and calls Pipeline 2's earlier-rating procedure. Rating source games must finish strictly before the current game starts. Unknown opponent ratings default to the active estimate. The previous sampling, move window, clock reconstruction and 25,000-node Stockfish error rule are reused. The original never changes. Its adapter SHA-256 is checked again after saving and reloading the updated copy.

The [update](update.py) keeps historical clock scaling fixed and trains on 186 Bullet and 492 Rapid turns after excluding sampled boards from the prior archive. Validation also removes boards from earlier partitions. Validation move log loss picked epoch 6 for Bullet and 2 for Rapid among 12 candidate update epochs. These are positive-epoch candidates, compared with an untouched epoch-zero baseline. The primary comparison reports all sampled later turns and includes a distinct-board sensitivity analysis. [Paired estimates](paired.csv) resample whole games 4,000 times. Rows give each named model minus the original. Each bootstrap draw includes all sampled turns of a drawn game and repeated draws keep their multiplicity. Intervals do not capture variation across seeds, sessions or other players.

## Reproduce

[Metrics](metrics.csv), [forecasts](forecasts.csv.gz), [game provenance](games.csv) and [sampled positions](positions.csv.gz) permit checking results without fetching data. Re-training also requires the original adapter, pipeline modules and [dependencies](../ghost/requirements.txt). To reconstruct the sample from raw data, use the matching November and December 2026 snapshots under `final_pipeline/.local/nov.json` and `dec.json` and the Pipeline 2 archive. Live monthly snapshots may change. Both commands run from the project root.

```sh
python -m final_pipeline.fresh.ingest
python -m final_pipeline.fresh.update
```

## Secondary time-series check

After the fixed comparison, I repeated the update at the 40%, 60% and 80% chronological boundaries, scoring only the next fifth each time. Every fit starts from the same historical ghost. The first three quarters of the previous games train the update and the last quarter of that prefix chooses the best positive epoch. Early test games can appear in the training pool of a later fit. Each evaluated move contributes once to the pooled result. See the [folds](rolling_folds.csv) and [paired changes](rolling_paired.csv).

The positive-epoch update slightly lowered log loss in every window. Pooled Bullet log loss changed by −0.0039 across 202 turns from 17 games, with a game bootstrap interval of −0.0125 to +0.0061. Rapid changed by −0.0051 across 496 turns from 44 games, with an interval of −0.0106 to +0.0004. Both intervals include zero. These exploratory windows share training games and partially reuse the fixed comparison's test period, so their results provide a sensitivity check on the same sample. Run `python -m final_pipeline.fresh.rolling` to rebuild this analysis.
