# A personal chess coach for Bullet and Rapid

[**Open in Colab**](https://colab.research.google.com/github/JamesOlaitan/CS156-ML-Repo/blob/main/pipeline_2/notebooks/second_pipeline.ipynb) · [Read the executed notebook](notebooks/second_pipeline.ipynb)

Choose **Runtime → Run all** in Colab, or open the notebook in Jupyter and choose **Run All**. The first cell installs missing packages and fetches a verified 9.7 MB archive from this folder if you opened the notebook on its own. A CPU is enough. The replay can take a few minutes to check every decision.

I study when I make moves that give up a substantial chance to win or draw, and what I can practice in response. I replay 3,543 eligible games from my Chess.com history, which spans December 2019 through November 2026. The position rules yield 40,254 decisions from 3,449 of those games. Stockfish searches the consequences of each move, a risk model prioritizes turns for review, and Maia-2 ranks the moves I might choose.

![Chess coach pipeline](docs/diagram/workflow.png)

## Submission

- [Executed notebook](notebooks/second_pipeline.ipynb) with replay, worked model math, measured comparisons, plots and code.
- [Paper source](report/second_pipeline.tex) and [timing-study section](report/timed_results.tex).
- [Editable Excalidraw diagram](docs/diagram/workflow.excalidraw).
- [Held-out model comparison](results/risk_heldout_table.md), [weakness map](figures/weakness_map.png) and [annotated chess positions](figures/chess_cases.png).
- [Game records and replay instructions](data/README.md) and [practice-study protocol](experiment/curriculum_protocol.md).

## Main findings

Validation selected the pooled hand-built fully connected network. Its test average precision was .357 on Bullet and .256 on Rapid, versus .166 and .152 for constant predictions. A handwritten CNN had the best Rapid test point estimate. The selected personalized Maia-2 move model placed my recorded move in the top three on 74.4% of Bullet and 79.1% of Rapid positions. The annotated examples show one correctly anticipated mistake and one the move model missed.

The follow-up adds a GRU that reads the eight completed half-moves before the prediction and a graph network that passes messages along attacks and protections. A validation-selected blend used 50% dense, 25% sequence and 25% graph risk. On the same test games its mean Brier error improved by .0028 and its AP gain was uncertain. The practice selector learns from assessment gains collected after an exercise. [Follow-up results](results/risk_extension_study.json) · [Paired comparisons](results/risk_extension_contrasts.csv)

The fully connected network led validation at mistake cutoffs of .05, .10 and .15 expected points lost. Test AP stayed above the corresponding mistake rate at all three cutoffs. With a 250,000-node Stockfish search, the mistake label agreed with the shorter search on 116 of 120 tactical audit turns. [Cutoff comparison](results/threshold_sensitivity.selected.csv) · [Tactical audit](data/processed/tactical_engine_audit.json)

A controlled training-size study fixes the validation and test games. The boosted tree reaches .293 mean test AP with half the fitting games and .307 with all of them. The last quarter improves the fully connected network by .041 AP in Bullet. [Training-size plot](figures/training_size.png)

The rated puzzle history adds a timing baseline. It contains all 25 visible attempts, including misses, and reconciles web Avg Time and mobile Target as distinct fields. The [timing plot](figures/recent_puzzle_timing.png) shows recorded pace and completion. The separate [thinking-time study](experiment/thinking-time-study.html) uses randomized deadlines on 24 fresh positions. In the completed session I played the correct first move on 4 of 12 boards at 6 seconds and 9 of 12 at 20 seconds. The [scored aggregate results](results/thinking_time.json) include timeouts, Stockfish quality and the exact paired tests.

The adaptive and fixed practice pilots each have both assessments and four verified full practice slots. The blocks belonged to different pairs. Stockfish quality went from .417 to .500 after the adaptive fork drill and from .195 to .167 after the fixed pin drill. The review clock now pauses on a hidden tab, keeping the practice dose consistent. [Adaptive pilot](results/curriculum_pilot.json) · [Fixed pilot](results/curriculum_pilot_fixed.json) · [Practice protocol](experiment/curriculum_protocol.md)

All four completed pairs used four minutes per arm. The differences in mean quality gain favoring adaptive practice were .251, .001, .787 and .500, averaging .3845 on the 0–1 scale. The third pair supplied about half that gap, with different starting scores in the two arms. These pairs used the initial policy. [Pair results](results/curriculum_comparison.json) · [Fourth fixed block](results/curriculum_block_010.json)

The first bandit fit now uses four scored adaptive blocks. The fit snapshot includes the four rewards, input features and scores for the 12 possible drills. The study status tracks when a learned choice is issued and scored. [First fit](results/curriculum_first_bandit_fit.json) · [Study status](results/curriculum_progress.json)

## What Run All checks

The notebook replays the 3,543 games, verifies both clocks and the legal engine lines, runs the model tests, traces two networks through a held-out move and rebuilds the comparisons from saved predictions. The final cell leaves retraining switched off. You can run the saved analysis without Stockfish, Maia weights or a Chess.com login.

For a fully local run, open this folder's notebook in a Python 3.12 kernel with the replay packages installed. The [file list](notebooks/runtime_files.txt) records every input in the small archive. The [builder](notebooks/build_notebook.py) packages them, computes the SHA-256 fingerprint and executes the notebook.

## Optional training setup

From `pipeline_2`, use Python 3.12 to recreate the original training environment and rebuild the executed notebook.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python notebooks/build_notebook.py
```

## Rebuild upstream results

Obtain the full [Stockfish 19 release](https://github.com/official-stockfish/Stockfish/releases/tag/sf_19) for your architecture. Set `STOCKFISH_EXECUTABLE` to its executable path. The game records include 3,543 original PGNs and prior-game ratings. The released Maia-2 Rapid checkpoint is downloaded or loaded by `maia_features.py` and cached locally. The training run uses the checksum recorded in `results/maia_run.json`.

```sh
.venv/bin/python data_pipeline.py --engine "$STOCKFISH_EXECUTABLE"
.venv/bin/python audit_data.py --engine "$STOCKFISH_EXECUTABLE"
.venv/bin/python audit_data.py --tactical --engine "$STOCKFISH_EXECUTABLE"
.venv/bin/python baselines.py
.venv/bin/python maia_transfer.py data/processed/positions.csv.gz --device cpu --threads 4
.venv/bin/python evaluate_risk.py
.venv/bin/python threshold_sensitivity.py
.venv/bin/python model_walkthrough.py
.venv/bin/python training_size_study.py
.venv/bin/python sequence_risk.py
.venv/bin/python graph_model.py
.venv/bin/python risk_extension_study.py
.venv/bin/python maia_move_evaluation.py
.venv/bin/python coach_analysis.py --risk results/selected_test_risk.csv
.venv/bin/python case_studies.py --engine "$STOCKFISH_EXECUTABLE"
.venv/bin/python model_figures.py
.venv/bin/python paper_figures.py
.venv/bin/python tactical_figure.py
.venv/bin/python experiment/analyze_puzzle_history.py
.venv/bin/python -m pytest -q
.venv/bin/python notebooks/build_notebook.py
```

Build the paper with `latexmk -pdf second_pipeline.tex` from `report/`. For the timed study, finish the offline board and run `.venv/bin/python experiment/score_trials.py /path/to/responses-thinking-time.json --engine "$STOCKFISH_EXECUTABLE"`. Use the same browser tab for the timed positions and avoid refreshing a revealed board. The full timed response history is separate from the public game archive.

