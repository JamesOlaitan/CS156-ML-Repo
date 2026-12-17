# Beating My Ghost

Could an engine teach a model of my chess something I could use the next time I play?

I start with a bishop recapture I made in a tenth of a second. The ghost earns credit for predicting it. A chess teacher ought to help me find the other move.

## Start here

[**Open in Colab**](https://colab.research.google.com/github/JamesOlaitan/CS156-ML-Repo/blob/main/final_pipeline/Beating_My_Ghost.ipynb) and choose **Runtime → Run all**, or open [Beating_My_Ghost.ipynb](Beating_My_Ghost.ipynb) in Jupyter and choose **Run All**. The first cell installs missing Python packages. When opened alone, the notebook downloads one 16 MB bundle from this folder, verifies its SHA-256 hash and extracts it privately. The bundle contains the [complete list of inputs](notebook_files.txt), including the historical Pipeline 2 data used here.

A CPU is enough. The notebook runs network predictions, replays recorded decisions, fits the music ranking model, recalculates the comparisons and generates 22 audio players. Long training runs and human trials are separate. The GitHub preview keeps the figures and tables. Run the cells for sound. The submitted ZIP includes the complete executed notebook with sound already embedded.

## Explore the project

For these local examples, download the repository or extract the submitted ZIP and work from the directory containing both `final_pipeline` and `pipeline_2`. Download each HTML file before opening it in a browser.

1. The submitted archive opens with the paper, `Beat_Your_Ghost.pdf`. Open [Explore.html](Explore.html) to compare the moves each engine considered across four positions. Open [Arena.html](Arena.html) to step through all 5,016 tournament games or switch colors on the same opening. Start with the four-turn mate in Bullet qualifier VB01. Choose **Taught ghosts** to jump to the first different move and play out either game.
2. Open [Beating_My_Ghost.ipynb](Beating_My_Ghost.ipynb) inside `final_pipeline` in Jupyter. After setup, M1–M11 reproduce the music in order. Start at M7 for the two consecutive decisions.
3. Open `final_pipeline/music/Replay.html` directly in a browser for a synchronized chessboard and piano roll. Try **Two accents**, then **Clock race**. All three soundtracks are embedded.
4. For a quick check with the Python standard library, run `python final_pipeline/ghost/demo.py`. This recomputes the imitation scores from move-level forecasts.
5. Run `python final_pipeline/fresh/verify_independent.py` with the environment below to reproduce the later-game counts, chronological splits and paired comparisons.

## Optional full project verification

I used CPython 3.12.13. The short path runs on the CPU. A C++17 compiler on the path enables the live 400-simulation search. The notebook also includes saved visit counts. The source files assume the relative directory layout inside this archive.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r final_pipeline/requirements.txt
python -m final_pipeline.verify --execute
```

The verification command checks the SHA-256 manifest when present, [replays every tournament game](arena/audit.md), runs the chess and audio tests, then executes every code cell without changing the saved notebook. For an interactive run select the project environment in Jupyter. With the environment and project files in place, the replay also works offline. The quick checks do not call a remote service, open a Chess.com session or require a Stockfish executable.

## What each directory contains

| Folder under final_pipeline | Experiment |
|---|---|
| engine | Residual policy and value network, batched C++ search, raw training curves, saved checkpoints, depth and budget comparisons |
| endgames | Independent perfect-play check on 256 generated king-and-pawn endings with exact Syzygy outcomes |
| interpretation | Layer probes, CKA comparisons, paired board edits and interventions |
| ghost | Human imitation, teaching updates, replay controls, ranking and style tests |
| fresh | Later-game check with the December 16 archive and chronological updates |
| clocks | One-minute games, reply time, probability of winning on time and matched alternative moves |
| transformers | Full-move encoder, source-conditioned decoder, legality and attention analyses |
| arena | Paired openings, recorded games, champion selection and pre/post comparisons |
| practice | Timed local study, matched assignments and aggregate analysis |
| music | Original compositions, M1–M11 audio source, review calibration and chart/listener experiments |
| report | Figures for the notebook and paper. The submission archive also contains the XeLaTeX source. |

## Data and scope

The retention and listening studies are complete. Cell F reconstructs the timed scores from the published aggregates. Each round includes 24 positions on the four lessons and six on pins. The frozen prediction uses all 18 boards for each topic. I repeated the assessment at 250,000 Stockfish nodes per decision as an exploratory check. The local scoring programs in `practice/analyze.py` and `practice/deeper.py` require the private session record, which I omitted. Cell M14 checks the counts and ratings from the listening study. Open [the six listening rankings](music/study/Favorites.html) for the winning excerpts and the original game links.

I reuse my processed [Pipeline 2 chess archive](../pipeline_2/data/README.md), its Chess.com reader, the Maia-2 adaptation code and Stockfish labels. The retained public-game material includes player names and game URLs. The old test period has been studied before. The later [100-game check](fresh/README.md) is disjoint and excludes three Game Reviews. The [Lichess puzzle database](https://database.lichess.org/) supplies the new teaching and assessment positions. The shared files omit private chess responses, participant notes, timestamps and raw listener votes.

I used this [chart snapshot](https://github.com/ditzaa/spotify-2023-data-insights/blob/main/spotify-2023.csv) and the [McGill Billboard annotations](https://ddmal.ca/research/The_McGill_Billboard_Project_%28Chord_Analysis_Dataset%29/) separately. The notebook refits the chart model from numeric features and checks the aggregate chord counts. The music is original. It uses a rendered backing plus synthesized instruments. Reproducing the Mac sample rendering from the MIDI requires the matching local instrument libraries. The supplied notebook uses the recorded accompaniment. The replay uses Cburnett pieces from python-chess.

## Longer training runs

Use a separate copy for regeneration. The original saved results and model hashes are fixed references. Individual folders give training commands, seeds, model choices and evaluation details. The full runs use a local Stockfish 19 binary at `pipeline_2/.cache/stockfish/stockfish-macos-universal`, matching networks, the authors’ [Maia-2 Rapid weights](https://github.com/CSSLab/maia2) in `pipeline_2/.cache/maia`, and a C++17 compiler. The portable bundle excludes third-party weights, native binaries, temporary caches and most intermediate checkpoints. I include the initial, supervised and final small chess players, both transformer variants and the first B replay for the worked update. My personal adapters are separate. Running the completed notebook does not require them. CPU and Apple GPU searches can diverge near ties.

Train the [engines](engine/README.md) and [transformers](transformers/README.md) first. Use the supplied immutable puzzle split, since regenerating exclusions from my past private practice history would require those records. Use the [ghost instructions](ghost/README.md) to fit the initial player. Run [arena](arena/README.md) qualification and the before games before fitting the combined and transformer students. The [clocks](clocks/README.md) panel supplies the paired move-cost comparison. Use the engine and [interpretation](interpretation/README.md) scripts for independent analyses. Rebuilding the report from the submitted archive on this Mac uses `sh final_pipeline/report/build.sh` with XeLaTeX and the Georgia, Menlo, Bradley Hand and Avenir Next fonts.

I used Codex to assist with programming, experiments, checking the numerical explanations, illustrations and drafting. Personal play and listening outcomes can come only from my own sessions.
