# Checking the tournament independently

In the extracted ZIP, run `python -m final_pipeline.arena.audit --complete --drift --portable` from the folder containing both project directories. This checks the 5,016 reported games and all weight files included in that ZIP. For the six personal adapters, the archive supplies the SHA-256 digests I computed from the weights. The script also checks those weights directly if you extract the separate adapters into the same folder. The portable check ignores file modification times, which change when the ZIP is unpacked.

Run [audit.py](audit.py) at the repository root. It reads the closed match files present when the check starts, ignores temporary files and leaves all inputs unchanged. It does not load the neural networks or open personal archives.

```sh
pipeline_2/.venv/bin/python -B -m final_pipeline.arena.audit
```

After the main and supplemental summaries finish, use the stricter command below. Omit `--drift` to require only the main schedule and its summary. Both commands replay every complete log they find, including a separately identified pilot.

```sh
pipeline_2/.venv/bin/python -B -m final_pipeline.arena.audit --complete --drift
```

## What the replay verifies

- The 84 openings are legal after 12 half-moves. They have distinct source games and positions after accounting for color reflection. Each format has 16 validation and 26 test openings. Each pair plays both colors on every scheduled opening in the declared order.
- Reusing an existing stage requires the saved round, players, opening file, match program and weight hashes to match. The audit reconstructs this configuration from disk, checks for missing or duplicate slots and reports changes of device. The two main formats total 4,704 games. The pilot and 312 extra drift games stay separate.
- Starting from the initial board preserves repetition history through the opening. The replay verifies every move against python-chess, the first qualifying draw or mate, the exact point score and whether any recorded transformer replacement followed an illegal raw action. A flagged attempt consumes time and never reaches the board.
- Both clocks start full. Per-turn rounding permits at most 0.000005 milliseconds of error per charge plus a small floating-point allowance. The audit reconstructs the simultaneous batches, verifies identical debits within each batch and checks that total repair time fits the batch. Summed charges cannot exceed the reported run duration.
- It recomputes the qualifying leaders, using the declared validation and timing tiebreakers if necessary. When required, it compares all ordered pair counts, wins, draws, losses and point averages with the summary files.

## How to interpret the warnings

The script highlights single debits over one second, balances under one second, games shorter than ten or longer than 512 half-moves, repetition draws in at least one third of a file, and repairs on a majority of raw transformer turns. These are descriptive review thresholds. They never alter a game or remove an observation.

The initial Bullet qualification check covered 480 games and 55,820 turns. All replayed correctly. Threefold repetition ended 213 games. Nine continued beyond 512 half-moves and the longest reached 807. Both transformers lost in four half-moves as White against B400 on opening vb01. The encoder replaced 6,103 of 8,284 raw moves and the decoder replaced 7,241 of 8,096. Every move actually played was legal. No clock expired. The smallest remaining balance was 27.51 seconds.

The logs contain elapsed run time and per-batch charges. These establish accounting consistency. They cannot recover isolated per-player response time, verify who generated a move, or prove when a game began. The audit checks split membership and prerequisite files. It warns if modification times suggest a conflicting order, which can also happen when files are copied or summaries regenerated. It cannot confirm source-game dates independently without the private archive. The restart check covers the fields in the saved configuration. That configuration omits imported code and library versions, so matching hashes alone cannot guarantee an identical new run.
