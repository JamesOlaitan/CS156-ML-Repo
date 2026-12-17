# Prospective evaluation of personalized chess practice

A practice block assigns one tactical motif, rating band and per-position deadline. It then measures whether performance improves on different positions that provide the same mix of motifs and deadlines. The code creates the exercise pages, records decisions and scores each block. Assessments from the first two blocks were scored descriptively because both reviews were interrupted. Four subsequent pairs completed all four minutes in each arm. They produced four adaptive rewards and four paired comparisons, with a mean adaptive-minus-fixed quality gain of .3845. [Adaptive pilot](../results/curriculum_pilot.json) · [Fixed pilot](../results/curriculum_pilot_fixed.json) · [Paired results](../results/curriculum_comparison.json)

## How the coach chooses practice

The action space has 12 combinations of fork, pin and hanging piece, with two Lichess puzzle rating bands (1250–1399 and 1400–1550) and two solve deadlines (6 and 20 seconds). Each block contains six 40-second slots, totaling four minutes in either arm. The deadline sets the time for the first attempt. The remaining slot shows the first move on the board and the recommended line for review. In blocks with pausable review, a slot finishes after the logged solve time and visible review time add to 40 seconds. Time spent away from the review tab is excluded from the slot. [Lichess puzzle database](https://database.lichess.org/#puzzles)

The opening rule uses my weakness map and prior assessments. To stop a small count of mistakes from setting my entire curriculum, it adds 20 turns at the overall error rate of the same format before calculating a motif rate. It then averages the two format rates. For example, a motif with 3 mistakes in 10 turns and an overall format error rate of 0.15 starts at ((3+20×0.15)/(10+20)=0.20). It gives priority to motifs where my short-deadline assessment accuracy is low and I have had less practice. It starts with the easier band and longer deadline until my results meet the explicit thresholds in the code.

The cue translates a database tag into a question I can ask over the board. A held-out rapid example started with 11.Bxf3. The bishop left e2, where it was the only defender of the pawn on c4, and Black could take with ...Nxc4. In the bullet example, Qb8 left b7, removing the only defender of c6 and allowing ...Nxc6, with the knight attacking b8 and d8. The fork and hanging-piece queues therefore start with the question “Before recapturing, what did this piece defend?” A puzzle with the fork tag can train recognizing a similar fork, although its tags and the weakness map’s board conditions describe different events.

Once four adaptive blocks have yielded scored rewards, the policy switches to a contextual bandit. For every possible action, its feature row records the theme, difficulty, deadline, prior motif risk, recent assessment accuracy and exposure. Specific terms let harder puzzles mean something different when performance on longer deadlines is already high. If \(x_i\) is the logged feature row for the i-th completed adaptive block and \(r_i\) its reward, the model computes

```text
A = I + sum(x_i x_i^T)
b = sum(x_i r_i)
theta = solve(A, b)
value(x) = x^T theta + 0.10 sqrt(x^T solve(A, x))
```

The estimated gain is the dot product \(x^T\theta\). The second term raises the priority of an action whose feature directions have little supporting data. The identity term keeps the fit stable when the early set of rewards is small. Each block’s selection explores uniformly among all 12 actions 20% of the time and otherwise chooses from the actions tied for the highest score, uniformly within a tie. The plan logs the complete action probabilities, tie set, RNG seed, context values and chosen feature row. The rule phase also uses this exploration budget so early rewards inform more than one exercise type. Scores from fixed blocks can inform the recorded learner context, while the reward regression uses completed adaptive blocks.

## How two practice blocks are compared

Each numbered pair includes one adaptive block and one fixed block. A seeded random draw decides the order. The fixed action cycles through the 12 combinations on a predetermined schedule. The player completes the same number of practice slots for each arm. A new block begins after scoring the previous one so the learner state is available before selecting the next action.

Each block starts with six assessment positions and ends with six different positions. Each phase covers all three motifs at both 6 and 20 seconds. A pre and post match uses the same side to move, puzzle tag and deadline, with puzzle ratings within 12 points. A seeded coin decides which member goes first. The plan excludes earlier trial positions, puzzle source games, exact and mirrored repeat positions, and the available personal game positions. It keeps the answer key in a separate file from each assessment page.

A selected legal move gets a quality score of one minus the expected points lost according to Stockfish. A timeout or no submitted move gets zero quality and accuracy. In addition to quality, the script reports exact first-move success and time to submit. For missed replies, the elapsed-time statistic uses the full assessment deadline so skipping a difficult position cannot improve the speed metric. The reward averages the post-minus-pre quality change over the two deadlines. Because each phase has three positions per deadline, each motif contributes equally. The learner updates on this reward and keeps practice attempts out of the reward. Responses during review are practice, and the follow-up positions measure performance after that practice.

The evaluation compares within-pair quality gains and reports accuracy and decision-time changes by deadline. A block with fewer than six verified full practice slots is recorded as a deviation. If both assessments were already completed, their scores describe the session. The block contributes no reward or paired effect estimate. The next plan starts a fresh randomized pair and reserves every board from the interrupted block so it cannot reappear. Blocks share one player and can influence later performance through practice, fatigue and carryover. Their data support a personal descriptive comparison. A larger number of paired blocks is needed for a precise estimate, particularly after the switch from rules to a learned scoring function.

## Generate and score a block

Obtain the same Lichess archive used for the thinking-time study. Use the project environment from the repository root. The optional second archive folder below includes the refreshed November snapshot when available.

```sh
python pipeline_2/experiment/curriculum.py plan \
  --archive /path/to/lichess_db_puzzle.csv.zst --ledger /path/to/practice-ledger \
  --personal-archive /path/to/monthly_chess_archives --personal-archive pipeline_2/.cache \
  --participant-output /path/to/participant-pages
```

Open the new block's `start.html` from the participant folder. It links to `pre.html`, `practice.html` and `post.html` in that order. Save the three response files. Keep the tab visible during each timed solve. If you leave during review, return to the tab to resume the countdown until Continue becomes available. If the page reports that a solve was interrupted, download the log and contact the organizer before opening `post.html`.

```sh
python pipeline_2/experiment/curriculum.py score /path/to/practice-ledger/block-001 \
  --pre /path/to/responses-pre.json --practice /path/to/responses-practice.json \
  --post /path/to/responses-post.json --engine /path/to/full-stockfish-19
python pipeline_2/experiment/curriculum.py report --ledger /path/to/practice-ledger
python pipeline_2/experiment/curriculum.py status --ledger /path/to/practice-ledger
```

Once four adaptive blocks are scored, `curriculum.py fit --ledger /path/to/practice-ledger` reports the fitted coefficients and candidate scores without assigning a new block. The first fit uses the four rewards from blocks 003, 005, 008, and 009. [First fit](../results/curriculum_first_bandit_fit.json)

For an interrupted practice block, supply the pre and practice logs. Include `--post` if that assessment was already taken. Use `--summary-output` to export scores and completion counts without the positions or responses.

The first plan used the rule with a 0.197 prior risk for forks, compared with 0.113 for hanging pieces and 0.105 for pins. The seeded random order assigned the adaptive arm first and the rule chose easier fork exercises with a 20-second solve deadline. It logged an 81.67% selection probability. The plan contains fresh positions, four minutes of practice and six positions in each assessment. At generation there were zero scored blocks and zero completed pairs.
