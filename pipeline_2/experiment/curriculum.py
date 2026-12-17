"""Plan and score equal-time personal chess practice blocks prospectively."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import asdict, dataclass
from hashlib import sha256
from itertools import product
from pathlib import Path
import csv
import gzip
import io
import json
import random

import chess.engine
import chess.pgn
import numpy as np

from build_trials import displayable, fen_key, load_candidates, personal_fens
from score_trials import evaluate


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SEED = 1562702
THEMES = ("fork", "pin", "hangingPiece")
MOTIFS = {"fork": "knight_fork", "pin": "absolute_pin", "hangingPiece": "loose_piece"}
RATING_BANDS = {"easier": (1250, 1399), "harder": (1400, 1550)}
DEADLINES = (6, 20)
CUES = {
    "fork": "Before recapturing, what did this piece defend? Look for a knight landing square that would attack two targets.",
    "pin": "Follow the line behind the piece you want to move. Would moving it expose a more valuable piece?",
    "hangingPiece": "Before recapturing, what did this piece defend? Look for a piece that loses its sole guard.",
}
SLOT_SECONDS = 40
PRACTICE_SLOTS = 6
CUMULATIVE_REVIEW = "cumulative_visible_review"
MIN_ADAPTIVE_REWARDS = 4
EPSILON = 0.20
RIDGE = 1.0
EXPLORATION_BONUS = 0.10


@dataclass(frozen=True)
class Action:
    theme: str
    difficulty: str
    deadline: int


ACTIONS = tuple(Action(*values) for values in product(THEMES, RATING_BANDS, DEADLINES))


def log_write(path, value):
    with path.open("x", encoding="utf-8") as file:
        json.dump(value, file, indent=2)
        file.write("\n")


def historical_risk(path):
    with path.open() as file:
        rows = list(csv.DictReader(file))
    # Shrink sparse motif observations toward the overall format mean, using
    # 20 equivalent prior turns. This is a curriculum prior, not a causal estimate.
    background = {r["format"]: float(r["observed_rate"]) for r in rows if r["motif"] == "all_positions"}
    return {
        theme: float(np.mean([
            (int(r["mistakes"]) + 20 * background[r["format"]]) / (int(r["positions"]) + 20)
            for r in rows if r["motif"] == motif
        ]))
        for theme, motif in MOTIFS.items()
    }


def learner_context(history, prior):
    state = {}
    for theme in THEMES:
        before = [trial for block in history[-4:] for trial in block["scored"]["pre"]
                  if trial["theme"] == theme]
        counts = [sum(r["correct"] for r in before if r["seconds"] == s) for s in DEADLINES]
        totals = [sum(r["seconds"] == s for r in before) for s in DEADLINES]
        # Half-credit prior limits overreaction to a single puzzle per deadline.
        short, long = [(success + 1) / (total + 2) for success, total in zip(counts, totals)]
        exposure = sum(block["action"]["theme"] == theme for block in history)
        state[theme] = {"risk": prior[theme], "short": short, "long": long, "exposure": exposure}
    return state


def features(action, context):
    c = context[action.theme]
    short_action = float(action.deadline == 6)
    harder = float(action.difficulty == "harder")
    return np.array([
        1., *(float(action.theme == t) for t in THEMES), harder, short_action,
        c["risk"], c["short"], c["long"] - c["short"], 1 / (1 + c["exposure"]),
        harder * c["long"], short_action * (c["long"] - c["short"]),
    ])


def rule_score(action, context):
    c = context[action.theme]
    recommended_deadline = 6 if c["long"] >= 0.65 else 20
    recommended_level = "harder" if c["long"] >= 0.75 and c["short"] >= 0.60 else "easier"
    return c["risk"] + 0.25 * (1 - c["short"]) + 0.10 / (1 + c["exposure"]) + (
        0.15 * (action.deadline == recommended_deadline) + 0.15 * (action.difficulty == recommended_level)
    )


def fit_bandit(observed, action_vectors):
    x = np.array([block["action_features"] for block in observed])
    y = np.array([block["reward"] for block in observed])
    precision = RIDGE * np.eye(x.shape[1]) + x.T @ x
    target = x.T @ y
    weights = np.linalg.solve(precision, target)
    mean_gain = action_vectors @ weights
    inverse_times_x = np.linalg.solve(precision, action_vectors.T).T
    bonus = EXPLORATION_BONUS * np.sqrt(np.sum(action_vectors * inverse_times_x, axis=1))
    return precision, target, weights, mean_gain, bonus


def adaptive_choice(context, history, rng):
    observed = [block for block in history if block["arm"] == "adaptive"]
    vectors = np.stack([features(action, context) for action in ACTIONS])
    policy = "rule"
    if len(observed) >= MIN_ADAPTIVE_REWARDS:
        policy = "linear_ucb"
        _, _, _, mean_gain, bonus = fit_bandit(observed, vectors)
        scores = mean_gain + bonus
    else:
        scores = np.array([rule_score(action, context) for action in ACTIONS])
    tied = np.flatnonzero(np.isclose(scores, scores.max(), atol=1e-12, rtol=0))
    explore = rng.random() < EPSILON
    picked = rng.randrange(len(ACTIONS)) if explore else rng.choice(tied.tolist())
    probabilities = np.full(len(ACTIONS), EPSILON / len(ACTIONS))
    probabilities[tied] += (1 - EPSILON) / len(tied)
    return ACTIONS[picked], {
        "policy": policy, "explored": explore, "best_score_ties": tied.tolist(),
        "action_index": picked, "action_propensity": float(probabilities[picked]),
        "policy_scores": scores.tolist(), "all_action_propensities": probabilities.tolist(),
        "action_features": vectors[picked].tolist(), "completed_adaptive_rewards": len(observed),
    }


def choose(low, high, group, excluded_games, excluded_fens):
    return [
        item for item in group if low <= item["rating"] <= high
        and item["source_game"] not in excluded_games
        and fen_key(chess.Board(item["fen"])) not in excluded_fens
    ]


def reserve(item, excluded_games, excluded_fens):
    excluded_games.add(item["source_game"])
    board = chess.Board(item["fen"])
    excluded_fens.update((fen_key(board), fen_key(board.mirror())))


def fresh_puzzles(candidates, action, excluded_games, excluded_fens, rng):
    pre, post, practice = [], [], []
    for theme in THEMES:
        # Same color, same deadline and near-identical rating for matched pre/post
        # pairs. One shorter and one longer assessment per theme in each phase.
        difficulty = list(RATING_BANDS.values())
        rng.shuffle(difficulty)
        for deadline, (lower, upper) in zip(DEADLINES, difficulty):
            pool = choose(lower, upper, candidates[theme], excluded_games, excluded_fens)
            rng.shuffle(pool)
            for left in pool:
                matches = [
                    right for right in pool
                    if right["source_game"] != left["source_game"]
                    and right["fen"].split()[1] == left["fen"].split()[1]
                    and fen_key(chess.Board(right["fen"])) != fen_key(chess.Board(left["fen"]))
                    and abs(right["rating"] - left["rating"]) <= 12
                ]
                if matches:
                    right = min(matches, key=lambda r: abs(r["rating"] - left["rating"]))
                    if rng.getrandbits(1):
                        left, right = right, left
                    for phase_list, item in ((pre, left), (post, right)):
                        phase_list.append(dict(item, seconds=deadline))
                        reserve(item, excluded_games, excluded_fens)
                    break
            else:
                raise ValueError(f"No fresh matched {theme} assessments from {lower}–{upper}")
    for _ in range(PRACTICE_SLOTS):
        lower, upper = RATING_BANDS[action.difficulty]
        eligible = choose(lower, upper, candidates[action.theme], excluded_games, excluded_fens)
        if not eligible:
            raise ValueError(f"Too few unseen exercises for {action}")
        item = rng.choice(eligible)
        reserve(item, excluded_games, excluded_fens)
        practice.append(dict(item, seconds=action.deadline))
    for phase, trials in (("pre", pre), ("post", post), ("practice", practice)):
        rng.shuffle(trials)
        for i, trial in enumerate(trials, 1):
            trial["source_puzzle"] = trial["id"]
            trial["id"] = f"{phase.upper()}{i:02d}"
    return {"pre": pre, "post": post, "practice": practice}


def earlier_plans(ledger, require_resolved=True):
    plans = []
    history = []
    for folder in sorted(path for path in ledger.glob("block-*") if path.is_dir()):
        plan = json.loads((folder / "plan.json").read_text())
        if plan["number"] != len(plans) + 1:
            raise ValueError(f"Curriculum block numbering mismatch in {folder.name}")
        plans.append(plan)
        score, deviation = folder / "score.json", folder / "deviation.json"
        if score.exists() and deviation.exists():
            raise ValueError(f"Conflicting curriculum results in {folder.name}")
        result = deviation if deviation.exists() else score
        if not result.exists():
            if require_resolved:
                raise ValueError(f"Resolve {folder.name} before planning another block")
            continue
        scored = json.loads(result.read_text())
        digest = sha256((folder / "plan.json").read_bytes()).hexdigest()
        if scored["plan_sha256"] != digest:
            raise ValueError(f"Curriculum provenance mismatch in {folder.name}")
        if result == score:
            history.append(scored)
    return plans, history


def next_assignment(plans, history):
    pair = 1
    if plans:
        last = plans[-1]
        pair = last["pair"]
        new_pair = len(plans) == 1 or plans[-2]["pair"] != pair
        if new_pair and history and history[-1]["number"] == last["number"]:
            arm = "adaptive" if last["arm"] == "fixed" else "fixed"
            return pair, arm, 1.0
        pair += 1
    rng = random.Random(f"{SEED}:arm:{pair - 1}")
    return pair, rng.choice(("adaptive", "fixed")), 0.5


def known_positions(archive_folders):
    known = personal_fens(archive_folders)
    with gzip.open(ROOT / "data" / "raw" / "selected_games.jsonl.gz", "rt") as file:
        for line in file:
            game = chess.pgn.read_game(io.StringIO(json.loads(line)["pgn"]))
            board = game.board()
            for move in game.mainline_moves():
                board.push(move)
                if board.fullmove_number >= 14:
                    known.update((fen_key(board), fen_key(board.mirror())))
    return known


def assessment_html(protocol, phase, items):
    label = "Before practice" if phase == "pre" else "After practice"
    template = (HERE / "timed_template.html").read_text()
    original_intro = template[template.index("<section id=\"intro\">"):template.index("<section id=\"study\"")]
    updated_intro = f"""<section id="intro">
<p>{label}. Play one legal move per position by clicking its source and destination. Each clock starts when its board becomes visible.</p>
<p>Complete the warm-up, then play {len(items)} positions without notes or an engine. Download the responses after the final position.</p>
<button class="control" id="begin">Begin warm-up</button>
</section>
"""
    return template.replace(original_intro, updated_intro).replace(
        "Chess thinking-time study", f"{label} chess assessment"
    ).replace("__TRIALS__", json.dumps([displayable(r) for r in items])).replace(
        "__PROTOCOL_ID__", f"{protocol}-{phase}"
    ).replace("__WARMUP__", json.dumps(displayable({"id": "warmup", "fen": chess.STARTING_FEN, "seconds": 20}))).replace(
        "responses-thinking-time.json", f"responses-{phase}.json"
    )


def plan_block(args):
    args.ledger.mkdir(parents=True, exist_ok=True)
    plans, history = earlier_plans(args.ledger)
    number = len(plans) + 1
    pair, arm, arm_probability = next_assignment(plans, history)
    context = learner_context(history, historical_risk(args.weakness_map))
    if arm == "adaptive":
        action, decision = adaptive_choice(context, history, random.Random(f"{SEED}:action:{number}"))
    else:
        index = (5 * (pair - 1)) % len(ACTIONS)
        action = ACTIONS[index]
        decision = {"policy": "fixed_cycle", "action_index": index, "action_propensity": 1.0,
                    "action_features": features(action, context).tolist()}
    excluded_fens = known_positions(args.personal_archive)
    candidates, prefix = load_candidates(args.archive, excluded_fens)
    initial = json.loads((HERE / "trial_key.json").read_text())["trials"]
    excluded_games = set()
    previously_assigned = [trial for plan in plans for phase in plan["trials"].values() for trial in phase]
    for item in initial + previously_assigned:
        reserve(item, excluded_games, excluded_fens)
    trials = fresh_puzzles(candidates, action, excluded_games, excluded_fens,
                           random.Random(f"{SEED}:positions:{number}"))
    folder = args.ledger / f"block-{number:03d}"
    folder.mkdir()
    protocol = f"cs156-curriculum-{number:03d}"
    plan = {
        "protocol": protocol, "number": number, "pair": pair,
        "arm": arm, "conditional_arm_propensity": arm_probability, "action": asdict(action),
        "seed": SEED, "context": context, "decision": decision, "action_order": [asdict(a) for a in ACTIONS],
        "cue": CUES[action.theme], "archive_prefix_sha256": prefix,
        "practice_timing": CUMULATIVE_REVIEW,
        "slot_seconds": SLOT_SECONDS, "practice_seconds": PRACTICE_SLOTS * SLOT_SECONDS, "trials": trials,
    }
    log_write(folder / "plan.json", plan)
    for phase in ("pre", "post"):
        (folder / f"{phase}.html").write_text(assessment_html(protocol, phase, trials[phase]))
    make_practice_page(folder, protocol, action, trials["practice"])
    if args.participant_output:
        participant_folder = args.participant_output / folder.name
        participant_folder.mkdir(parents=True, exist_ok=True)
        (participant_folder / "start.html").write_bytes((HERE / "practice_start.html").read_bytes())
        for phase in ("pre", "practice", "post"):
            form = f"{phase}.html"
            (participant_folder / form).write_bytes((folder / form).read_bytes())
    print(json.dumps({key: plan[key] for key in ("protocol", "number", "pair", "arm", "action", "practice_seconds")}, indent=2))


def make_practice_page(folder, protocol, action, items):
    page = assessment_html(protocol, "practice", items).replace("After practice chess assessment", "Chess practice")
    before, remaining = page.split('<section id="intro">', 1)
    _, after = remaining.split("</section>", 1)
    page = before + f"""<section id="intro">
<p>{CUES[action.theme]}</p>
<p>Play six positions. Each gets a {action.deadline}-second solve deadline and a 40-second slot including review. The review clock pauses when the tab is hidden and resumes when you return. Continue once the button becomes available.</p>
<button class="control" id="begin">Begin practice</button>
</section>""" + after
    feedback = {
        r["id"]: {
            "line": chess.Board(r["fen"]).variation_san([chess.Move.from_uci(m) for m in r["line"]]),
            "first": r["solution"],
        }
        for r in items
    }
    review_script = (HERE / "practice_review.js").read_text()
    page = page.replace(
        "const trials =",
        f"const solutions = {json.dumps(feedback)};\nconst practiceSlotMs = {SLOT_SECONDS * 1000};\nconst trials =",
    )
    page = page.replace('index = records.length ? records.length : -1;', 'index = records.length;')
    page = page.replace("function ready() {", review_script + "\nfunction ready() {\n  if (continuePracticeReview()) return;")
    page = page.replace("  })[status];", "  })[status];\n  continuePracticeReview();")
    page = page.replace('$("download").onclick =', """window.addEventListener("pagehide", () => {
  if (started !== null) finish("interrupted");
});
$("download").onclick =""")
    (folder / "practice.html").write_text(page)


def score_block(args):
    plan_path = args.block / "plan.json"
    plan = json.loads(plan_path.read_text())
    if any((args.block / filename).exists() for filename in ("score.json", "deviation.json")):
        raise ValueError(f"Curriculum result already recorded in {args.block.name}")
    if args.summary_output and args.summary_output.exists():
        raise ValueError(f"Summary already exists at {args.summary_output}")
    practice_log = json.loads(args.practice.read_text())
    scheduled = len(plan["trials"]["practice"])
    fully_completed = sum(
        r.get("full_slot") is True and not r.get("review_interrupted") and r["status"] != "interrupted"
        and (plan.get("practice_timing") != CUMULATIVE_REVIEW
             or r.get("reviewed_ms") == plan["slot_seconds"] * 1000 - r["elapsed_ms"])
        for r in practice_log["responses"]
    )
    complete = len(practice_log["responses"]) == fully_completed == scheduled
    if complete and args.post is None:
        raise ValueError("Completed practice requires the post-practice assessment")
    scored = {}
    with chess.engine.SimpleEngine.popen_uci(str(args.engine.resolve())) as engine:
        engine.configure({"Threads": 1, "Hash": 64, "UCI_ShowWDL": True})
        logs = {"pre": json.loads(args.pre.read_text()), "practice": practice_log}
        if args.post is not None:
            logs["post"] = json.loads(args.post.read_text())
        for phase, log in logs.items():
            trials = plan["trials"][phase]
            if phase == "practice":
                trials = trials[:len(log["responses"])]
            key = {"protocol": f"{plan['protocol']}-{phase}", "trials": trials}
            scored[phase] = evaluate(engine, key, log, args.nodes)
        engine_name = engine.id["name"]
    assessments = ("pre", "post") if "post" in scored else ("pre",)
    match = {}
    for seconds in DEADLINES:
        match[str(seconds)] = {}
        for phase in assessments:
            rows = [r for r in scored[phase] if r["seconds"] == seconds]
            # Timeout/missed answers receive zero accuracy and quality. Speed
            # uses deadline censoring for responses without an accepted move.
            match[str(seconds)][phase] = {
                "n": len(rows),
                "correct": sum(r["correct"] for r in rows),
                "quality": float(np.mean([r["quality_by_deadline"] for r in rows])),
                "accuracy": float(np.mean([r["correct"] for r in rows])),
                "elapsed_censored_seconds": float(np.mean([
                    r["elapsed_ms"] / 1000 if r["status"] == "move" else seconds for r in rows
                ])),
                "statuses": dict(Counter(r["status"] for r in rows)),
            }
    result = {k: plan[k] for k in ("protocol", "number", "pair", "arm", "action")}
    result.update(status="scored" if complete else "incomplete_practice",
                  practice_slots={"scheduled": scheduled, "logged": len(scored["practice"]),
                                  "fully_completed": fully_completed},
                  slot_seconds=plan["slot_seconds"], scores_by_deadline=match,
                  engine=engine_name, engine_nodes=args.nodes)
    if "post" in scored:
        gains = {s: {k: groups["post"][k] - groups["pre"][k]
                     for k in ("quality", "accuracy", "elapsed_censored_seconds")}
                 for s, groups in match.items()}
        result["gains_by_deadline"] = gains
        result["mean_quality_change"] = float(np.mean([g["quality"] for g in gains.values()]))
    if complete:
        result["reward"] = result["mean_quality_change"]
    private = dict(result, action_features=plan["decision"]["action_features"], scored=scored,
                   plan_sha256=sha256(plan_path.read_bytes()).hexdigest())
    log_write(args.block / ("score.json" if complete else "deviation.json"), private)
    if args.summary_output:
        log_write(args.summary_output, result)
    print(json.dumps(result, indent=2))


def report(ledger):
    plans, observed = earlier_plans(ledger, require_resolved=False)
    paired = {}
    for block in observed:
        paired.setdefault(block["pair"], {})[block["arm"]] = block
    pairs = [part for part in paired.values() if set(part) == {"adaptive", "fixed"}]
    if not pairs:
        print(json.dumps({"planned_blocks": len(plans), "scored_blocks": len(observed),
                          "completed_pairs": 0, "status": "no completed paired evaluation"}, indent=2))
        return
    differences = [p["adaptive"]["reward"] - p["fixed"]["reward"] for p in pairs]
    paired_assignments = []
    for pair in pairs:
        arms = {}
        for arm, block in pair.items():
            plan = plans[block["number"] - 1]
            decision = plan["decision"]
            arms[arm] = {
                "block": block["number"], "action": plan["action"],
                "arm_propensity": plan["conditional_arm_propensity"], "policy": decision["policy"],
                "explored": decision.get("explored", False), "action_propensity": decision["action_propensity"],
                "highest_scored_actions": [plan["action_order"][i] for i in decision.get("best_score_ties", [])],
            }
        paired_assignments.append(arms)
    deadline_vs_fixed = {
        str(s): {
            k: float(np.mean([p["adaptive"]["gains_by_deadline"][str(s)][k] -
                              p["fixed"]["gains_by_deadline"][str(s)][k] for p in pairs]))
            for k in ("quality", "accuracy", "elapsed_censored_seconds")
        }
        for s in DEADLINES
    }
    print(json.dumps({"completed_pairs": len(pairs), "paired_assignments": paired_assignments,
                      "pairwise_quality_gain_difference": differences,
                      "mean_adaptive_minus_fixed_gain": float(np.mean(differences)),
                      "deadline_adaptive_minus_fixed_gain": deadline_vs_fixed,
                      "status": "descriptive single-player paired study"}, indent=2))


def study_status(ledger):
    plans, observed = earlier_plans(ledger, require_resolved=False)
    deviations = {int(file.parent.name.split("-")[-1]) for file in ledger.glob("block-*/deviation.json")}
    scored_numbers = {block["number"] for block in observed}
    rewards = [block for block in observed if block["arm"] == "adaptive"]
    learned_choices = [plan for plan in plans if plan["decision"]["policy"] == "linear_ucb"]
    counts = Counter(block["pair"] for block in observed)
    return {
        "planned_blocks": len(plans),
        "scored_blocks": len(observed),
        "deviations": len(deviations),
        "completed_pairs": sum(count == 2 for count in counts.values()),
        "adaptive_rewards": len(rewards),
        "rewards_required_to_fit": MIN_ADAPTIVE_REWARDS,
        "additional_rewards_required_to_fit": max(0, MIN_ADAPTIVE_REWARDS - len(rewards)),
        "learned_decisions_issued": len(learned_choices),
        "learned_decisions_scored": sum(plan["number"] in scored_numbers for plan in learned_choices),
        "unscored_blocks": [
            plan["number"] for plan in plans if plan["number"] not in scored_numbers | deviations
        ],
        "completed_adaptive_blocks": [
            {"block": block["number"], "reward": block["reward"],
             "policy": plans[block["number"] - 1]["decision"]["policy"]}
            for block in rewards
        ],
    }


def fitted_policy_snapshot(ledger, weakness_map):
    _, history = earlier_plans(ledger, require_resolved=False)
    observed = [block for block in history if block["arm"] == "adaptive"]
    if len(observed) < MIN_ADAPTIVE_REWARDS:
        raise ValueError(f"First fit requires {MIN_ADAPTIVE_REWARDS} completed adaptive rewards")
    context = learner_context(history, historical_risk(weakness_map))
    vectors = np.stack([features(action, context) for action in ACTIONS])
    precision, target, weights, means, bonuses = fit_bandit(observed, vectors)
    return {
        "kind": "unassigned_policy_fit",
        "policy": "linear_ucb",
        "scored_through_block": history[-1]["number"],
        "ridge": RIDGE,
        "uncertainty_weight": EXPLORATION_BONUS,
        "random_draw_probability": EPSILON,
        "rewards": [{"block": block["number"], "reward": block["reward"], "features": block["action_features"]}
                    for block in observed],
        "precision": precision.tolist(), "target": target.tolist(), "coefficients": weights.tolist(),
        "actions": [
            {"action": asdict(action), "features": vector.tolist(), "mean_gain": float(mean),
             "uncertainty_bonus": float(bonus), "score": float(mean + bonus)}
            for action, vector, mean, bonus in zip(ACTIONS, vectors, means, bonuses)
        ],
    }


def main():
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan")
    plan.add_argument("--archive", type=Path, required=True)
    plan.add_argument("--ledger", type=Path, required=True)
    plan.add_argument("--weakness-map", type=Path, default=ROOT / "results" / "weakness_map.csv")
    plan.add_argument("--personal-archive", type=Path, action="append", default=[])
    plan.add_argument("--participant-output", type=Path)
    score = commands.add_parser("score")
    score.add_argument("block", type=Path)
    for phase in ("pre", "practice", "engine"):
        score.add_argument("--" + phase, type=Path, required=True)
    score.add_argument("--post", type=Path)
    score.add_argument("--nodes", type=int, default=250_000)
    score.add_argument("--summary-output", type=Path)
    summary = commands.add_parser("report")
    summary.add_argument("--ledger", type=Path, required=True)
    status = commands.add_parser("status")
    status.add_argument("--ledger", type=Path, required=True)
    fit = commands.add_parser("fit", help="Fit and summarize the policy without assigning a drill")
    fit.add_argument("--ledger", type=Path, required=True)
    fit.add_argument("--weakness-map", type=Path, default=ROOT / "results" / "weakness_map.csv")
    args = parser.parse_args()
    if args.command == "plan":
        plan_block(args)
    elif args.command == "score":
        score_block(args)
    elif args.command == "status":
        print(json.dumps(study_status(args.ledger), indent=2))
    elif args.command == "fit":
        print(json.dumps(fitted_policy_snapshot(args.ledger, args.weakness_map), indent=2))
    else:
        report(args.ledger)


if __name__ == "__main__":
    main()
