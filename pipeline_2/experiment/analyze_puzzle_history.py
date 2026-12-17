"""Compare recorded Chess.com puzzle times across the web and mobile displays."""
from pathlib import Path
import json

import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
MATCH_KEYS = ["date", "puzzle_rating", "correct_moves", "required_moves"]


def seconds(display):
    """Convert a mobile mm:ss display to integer seconds."""
    minutes, remaining = display.split(":")
    if not minutes.isdigit() or len(remaining) != 2 or not remaining.isdigit() or int(remaining) >= 60:
        raise ValueError(f"Invalid mobile time: {display}")
    return 60 * int(minutes) + int(remaining)


def load_attempts(raw=RAW):
    web = pd.read_csv(raw / "recent_puzzles_web.csv", dtype={"puzzle_id": str})
    mobile = pd.read_csv(raw / "recent_puzzles_mobile.csv")
    mobile["target_seconds"] = mobile.target_display.map(seconds)
    mobile["mobile_my_seconds"] = mobile.my_time_display.map(seconds)
    for frame in (web, mobile):
        if not (frame.correct_moves.between(0, frame.required_moves).all()
                and frame.required_moves.gt(0).all()):
            raise ValueError("Invalid puzzle move counts")
    if not (web.my_seconds.gt(0).all() and web.average_seconds.gt(0).all()
            and mobile.target_seconds.gt(0).all()):
        raise ValueError("Elapsed and reference times must be positive")
    aligned = mobile.merge(web, on=MATCH_KEYS, how="left", validate="one_to_one")
    if not aligned.mobile_my_seconds.eq(aligned.my_seconds).all():
        raise ValueError("Mobile-to-web puzzle times failed reconciliation")
    web["solved"] = web.correct_moves.eq(web.required_moves)
    web["relative_time"] = web.my_seconds / web.average_seconds
    return web, aligned


def success_count(group):
    return {"attempts": len(group), "solved": int(group.solved.sum())}


def summarize(attempts, aligned):
    quicker = attempts.relative_time.le(1)
    longest = attempts.loc[attempts.my_seconds.idxmax()]
    without_longest = attempts.drop(index=longest.name)
    return {
        "first_date": attempts.date.min(), "last_date": attempts.date.max(),
        "display_dates": attempts.date.nunique(),
        "rating_range": [int(attempts.puzzle_rating.min()), int(attempts.puzzle_rating.max())],
        "overall": success_count(attempts),
        "at_or_below_average": success_count(attempts.loc[quicker]),
        "above_average": success_count(attempts.loc[~quicker]),
        "above_average_without_longest": success_count(without_longest.loc[without_longest.relative_time.gt(1)]),
        "median_seconds_solved": float(attempts.loc[attempts.solved, "my_seconds"].median()),
        "median_seconds_missed": float(attempts.loc[~attempts.solved, "my_seconds"].median()),
        "longest_seconds": int(longest.my_seconds),
        "longest_solved": bool(longest.solved),
        "mobile_rows_matched": len(aligned),
        "mobile_target_differs_from_average": int(aligned.target_seconds.ne(aligned.average_seconds).sum()),
    }


def plot_attempts(attempts, path):
    fig, ax = plt.subplots(figsize=(8.4, 3.2))
    for solved, label, color, marker in (
        (True, "Full solve", "#255b52", "o"), (False, "Missed or partial", "#9c492d", "x")
    ):
        group = attempts.loc[attempts.solved.eq(solved)]
        ax.scatter(group.relative_time, group.required_moves, label=label, color=color,
                   marker=marker, linewidths=1.6, s=38, zorder=4)
    ax.axvline(1, color="#586666", ls="--", lw=1.1)
    ax.set(xscale="log", xlim=(.065, 17), ylim=(.55,7.45), yticks=range(1,8),
           xlabel="My elapsed time ÷ web average (log scale)", ylabel="Required moves")
    ticks = [.1, .25, .5, 1, 2, 5, 10]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FixedFormatter([f"{tick:g}×" for tick in ticks]))
    longest = attempts.loc[attempts.my_seconds.idxmax()]
    ax.annotate("19m 14s", (longest.relative_time, longest.required_moves),
                xytext=(-11, 12), textcoords="offset points", ha="right", color="#6d4338", fontsize=9)
    ax.grid(axis="y", alpha=.17)
    ax.spines[["top","right"]].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, 1.18), frameon=False, ncol=2)
    fig.subplots_adjust(left=.11, right=.98, bottom=.21, top=.84)
    fig.savefig(path, dpi=210)
    plt.close(fig)


if __name__ == "__main__":
    attempts, aligned = load_attempts()
    result = summarize(attempts, aligned)
    (ROOT / "results" / "recent_puzzles_summary.json").write_text(json.dumps(result, indent=2) + "\n")
    plot_attempts(attempts, ROOT / "figures" / "recent_puzzle_timing.png")
    print(json.dumps(result, indent=2))
