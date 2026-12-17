"""Turn pre-move board features and held-out predictions into coach diagnostics."""
from __future__ import annotations

import argparse
from pathlib import Path

import chess
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
PALETTE = {"bullet": "#296258", "rapid": "#ac5237"}
TACTICS = {
    "loose_piece": "Attacked loose piece",
    "absolute_pin": "Piece pinned to king",
    "knight_fork": "Checking knight fork available",
    "in_check": "King already in check",
}


def knight_fork_moves(board):
    """Legal opponent knight moves that give check and attack a rook or queen."""
    if board.is_check():
        return ()
    opponent_view = board.copy(stack=False)
    opponent_view.turn = not board.turn
    # A pass is hypothetical; any en-passant right belongs to the original mover.
    opponent_view.ep_square = None
    if not opponent_view.is_valid():
        return ()
    king_square = board.king(board.turn)
    player_heavies = board.pieces(chess.ROOK, board.turn) | board.pieces(chess.QUEEN, board.turn)
    forks = []
    for move in list(opponent_view.legal_moves):
        if opponent_view.piece_type_at(move.from_square) != chess.KNIGHT:
            continue
        opponent_view.push(move)
        attacked = opponent_view.attacks(move.to_square)
        if king_square in attacked and attacked & player_heavies:
            forks.append(move.uci())
        opponent_view.pop()
    return tuple(forks)


def tactical_flags(fen):
    board = chess.Board(fen)
    mover = board.turn
    loose = []
    for piece in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN):
        for square in board.pieces(piece, mover):
            if board.attackers(not mover, square) and not board.attackers(mover, square):
                loose.append(chess.square_name(square))
    pins = [
        chess.square_name(square)
        for piece in (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)
        for square in board.pieces(piece, mover)
        if board.is_pinned(mover, square)
    ]
    forks = knight_fork_moves(board)
    return {
        "loose_piece": bool(loose), "absolute_pin": bool(pins), "knight_fork": bool(forks),
        "in_check": board.is_check(), "loose_squares": " ".join(loose),
        "pinned_squares": " ".join(pins), "fork_moves_if_pass": " ".join(forks),
    }


def by_game(group, indicator, outcome):
    active = group.loc[group[indicator]]
    return (active.groupby("game_id", sort=True)[outcome].agg(["sum", "count"])
            .reindex(sorted(group.game_id.unique()), fill_value=0).to_numpy())


def bootstrap_rates(summary, draws):
    counts = summary[draws].sum(axis=1)
    return np.divide(counts[:, 0], counts[:, 1], out=np.full(len(counts), np.nan),
                     where=counts[:, 1] > 0)


def weakness_summary(frame, seed=156, repeats=4000):
    """Keep game clusters and the real format-specific number of test games."""
    heldout = frame.loc[frame.split.eq("test")].copy()
    heldout["all_positions"] = True
    rng = np.random.default_rng(seed)
    groups = {fmt: heldout.loc[heldout.format.eq(fmt)] for fmt in PALETTE}
    draws = {fmt: rng.integers(0, data.game_id.nunique(), (repeats, data.game_id.nunique()))
             for fmt, data in groups.items()}
    rows, gaps = [], []
    for motif in ("all_positions", *TACTICS):
        rate_samples = {}
        for fmt, group in groups.items():
            active = group.loc[group[motif]]
            stats = by_game(group, motif, "substantial_mistake")
            rate_samples[fmt] = bootstrap_rates(stats, draws[fmt])
            enough = len(active) >= 30 and active.game_id.nunique() >= 10
            low, high = np.nanquantile(rate_samples[fmt], (0.025, 0.975)) if enough else (np.nan, np.nan)
            rows.append({"motif": motif, "format": fmt, "positions": len(active),
                         "games": active.game_id.nunique(), "mistakes": int(active.substantial_mistake.sum()),
                         "observed_rate": active.substantial_mistake.mean(), "rate_low": low, "rate_high": high,
                         "mean_risk": active.risk.mean() if "risk" in active else np.nan,
                         "sufficient_support": enough})
        bullet, rapid = rows[-2:]
        valid = bullet["sufficient_support"] and rapid["sufficient_support"]
        gap = rate_samples["bullet"] - rate_samples["rapid"]
        low, high = np.nanquantile(gap, (0.025,0.975)) if valid else (np.nan,np.nan)
        gaps.append({"motif": motif, "bullet_minus_rapid": bullet["observed_rate"] - rapid["observed_rate"],
                     "gap_low": low, "gap_high": high, "sufficient_support": valid})
    return pd.DataFrame(rows), pd.DataFrame(gaps)


def plot_map(summary, gaps, path):
    labels = {"all_positions": "All evaluated turns", **TACTICS}
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.7, 4.4), gridspec_kw={"width_ratios":[1.27,1]})
    motifs = list(labels)
    for i, (fmt, color) in enumerate(PALETTE.items()):
        group = summary.loc[summary.format.eq(fmt)].set_index("motif").loc[motifs]
        positions = np.arange(len(labels)) + (-.17 if i == 0 else .17)
        supported = group.sufficient_support.to_numpy()
        left.hlines(positions[supported], 100*group.rate_low[supported], 100*group.rate_high[supported],
                    color=color, lw=1.5, alpha=.8)
        left.scatter(100*group.observed_rate[supported], positions[supported], s=35,
                     color=color, label=fmt.title(), zorder=3)
        left.scatter(100*group.observed_rate[~supported], positions[~supported], s=29,
                     marker="x", color=color, alpha=.62, zorder=3)
        if group.mean_risk.notna().any():
            left.scatter(100*group.mean_risk, positions, s=27, marker="D", facecolors="none",
                         edgecolors=color, zorder=3)
        for y, n in zip(positions, group.positions):
            left.text(1.005, y, str(n), color=color, transform=left.get_yaxis_transform(), size=8,
                      va="center")
    for row, item in enumerate(gaps.itertuples(index=False)):
        if item.sufficient_support:
            right.hlines(row, 100*item.gap_low, 100*item.gap_high, color="#334449", lw=1.5)
            right.scatter(100*item.bullet_minus_rapid, row, s=34, color="#334449", zorder=3)
        else:
            right.text(0, row, "limited support", color="#666666", va="center", ha="center",
                       bbox={"facecolor":"white","edgecolor":"none","pad":1.5}, size=8)
    right.axvline(0, color="#7b8784", lw=1, ls="--", zorder=0)
    left.legend(loc="lower center", bbox_to_anchor=(.5, 1.01), ncol=2, frameon=False)
    left.text(1.005, 1.015, "Turns", transform=left.transAxes, size=8, color="#666666")
    left.set(yticks=range(len(labels)), yticklabels=list(labels.values()), xlabel="Substantial mistakes (%)")
    right.set(yticks=range(len(labels)), yticklabels=[], xlabel="Bullet minus Rapid (percentage points)")
    for axis in (left, right):
        axis.set_ylim(len(labels) -.55, -.45)
        axis.grid(axis="x", alpha=.16)
        axis.spines[["top","right","left"]].set_visible(False)
        axis.tick_params(axis="y", length=0)
    fig.subplots_adjust(left=.255, right=.98, wspace=.22, top=.865, bottom=.17)
    fig.savefig(path, dpi=210, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/processed/positions.csv.gz")
    parser.add_argument("--risk", type=Path, help="CSV with exactly one row_id, risk per held-out position")
    args = parser.parse_args()
    frame = pd.read_csv(args.data, dtype={"game_id":str, "row_id":str})
    flags = pd.DataFrame([tactical_flags(fen) for fen in frame.fen])
    frame["in_check"] = frame.in_check.astype(bool)
    if not frame.in_check.eq(flags.in_check).all():
        raise ValueError("Replayed check flag disagrees with archive label input")
    frame = pd.concat((frame, flags.drop(columns="in_check")), axis=1)
    if args.risk:
        risk = pd.read_csv(args.risk, dtype={"row_id":str})[["row_id","risk"]]
        if set(risk.row_id) != set(frame.loc[frame.split.eq("test"), "row_id"]):
            raise ValueError("Risk predictions must cover the exact test population")
        frame = frame.merge(risk, on="row_id", how="left", validate="one_to_one")
    summary, gaps = weakness_summary(frame)
    keep = ["row_id", "game_id", "split", "format", *TACTICS,
            "loose_squares", "pinned_squares", "fork_moves_if_pass"]
    frame[keep].to_csv(ROOT / "results/tactical_flags.csv.gz", index=False)
    summary.to_csv(ROOT / "results/weakness_map.csv", index=False)
    gaps.to_csv(ROOT / "results/weakness_gaps.csv", index=False)
    plot_map(summary, gaps, ROOT / "figures/weakness_map.png")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
