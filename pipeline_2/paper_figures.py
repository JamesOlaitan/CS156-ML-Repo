"""Draw the paper's labeled boards and exact input representations."""
from pathlib import Path
import json

import chess
import matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle
import numpy as np
import pandas as pd

from baseline_features import board_features, POSITION_NAMES, SIDE_NAMES

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "figures"
INK = "#252a29"
PENCIL = "#686b64"
PINE = "#256159"
RUST = "#9a452c"
PALE = "#f8f7f1"
HAND_FILE = Path("/System/Library/Fonts/Supplemental/Bradley Hand Bold.ttf")
HAND = FontProperties(fname=HAND_FILE) if HAND_FILE.exists() else FontProperties(style="italic")
PIECES = FontProperties(family="DejaVu Sans")


def canvas(width, height, bounds):
    fig, ax = plt.subplots(figsize=(width, height), layout=None)
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    ax.set(xlim=(0, bounds[0]), ylim=(0, bounds[1]), aspect="equal")
    ax.axis("off")
    return fig, ax


def label(ax, x, y, value, *, color=INK, size=12, hand=False, align="left", weight="normal"):
    ax.text(x, y, value, fontsize=size, fontproperties=HAND if hand else None,
            ha=align, va="center", color=color, weight=weight, zorder=12, linespacing=1.24)


def pencil(ax, start, stop, *, color=PENCIL, arrow=False, dashed=False):
    patch = FancyArrowPatch(start, stop, arrowstyle="-|>" if arrow else "-", color=color, lw=1.25,
                            linestyle="--" if dashed else "-", mutation_scale=11, zorder=10)
    ax.add_patch(patch)


def chessboard(ax, board, left, bottom, size, *, highlights=None, files="abcdefgh", ranks=range(1, 9)):
    """Plot an exact White-view board, or a labeled crop from it."""
    files, ranks = tuple(files), tuple(ranks)
    cell = size / len(files)
    centers = {}
    highlights = highlights or {}
    for row, rank in enumerate(ranks):
        for col, file in enumerate(files):
            name = f"{file}{rank}"
            square = chess.parse_square(name)
            x, y = left + col * cell, bottom + row * cell
            fill = ("#efeee7" if chess.SquareSet(chess.BB_LIGHT_SQUARES) & chess.SquareSet([square])
                    else "#d9dcd3")
            ax.add_patch(Rectangle((x, y), cell, cell, facecolor=highlights.get(name, fill),
                                   edgecolor="#85877f", linewidth=.32, zorder=1))
            cx, cy = x + cell / 2, y + cell / 2
            centers[name] = (cx, cy)
            piece = board.piece_at(square)
            if piece:
                glyph = chess.UNICODE_PIECE_SYMBOLS[piece.symbol().lower()]
                outline = [patheffects.withStroke(linewidth=1.3, foreground=INK)] if piece.color else []
                ax.text(cx, cy, glyph, fontproperties=PIECES, fontsize=34 * cell, color="#fffef8" if piece.color else INK,
                        ha="center", va="center", path_effects=outline, zorder=3)
    ax.add_patch(Rectangle((left, bottom), size, cell * len(ranks), fill=False, ec=INK, lw=.95, zorder=4))
    for i, file in enumerate(files):
        label(ax, left + (i + .5) * cell, bottom - .13, file, size=11, align="center")
    for i, rank in enumerate(ranks):
        label(ax, left - .12, bottom + (i + .5) * cell, str(rank), size=11, align="center")
    return centers


def move_arrow(ax, board_centers, origin, target, *, color, dashed=False):
    start, end = board_centers[origin], board_centers[target]
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=14, lw=2.2,
                                 shrinkA=12, shrinkB=12, linestyle="--" if dashed else "-",
                                 color=color, alpha=.95, zorder=7))


def opening_board(before):
    fig, ax = canvas(10.2, 3.9, (10.2, 3.9))
    after = before.copy()
    after.push_uci("e2f3")
    left = chessboard(ax, before, .28, .38, 2.94, highlights={"e2": "#c5ddd3", "f3": "#c5ddd3", "c4": "#f0d0bf"})
    right = chessboard(ax, after, 5.55, .38, 2.94, highlights={"f3": "#c5ddd3", "e5": "#f0d0bf", "c4": "#f0d0bf"})
    move_arrow(ax, left, "e2", "f3", color=PINE)
    move_arrow(ax, left, "e2", "c4", color=RUST, dashed=True)
    move_arrow(ax, right, "e5", "c4", color=RUST)
    label(ax, .28, 3.67, "Just before my move", hand=True, size=17)
    label(ax, 5.55, 3.67, "Right after my move", hand=True, size=17)
    label(ax, 3.47, 2.49, "e2 to f3\nMy bishop takes\nBlack's bishop", color=PINE, size=13)
    label(ax, 3.47, 1.10, "e2 to c4\nPawn it used\nto protect", color=RUST, size=13)
    label(ax, 8.72, 1.82, "e5 to c4\nBlack can take\nmy pawn", color=RUST, size=12.5)
    return fig


def plane_sheet(ax, origin, occupied, *, hatch=False, mark=None):
    base = np.asarray(origin)
    across, depth = np.array((.25, .11)), np.array((-.171, .119))
    point = lambda x, y: base + x * across + y * depth
    border = [point(0, 0), point(8, 0), point(8, 8), point(0, 8)]
    front = np.array(border[:2])
    ax.add_patch(Polygon([*front, *(front[::-1] - (0, .11))], facecolor="#e6e5db",
                         hatch="////" if hatch else None, ec=PENCIL, lw=.55, zorder=2))
    ax.add_patch(Polygon(border, facecolor=PALE, ec=INK, lw=1.3, zorder=3))
    for n in range(1, 8):
        ax.plot(*np.array([point(n, 0), point(n, 8)]).T, color="#b2b2a9", lw=.44, zorder=4)
        ax.plot(*np.array([point(0, n), point(8, n)]).T, color="#b2b2a9", lw=.44, zorder=4)
    for square in occupied:
        col, row = chess.square_file(square), chess.square_rank(square)
        ax.add_patch(Polygon([point(col, row), point(col+1, row), point(col+1, row+1),
                             point(col, row+1)], color="#d1ddd3", ec=PINE, lw=.55, zorder=5))
        label(ax, *point(col + .5, row + .5), "1", size=10, align="center", color=PINE, weight="bold")
    return point(chess.square_file(mark) + .5, chess.square_rank(mark) + .5) if mark is not None else None


def input_sketch(before, row):
    fig, ax = canvas(11.9, 4.9, (11.9, 4.9))
    chessboard(ax, before, .29, .73, 2.96, highlights={"e2": "#cadfd5", "f3": "#cadfd5"})
    label(ax, .29, 4.05, "Board before move 11", hand=True, size=17)
    label(ax, .38, .22, "Same board in both models", size=12)
    pencil(ax, (3.32, 2.37), (4.00, 2.37), arrow=True)
    pencil(ax, (3.56, 2.37), (3.56, .96))
    pencil(ax, (3.56, .96), (7.05, .96), arrow=True)
    label(ax, 4.13, 3.61, "One row of numbers", hand=True, size=17)
    card = Rectangle((4.03, 1.69), 2.93, 1.59, facecolor=PALE, ec=INK, lw=1.2, zorder=2)
    card.set_sketch_params(scale=.6, length=35, randomness=1.5)
    ax.add_patch(card)
    sample = [("Seconds on my clock", f"{row.pre_clock_seconds:.0f}"),
              ("Legal moves", str(before.legal_moves.count())),
              ("Attacked squares\nnext to my king", str(board_features(before)[len(POSITION_NAMES)+SIDE_NAMES.index("king_ring_attack_count")]))]
    for i, (name, value) in enumerate(sample):
        y = 2.97 - .47 * i
        label(ax, 4.15, y, name, size=12)
        label(ax, 6.77, y, value, size=13, align="right", weight="bold")
    label(ax, 7.28, 4.64, "Stack of square maps", hand=True, size=18)
    pencil(ax, (8.57, .64), (8.57, 2.56), dashed=True)
    pencil(ax, (10.57, 1.52), (10.57, 3.45), dashed=True)
    lower = plane_sheet(ax, (8.57, .64), before.pieces(chess.BISHOP, chess.BLACK), hatch=True, mark=chess.F3)
    upper = plane_sheet(ax, (8.57, 2.56), before.pieces(chess.BISHOP, chess.WHITE), hatch=True, mark=chess.E2)
    pencil(ax, upper + (.12, .03), (10.78, 3.69))
    pencil(ax, lower + (.12, -.03), (10.78, 1.25))
    label(ax, 10.70, 3.88, "My bishops", hand=True, color=PINE, size=14)
    label(ax, 10.78, 3.62, "e2 = 1", color=PINE, size=12)
    label(ax, 10.63, 1.03, "Their bishops", hand=True, color=PINE, size=13)
    label(ax, 10.79, .76, "f3 = 1", color=PINE, size=12)
    label(ax, 9.14, .22, "2 of 17 maps shown", size=12)
    return fig


def attacker_geometry(before):
    fig, ax = canvas(10.2, 2.62, (10.2, 2.62))
    centers = chessboard(ax, before, .38, .28, 2.00, highlights={"g2": "#f0d0bf"},
                         files="efgh", ranks=range(1, 5))
    move_arrow(ax, centers, "f3", "g2", color=RUST, dashed=True)
    label(ax, 2.64, 1.79, "Black bishop f3", hand=True, size=15)
    label(ax, 2.64, 1.12, "attacks g2", hand=True, size=15, color=RUST)
    label(ax, 2.64, .43, "White king: g1", size=11)
    pencil(ax, (5.02, 1.31), (6.18, 1.31), arrow=True)
    label(ax, 6.45, 1.88, "One input in the table", hand=True, size=16)
    ax.add_patch(Rectangle((6.41, .62), 3.47, .84, facecolor=PALE, ec=INK, lw=1.15))
    label(ax, 6.58, 1.03, "Attacked squares next to White's king", size=10.8)
    label(ax, 9.66, 1.03, "1", size=14, align="right", weight="bold")
    return fig


def maia_inputs(before):
    fig, ax = canvas(12.6, 3.38, (12.6, 3.38))
    chessboard(ax, before, .35, .88, 1.73)
    label(ax, .23, .40, "18 square maps", hand=True, size=13.5)
    label(ax, .23, .13, "+ two prior ratings", size=12)
    pencil(ax, (2.24, 1.72), (3.02, 1.72), arrow=True)
    for i in range(8):
        ax.add_patch(Rectangle((3.15, .88 + .237 * i), 1.17, .16, facecolor="#d1ddd3",
                               ec=PINE, lw=.55))
    label(ax, 3.02, 3.08, "Maia reads the board", hand=True, size=14)
    label(ax, 3.05, .42, "8 vectors", size=12)
    label(ax, 3.05, .15, "1,024 entries each", size=12)
    pencil(ax, (4.50, 1.72), (6.61, 1.72), arrow=True)
    label(ax, 5.56, 2.37, "Normalize each,\nthen average", size=12, align="center")
    ax.add_patch(Rectangle((6.66, 1.55), 1.52, .34, facecolor="#e4ebe3", ec=PINE, lw=.7))
    label(ax, 7.42, 1.74, "…", size=16, align="center", color=PINE)
    label(ax, 6.66, .60, "Normalize again", hand=True, size=13.5)
    label(ax, 6.54, .26, "1 vector of 1,024 entries", size=12)
    label(ax, 7.13, 3.08, "Clocks and turn number", size=12, align="center")
    pencil(ax, (8.54, 3.09), (8.91, 3.09), dashed=True)
    pencil(ax, (8.91, 3.09), (8.91, 2.48), dashed=True, arrow=True)
    pencil(ax, (8.26, 1.72), (8.91, 1.72))
    pencil(ax, (8.91, 1.72), (8.91, 2.47))
    pencil(ax, (8.91, 1.72), (8.91, .92))
    pencil(ax, (8.91, 2.47), (9.55, 2.47), arrow=True)
    pencil(ax, (8.91, .92), (9.55, .92), arrow=True)
    for y, title, detail in ((2.48, "Mistake risk", "One probability"),
                             (.91, "Likely moves", "Adjust legal move scores")):
        ax.add_patch(Rectangle((9.57, y-.54), 2.89, 1.08, facecolor=PALE, ec=INK, lw=1))
        label(ax, 9.72, y+.18, title, hand=True, size=14, color=PINE)
        label(ax, 9.72, y-.19, detail, size=12)
    return fig


def main():
    case = json.loads((ROOT / "results/cases.json").read_text())[0]
    board = chess.Board(case["fen"])
    row = pd.read_csv(ROOT / "data/processed/positions.csv.gz").set_index("row_id").loc[case["row_id"]]
    figures = {
        "opening_move_labeled": opening_board(board), "inputs_exploded": input_sketch(board, row),
        "attacker_geometry": attacker_geometry(board), "maia_inputs": maia_inputs(board),
    }
    for name, fig in figures.items():
        fig.savefig(OUT / f"{name}.pdf")
        fig.savefig(OUT / f"{name}.png", dpi=180)
        plt.close(fig)


if __name__ == "__main__":
    main()
