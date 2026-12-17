"""Draw the attack and protection messages entering c4 on the Rapid case board."""

import json
from pathlib import Path

import chess
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from graph_model import ATTACK, PROTECT, encode_pieces
from paper_figures import INK, PALE, PINE, RUST, canvas, chessboard, label, move_arrow, pencil


ROOT = Path(__file__).resolve().parent


def node(ax, left, y, square, piece, color):
    ax.add_patch(Rectangle((left, y-.40), 2.02, .80, facecolor=PALE, ec=color, lw=1.25))
    label(ax, left+.14, y+.14, square, size=16, hand=True, color=color)
    label(ax, left+.14, y-.16, piece, size=14)


def main():
    case = json.loads((ROOT / "results" / "cases.json").read_text())[0]
    board = chess.Board(case["fen"])
    _, edges, squares = encode_pieces(board)
    pawn, knight, bishop = map(squares.index, (chess.C4, chess.E5, chess.E2))
    assert board.turn == chess.WHITE and board.piece_at(chess.C4) == chess.Piece(chess.PAWN, chess.WHITE)
    assert board.piece_at(chess.E5) == chess.Piece(chess.KNIGHT, chess.BLACK)
    assert board.piece_at(chess.E2) == chess.Piece(chess.BISHOP, chess.WHITE)
    assert edges[pawn, knight] == ATTACK and edges[pawn, bishop] == PROTECT
    assert (edges[pawn] != 0).sum() == 2

    fig, ax = canvas(10.8, 4.30, (10.8, 4.30))
    left = chessboard(ax, board, .32, .48, 3.12,
                      highlights={"c4": "#efdcca", "e2": "#cadfd5", "e5": "#f0d0bf"})
    move_arrow(ax, left, "e2", "c4", color=PINE)
    move_arrow(ax, left, "e5", "c4", color=RUST)
    label(ax, .32, 3.94, "Rapid board before move 11", hand=True, size=18)
    pencil(ax, (3.69, 2.06), (4.68, 2.06), arrow=True)
    label(ax, 4.95, 3.94, "What reaches the pawn's node?", hand=True, size=18)
    node(ax, 4.95, 2.94, "e5", "Black knight", RUST)
    node(ax, 4.95, 1.18, "e2", "White bishop", PINE)
    node(ax, 8.48, 2.06, "c4", "White pawn", INK)
    pencil(ax, (7.00, 2.93), (8.47, 2.25), color=RUST, arrow=True)
    pencil(ax, (7.00, 1.19), (8.47, 1.86), color=PINE, arrow=True)
    label(ax, 7.66, 2.94, "attacks", color=RUST, size=15, hand=True, align="center")
    label(ax, 7.66, 1.17, "protects", color=PINE, size=15, hand=True, align="center")
    label(ax, 4.95, .30, "The two link types use different weights.", size=14)

    output = ROOT / "figures" / "graph_rapid_messages"
    fig.savefig(output.with_suffix(".pdf"))
    fig.savefig(output.with_suffix(".png"), dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
