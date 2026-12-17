"""Draw three verified examples of the weakness map's chessboard conditions."""

import chess
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle

from coach_analysis import TACTICS, knight_fork_moves, tactical_flags
from paper_figures import INK, OUT, PENCIL, PIECES, PINE, RUST, canvas, label


LOOSE = "k7/8/7b/8/5N2/8/8/1K6 w - - 0 1"
PIN = "k7/4r3/8/8/8/8/4N3/4K3 w - - 0 1"
FORK = "k7/8/8/8/7n/8/3R4/6K1 w - - 0 1"
THREAT_SQUARE = "#efd2c4"
MOVE_SQUARE = "#c9dfd7"
BOARD_SIZE = 134
BOARD_BOTTOM = 53


def verified_boards():
    boards = {flag: chess.Board(fen) for flag, fen in (
        ("loose_piece", LOOSE), ("absolute_pin", PIN), ("knight_fork", FORK),
    )}
    for name, board in boards.items():
        assert board.is_valid() and board.turn == chess.WHITE
        flags = tactical_flags(board.fen())
        assert {flag for flag in TACTICS if flags[flag]} == {name}

    loose = boards["loose_piece"].copy()
    assert list(loose.attackers(chess.BLACK, chess.F4)) == [chess.H6]
    assert not loose.attackers(chess.WHITE, chess.F4)
    loose.push_san("Ka1")
    assert loose.parse_san("Bxf4").uci() == "h6f4"

    pin = boards["absolute_pin"]
    proposed = chess.Move.from_uci("e2c3")
    assert pin.is_pseudo_legal(proposed) and proposed not in pin.legal_moves
    assert pin.is_pinned(chess.WHITE, chess.E2)

    fork = boards["knight_fork"].copy()
    assert knight_fork_moves(fork) == ("h4f3",)
    fork.turn = chess.BLACK
    assert fork.parse_san("Nf3+").uci() == "h4f3"
    fork.push_san("Nf3+")
    assert fork.is_check() and chess.D2 in fork.attacks(chess.F3)
    return boards


def draw_board(ax, board, left, highlights):
    cell = BOARD_SIZE / 8
    centers = {}
    for square in chess.SQUARES:
        file, rank = chess.square_file(square), chess.square_rank(square)
        name = chess.square_name(square)
        x, y = left + file * cell, BOARD_BOTTOM + rank * cell
        fill = "#f1eee7" if (file + rank) % 2 else "#daddd4"
        ax.add_patch(Rectangle((x, y), cell, cell, facecolor=highlights.get(name, fill),
                               edgecolor="#82867e", linewidth=.26, zorder=1))
        cx, cy = centers[name] = (x + cell / 2, y + cell / 2)
        if piece := board.piece_at(square):
            glyph = chess.UNICODE_PIECE_SYMBOLS[piece.symbol().lower()]
            outline = [patheffects.withStroke(linewidth=1.0, foreground=INK)] if piece.color else []
            ax.text(cx, cy, glyph, fontproperties=PIECES, fontsize=15.5,
                    color="#fffef8" if piece.color else INK, ha="center", va="center",
                    zorder=5, path_effects=outline)
    ax.add_patch(Rectangle((left, BOARD_BOTTOM), BOARD_SIZE, BOARD_SIZE, fill=False,
                           edgecolor=INK, linewidth=.8, zorder=2))
    for i, file in enumerate(chess.FILE_NAMES):
        label(ax, left + (i + .5) * cell, BOARD_BOTTOM - 7, file, size=8.2, align="center")
        label(ax, left - 7, BOARD_BOTTOM + (i + .5) * cell, str(i + 1), size=8.2,
              align="center")
    return centers


def arrow(ax, centers, origin, target, color, *, dashed=False, shrink_a=8, shrink_b=8):
    style = (0, (3.2, 2.0)) if dashed else "-"
    ax.add_patch(FancyArrowPatch(centers[origin], centers[target], arrowstyle="-|>",
                                 mutation_scale=10, linewidth=1.45, linestyle=style,
                                 shrinkA=shrink_a, shrinkB=shrink_b, color=color, zorder=4))


def plot_examples():
    boards = verified_boards()
    figure, ax = canvas(490 / 72, 214 / 72, (490, 214))
    panels = (
        ("A.  Attacked loose piece", "loose_piece", 14,
         {"h6": MOVE_SQUARE, "f4": THREAT_SQUARE},
         "Black's bishop on h6 can take\nthe knight on f4 if White moves\nits king to a1."),
        ("B.  Absolute pin to king", "absolute_pin", 178,
         {"e7": MOVE_SQUARE, "e2": THREAT_SQUARE, "e1": THREAT_SQUARE},
         "The rook on e7 pins the knight.\nMoving the knight to c3 would\nexpose the king on e1."),
        ("C.  Hypothetical fork", "knight_fork", 342,
         {"h4": MOVE_SQUARE, "f3": MOVE_SQUARE, "g1": THREAT_SQUARE, "d2": THREAT_SQUARE},
         "If Black could move its knight\nfrom h4 to f3, it would threaten\nthe king on g1 and rook on d2."),
    )
    for title, flag, left, squares, description in panels:
        label(ax, left, 201, title, size=9.8, weight="bold")
        centers = draw_board(ax, boards[flag], left, squares)
        label(ax, left, 22.5, description, size=8.4)
        if flag == "loose_piece":
            arrow(ax, centers, "h6", "f4", RUST)
        elif flag == "absolute_pin":
            arrow(ax, centers, "e7", "e2", RUST)
            arrow(ax, centers, "e2", "e1", RUST, dashed=True, shrink_a=5, shrink_b=5)
            arrow(ax, centers, "e2", "c3", PENCIL, dashed=True, shrink_b=5)
            x, y = centers["c3"]
            ax.plot([x-3, x+3], [y-3, y+3], color=PENCIL, linewidth=1.1, zorder=6)
            ax.plot([x-3, x+3], [y+3, y-3], color=PENCIL, linewidth=1.1, zorder=6)
        else:
            arrow(ax, centers, "h4", "f3", PINE, shrink_b=3.5)
            arrow(ax, centers, "f3", "g1", RUST, dashed=True, shrink_a=3.2)
            arrow(ax, centers, "f3", "d2", RUST, dashed=True, shrink_a=3.2)
            ax.add_patch(Circle(centers["f3"], 2.3, edgecolor=PINE, facecolor="#f9f9f6",
                                linewidth=1.2, zorder=5))
    return figure


def main():
    figure = plot_examples()
    figure.savefig(OUT / "tactical_examples.pdf")
    figure.savefig(OUT / "tactical_examples.png", dpi=250)
    plt.close(figure)


if __name__ == "__main__":
    main()
