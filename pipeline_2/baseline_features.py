"""Build model inputs using only the board and information known before the move."""

from dataclasses import dataclass

import chess
import numpy as np
import pandas as pd


PIECE_VALUE = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3,
               chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}
PIECE_NAMES = tuple(chess.piece_name(piece) for piece in chess.PIECE_TYPES)
CENTER = tuple(chess.parse_square(square) for square in ("d4", "d5", "e4", "e5"))
CONTEXT_NAMES = (
    "is_rapid", "is_black", "log_base_seconds", "log_increment_seconds",
    "log_player_clock", "player_clock_recorded", "player_clock_fraction",
    "log_opponent_clock", "opponent_clock_recorded", "opponent_clock_fraction",
    "log_fullmove",
)
POSITION_NAMES = (
    "in_check", "legal_moves", "legal_captures", "legal_checks", "legal_promotions",
    "double_piece_attacks_own", "double_piece_attacks_opponent",
    "halfmove_clock", "own_kingside_castle", "own_queenside_castle",
    "opponent_kingside_castle", "opponent_queenside_castle", "en_passant_available",
)
SIDE_NAMES = (
    *(f"{name}_count" for name in PIECE_NAMES[:-1]),
    "material", "attacked_nonking_count", "loose_attacked_count",
    "loose_attacked_value", "cheaper_attacker_count", "king_ring_attack_count",
    "center_controlled_count", "doubled_pawn_count", "isolated_pawn_count",
    "pawn_forward_steps",
)
TABULAR_NAMES = (
    *CONTEXT_NAMES, *POSITION_NAMES,
    *(f"{side}_{name}" for side in ("own", "opponent") for name in SIDE_NAMES),
)
PLANE_NAMES = (
    *(f"{side}_{name}" for side in ("own", "opponent") for name in PIECE_NAMES),
    "en_passant_target", "own_kingside_castle", "own_queenside_castle",
    "opponent_kingside_castle", "opponent_queenside_castle",
)


@dataclass
class FeatureArrays:
    tabular: np.ndarray
    planes: np.ndarray
    context: np.ndarray


def clock_context(dataset):
    """Keep a missing-clock indicator alongside each value used by a model."""
    def numbers(column):
        return pd.to_numeric(dataset[column], errors="coerce").to_numpy(dtype=float)

    base = numbers("base_seconds")
    increment = numbers("increment_seconds")
    own_clock = numbers("pre_clock_seconds")
    opp_clock = numbers("opponent_pre_clock_seconds")
    base_for_fraction = np.where(base > 0, base, np.nan)
    return np.column_stack((
        dataset["format"] == "rapid", dataset["player_color"] == "black",
        np.log1p(base), np.log1p(increment),
        np.log1p(own_clock), np.isfinite(own_clock), own_clock / base_for_fraction,
        np.log1p(opp_clock), np.isfinite(opp_clock), opp_clock / base_for_fraction,
        np.log1p(numbers("fullmove_number")),
    )).astype(np.float32)


def canonical_board(fen):
    """Orient both colors to move toward increasing ranks, with own pieces White."""
    board = chess.Board(fen)
    return board if board.turn == chess.WHITE else board.mirror()


def castling_rights(board):
    return (
        int(board.has_kingside_castling_rights(chess.WHITE)),
        int(board.has_queenside_castling_rights(chess.WHITE)),
        int(board.has_kingside_castling_rights(chess.BLACK)),
        int(board.has_queenside_castling_rights(chess.BLACK)),
    )


def board_planes(board):
    """Return an 8×8×17 array with [rank, file, channel] indexing."""
    planes = np.zeros((8, 8, len(PLANE_NAMES)), dtype=np.float32)
    for square, piece in board.piece_map().items():
        channel = piece.piece_type - 1 + (0 if piece.color == chess.WHITE else 6)
        planes[chess.square_rank(square), chess.square_file(square), channel] = 1
    if board.ep_square is not None and board.has_legal_en_passant():
        rank, file = chess.square_rank(board.ep_square), chess.square_file(board.ep_square)
        planes[rank, file, 12] = 1
    planes[:, :, 13:] = castling_rights(board)
    return planes


def side_features(board, color, pieces):
    """Summarize material and pressure from the current arrangement of pieces."""
    counts = [len(board.pieces(piece, color)) for piece in chess.PIECE_TYPES[:-1]]
    material = sum(PIECE_VALUE[piece] * count for piece, count in enumerate(counts, start=1))
    attacked = loose = loose_value = cheaper = 0
    for square, piece in pieces.items():
        if piece.color != color or piece.piece_type == chess.KING:
            continue
        enemy_attackers = board.attackers(not color, square)
        if not enemy_attackers:
            continue
        value = PIECE_VALUE[piece.piece_type]
        attacked += 1
        if not board.attackers(color, square):
            loose += 1
            loose_value += value
        if any(0 < PIECE_VALUE[pieces[source].piece_type] < value for source in enemy_attackers):
            cheaper += 1
    king = board.king(color)
    king_ring = () if king is None else chess.SquareSet(chess.BB_KING_ATTACKS[king])
    king_pressure = sum(bool(board.attackers(not color, square)) for square in king_ring)
    center = sum(bool(board.attackers(color, square)) for square in CENTER)
    pawns = board.pieces(chess.PAWN, color)
    pawn_files = np.bincount([chess.square_file(pawn) for pawn in pawns], minlength=8)
    doubled = sum(max(0, count-1) for count in pawn_files)
    neighboring_pawns = np.pad(pawn_files, 1)[:-2] + np.pad(pawn_files, 1)[2:]
    isolated = sum(pawn_files[neighboring_pawns == 0])
    advancement = sum(chess.square_rank(pawn)-1 if color else 6-chess.square_rank(pawn)
                      for pawn in pawns)
    return (*counts, material, attacked, loose, loose_value, cheaper, king_pressure,
            center, doubled, isolated, advancement)


def board_features(board):
    pieces = board.piece_map()
    legal_moves = list(board.legal_moves)
    double_attacks = []
    for color in (chess.WHITE, chess.BLACK):
        count = 0
        for square, piece in pieces.items():
            if piece.color == color:
                targets = board.attacks(square) & board.occupied_co[not color]
                count += len(targets) >= 2
        double_attacks.append(count)
    return (
        int(board.is_check()), len(legal_moves),
        sum(board.is_capture(move) for move in legal_moves),
        sum(board.gives_check(move) for move in legal_moves),
        sum(move.promotion is not None for move in legal_moves),
        *double_attacks, board.halfmove_clock,
        *castling_rights(board), int(board.has_legal_en_passant()),
        *side_features(board, chess.WHITE, pieces),
        *side_features(board, chess.BLACK, pieces),
    )


def build_features(dataset):
    context = clock_context(dataset)
    spatial = np.empty((len(dataset), 8, 8, len(PLANE_NAMES)), dtype=np.float32)
    summarized_board = np.empty((len(dataset), len(TABULAR_NAMES)-len(CONTEXT_NAMES)),
                                dtype=np.float32)
    for index, fen in enumerate(dataset["fen"]):
        board = canonical_board(fen)
        spatial[index] = board_planes(board)
        summarized_board[index] = board_features(board)
    return FeatureArrays(np.column_stack((context, summarized_board)), spatial, context)


@dataclass
class Standardizer:
    """Fit imputation and scaling on the training scope, then reuse both."""

    medians: np.ndarray
    means: np.ndarray
    scales: np.ndarray
    active: np.ndarray

    @classmethod
    def fit(cls, x):
        medians = np.zeros(x.shape[1], dtype=np.float32)
        observed = np.isfinite(x)
        for column in np.flatnonzero(observed.any(axis=0)):
            medians[column] = np.median(x[observed[:, column], column])
        filled = np.where(observed, x, medians)
        means = filled.mean(axis=0)
        scales = filled.std(axis=0)
        active = scales >= 1e-4
        scales[~active] = 1
        return cls(medians, means, scales, active)

    def transform(self, x):
        filled = np.where(np.isfinite(x), x, self.medians)
        return ((filled - self.means) / self.scales) * self.active
