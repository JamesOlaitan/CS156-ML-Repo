"""Small residual policy/value network and a side-to-move view of orthodox chess."""
from pathlib import Path

import chess
import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
RUN = HERE / "results"
EXCLUDED = {"149621891317", "78419397331", "172037106276",
            "189258573984", "189259932020", "189770687526", "187888491336",
            "187561403378", "5884418300", "5227098857", "187559924502", "172363261062"}
SEED = 156


def vocabulary():
    """Maia-2 index order, obtained from python-chess without requiring model assets."""
    moves = []
    for src in chess.SQUARES:
        for attacks in (chess.BB_DIAG_ATTACKS[src][0] | chess.BB_RANK_ATTACKS[src][0] |
                        chess.BB_FILE_ATTACKS[src][0], chess.BB_KNIGHT_ATTACKS[src]):
            moves.extend(chess.Move(src, dst).uci() for dst in chess.scan_reversed(attacks))
    for src in range(48, 56):
        for dst in (src + 8, src + 7, src + 9):
            if dst // 8 == 7:
                moves.extend(chess.Move(src, dst, piece).uci() for piece in (5, 4, 3, 2))
    return tuple(moves)


MOVES = vocabulary()
MOVE_MAP = np.full((6, 64, 64), -1, dtype=np.int32)
for i, uci in enumerate(MOVES):
    move = chess.Move.from_uci(uci)
    MOVE_MAP[move.promotion or 0, move.from_square, move.to_square] = i


def move_id(board, move):
    mask = 0 if board.turn else 56
    return int(MOVE_MAP[move.promotion or 0, move.from_square ^ mask, move.to_square ^ mask])


def encode(board):
    """18 planes x ranks ascending x files ascending. White always moves in this view."""
    us, them = board.occupied_co[board.turn], board.occupied_co[not board.turn]
    bb = (board.pawns, board.knights, board.bishops, board.rooks, board.queens, board.kings)
    sets = [color & pieces for color in (us, them) for pieces in bb] + [chess.BB_ALL]
    rights = board.castling_rights
    corners = (7, 0, 63, 56) if board.turn else (63, 56, 7, 0)
    sets.extend(chess.BB_ALL if rights & (1 << sq) else 0 for sq in corners)
    sets.append(0 if board.ep_square is None else 1 << board.ep_square)
    bits = np.asarray(sets, dtype="<u8").view("u1")
    out = np.unpackbits(bits, bitorder="little").reshape(18, 8, 8)
    return (out if board.turn else out[:, ::-1]).astype("f4", order="C")


def conv(n, k=3, inputs=None):
    return nn.Sequential(nn.Conv2d(inputs or n, n, k, padding=k//2, bias=False),
                         nn.BatchNorm2d(n), nn.ReLU())


class Block(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.branch = nn.Sequential(conv(n), nn.Conv2d(n, n, 3, padding=1, bias=False),
                                    nn.BatchNorm2d(n))

    def forward(self, x):
        return torch.relu(x + self.branch(x))


class Network(nn.Module):
    """Score each origin/destination pair with a learned dot product plus square biases."""
    def __init__(self, width=32, blocks=3):
        super().__init__()
        self.stem = conv(width, inputs=18)
        self.blocks = nn.ModuleList(Block(width) for _ in range(blocks))
        self.policy = nn.Conv2d(width, 18, 1)
        self.action_bias = nn.Parameter(torch.zeros(len(MOVES)))
        p, src, dst = np.where(MOVE_MAP >= 0)
        ids = np.empty(len(MOVES), dtype=np.int64)
        ids[MOVE_MAP[p, src, dst]] = src * 64 + dst
        self.register_buffer("pair", torch.tensor(ids), persistent=False)
        self.value = nn.Sequential(conv(4, 1, width), nn.Flatten(), nn.Linear(256, 32),
                                   nn.ReLU(), nn.Linear(32, 1), nn.Tanh())

    def forward(self, x):
        x = self.stem(x)
        for block in self.blocks:
            x = block(x)
        src, dst, start, end = self.policy(x).flatten(2).split((8, 8, 1, 1), dim=1)
        pair = torch.bmm(src.transpose(1, 2), dst) * 0.35355339 + start.transpose(1, 2) + end
        return pair.flatten(1).index_select(1, self.pair) + self.action_bias, self.value(x).flatten()


def save(model, path, **info):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({"model": {k: v.cpu() for k, v in model.state_dict().items()}, **info}, tmp)
    tmp.replace(path)


def load_model(name, device="cpu"):
    path = RUN / f"{name}.pt" if name in ("A", "B", "init", "supervised", "anchored") else Path(name)
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = Network()
    model.load_state_dict(state["model"])
    return model.to(device).eval()
