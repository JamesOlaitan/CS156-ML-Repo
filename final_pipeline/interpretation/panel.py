"""Build label-independent game splits and geometry-only candidate labels."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import chess
import numpy as np

from ..engine import encode
from ..engine.selfplay import fresh_ids
from ..engine.supervise import rows

HERE = Path(__file__).resolve().parent
OUT = HERE/"results"
TACTICS = HERE.parent/"practice"/"transfer.json"
LABELS = ("knight","attacked","sole","opens","check","fork","shelter","breaks","checking_line")
TITLES = ("Knight moves","Origin attacked","Sole defender","Line opens","Check",
          "Fork","Pawn cover","King-zone pawn captured","Line opens with check")
SLIDERS = (chess.BISHOP, chess.ROOK, chess.QUEEN)


def digest(x):
    return hashlib.sha256(f"concepts:156:{x}".encode()).hexdigest()


def describe(board, move):
    """Use attacks in the geometric chess sense. Pins can prevent a legal capture."""
    us, them = board.turn, not board.turn
    a, b = move.from_square, move.to_square
    king = board.king(them)
    attackers = board.attackers(them, a)
    guarded = [s for s in board.attacks(a) if board.color_at(s)==us and
               board.piece_type_at(s)!=chess.KING and board.is_attacked_by(them,s)
               and len(board.attackers(us,s))==1]
    adjacent = chess.SquareSet(chess.BB_KING_ATTACKS[king])
    cover = [s for s in adjacent if board.piece_at(s)==chess.Piece(chess.PAWN,them)]
    after = board.copy(stack=False)
    after.push(move)
    attacked = [s for s in after.attacks(b) if after.color_at(s)==them and
                after.piece_type_at(s)!=chess.PAWN]
    opened = []
    for src in chess.scan_forward(after.occupied_co[us]):
        if src == b or after.piece_type_at(src) not in SLIDERS:
            continue
        for target in after.attacks(src):
            if (after.color_at(target)==them and
                chess.between(src,target)&chess.BB_SQUARES[a] and
                target not in board.attacks(src)):
                opened.append([src,target])
    check = after.is_check()
    return dict(zip(LABELS,map(int,(
        board.piece_type_at(a)==chess.KNIGHT, bool(attackers), bool(guarded),
        bool(opened), check, len(attacked)>=2, len(cover)>=2, b in cover,
        bool(opened) and check))))


def build():
    OUT.mkdir(parents=True,exist_ok=True)
    tactical = []
    for row in json.loads(TACTICS.read_text()):
        if row["split"] not in ("train","validation"):
            continue
        tactical.append(dict(game=row["source_game"], row_id=row["id"], split=row["split"],
                             fen=row["fen"], uci=row["solution"], source=row["theme"]))
    personal = []
    for split in ("train","validation"):
        prior = None if split=="train" else set(fresh_ids(split))
        by_game = defaultdict(list)
        for i,row in enumerate(rows(split)):
            if prior is None or i in prior:
                by_game[row["game_id"]].append(row)
        for game, group in by_game.items():
            r = min(group,key=lambda r:digest(r["row_id"]))
            personal.append(dict(game=game, row_id=r["row_id"], split=split,
                                 fen=r["fen"], uci=r["move_uci"], source=r["format"]))
    for name, data in [("tactics",tactical),("personal",personal)]:
        assert len({r["game"] for r in data})==len(data)
        for r in data:
            board = chess.Board(r["fen"])
            r.update(describe(board,board.parse_uci(r["uci"])))
        for split in ("train","validation"):
            group = [r for r in data if r["split"]==split]
            print(name,split,len(group),{k:sum(r[k] for r in group) for k in LABELS})
        (OUT/f"{name}.json").write_text(json.dumps(data,indent=1))


class Panel:
    """Every example has one board, one candidate and a different source game."""
    def __init__(self,name):
        self.name = name
        records = json.loads((OUT/f"{name}.json").read_text())
        self.rows = sorted(records,key=lambda r:(r["split"]!="train",digest(r["row_id"])))
        self.n = sum(r["split"]=="train" for r in records)
        self.boards = [chess.Board(r["fen"]) for r in self.rows]
        self.x = np.stack([encode(b) for b in self.boards])
        self.y = np.asarray([[r[k] for k in LABELS] for r in self.rows],np.float64)
        self.moves = [b.parse_uci(r["uci"]) for b,r in zip(self.boards,self.rows)]
        self.a = np.asarray([m.from_square ^ (0 if b.turn else 56)
                             for b,m in zip(self.boards,self.moves)])
        self.b = np.asarray([m.to_square ^ (0 if b.turn else 56)
                             for b,m in zip(self.boards,self.moves)])
        self.coords = np.hstack([np.eye(8)[k] for k in (self.a//8,self.a%8,self.b//8,self.b%8)]
                               + [np.eye(6)[[m.promotion or 0 for m in self.moves]]])

    def features(self, x):
        """Features supplied to the same probe at each depth, including raw planes."""
        z = x.reshape(len(x),-1,64)
        idx = np.arange(len(x))
        return np.hstack([z[idx,:,self.a],z[idx,:,self.b],z.mean(2),self.coords])


if __name__=="__main__":
    build()
