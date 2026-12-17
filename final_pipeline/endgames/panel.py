"""Prepare a deterministic, balanced set without consulting any chess player."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import random
import tarfile
import tempfile
from urllib.request import urlopen

import chess
import chess.syzygy

HERE = Path(__file__).resolve().parent
ARCHIVE = "https://files.pythonhosted.org/packages/93/09/7d04d7581ae3bb8b598017941781bceb7959dd1b13e3ebf7b6a2cd843bc9/chess-1.11.2.tar.gz"
CHECKSUM = "a8b43e5678fdb3000695bdaa573117ad683761e5ca38e591c4826eba6d25bb39"
SEED = 156259
PANEL = HERE / "positions.json"
MANIFEST = HERE / "sources.json"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def extract(archive, directory):
    if digest(archive) != CHECKSUM:
        raise ValueError("Unexpected source archive checksum")
    manifest = {"url": ARCHIVE, "sha256": CHECKSUM, "tables": {}}
    with tarfile.open(fileobj=io.BytesIO(archive),mode="r:gz") as source:
        for piece in "PQRBN":
            for suffix in ["rtbw","rtbz"]:
                name = f"K{piece}vK.{suffix}"
                data = source.extractfile("chess-1.11.2/data/syzygy/regular/"+name).read()
                manifest["tables"][name] = {"bytes": len(data), "sha256": digest(data)}
                (directory/name).write_bytes(data)
    return manifest


def spaced(geometry, prior):
    # Normalize to a white pawn, then compare with both left/right orientations.
    # Reject all positions within one king step on every piece, regardless of turn.
    for flip in (0,7):
        for previous in prior:
            if all(chess.square_distance(x^flip,y)<=1 for x,y in zip(geometry,previous)):
                return False
    return True


def sample(tb):
    rng = random.Random(SEED)
    seen, rows = [], []
    for index in range(256):
        attacker = index%2==0
        color = index%4<2
        for _ in range(100000):
            pawn = rng.randrange(8,56)
            own, opp = rng.sample(range(64),2)
            if pawn in (own,opp):
                continue
            board = chess.Board.empty()
            for sq,pc in [(pawn,"P"),(own,"K"),(opp,"k")]:
                board.set_piece_at(sq,chess.Piece.from_symbol(pc))
            board.turn = attacker
            if not board.is_valid() or board.is_game_over() or board.legal_moves.count()<2:
                continue
            if tb.probe_wdl(board)!=(2 if attacker else 0):
                continue
            if not color:
                board = board.mirror()
            scores, dtz, san = {}, {}, {}
            for move in board.legal_moves:
                uci = move.uci()
                san[uci] = board.san(move)
                board.push(move)
                scores[uci] = -tb.probe_wdl(board)
                dtz[uci] = -tb.probe_dtz(board)
                assert scores[uci] in (-2,0,2)
                assert board.halfmove_clock+abs(dtz[uci])<100
                board.pop()
            assert tb.probe_wdl(board)==max(scores.values())==(2 if attacker else 0)
            if len(set(scores.values()))<2 or not spaced((pawn,own,opp),seen):
                continue
            seen.append((pawn,own,opp))
            rows.append(dict(id=index+1, fen=board.fen(), task="win" if attacker else "draw",
                             turn="white" if board.turn else "black", pawn="white" if color else "black",
                             wdl=tb.probe_wdl(board), dtz=tb.probe_dtz(board),
                             san=san, move_wdl=scores, move_dtz=dtz))
            break
        else:
            raise RuntimeError("Could not fill the panel under the spacing rule")
    return rows


def save_or_verify(path,value):
    text = json.dumps(value,indent=1,sort_keys=True)+"\n"
    if path.exists() and path.read_text()!=text:
        raise ValueError(f"{path.name} differs from frozen sample")
    if not path.exists():
        path.write_text(text)


def check_example_lines(items, tb):
    """Verify the annotated follow-ups from the first two boards."""
    for index,moves,outcome in [(0,["e4","Ke7"],0),(1,["Kb7","c8=Q+","Kxc8"],0),
                                (1,["Ka7","c8=Q"],-2)]:
        b=chess.Board(items[index]["fen"])
        mover=b.turn
        for notation in moves:
            b.push_san(notation)
            signed=tb.probe_wdl(b) * (1 if b.turn==mover else -1)
            assert signed==outcome


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",type=Path,help="Use a local copy of the pinned PyPI source instead of downloading")
    opts=parser.parse_args()
    raw=opts.archive.read_bytes() if opts.archive else urlopen(ARCHIVE,timeout=30).read()
    with tempfile.TemporaryDirectory(prefix="chess_tables_") as directory:
        manifest=extract(raw,Path(directory))
        with chess.syzygy.open_tablebase(directory) as tb:
            items=sample(tb)
            check_example_lines(items,tb)
    save_or_verify(PANEL,items)
    manifest.update(seed=SEED,n=len(items),panel_sha256=digest(PANEL.read_bytes()))
    save_or_verify(MANIFEST,manifest)
    print(len(items),"decisions,",sum(len(x["move_wdl"]) for x in items),"legal moves")
    print("Frozen panel SHA-256",manifest["panel_sha256"])
