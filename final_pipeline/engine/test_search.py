import random
import chess
import numpy as np
import torch

from .network import Network, encode, move_id
from .search import Trees, library, position, search, policies


def check_position(board):
    b = position(board)
    moves = np.empty(256, np.int32)
    children = np.empty((256, 70), np.int8)
    x = np.empty((18, 8, 8), np.float32)
    n = library().inspect(b.ctypes.data, moves.ctypes.data, x.ctypes.data, children.ctypes.data)
    legal = {move_id(board, m):m for m in board.legal_moves}
    assert np.array_equal(x, encode(board))
    assert n == len(legal) and set(moves[:n]) == set(legal), board.fen()
    for i, a in enumerate(moves[:n]):
        board.push(legal[a])
        assert np.array_equal(position(board), children[i]), board.fen()
        board.pop()


def test_moves(n=300):
    rng = random.Random(156)
    b = chess.Board()
    for _ in range(n):
        check_position(b)
        if b.is_game_over():
            b = chess.Board()
        else:
            b.push(rng.choice(list(b.legal_moves)))
    for fen in ["r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "5k2/P7/8/8/8/8/1p6/R3K3 b - - 0 1",
                "4k3/8/8/3Pp3/8/8/8/4K3 w - e6 0 2", "4k3/8/8/4KPpr/8/8/8/8 w - g6 0 2"]:
        check_position(chess.Board(fen))


def test_search():
    torch.manual_seed(2)
    torch.set_num_threads(1)
    net = Network().eval()
    b = chess.Board()
    b.push_uci("e2e4")
    mate = chess.Board("7k/5Q2/6K1/8/8/8/8/8 w - - 0 1")
    roots = [b, mate]
    t = Trees(roots)
    results = t.results(net, sims=400, depth=5)
    for r, p in zip(results, policies(net, roots)):
        assert sum(r.visits.values()) == 400
        assert r.priors.keys() == p.keys()
        assert max(abs(r.priors[k]-p[k]) for k in p) < 0.00001
        assert r.max_depth <= 5
    assert results[1].q["f7g7"] == 1
    for i, r in enumerate(results):
        m = chess.Move.from_uci(max(r.visits, key=r.visits.get))
        t.advance(i, move_id(roots[i], m))
        roots[i].push(m)
    r, last = t.results(net, sims=101)
    assert r.reused > 0 and sum(r.visits.values()) == 101+r.reused
    assert last.value == -1 and not last.visits
    b = chess.Board()
    for m in ["g1f3","g8f6","f3g1","f6g8"]*2:
        b.push_uci(m)
    r = search(net, [b], sims=12)[0]
    assert r.value == 0 and not r.visits


if __name__ == "__main__":
    test_moves(3000)
    test_search()
    print("Passed 3,004 position checks and search invariants")
