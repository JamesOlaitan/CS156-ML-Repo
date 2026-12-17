"""Tiny CPU checks with synthetic weights. No checkpoints needed."""
import chess
import torch
import numpy as np

from . import BoardTransformer, policies, decisions, absolute, _VOCAB
from .model import MOVES, DECODER_INDEX
from final_pipeline.engine import encode, move_id


def sample():
    return [chess.Board(), chess.Board("1r2k3/P7/8/8/8/8/7p/4K3 w - - 0 1"),
            chess.Board("1r2k3/P7/8/8/8/8/7p/4K3 b - - 0 1"),
            chess.Board("8/8/4k3/2pP4/8/8/8/4K3 w - c6 0 1"),
            chess.Board("4k3/8/8/8/8/8/8/R3K2R w KQ - 0 1"),
            chess.Board("k7/1Q6/2K5/8/8/8/8/8 b - - 0 1")]


def test_complete_vocabulary():
    assert [_VOCAB["decoder"][j] for j in DECODER_INDEX] == list(MOVES)
    for b in sample():
        for m in b.legal_moves:
            assert absolute(MOVES[move_id(b, m)], b) == m.uci()


def test_joint_probabilities():
    torch.manual_seed(156)
    net = BoardTransformer("decoder").eval()
    x = torch.tensor(np.stack([encode(b) for b in sample()]))
    logp, _ = net(x)
    torch.testing.assert_close(logp.exp().sum(1), torch.ones(len(x)))
    src, dst, suffix = net.policy.components(net.memory(x))
    pair = "a7b8"
    # Compare one capture promotion and one normal move to hand-composed probabilities.
    for name, term in [(pair+"n", suffix[:, 1, 4]), ("e2e4", 0.)]:
        m = chess.Move.from_uci(name)
        expected = src[:, m.from_square] + dst[:, m.from_square, m.to_square] + term
        torch.testing.assert_close(logp[:, _VOCAB["decoder"].index(name)], expected)


def test_api():
    boards = sample()
    for kind in ["encoder", "decoder"]:
        model = BoardTransformer(kind).eval()
        rows = decisions(model, boards)
        single = policies(model, boards, batch=1)
        for r,p,b in zip(rows,single,boards):
            assert set(r["policy"]) == {m.uci() for m in b.legal_moves}
            if p:
                assert abs(sum(r["policy"].values()) - 1) < 1e-6
                assert r["repaired"] == (r["raw_uci"] not in p)
                assert r["uci"] in p and (r["legal_rank"] == 1 or r["repaired"])
                np.testing.assert_allclose(list(r["policy"].values()), list(p.values()), atol=1e-5)
            else:
                assert r["uci"] is None and not r["repaired"]


def test_unrestricted_and_masked_score():
    torch.manual_seed(15)
    for kind in ("encoder","decoder"):
        board=chess.Board()
        m=BoardTransformer(kind).eval()
        legal=torch.tensor([[move_id(board,move) for move in board.legal_moves]+[-1]])
        logits,_=m(torch.tensor(encode(board)).unsqueeze(0))
        cond=m.legal(logits,legal).softmax(1)
        raw=logits.softmax(1)
        active=m.slots[legal[0,:-1]]
        mass=raw[0,active].sum()
        torch.testing.assert_close(cond[0,:-1],raw[0,active]/mass)
        assert cond[0,-1]==0
