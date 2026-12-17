"""Checks for the fixed panels, label rules and root interventions."""
import json
import chess
import numpy as np
import torch

from final_pipeline.engine import Network
from final_pipeline.engine.trace import FEN
from final_pipeline.interpretation.panel import describe, LABELS, OUT
from final_pipeline.interpretation.probes import gram_center, auc
from final_pipeline.interpretation.intervene import predict
from final_pipeline.interpretation.agreement import comparison


def test_geometry():
    b = chess.Board(FEN)
    assert describe(b,b.parse_uci("e2f3"))["sole"]==1
    assert describe(b,b.parse_uci("g2f3"))["sole"]==0
    assert describe(b,b.parse_uci("e2f3"))["knight"]==0


def test_whole_game_separation():
    for name in ["tactics","personal"]:
        records = json.loads((OUT/f"{name}.json").read_text())
        assert len(set(r["game"] for r in records))==len(records)
        assert {r["split"] for r in records}=={"train","validation"}


def test_triplets():
    triplets = json.loads((OUT/"triplets.json").read_text())
    assert len({r["game"] for r in triplets})==len(triplets)
    for item in triplets:
        before = chess.Board(item["parent"])
        pieces = []
        for key in ("positive","negative","control"):
            after = before.copy()
            move = before.parse_uci(item[key]["setup"])
            pieces.append(move.from_square)
            assert not before.is_capture(move) and not before.is_castling(move)
            after.push(move)
            assert after.fen()==item[key]["fen"]
            labels = describe(after,after.parse_uci(item["candidate"]))
            assert labels[item["theme"]]==int(key!="negative")
        assert len(set(pieces))==1


def test_metrics():
    g=gram_center(np.random.default_rng(1).normal(size=(64,5,8,8)))
    assert np.isclose((g*g).sum(),1)
    y=np.array([[1,1,1],[0,0,0]])
    scores=np.array([[1.,0.,0.],[0.,0.,1.]])
    assert np.allclose(auc(y,scores),[1,.5,0])


def test_auroc_difference_uses_same_examples():
    y=np.array([0,1]*10)
    assert np.allclose(comparison(y,[1-y,y]),[1.,1.,1.])
    shared=np.arange(len(y))
    assert np.allclose(comparison(y,[shared,shared]),[0.,0.,0.])
    assert comparison(np.ones_like(y),[shared,shared])==(None,None,None)
    assert comparison(y[:4],[1-y[:4],y[:4]])==(1.,None,None)


def test_intervention_root_only():
    torch.set_num_threads(1)
    torch.manual_seed(3)
    model=Network().eval()
    rows=[dict(theme="sole",fen=FEN,candidate="e2f3")]
    vector = np.zeros((len(LABELS),64))
    vector[:,0]=1.
    center = np.ones(64)
    start=predict(model,rows,sims=64)
    removed=predict(model,rows,"remove",(vector,center),sims=64)
    noise=predict(model,rows,"random",(vector,center),sims=64)
    assert abs(removed[0]["norm"]-noise[0]["norm"])<1e-6
    assert start==predict(model,rows,sims=64)
    assert start[0]["margin"]!=removed[0]["margin"]
