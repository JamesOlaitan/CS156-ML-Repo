"""Offline checks using the frozen labels and trained player files."""
import csv
import json
from collections import Counter
from itertools import combinations

import chess
import torch
from final_pipeline.endgames.panel import HERE,PANEL,MANIFEST,digest
from final_pipeline.endgames.summarize import ORDER


def test_panel():
    rows=json.loads(PANEL.read_text())
    assert digest(PANEL.read_bytes())==json.loads(MANIFEST.read_text())["panel_sha256"]
    assert Counter((r["turn"],r["task"]) for r in rows)=={
        (side,task):64 for side in ("white","black") for task in ("win","draw")}
    positions=[]
    for r in rows:
        board=chess.Board(r["fen"])
        assert board.is_valid() and not board.is_game_over() and len(board.piece_map())==3
        assert {m.uci() for m in board.legal_moves}==set(r["move_wdl"])
        assert set(r["move_wdl"].values())==({0,2} if r["task"]=="win" else {-2,0})
        if board.pieces(chess.PAWN,False):
            board=board.mirror()
        positions.append((board.king(True),board.king(False),next(iter(board.pieces(chess.PAWN,True)))))
    for a,b in combinations(positions,2):
        for flip in (0,7):
            assert max(chess.square_distance(x^flip,y) for x,y in zip(a,b))>1


def test_frozen_choices():
    rows=json.loads(PANEL.read_text())
    boards=[chess.Board(r["fen"]) for r in rows]
    with (HERE/"choices.csv").open() as f:
        choices=list(csv.DictReader(f))
    counts=Counter()
    for choice in choices:
        player=choice["player"]+(choice["budget"] if choice["budget"]!="0" else "")
        index=int(choice["id"])-1
        assert boards[index].parse_san(choice["san"]).uci()==choice["move"]
        label=rows[index]
        assert int(choice["retained"])==(label["move_wdl"][choice["move"]]==label["wdl"])
        counts[index,player]+=1
    assert counts=={(i,p):1 for i in range(256) for p in ORDER if p!="uniform"}


def test_model_identity():
    # Training writes an additional metadata field in the convenient short filename.
    torch.set_num_threads(1)
    hashes=json.loads((HERE/"run.json").read_text())["weights_sha256"]
    root=HERE.parent/"engine/results"
    for name in ("A","B","anchored"):
        archive=root/name/"r024.pt"
        path=root/(name+".pt")
        assert digest(path.read_bytes())==hashes[name]
        a,b=(torch.load(p,map_location="cpu",weights_only=True) for p in (archive,path))
        assert b["round"]==24 and a["history"]==b["history"]
        assert a["model"].keys()==b["model"].keys()
        assert all(torch.equal(t,b["model"][key]) for key,t in a["model"].items())
    for name in ("encoder","decoder"):
        path=HERE.parent/"transformers/results/primary"/(name+".pt")
        assert digest(path.read_bytes())==hashes[name]
    assert digest((root/"supervised.pt").read_bytes())==hashes["supervised"]
