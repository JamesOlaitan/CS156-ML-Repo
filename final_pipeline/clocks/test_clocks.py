"""Checks on synthetic games. The historical records are separate from these fixtures."""
import chess
import numpy as np
import pandas as pd
import pytest
from final_pipeline.clocks.replay import replay, BOARD
from final_pipeline.clocks.predict import candidate,band
from final_pipeline.clocks.evaluate import cluster_info


def game(moves, player="white", result="1-0", reason="White won on time"):
    pgn = f'[TimeControl "60"]\n[Result "{result}"]\n[Termination "{reason}"]\n\n{moves} {result}'
    return {"url":"https://example.com/1","pgn":pgn,"split":"train","player_side":player}


def test_clocks_no_peek():
    start="1. e4 {[%clk 0:00:59.1]} "
    first=start+"e5 {[%clk 0:00:58.0]} 2. Nf3 {[%clk 0:00:58.0]}"
    second=start+"c5 {[%clk 0:00:54.0]}"
    _,x=replay(game(first))
    _,y=replay(game(second,result="0-1",reason="Black won on time"))
    assert [x[0][k] for k in BOARD]==[y[0][k] for k in BOARD]
    assert x[0]["reply_s"]==2 and y[0]["reply_s"]==6
    assert x[1]["response"]=="flag_before_reply" and x[1]["reply_s"] is None
    assert x[1]["own_s"]==58 and x[1]["opponent_s"]==58
    assert x[0]["flag_win"]==1 and y[0]["flag_win"]==0


def test_black_moves_second():
    moves="1. e4 {[%clk 0:00:59.1]} e5 {[%clk 0:00:56.0]} 2. Nf3 {[%clk 0:00:58.0]}"
    _,x=replay(game(moves,player="black"))
    assert len(x)==1 and x[0]["reply_s"]==1.1
    b=chess.Board()
    b.push_uci("e2e4")
    entry=candidate(b,b.parse_uci("e7e5"),56,59.1)
    assert all(entry[k]==x[0][k] for k in BOARD)
    assert entry["own_pace"]==4 and entry["opp_pace"]==pytest.approx(.9)
    assert x[0]["row_id"]=="1:1"


def test_checkmate_and_resignation():
    moves=("1. f3 {[%clk 0:00:57.1]} e5 {[%clk 0:00:59.0]} "
           "2. g4 {[%clk 0:00:55.0]} Qh4# {[%clk 0:00:58.8]}")
    _,rows=replay(game(moves,player="black",result="0-1",reason="Black won by checkmate"))
    assert rows[-1]["response"]=="checkmate" and rows[-1]["reply_s"] is None
    assert rows[-1]["reply_count"]==0 and rows[-1]["flag_win"]==0
    _,rows=replay(game("1. e4 {[%clk 0:00:59.1]}",reason="White won by resignation"))
    assert rows[-1]["response"]=="resignation" and rows[-1]["reply_s"] is None


def test_forecast_scope_and_bootstrap():
    b=chess.Board()
    with pytest.raises(ValueError):
        candidate(b,chess.Move.from_uci("e2e5"),59,60)
    with pytest.raises(ValueError):
        candidate(b,chess.Move.from_uci("e2e4"),590,600)
    assert list(band([0,2,5,10,10.1,20,40,60]))==[0,0,1,2,3,3,4,5]
    same=pd.DataFrame({"game_id":[1,1,2,2]})
    got=cluster_info(same,np.array([-1,-1,1,1]))
    assert got["mean"]==0 and got["ci95"]==[-1.,1.]


def test_archived_and_hypothetical_scales_match():
    b=chess.Board()
    for m in ("e4","e5","Nf3","Nc6","Bc4","Bc5"):
        b.push_san(m)
    trial=candidate(b,b.parse_san("O-O"),54.7,53.9)
    assert trial["opp_pace"]==float(f"{(60-53.9)/3:.7g}")
    assert trial["lead_s"]==.8


def test_joint_panel_keeps_loss_and_reply_denominators_distinct():
    from final_pipeline.clocks.panel import summarize
    rows=[]
    labels=["engine_A_0","engine_B_400","encoder_primary","decoder_primary"]
    for i,label in enumerate(labels):
        for j,fmt in enumerate(("bullet","bullet","bullet","rapid")):
            rows.append(dict(format=fmt,model=label,row_id=f"gid{j}:10",game_id=j,
                     opponent_s=7,reply_s=None if j==3 or (i==2 and j==0) else i/5,
                     flag_win=None if j==3 else .2,check=0,loss=i/10,mistake=0,match=0))
    means,contrasts=summarize(pd.DataFrame(rows))
    selected=contrasts[(contrasts.model=="encoder_primary")&(contrasts.reference=="engine_B_400")]
    loss=selected[(selected.group=="all_bullet") & (selected.field=="loss")].iloc[0]
    assert loss.n==3 and loss.mean_change==pytest.approx(.1)
    time=selected[(selected.group=="60+0")&(selected.field=="reply_s")].iloc[0]
    assert time.n==2 and time.mean_change==pytest.approx(.2)
    assert not selected[(selected.group=="rapid")&(selected.field=="reply_s")].shape[0]
    assert means[(means.group=="60+0")&(means.model=="encoder_primary")].iloc[0].with_reply_prediction==2
