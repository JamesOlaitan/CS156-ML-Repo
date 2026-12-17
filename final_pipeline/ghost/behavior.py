"""Measure observable tendencies using identical legal opportunities for every player."""
from collections import Counter, defaultdict
import gzip
import io
import json

import chess
import chess.pgn
import numpy as np
import pandas as pd
import torch

from .choices import MODELS, interval
from .fit import Historic
from .history import RAW, RESERVED, HERE
from .player import FORMATS, Ghost
from .study import personal_probs, side_index

VALUE = [0,1,3,3,5,9,0]


def attackers(board,side):
    king = board.king(not side)
    ring = chess.BB_KING_ATTACKS[king] | chess.BB_SQUARES[king]
    return sum(bool(board.attacks_mask(sq)&ring)
               for sq in chess.scan_forward(board.occupied_co[side] & ~board.kings))


def marks(board):
    us = board.turn
    before = attackers(board,us)
    result = {}
    for move in board.legal_moves:
        cap = board.is_capture(move)
        old = board.attacks_mask(move.from_square)
        after = board.copy(stack=False)
        after.push(move)
        check = after.is_check()
        hits = after.attacks_mask(move.to_square) & ~old & after.occupied_co[not us]
        value = VALUE[after.piece_type_at(move.to_square)]
        threat = not check and any(VALUE[after.piece_type_at(s)]>value for s in chess.scan_forward(hits))
        buildup = not cap and not check and attackers(after,us)>before
        protects = [sq for sq in chess.scan_forward(old & board.occupied_co[us] & ~board.kings)
                    if board.is_attacked_by(not us,sq) and len(board.attackers(us,sq))==1]
        exposed = False
        if protects and not board.is_castling(move):
            exposed = any(reply.to_square in protects and not after.is_attacked_by(us,reply.to_square)
                          for reply in after.generate_legal_captures())
        result[move.uci()] = dict(check=check,threat=threat,buildup=buildup,exposed=exposed)
    return result


def historical_lines():
    """Use all available opening plies, even though the move head trains from move six."""
    signatures = defaultdict(Counter)
    played, future = [], {}
    for raw in map(json.loads,gzip.open(RAW,"rt")):
        gid = raw["url"].rsplit("/",1)[-1]
        if gid in RESERVED or raw["split"]=="validation":
            continue
        side = raw["player_side"]=="white"
        game = chess.pgn.read_game(io.StringIO(raw["pgn"]))
        board = game.board()
        moves = []
        checks = []
        fmt = raw["time_class"]
        for move in game.mainline_moves():
            if board.turn==side:
                moves.append(move.uci())
                key = (fmt,side,len(moves))
                if len(moves)<=5:
                    if raw["split"]=="train":
                        signatures[key][tuple(moves)]+=1
                    else:
                        played.append((gid,key,tuple(moves)))
                checks.append((board.ply(),board.gives_check(move)))
            board.push(move)
            if raw["split"]=="train" and len(moves)==5:
                break
        if raw["split"]=="test":
            for i,(ply,_) in enumerate(checks[:-2]):
                future[f"{gid}:{ply}"] = any(check for _,check in checks[i+1:i+3])
    repeated = []
    for gid,k,moves in played:
        count = signatures[k][moves]
        repeated.append(dict(game_id=gid,format=k[0],white=k[1],own_moves=k[2],seen=count>0,
                             earlier_games=sum(signatures[k].values()),matches=count))
    table = pd.DataFrame(repeated)
    table.to_csv(HERE/"opening_reuse_rows.csv",index=False)
    table.groupby(["format","own_moves"]).agg(n=("game_id","size"),seen=("seen","sum"),
        proportion=("seen","mean"),median_prior_matches=("matches","median")).reset_index().to_csv(
        HERE/"opening_reuse.csv",index=False)
    return future


def assess(models=MODELS):
    data = Historic()
    baseline = Ghost()
    future = historical_lines()
    outcomes = []
    for fmt in FORMATS:
        data.use_norm(baseline.metadata[fmt])
        ids = data.ids[fmt,"test"]
        rows = data.rows.loc[ids]
        values = {}
        for name in models:
            model = None if name=="generic" else Ghost(name).model
            values[name] = personal_probs(data,fmt,ids,model).numpy()
        for j,r in enumerate(rows.itertuples()):
            board = chess.Board(r.fen)
            choices = marks(board)
            for feature in ("check","threat","buildup","exposed"):
                positive = [code for code,opts in choices.items() if opts[feature]]
                if len(positive) in (0,len(choices)):
                    continue
                actions = [side_index(m,not board.turn) for m in positive]
                observed = int(r.move_uci in positive)
                common = dict(row_id=r.row_id,game_id=r.game_id,format=fmt,feature=feature,
                              observed=observed,uniform=len(positive)/len(choices),move=r.fullmove_number,
                              base=r.base_seconds,increment=r.increment_seconds,own=r.pre_clock_seconds,
                              opp=r.opponent_pre_clock_seconds,soon=future.get(r.row_id),
                              seconds=r.thinking_time_seconds)
                for name,probs in values.items():
                    outcomes.append(dict(common,model=name,probability=probs[j,actions].sum().item(),
                                         chosen=int(int(probs[j].argmax()) in actions)))
    turns = pd.DataFrame(outcomes)
    all_rows = [turns.assign(condition="all")]
    bullet = turns[turns["format"].eq("bullet") & turns.base.eq(60) & turns.increment.eq(0)]
    for cond,mask in [("opponent_10s_or_less", bullet.opp<=10),("opponent_above_10s",bullet.opp>10),
                      ("trailing", bullet.own<bullet.opp),("ahead_or_level", bullet.own>=bullet.opp)]:
        all_rows.append(bullet[mask].assign(condition=cond))
    for cond,mask in [("early",turns.move<=15),("middle",turns.move.between(16,25)),("late",turns.move>25),
                      ("before_recorded_check",turns.soon.eq(True)),("no_check_next_two",turns.soon.eq(False))]:
        all_rows.append(turns[mask].assign(condition=cond))
    rapid = turns[turns["format"].eq("rapid") & turns.own.gt(60)]
    all_rows.append(rapid[rapid.seconds.le(2)].assign(condition="at_most_2s"))
    all_rows.append(rapid[rapid.seconds.gt(2)].assign(condition="more_than_2s"))
    summary = []
    for (fmt,feature,cond,name),g in pd.concat(all_rows).groupby(["format","feature","condition","model"]):
        summary.append(dict(format=fmt,feature=feature,condition=cond,model=name,
                            observed=g.observed.mean(),uniform=g.uniform.mean(),probability=g.probability.mean(),
                            chosen=g.chosen.mean(),**interval(g.game_id,g.probability-g.observed,2000)))
    pd.DataFrame(summary).to_csv(HERE/"behavior.csv",index=False)
    turns.to_csv(HERE/"behavior_rows.csv.gz",index=False)


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline",action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    assess(("generic","original") if args.baseline else MODELS)
