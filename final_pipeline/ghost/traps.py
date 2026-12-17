"""Separate indirect solutions from the smaller set where an immediate tactic loses points."""
import json

import chess
import chess.engine
import pandas as pd

from ..practice.prepare import classify
from .costs import THEMES
from .evaluate import comparative, PRIMARY
from .player import HERE
from .prepare import EVAL, read_trials
from .referee import Referee, NODES


def run():
    records = []
    with Referee() as sf:
        for item in read_trials(EVAL):
            if item["split"]!="test" or item["theme"] not in THEMES or item["direct"]:
                continue
            board = chess.Board(item["fen"])
            direct = [m for m in list(board.legal_moves) if classify(board,m,item["theme"])]
            if not direct:
                continue
            # Stockfish chooses its preferred immediate tactic under the geometric definition.
            info = sf.engine.analyse(board,chess.engine.Limit(nodes=NODES),root_moves=direct,game=object())
            candidate = info["pv"][0].uci()
            mark = sf.score(item["fen"],candidate)
            line = sf.inspect(item["fen"],candidate)[candidate]["line"]
            # Require agreement on the indirect best move and loss under both searches.
            loss = min(mark["loss"],mark["reference"]-info["wdl"].pov(board.turn).expectation())
            trap = loss>=.10-1e-9 and item["solution"]==mark["sf_move"]
            records.append({"id":item["id"],"theme":item["theme"],"trap":trap,
                           "candidate":candidate,"line":" ".join(line[:6]),"lower_loss":loss,
                           "immediate_options":" ".join(m.uci() for m in direct),**mark})
    table = pd.DataFrame(records)
    table.to_csv(HERE/"traps.csv",index=False)
    scores = pd.read_csv(HERE/"transfer_rows.csv.gz",dtype={"id":str})
    joined = scores.merge(table[table.trap][["id","immediate_options"]],on="id",validate="m:1")
    joined["takes_bait"] = [m in codes.split() for m,codes in zip(joined.move,joined.immediate_options)]
    out = []
    for fmt,g in joined.groupby("format"):
        for theme in [*g.theme.unique(),"all_taught"]:
            block = g if theme=="all_taught" else g[g.theme.eq(theme)]
            for model in PRIMARY:
                out.append({"theme":theme,"format":fmt,**comparative(block,model),
                            "takes_bait":int(block[block.model.eq(model)].takes_bait.sum())})
    pd.DataFrame(out).to_csv(HERE/"trap_scores.csv",index=False)


if __name__=="__main__":
    run()
