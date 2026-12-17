"""Recheck illustrative decisions and quantify expected-score saturation."""
import argparse
import json
from pathlib import Path

import chess
import chess.engine
import pandas as pd

from .options import cases, RUN
from .evaluate import cluster_info

# Selected after seeing the table. Illustrations only.
IDS = ("187564465838:60","187567866652:41","187584201078:102","187566293114:73")


def examples(executable):
    frame = pd.read_csv(RUN/"pairs.csv").set_index("row_id")
    checked = {}
    with chess.engine.SimpleEngine.popen_uci(str(executable)) as engine:
        engine.configure({"Threads":1,"Hash":64,"UCI_ShowWDL":True})
        for board, move, row, kind, pool in cases():
            if row.name not in IDS:
                continue
            detail = frame.loc[row.name].to_dict()
            other = board.parse_uci(detail["alternative_uci"])
            for label, roots in (("unrestricted",None), ("played",[move]), ("alternative",[other])):
                result = engine.analyse(board,chess.engine.Limit(nodes=250_000),
                                        root_moves=roots,game=object())
                wdl = result["wdl"].pov(board.turn)
                detail[label+"_deep"] = dict(expected=wdl.expectation(), nodes=result["nodes"],
                    score=str(result["score"].pov(board.turn)), line=board.variation_san(result["pv"][:6]))
            checked[row.name] = detail
    kept = frame[(frame.kind=="check") & (frame.alternative_loss<=.02+1e-9)
                 & (frame.alternative_options>0)]
    balanced = kept[kept.reference.between(.2,.8)]
    output = {"moderate_positions":dict(n=len(balanced),all_checks=len(kept),
                  games=balanced.game_id.nunique(), late=int((balanced.opponent_s<=10).sum()),
                  reply_diff=cluster_info(balanced,balanced.reply_diff),
                  flag_diff=cluster_info(balanced,balanced.flag_diff),
                  score_diff=cluster_info(balanced,balanced.score_diff)), "examples":checked}
    assert set(checked)==set(IDS)
    (RUN/"examples.json").write_text(json.dumps(output,indent=2,allow_nan=False)+"\n")
    print(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--engine",type=Path,required=True)
    examples(p.parse_args().engine)
