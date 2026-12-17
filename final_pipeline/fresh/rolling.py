"""Exploratory expanding-window sensitivity check, separate from the fixed primary split."""
import numpy as np
import pandas as pd
import torch

from .ingest import HERE
from .update import NewGames, update
from ..ghost.history import TABLE, key
from ..ghost.fit import predictions
from ..ghost.player import Ghost, FORMATS, restore
from ..ghost.choices import pairs


def run():
    data = NewGames()
    original = Ghost()
    old_keys = set(pd.read_csv(TABLE,usecols=["fen"]).fen.map(key))
    forecasts,log = [],[]
    for fmt in FORMATS:
        group = data.rows[data.rows["format"].eq(fmt)].sort_values(["end_time","ply"]).copy()
        group["pos_key"] = group.fen.map(key)
        games = list(group.game_id.unique())
        for step in (2,3,4):
            left,right = len(games)*step//5,len(games)*(step+1)//5
            boundary = 3*left//4
            train = group[group.game_id.isin(games[:boundary])]
            valid = group[group.game_id.isin(games[boundary:left])]
            test = group[group.game_id.isin(games[left:right])]
            assert train.game_end_utc.max()<valid.game_start_utc.min()
            assert valid.game_end_utc.max()<test.game_start_utc.min()
            earlier = old_keys|set(train.pos_key)
            tr = train[~train.pos_key.isin(old_keys)].index.to_numpy()
            va = valid[~valid.pos_key.isin(earlier)].index.to_numpy()
            held = test.assign(novel=~test.pos_key.isin(earlier|set(valid.pos_key)))
            state,_,info = update(data,fmt,tr,va)
            candidate = Ghost().model
            restore(candidate,state)
            label = f"{20*step}–{20*(step+1)}%"
            log.append({"format":fmt,"window":label,"train_games":boundary,"validation_games":left-boundary,
                        "test_games":right-left,"test_turns":len(test),**info})
            for name,model in [("original",original.model),("updated",candidate)]:
                pred = predictions(data,model,fmt,held.index.to_numpy())
                frame = held[["row_id","game_id","format","novel"]].join(pred.drop(columns="choice"))
                forecasts.append(frame.assign(window=label,model=name))
    df = pd.concat(forecasts,ignore_index=True)
    assert not df.duplicated(["row_id","model"]).any()
    df.to_csv(HERE/"rolling_forecasts.csv.gz",index=False)
    pd.DataFrame(log).to_csv(HERE/"rolling_folds.csv",index=False)
    out = []
    for scope,rows in [("sampled",df),("novel",df[df.novel])]:
        pooled = pd.concat([rows,rows.assign(window="pooled")])
        out.append(pairs(pooled,["format","window"],["top1","top3","nll"]).assign(scope=scope))
    result = pd.concat(out,ignore_index=True)
    result.to_csv(HERE/"rolling_paired.csv",index=False)
    print(result[(result.window=="pooled")&(result.scope=="sampled")].to_string(index=False))


if __name__=="__main__":
    torch.set_num_threads(1)
    run()
