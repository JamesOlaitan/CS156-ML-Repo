"""Post hoc diagnostics for the move dependence of historical timing forecasts."""
import json
import chess
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from .predict import data, Model, BOARD, CLOCK, candidate, models
from .replay import RUN
from .evaluate import cluster_info


def counterfactuals(test):
    pairs=pd.read_csv(RUN/"pairs.csv")
    pairs=pairs[(pairs.alternative_loss<=.02+1e-9)&(pairs.alternative_options>0)].copy()
    observed=test.set_index("row_id").loc[pairs.row_id]
    alts=[]
    for r in pairs.itertuples():
        b=chess.Board(r.fen)
        m=b.parse_uci(r.alternative_uci)
        alts.append(candidate(b,m,r.own_s,r.opponent_s))
    alt=pd.DataFrame(alts,index=observed.index)
    assert alt[["own_s","opponent_s","move_number","own_pace","opp_pace","own_white"]].equals(
        observed[["own_s","opponent_s","move_number","own_pace","opp_pace","own_white"]])
    return pairs,observed,alt


def run():
    """All fits use identical training/validation/test games. No model selection."""
    frame=data()
    train, valid, test = (frame[frame.split==k].copy() for k in ("train","validation","test"))
    pairs,observed,alt=counterfactuals(test)
    _,clock,board=models()
    fits={
        "clock":clock,
        "pace":Model(CLOCK+["move_number","own_pace","opp_pace","own_white"],train,valid),
        "material":Model([k for k in BOARD if k not in ("reply_count","check","threat")],train,valid),
        "without_tags":Model([k for k in BOARD if k not in ("check","threat")],train,valid),
        "full":board
    }
    result=dict(columns={},evaluation={},predicted_contrasts={})
    for key,fit in fits.items():
        result["columns"][key]=fit.cols
        test[key+"_s"],test[key+"_p"]=fit.predict(test)
        test[key+"_ae"]=(test[key+"_s"]-test.reply_s).abs()
        test[key+"_bs"]=(test[key+"_p"]-test.flag_win)**2
        left=fit.predict(observed)
        right=fit.predict(alt)
        for j,metric in enumerate(["reply","flag"]):
            pairs[key+"_"+metric]=left[j]-right[j]
            if key in ("clock","pace"):
                np.testing.assert_array_equal(left[j],right[j])
            if key=="full":
                np.testing.assert_allclose(pairs[metric+"_diff"],left[j]-right[j],atol=1e-7)
    for name,subset in [("all",test),("last10",test[test.opponent_s<=10]),
                        ("check",test[test.check==1]),("noncheck",test[test.check==0])]:
        replies=subset[subset.reply_s.notna()]
        info=dict(turns=len(subset),replies=len(replies),games=subset.game_id.nunique())
        for key in fits:
            info[key]=dict(mae=float(replies[key+"_ae"].mean()),
                brier=float(subset[key+"_bs"].mean()),
                full_minus_mae=cluster_info(replies,replies.full_ae-replies[key+"_ae"]),
                full_minus_brier=cluster_info(subset,subset.full_bs-subset[key+"_bs"]))
        result["evaluation"][name]=info
    for kind in ["check","threat"]:
        g=pairs[pairs.kind==kind]
        info=dict(pairs=len(g),games=g.game_id.nunique())
        for key in fits:
            info[key]=dict(reply_s=cluster_info(g,g[key+"_reply"]),flag=cluster_info(g,g[key+"_flag"]))
        result["predicted_contrasts"][kind]=info
    (RUN/"controls.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    for key in fits:
        print(key,result["evaluation"]["all"][key],result["predicted_contrasts"]["check"][key]["reply_s"])


if __name__=="__main__":
    with threadpool_limits(limits=2):
        run()
