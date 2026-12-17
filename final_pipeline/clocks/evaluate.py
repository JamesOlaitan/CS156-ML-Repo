"""Evaluate one-step timing and eventual win-on-time predictions on later games."""
import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from .predict import band, BANDS, data, models, RUN, SEED, PARAMS


def cluster_info(g, values, n=4000):
    """Paired, position-weighted mean. Resample whole games so adjacent moves stay together."""
    d = pd.DataFrame(dict(id=g.game_id.to_numpy(), y=np.asarray(values)))
    by = d.groupby("id").y.agg(["sum","count"]).to_numpy()
    rng = np.random.default_rng(SEED)
    draws = by[rng.integers(len(by), size=(n, len(by)))].sum(1)
    return dict(mean=float(d.y.mean()), ci95=np.quantile(draws[:,0]/draws[:,1],[.025,.975]).tolist())


def time_metrics(part):
    g = part[part.reply_s.notna()]
    res = dict(n=len(g),games=g.game_id.nunique(), actual_median_s=float(g.reply_s.median()))
    for label in ("band", "clock", "board"):
        err = (g[f"{label}_s"]-g.reply_s).abs()
        res[label] = dict(mae=float(err.mean()), median_ae=float(err.median()))
    for label in ("band","clock"):
        diff = (g.board_s-g.reply_s).abs() - (g[f"{label}_s"]-g.reply_s).abs()
        res["board_minus_"+label+"_mae"] = cluster_info(g,diff)
    return res


def flag_metrics(g):
    out = dict(n=len(g),games=g.game_id.nunique(), observed=float(g.flag_win.mean()))
    errors = {}
    for label in ["clock","board"]:
        p = g[label+"_p"]
        errors[label] = (p-g.flag_win)**2
        out[label] = dict(mean_p=float(p.mean()), brier=float(errors[label].mean()))
    out["board_minus_clock_brier"] = cluster_info(g, errors["board"]-errors["clock"])
    return out


def compare_observed(g):
    """Compare recorded choices on overlapping clock/phase/capture strata."""
    r = g[g.reply_s.notna()].copy()
    r["type"] = np.select([r.check.eq(1),r.threat.eq(1)],["check","threat"],"other")
    r["opp_band"] = band(r.opponent_s)
    r["my_band"] = band(r.own_s)
    result = {}
    for label in ("check","threat"):
        sample = r[r.type.isin([label,"other"])]
        cols = ["phase","opp_band","my_band","capture"]
        flat = sample.groupby(cols+["type"]).reply_s.agg(["mean","count"]).unstack().dropna()
        w = flat["count"].min(axis=1)
        result[label] = dict(strata=len(w), weight=int(w.sum()))
        for key in (label,"other"):
            result[label][key] = dict(moves=int(flat["count"][key].sum()),
                mean_s=float(np.average(flat["mean"][key],weights=w)))
    return result


def run():
    bands, clock, board = models()
    frame = data()
    test = frame[frame.split=="test"].copy()
    test["band_s"] = np.minimum(test.opponent_s, [bands[j] for j in band(test.opponent_s)])
    for label, model in (("clock",clock), ("board",board)):
        test[label+"_s"], test[label+"_p"] = model.predict(test)
    test["phase"] = pd.cut(test.move_number, [0,10,25,np.inf],labels=["1-10","11-25","26+"]).astype(str)
    parts = [("all", test), ("last10",test[test.opponent_s<=10]), ("above10",test[test.opponent_s>10])]
    parts += [(k,v) for k,v in test.groupby("phase")]
    report = dict(time_bands=BANDS, train_median_seconds=bands, params=PARAMS,
                  calibration={k:dict(intercept=float(m.calibrator.intercept_[0]),
                                       slope=float(m.calibrator.coef_[0,0]))
                               for k,m in [("clock",clock), ("board",board)]},
                  split_counts={k:dict(games=g.game_id.nunique(), decisions=len(g),
                                      replies=int(g.reply_s.notna().sum())) for k,g in frame.groupby("split")},
                  time={k:time_metrics(g) for k,g in parts}, flag={k:flag_metrics(g) for k,g in parts},
                  matched=compare_observed(test))
    bins = []
    for model in ["clock","board"]:
        for bucket, g in test.groupby(np.minimum(4,(test[model+"_p"]*5).astype(int))):
            bins.append(dict(model=model, left=bucket*.2, n=len(g), games=g.game_id.nunique(),
                             predicted=g[model+"_p"].mean(), observed=g.flag_win.mean()))
    pd.DataFrame(bins).to_csv(RUN/"reliability.csv",index=False)
    test.to_csv(RUN/"predictions.csv.gz",compression={"method":"gzip","mtime":0},index=False)
    (RUN/"metrics.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        run()
