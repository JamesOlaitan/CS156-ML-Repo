"""Aggregate a completed study after the Rapid ghost's ranks are frozen. No response rows are exported."""
import argparse
from contextlib import contextmanager
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory

import chess
import chess.engine
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from .server import DB, PROTOCOL, PHASES, TESTS, LESSONS, LIMIT, STUDY

HERE = Path(__file__).resolve().parent
GHOST = HERE.parent/"ghost"
STOCKFISH = HERE.parents[1]/"pipeline_2"/".cache"/"stockfish"/"stockfish-macos-universal"
TOPICS = ("fork","defender","clearance","kingside")
CONTROL = "pin"
THEMES = (*TOPICS,CONTROL)
TRIALS = [r for phase in PHASES for r in TESTS[phase]]
NODES = 25_000
DRAWS = 10_000
SEED = 1561216


def require(ok,message):
    if not ok:
        raise ValueError(message)


def rank(x):
    return rankdata(-np.round(np.array(x,dtype=float),12),method="average",axis=-1)


def rho(x,y):
    """Spearman with midranks. Constant rankings are undefined."""
    a,b = rank(x),rank(y)
    a,b = a-a.mean(axis=-1,keepdims=True),b-b.mean(axis=-1,keepdims=True)
    norm = np.sqrt((a*a).sum(axis=-1)*(b*b).sum(axis=-1))
    product = (a*b).sum(axis=-1)
    return np.divide(product,norm,out=np.full_like(product,np.nan),where=norm>0)


def finite(value):
    return float(value) if np.isfinite(value) else None


def bounds(values):
    valid = np.asarray(values)[np.isfinite(values)]
    return np.quantile(valid,[.025,.975]).tolist() if len(valid) else [None,None]


def gate(folder):
    """Read only ghost outputs before considering participant data."""
    frozen = json.loads((folder/"ghost_rank.json").read_text())
    require(frozen.get("format")=="rapid" and frozen.get("student")=="combined"
            and frozen.get("reference")=="original" and frozen.get("games")==90,"Missing primary ghost ranking")
    require(set(frozen["means"])==set(THEMES) and set(frozen["taught_ranks"])==set(TOPICS),
            "Unexpected ghost themes")
    frame = pd.read_csv(folder/"human_boards_ghost_only.csv",dtype=str,keep_default_na=False)
    require(len(frame)==90 and frame.id.is_unique and set(frame.id)=={r["id"] for r in TRIALS},
            "Ghost comparison is incomplete")
    for name in ("before","after","gain"):
        frame[name] = pd.to_numeric(frame[name],errors="raise")
    require(frame.before.between(0,1).all() and frame.after.between(0,1).all() and
            np.allclose(frame.before-frame.after,frame.gain,atol=1e-10,rtol=0),"Invalid ghost scores")
    by_id = frame.set_index("id")
    require(all(by_id.loc[p["id"],"theme"]==p["theme"] and by_id.loc[p["id"],"triplet"]==p["triplet"]
                for p in TRIALS),"Puzzle assignments changed")
    means = frame.groupby("theme").gain.mean()
    require(all(abs(frozen["means"][t]-means[t])<1e-10 for t in THEMES),"Frozen ghost means changed")
    ranks = rank([means[t] for t in TOPICS])
    require(all(frozen["taught_ranks"][t]==ranks[i] for i,t in enumerate(TOPICS)),"Ghost ranks changed")
    return by_id.gain.to_dict()


def validate(s):
    """Reject partial, mismatched, out-of-order and invalid sessions before starting Stockfish."""
    require(s.get("stage")=="complete" and s.get("phase")=="retention","The delayed assessment is incomplete")
    require(s.get("protocol")==PROTOCOL,"Protocol mismatch")
    require(len(s.get("studies",[]))==len(LESSONS)==16 and len(s.get("attempts",[]))==len(TRIALS)==90,
            "The study requires every lesson and assessment")
    require(s.get("intervening") in ("yes","no"),"Missing intervening-practice answer")
    require(s["retention_start"]>=s["unlock"]>s["lessons_end"],"Invalid delay")
    previous = 0
    for card,entry in zip(LESSONS,s["studies"],strict=True):
        require(entry["id"]==card["id"] and abs(entry["visible"]-STUDY)<.001 and
                previous<=entry["start"]<=entry["end"],"Lesson log mismatch")
        previous = entry["end"]
    require(abs(previous-s["lessons_end"])<.001,"Lesson boundary mismatch")
    previous = 0
    for j,(item,a) in enumerate(zip(TRIALS,s["attempts"],strict=True)):
        require(item["id"]==a["id"] and item["phase"]==a["phase"] and a["index"]==j%30,
                "Assessment sequence mismatch")
        require(previous<=a["start"]<=a["end"] and 0<=a["elapsed"]<=LIMIT and
                abs(min(LIMIT,a["end"]-a["start"])-a["elapsed"])<.001,"Clock mismatch")
        require(type(a["timeout"]) is bool and type(a["interrupted"]) is bool,"Invalid status")
        if a["timeout"]:
            require(a["uci"] is None and a["elapsed"]==LIMIT,"Invalid timeout")
        else:
            require(a["elapsed"]<LIMIT and a["uci"] and chess.Move.from_uci(a["uci"]) in
                    chess.Board(item["fen"]).legal_moves,"Invalid submitted move")
        previous = a["end"]
    turns = s["attempts"]
    require(turns[29]["end"]<=s["studies"][0]["start"] and turns[30]["start"]>=s["lessons_end"] and
            turns[59]["end"]<=s["retention_start"]==turns[60]["start"],"Assessment boundary mismatch")


def play_loss(engine,board,move,nodes=NODES):
    """Use precisely the ghost's same-root scoring convention with no persistent move cache."""
    def assess(forced):
        info = engine.analyse(board,chess.engine.Limit(nodes=nodes),game=object(),root_moves=forced)
        wdl = info["wdl"].pov(board.turn)
        return info["pv"][0], (wdl.wins+.5*wdl.draws)/1000
    best,reference = assess(None)
    if move==best:
        return 0.
    actual,forced = assess([move])
    require(actual==move,"Stockfish did not honor a forced root")
    return max(0.,reference-forced)


def assess(s,ghost,executable,nodes=NODES):
    rows = []
    with chess.engine.SimpleEngine.popen_uci(str(executable)) as engine:
        engine.configure({"Threads":1,"Hash":32,"UCI_ShowWDL":True})
        require(engine.id["name"]=="Stockfish 19","Expected Stockfish 19")
        for item,turn in zip(TRIALS,s["attempts"],strict=True):
            # Pipeline 2 quality by deadline is zero on timeout, equivalent to loss 1 here.
            timeout = turn["timeout"]
            solved,loss = False,1.
            if not timeout:
                board = chess.Board(item["fen"])
                move = board.parse_uci(turn["uci"])
                loss = play_loss(engine,board,move,nodes)
                board.push(move)
                solved = move.uci()==item["solution"] or board.is_checkmate()
            rows.append(dict(theme=item["theme"],triplet=item["triplet"],phase=item["phase"],
                             elapsed=turn["elapsed"],timeout=timeout,interrupted=turn["interrupted"],
                             solved=solved,loss=loss,ghost=ghost[item["id"]]))
    return pd.DataFrame(rows)


def phase_summary(frame):
    rows = []
    for phase in PHASES:
        turns = frame[frame.phase.eq(phase)]
        for t in (*THEMES,"all_taught","all_trials"):
            g = turns if t=="all_trials" else turns[turns.theme.isin(TOPICS) if t=="all_taught" else turns.theme.eq(t)]
            rows.append(dict(theme=t,phase=phase,n=len(g),timeouts=int(g.timeout.sum()),
                             interrupted=int(g.interrupted.sum()),solved=int(g.solved.sum()),
                             mean_seconds=g.elapsed.mean(),mean_loss=g.loss.mean(),
                             answered_mean_loss=g.loc[~g.timeout,"loss"].mean()))
    return pd.DataFrame(rows)


def vectors(frame):
    """One row per matched triplet. Preserve each human and ghost pairing in every draw."""
    pivot = frame.pivot(index="triplet",columns="phase",values="loss").loc[:,list(PHASES)]
    require(len(pivot)==6 and not pivot.isna().any().any(),"Incomplete triplets")
    gains = frame.groupby("triplet").ghost.mean().reindex(pivot.index)
    return np.column_stack([pivot.to_numpy(),gains.to_numpy()])


def by_theme(frame):
    rng = np.random.default_rng(SEED)
    details,draws,means = [],{},{}
    for t in THEMES:
        z = vectors(frame[frame.theme.eq(t)])
        means[t] = z.mean(axis=0)
        draws[t] = z[rng.integers(0,len(z),size=(DRAWS,len(z)))].mean(axis=1)
    draws["all_taught"] = np.stack([draws[t] for t in TOPICS]).mean(axis=0)
    means["all_taught"] = np.stack([means[t] for t in TOPICS]).mean(axis=0)
    human = np.array([means[t][0]-means[t][2] for t in TOPICS])
    ghost = np.array([means[t][3] for t in TOPICS])
    hr,gr = rank(human),rank(ghost)
    for j,t in enumerate((*THEMES,"all_taught")):
        base,now,later,delta = means[t]
        b,i,r,d = draws[t].T
        entry = dict(theme=t,triplets=24 if t=="all_taught" else 6,
                     baseline_loss=base,immediate_loss=now,retention_loss=later)
        for field,value,sample in [
            ("human_gain",base-later,b-r),("immediate_gain",base-now,b-i),
            ("post_gain",now-later,i-r),("ghost_gain",delta,d),("human_minus_ghost",base-later-delta,b-r-d)]:
            require(np.isscalar(value) and np.isfinite(value), f"Expected one estimate for {t} {field}")
            lo,hi = bounds(sample)
            entry.update({field:value,field+"_low":lo,field+"_high":hi})
        entry["human_rank"] = hr[j] if t in TOPICS else None
        entry["ghost_rank"] = gr[j] if t in TOPICS else None
        details.append(entry)
    h_draw = np.column_stack([draws[t][:,0]-draws[t][:,2] for t in TOPICS])
    g_draw = np.column_stack([draws[t][:,3] for t in TOPICS])
    correlations = rho(h_draw,g_draw)
    pin = draws[CONTROL][:,0]-draws[CONTROL][:,2]
    change = h_draw.mean(axis=1)-pin
    return pd.DataFrame(details),dict(
        spearman=finite(rho(human,ghost)),spearman_bootstrap_interval=bounds(correlations),
        defined_rho_draws=int(np.isfinite(correlations).sum()),
        best_human=[t for t,j in zip(TOPICS,hr) if j==min(hr)],
        best_ghost=[t for t,j in zip(TOPICS,gr) if j==min(gr)],
        taught_minus_pin_gain=float(human.mean()-means[CONTROL][0]+means[CONTROL][2]),
        taught_minus_pin_interval=bounds(change))


def sensitivity(frame):
    f = frame[frame.theme.isin(TOPICS)].copy()
    def summary(g):
        losses = g.groupby(["theme","phase"]).loss.mean().unstack().reindex(index=TOPICS,columns=PHASES)
        ghost = g.groupby("theme").ghost.mean().reindex(TOPICS)
        delta = (losses.baseline-losses.retention).to_numpy()
        if not np.isfinite(delta).all() or not np.isfinite(ghost).all():
            return {"spearman":None,"best_human":None,"best_ghost":None}
        def best(v):
            ranks = rank(v)
            return [t for t,r in zip(TOPICS,ranks) if r==ranks.min()]
        return dict(spearman=finite(rho(delta,ghost)),best_human=best(delta),best_ghost=best(ghost))
    base = summary(f)
    result = {}
    # Aggregate omission results. Never store a board identifier or individual response.
    for col in ("board","triplet"):
        sets = [f.drop(index=i) for i in f.index] if col=="board" else [
            f[f.triplet.ne(k)] for k in f.triplet.unique()]
        outcomes = [summary(x) for x in sets]
        valid = [x["spearman"] for x in outcomes if x["spearman"] is not None]
        result["leave_one_"+col+"_out"] = {
            "n":len(outcomes),"defined":len(valid),"rho_min":min(valid,default=None),"rho_max":max(valid,default=None),
            **{key+"_changes":sum(x[key]!=base[key] for x in outcomes) for key in ["best_human","best_ghost"]}}
    for name,exclude in [("without_timeouts",f.timeout),("uninterrupted",f.interrupted),
                         ("uninterrupted_answered",f.interrupted|f.timeout)]:
        retained = f[~f.triplet.isin(f.loc[exclude,"triplet"])]
        result[name] = dict(triplets=retained.triplet.nunique(),**summary(retained))
    return result


def figure(paired,out):
    """Paired intervals share axes, with the untaught control visually separated."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    table = paired[paired.theme.isin(THEMES)].sort_values(["ghost_rank","theme"],na_position="last")
    labels = {"fork":"Fork","clearance":"Clearance","kingside":"Kingside attack",
              "defender":"Defender","pin":"Pin (untaught)"}
    ink = "#172C43"
    plt.rcParams.update({"font.family":"DejaVu Sans","text.color":ink,"svg.fonttype":"none",
                         "svg.hashsalt":"james-and-ghost","axes.labelcolor":ink})
    fig = plt.figure(figsize=(11.5,5.8),facecolor="#FBFAF6")
    ax = fig.add_axes([.20,.19,.56,.58],facecolor="#FBFAF6")
    y = np.arange(len(table))
    ax.axhspan(3.5,4.5,color="#E9EBE7")
    ax.axvline(0,color="#7D8689",ls="--",lw=1.2)
    for i,row in enumerate(table.itertuples()):
        ax.plot([row.human_gain,row.ghost_gain],[i-.12,i+.12],lw=1,color="#A5ADAD",zorder=1)
    for name,lbl,col,offset,marker in [("human_gain","James · delayed test","#AB4C26",-.12,"o"),
                                     ("ghost_gain","Ghost · combined lessons","#087D77",.12,"s")]:
        val = table[name].to_numpy()
        lo,hi = table[name+"_low"].to_numpy(),table[name+"_high"].to_numpy()
        ax.hlines(y+offset,lo,hi,color=col,lw=1.7,zorder=2)
        ax.scatter(val,y+offset,color=col,label=lbl,s=48,marker=marker,zorder=3)
    ax.set_yticks(y,[labels[t] for t in table.theme])
    ax.tick_params(axis="both",length=0,pad=10,labelcolor=ink)
    ax.set_ylim(4.5,-.5)
    ax.set_xlabel("Mean expected points saved per move",labelpad=10)
    ax.spines[:].set_visible(False)
    ax.legend(loc="lower center",bbox_to_anchor=(.5,1.008),frameon=False,ncol=2,fontsize=10)
    for x,title,field in [(1.11,"James","human_rank"),(1.31,"Ghost","ghost_rank")]:
        ax.text(x,1.045,title,transform=ax.transAxes,ha="center",weight="bold")
        for i,v in enumerate(table[field]):
            ax.text(x,i,"—" if pd.isna(v) else f"{v:g}",transform=ax.get_yaxis_transform(),ha="center",va="center")
    fig.text(.055,.91,"Did the same lessons help James and the ghost?",fontsize=19,weight="bold")
    fig.text(.055,.035,"Positive values indicate improvement. Lines show 95% paired bootstrap intervals over matched triplets. Ranks cover the four lessons.",fontsize=9,color="#546578")
    fig.savefig(out/"comparison.svg",metadata={"Date":None})
    plt.close(fig)


def run(session,folder,out,executable=STOCKFISH):
    ghost = gate(folder)
    s = json.loads(session.read_text())
    validate(s)
    results = assess(s,ghost,executable)
    paired,overall = by_theme(results)
    overall.update(protocol=PROTOCOL,players=1,assessments=90,lessons=16,
                   retention_hours=(s["retention_start"]-s["lessons_end"])/3600,
                   intervening_practice=s["intervening"],time_limit_seconds=LIMIT,
                   timeouts=int(results.timeout.sum()),interrupted=int(results.interrupted.sum()),
                   ghost_rank_sha256=sha256((folder/"ghost_rank.json").read_bytes()).hexdigest(),
                   nodes=NODES,stockfish_sha256=sha256(executable.read_bytes()).hexdigest(),
                   bootstrap_draws=DRAWS,seed=SEED,sensitivity=sensitivity(results))
    out.mkdir(exist_ok=True,parents=True)
    with TemporaryDirectory() as tmp:
        os.environ["MPLCONFIGDIR"] = tmp
        os.environ["XDG_CACHE_HOME"] = tmp
        figure(paired,out)
    phase_summary(results).to_csv(out/"phase.csv",index=False)
    paired.to_csv(out/"paired.csv",index=False)
    (out/"study.json").write_text(json.dumps(overall,indent=2,allow_nan=False)+"\n")
    return overall


def mock():
    """All inputs and outputs are temporary. The server's mock has no real record access."""
    with TemporaryDirectory() as temp:
        folder = Path(temp)
        sys.path.insert(0,str(HERE))
        try:
            simulation = runpy.run_path(str(HERE/"test_session.py"))["x"]
        finally:
            sys.path.pop(0)
        session = folder/"synthetic.json"
        out = folder/"results"
        try:
            gate(folder)
        except FileNotFoundError:
            pass
        else:
            raise AssertionError("An absent ghost ranking must block scoring")
        gains = dict(zip(THEMES,[.04,-.03,.12,.06,.025]))
        frame = pd.DataFrame([dict(id=p["id"],theme=p["theme"],triplet=p["triplet"],before=.5,
                                   after=.5-gains[p["theme"]],gain=gains[p["theme"]]) for p in TRIALS])
        frame.to_csv(folder/"human_boards_ghost_only.csv",index=False)
        fake = dict(format="rapid",student="combined",reference="original",games=90,means=gains,
                    taught_ranks=dict(zip(TOPICS,rank([gains[t] for t in TOPICS]))))
        (folder/"ghost_rank.json").write_text(json.dumps(fake))
        for bad in [dict(simulation,stage="overnight"),dict(simulation,attempts=simulation["attempts"][:-1]),
                    dict(simulation,protocol="other")]:
            session.write_text(json.dumps(bad))
            try:
                run(session,folder,out)
            except ValueError:
                pass
            else:
                raise AssertionError("Incomplete or mismatched session was accepted")
            require(not out.exists(),"An invalid session produced output")
        session.write_text(json.dumps(simulation))
        result = run(session,folder,out)
        require(result["timeouts"]==result["interrupted"]==3,"Timeout accounting")
        require(len(pd.read_csv(out/"phase.csv"))==21 and len(pd.read_csv(out/"paired.csv"))==6,"Aggregates")
        require(set(f.name for f in out.iterdir())=={"study.json","phase.csv","paired.csv","comparison.svg"},
                "Unexpected export")
        assert "<svg" in (out/"comparison.svg").read_text()
        print("Passed synthetic completion gates, same-root scoring, paired bootstrap and aggregate export.")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--mock",action="store_true")
    mode.add_argument("--completed",action="store_true")
    args = parser.parse_args()
    if args.mock:
        mock()
    elif args.completed:
        run(DB,GHOST,HERE/"results")
        print("Wrote aggregate practice results.")
