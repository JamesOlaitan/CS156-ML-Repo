"""Recreate the learning curves and the independent clock diagnostic from signed results."""
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from .model import RUN

PAPER,INK,SOFT,RULE = "#FBF8F0","#252921","#68685A","#D8D2C2"
PINE,RUST,BLUE = "#275B47","#8B4B2B","#40577B"
mpl.rcParams.update({"axes.facecolor":PAPER,"figure.facecolor":PAPER,"axes.edgecolor":RULE,
    "axes.labelcolor":INK,"xtick.color":SOFT,"ytick.color":SOFT, "text.color":INK,
    "font.size":10,"font.family":"serif","font.serif":["Georgia","DejaVu Serif"],
    "pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False})


def save(fig, path):
    for suffix in ("png","pdf"):
        fig.savefig(path.with_suffix("."+suffix),dpi=185)
    plt.close(fig)


def training():
    df = pd.read_csv(RUN/"learning.csv")
    engine = pd.read_json(RUN.parents[1]/"engine/results/supervised.jsonl",lines=True)
    engine["examples"]=engine.n*engine.epoch
    engine["kind"]="engine"
    engine["variant"]="primary"
    engine["selected"]=engine.epoch.eq(engine.best_epoch.iloc[-1])
    df = pd.concat([df,engine],ignore_index=True)
    df["thousands"]=df.examples/1000
    fig,axes=plt.subplots(2,2,figsize=(10.4,6.9))
    fig.subplots_adjust(left=.085,right=.97,bottom=.12,top=.81,wspace=.21,hspace=.48)
    fig.text(.065,.93,"How the move predictions changed during training",size=19)
    colors={"encoder":PINE,"decoder":RUST,"engine":BLUE}
    names={"encoder":"Encoder","decoder":"Encoder–decoder","engine":"B before self-play"}
    legend=[Line2D([],[],color=c,lw=2.5,label=names[k]) for k,c in colors.items()]
    legend.extend([Line2D([],[],color=SOFT,ls="--",label="No extra loss"),
                   Line2D([],[],color=INK,marker="o",ls="",label="Selected")])
    fig.legend(handles=legend,ncol=5,loc="center",bbox_to_anchor=(.5,.878),frameon=False,
               handlelength=1.9,columnspacing=1.65)
    panels=[("thousands","objective","Validation loss by examples seen"),
            ("train_seconds","objective","Validation loss by training time"),
            ("thousands","top1","Agreed with Stockfish after filtering"),
            ("thousands","raw_top1_legal","Suggested a legal move before filtering")]
    for ax,(x,y,title) in zip(axes.flatten(),panels):
        for (k,var),g in df.groupby(["kind","variant"]):
            main=var=="primary"
            scale=1 if y=="objective" else 100
            ax.plot(g[x],scale*g[y],color=colors[k],ls="-" if main else "--",
                    lw=1.9 if main else 1.25,alpha=1 if main else .7)
            if main:
                best=g[g.selected]
                ax.scatter(best[x],scale*best[y],color=colors[k],edgecolor=PAPER,s=52,zorder=3)
        ax.set_title(title,loc="left",pad=8,size=12)
        ax.set_xlabel("Seconds spent training" if x=="train_seconds" else "Training examples seen (thousands)")
        ax.set_xlim(left=0)
        if scale==100:
            ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(100,decimals=0))
            ax.set_ylim(bottom=-.6)
        ax.grid(axis="y",color=RULE,lw=.65)
        ax.set_axisbelow(True)
    fig.text(.065,.024,"Each pass used 31,782 boards. Loss adds legal move log loss and squared value error. Training times include shared GPU use.",size=9,color=SOFT)
    save(fig,RUN/"learning")


def clocks():
    folder=RUN.parents[1]/"clocks/results"
    data=json.loads((folder/"metrics.json").read_text())
    fig,axes=plt.subplots(1,2,figsize=(10.8,4.7))
    fig.subplots_adjust(left=.194,right=.96,bottom=.24,top=.72,wspace=.21)
    fig.text(.048,.896,"What do the board and pace add to the two clocks?",size=20)
    fig.text(.048,.826,"Change in prediction error on 91 later one-minute games. Values left of zero favor using the extra information.",size=10,color=SOFT)
    keys=["all","last10","1-10","11-25","26+"]
    names=["All positions","Opponent ≤ 10 s","Moves 1–10","Moves 11–25","Moves 26+"]
    for i,(metric,quantity,title,unit,scale) in enumerate([
        ("time","board_minus_clock_mae","Opponent’s reply time","Mean absolute error (milliseconds)",1000),
        ("flag","board_minus_clock_brier","My chance to win on time","Mean squared probability error",1)]):
        ax=axes[i]
        ax.axvline(0,color=INK,lw=1)
        for j,k in enumerate(keys):
            x=data[metric][k][quantity]
            lo,hi=[v*scale for v in x["ci95"]]
            val=x["mean"]*scale
            y=[4.5,3.5,2,1,0][j]
            color=PINE if i==0 else RUST
            ax.plot([lo,hi],[y,y],color=color,lw=2,solid_capstyle="round")
            ax.plot(val,y,marker="o",color=color,markersize=8,markeredgecolor=PAPER)
            label=f"{val:+.0f}" if i==0 else f"{val:+.3f}"
            ax.text(val,y+.22,label,ha="center",color=color,size=9,
                    bbox=dict(boxstyle="square,pad=.06",facecolor=PAPER,edgecolor="none"))
        ax.set_yticks([4.5,3.5,2,1,0],names if i==0 else [""]*5)
        ax.set_title(title,loc="left",size=12,pad=8)
        ax.set_ylim(-.45,5.18)
        ax.set_xlabel(unit, labelpad=7)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0,pad=10)
        ax.axhline(2.75,color=RULE,lw=.7)
        ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(nbins=5))
        ax.grid(axis="x",color=RULE,lw=.65)
        ax.set_axisbelow(True)
    fig.text(.048,.065,"95% intervals from 4,000 draws of whole games. Timing uses 3,150 completed replies. The win model uses 3,184 positions.",size=9,color=SOFT)
    save(fig,folder/"clock_errors")


if __name__=="__main__":
    training()
    clocks()
