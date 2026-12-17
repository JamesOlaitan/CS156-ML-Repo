"""Regenerate the personal learning curves and paired transfer comparisons."""
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR",str(HERE/"cache"/"matplotlib"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

INK = "#172C43"
GREY = "#647381"
BG = "#FBFAF6"
COLORS = {"bullet":"#087D77","rapid":"#AB4C26"}
plt.rcParams.update({"font.size":10,"text.color":INK,"axes.labelcolor":INK,"xtick.color":GREY,
                     "ytick.color":GREY,"axes.spines.top":False,"axes.spines.right":False,
                     "axes.spines.left":False,"axes.edgecolor":"#CCD2D4","axes.facecolor":BG,
                     "figure.facecolor":BG,"axes.axisbelow":True,"axes.grid":True,"axes.grid.axis":"y",
                     "grid.color":"#E4E4DE","font.family":"DejaVu Sans","svg.fonttype":"none",
                     "svg.hashsalt":"ghost-156"})


def write(fig,name):
    fig.savefig(HERE/(name+".svg"),bbox_inches="tight",pad_inches=.25,metadata={"Date":None})
    fig.savefig(HERE/'cache'/(name+'.png'),dpi=110,bbox_inches='tight',pad_inches=.25)
    plt.close(fig)


def curves():
    nested = pd.read_csv(HERE/"nested.csv")
    epochs = pd.read_csv(HERE/"epochs.csv")
    fig,axes = plt.subplots(2,3,figsize=(12.4,6.7))
    fig.subplots_adjust(hspace=.67,wspace=.27)
    for i,(fmt,c) in enumerate(COLORS.items()):
        test = nested[nested["format"].eq(fmt)&nested.split.eq("test")]
        base = test[test.model.eq("generic")].iloc[0]
        learned = test[test.games.gt(0)].sort_values("games")
        for j,field in enumerate(["top3","nll"]):
            ax = axes[i,j]
            ax.set_title(fmt.title()+("   ·   Top three" if j==0 else "   ·   Move log loss"),loc="left",color=c)
            ax.set_xscale("log",base=2)
            ax.axhline(base[field],ls="--",color=GREY,label="Generic Maia-2")
            ax.plot(learned.games,learned[field],"-o",lw=2.2,ms=5,color=c,label="Personal")
            if field=="top3":
                ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=1))
            labels = learned.games.to_list()[::2] if i==0 else learned.games.to_list()
            if learned.games.max() not in labels:
                labels.append(learned.games.max())
            ax.set_xticks(labels,[f"{x:,}" for x in labels])
            ax.set_xlabel("Recent training games")
            ax.tick_params(axis="both",labelsize=9,length=0,pad=6)
        trace = epochs[epochs["format"].eq(fmt)&epochs.train_games.eq(learned.games.max())]
        ax = axes[i,2]
        ax.set_title(fmt.title()+"   ·   Validation log loss",loc="left",color=c)
        ax.plot(trace.epoch,trace.nll,color=c,lw=2.2)
        lowest = trace.loc[trace.nll.idxmin()]
        ax.scatter(lowest.epoch,lowest.nll,s=60,color=INK,zorder=4)
        ax.annotate(f"Epoch {int(lowest.epoch)}",(lowest.epoch,lowest.nll),xytext=(0,14),
                    textcoords="offset points",ha="center",fontsize=9)
        ax.set_xlabel("Epoch on the full training set")
        ax.set_xticks([1,3,6,9,12])
        ax.tick_params(axis="both",labelsize=9,length=0,pad=6)
    fig.suptitle("How many games does the ghost need?",x=.12,y=1.04,ha="left",fontsize=19,weight="bold")
    fig.text(.12,.947,"Left and center use the same later turns at every training size. Dashed lines show generic Maia-2. Lower log loss is better.",fontsize=10,color=GREY)
    write(fig,"learning")


def transfer():
    scores = pd.read_csv(HERE/"transfer_scores.csv")
    themes = ["fork","defender","clearance","kingside","all_taught"]
    models = ["A","B","combined","transformer","general"]
    palette = ["#34619F","#A54421","#007B72","#884A92","#717980"]
    fig,axes = plt.subplots(1,2,figsize=(11,6),sharex=True,sharey=True)
    for fmt,ax in zip(COLORS,axes):
        test = scores[scores["format"].eq(fmt)&scores.split.eq("test")]
        ax.grid(False)
        ax.axvline(0,color=GREY,lw=1)
        ax.axhspan(3.5,4.5,color="#ECECE6",zorder=0)
        for j,(model,color) in enumerate(zip(models,palette)):
            df = test[test.model.eq(model)].set_index("theme").loc[themes]
            x = df.difference.to_numpy()
            ax.errorbar(x,np.arange(len(x))+(j-2)*.145,xerr=[x-df.low,df.high-x],fmt="o",
                        lw=1.2,color=color,label=model,ms=5)
        ax.set_title(fmt.title(),loc="left",color=COLORS[fmt])
        ax.set_xlabel("Mean expected points saved per move")
        ax.set_yticks(np.arange(5),["Fork","Defender","Clearance","Kingside","All four"])
        ax.tick_params(axis="both",length=0)
    axes[0].invert_yaxis()
    axes[0].legend(loc="upper left",bbox_to_anchor=(-.22,-.13),ncol=5,frameon=False)
    fig.suptitle("Did teaching reduce the ghost’s mistakes?",x=.04,y=1.04,ha="left",fontsize=18,weight="bold")
    fig.text(.04,.94,"Right of zero favors the taught copy. Bars show paired 95% bootstrap intervals over the same held-out games.",color=GREY)
    write(fig,"gains")


def frontier():
    scores = pd.read_csv(HERE/"test_frontier.csv")
    fig,axes = plt.subplots(1,2,figsize=(11,3.3),sharey=True)
    for fmt,ax in zip(COLORS,axes):
        block = scores[scores["format"].eq(fmt)].sort_values("tolerance",ascending=False)
        x = np.arange(len(block))
        ax.axhline(0,color=GREY,ls="--")
        ax.errorbar(x,-block.difference,yerr=[block.high-block.difference,block.difference-block.low],
                    fmt="o-",capsize=3,lw=1.8,color=COLORS[fmt])
        ax.set_title(fmt.title(),loc="left")
        ax.set_xticks(x,["Free","5","2","1","0.5","0"])
        ax.set_xlabel("Allowed drop in personal preference (percentage points)")
        ax.tick_params(axis="both",length=0)
    axes[0].set_ylabel("Extra expected points lost")
    fig.suptitle("How much does preserving style cost?",x=.05,y=1.18,ha="left",fontsize=18,weight="bold")
    fig.text(.05,1.01,"Validation picks one policy at each tolerance. On the test set, values above zero favor the least constrained choice.",color=GREY)
    write(fig,"frontier")


if __name__=="__main__":
    curves()
    if (HERE/"transfer_scores.csv").exists():
        transfer()
        frontier()
