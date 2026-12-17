"""Render report figures from the saved probe, CKA, search and learning tables."""
import argparse
import json
import os
from pathlib import Path

from .panel import OUT, LABELS, TITLES
from .probes import LAYERS
from ..engine.network import HERE as ENGINE, RUN

os.environ.setdefault("MPLCONFIGDIR", str(ENGINE/".cache"/"mpl"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

INK="#252921"
PINE="#275b47"
RUST="#8b4b2b"
PAPER="#fbf8f0"
MUTED="#6b6b61"
GRID="#dfddd3"
COLORS={"A":PINE,"B":RUST}
HEAT=LinearSegmentedColormap.from_list("probe",["#ba7558",PAPER,"#afd2c3","#276349"],N=256)
CM=LinearSegmentedColormap.from_list("sim",[PAPER,"#97c6b4","#174935"])
plt.rcParams.update({"figure.facecolor":PAPER,"axes.facecolor":PAPER,
                     "axes.spines.top":False,"axes.spines.right":False,
                     "axes.edgecolor":MUTED,"text.color":INK,"axes.labelcolor":INK,
                     "xtick.color":INK,"ytick.color":INK,"font.family":"DejaVu Sans",
                     "font.size":10,"axes.titlesize":13,"axes.titleweight":"bold",
                     "svg.fonttype":"none","axes.titlepad":9})


def save(fig,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(path.with_suffix(".png"),dpi=180,bbox_inches="tight")
    fig.savefig(path.with_suffix(".svg"),bbox_inches="tight")
    plt.close(fig)


def heatmaps(folder,kind):
    table=pd.read_csv(folder/f"{kind}_probes.csv")
    n=int(table["round"].max())
    for k,(start,end) in enumerate([(0,5),(5,9)]):
        fig,axes=plt.subplots(end-start,2,figsize=(12,1.9*(end-start)+1.6),squeeze=False)
        fig.subplots_adjust(hspace=.74,wspace=.16,top=.855,bottom=.12,left=.1,right=.95)
        title="Puzzle solutions" if kind=="tactics" else "James’s moves"
        fig.text(.1,.969,title+"   /   How well can each layer reveal the move’s features?",
                 fontsize=16,fontweight="bold")
        fig.text(.1,.937,"A score of .50 means chance. Each cell uses a new linear fit on the same training games.",color=MUTED)
        for j,(label,heading) in enumerate(zip(LABELS[start:end],TITLES[start:end])):
            group=table[table.concept==label]
            for i,arm in enumerate(["A","B"]):
                ax=axes[j,i]
                a=group[group.model==arm].pivot(index="layer",columns="round",values="auc").loc[list(LAYERS)]
                im=ax.imshow(a,origin="lower",aspect="auto",vmin=.25,vmax=1.,cmap=HEAT)
                if not i:
                    ax.set_yticks(range(4),["Stem","Block 1","Block 2","Block 3"],fontsize=9)
                    text=f"{heading}   ·   {int(group.positive.iloc[0])}/{int(group.n_eval.iloc[0])} positive"
                    ax.set_title(text,loc="left",fontsize=10)
                else:
                    ax.set_yticks([])
                    raw=group.loc[group.layer=="raw","auc"].iloc[0]
                    ax.set_title(f"Raw planes  {raw:.2f}",loc="right",fontsize=10)
                if j==end-start-1:
                    ticks=sorted(set([0,1,n//4,n//2,3*n//4,n]))
                    ax.set_xticks(ticks)
                    ax.set_xlabel("Self-play round")
                else:
                    ax.set_xticks([])
                if j==0:
                    ax.text(0,1.49,("A    Starting from random weights" if i==0 else "B    Starting from Stockfish examples"),
                            transform=ax.transAxes,fontsize=12,color=COLORS[arm],weight="bold")
                for spine in ax.spines.values():
                    spine.set_visible(False)
        fig.colorbar(im,cax=fig.add_axes([.31,.033,.38,.015]),orientation="horizontal",
                     ticks=[.25,.5,.75,1.],label="Held-out AUROC")
        save(fig,folder/"figures"/f"{kind}_heatmap_{k+1}")


def alignment(folder,kind):
    table=pd.read_csv(folder/f"{kind}_cka.csv")
    n=int(table["round"].max())
    fig,axes=plt.subplots(1,4,figsize=(12.8,3.5))
    fig.subplots_adjust(top=.74,bottom=.21,wspace=.25)
    fig.text(.10,.95,"How similarly do A and B group the same positions?",fontsize=16,weight="bold")
    fig.text(.10,.86,"Rows show A’s layers. Columns show B’s layers. The control changes the order of B’s positions.",color=MUTED)
    for i,(stage,heading) in enumerate([(-1,"Shared initialization"),(0,"After supervision"),(n,f"Round {n}"),(n,"Shuffled positions")]):
        s=table[(table["round"]==stage)&(table.comparison==("A_B" if stage>=0 else "initial_initial"))]
        matrix=s.pivot(index="left",columns="right",values="shuffled" if i==3 else "cka").loc[list(LAYERS),list(LAYERS)]
        ax=axes[i]
        im=ax.imshow(matrix,vmin=0,vmax=1,cmap=CM)
        labels=["Stem","1","2","3"]
        ax.set_xticks(range(4),labels)
        ax.set_yticks(range(4), labels if i==0 else [""]*4)
        ax.set_title(heading,fontsize=10)
        for r,c in np.ndindex((4,4)):
            value=matrix.iloc[r,c]
            ax.text(c,r,f"{value:.2f}",color="white" if value>.69 else INK,ha="center",va="center",fontsize=9)
    fig.colorbar(im,cax=fig.add_axes([.92,.22,.012,.52]),label="Linear CKA")
    save(fig,folder/"figures"/f"{kind}_cka")


def supervisor():
    frame=pd.read_json(RUN/"supervised.jsonl",lines=True)
    step=int(frame.loc[frame.objective.idxmin(),"epoch"])
    sample=pd.read_csv(RUN/"sweep"/"epochs_summary.csv")
    sample=sample[sample["format"]=="pooled"].copy()
    fig,axes=plt.subplots(1,3,figsize=(12.4,3.8))
    fig.subplots_adjust(wspace=.28,top=.73,bottom=.18,left=.065,right=.965)
    fig.text(.065,.95,"How much Stockfish practice helped?",fontsize=16,weight="bold")
    fig.text(.065,.86,f"The validation loss reached its minimum at epoch {step}. The move-quality panel uses one position from each of 192 validation games.",color=MUTED)
    for ax in axes:
        ax.axvline(step,ls="--",color=MUTED,lw=1)
        ax.set_xlabel("Supervised epoch")
        ax.set_xticks([0,step,8,12,len(frame)-1])
        ax.grid(axis="y",color=GRID)
    axes[0].plot(frame.epoch,frame.objective,color=RUST,marker="o",markersize=4)
    axes[0].set_title("Legal NLL + value MSE",loc="left")
    for col,text,color in [("top3","Top three",PINE),("top1","First choice",RUST)]:
        axes[1].plot(frame.epoch,frame[col],label=text,color=color,marker="o",markersize=4)
    axes[1].set_title("Stockfish move in model’s picks",loc="left",fontsize=11)
    axes[1].yaxis.set_major_formatter(PercentFormatter(1,0))
    axes[1].legend(frameon=False,loc="lower right",fontsize=9)
    axes[2].fill_between(range(len(sample)),sample.lo,sample.hi,color=RUST,alpha=.15)
    axes[2].plot(range(len(sample)),sample.loss,color=RUST,marker="o",markersize=4)
    axes[2].set_title("Expected points lost",loc="left")
    save(fig,RUN/"figures"/"supervision")


def learning():
    fig,axes=plt.subplots(1,3,figsize=(12.4,3.9))
    fig.subplots_adjust(wspace=.31,top=.72,bottom=.2,left=.065,right=.965)
    fig.text(.065,.95,"What changed during self-play?",fontsize=16,weight="bold")
    fig.text(.065,.86,"One round adds 6,144 new decisions per model. The time axis includes the supervised fitting time for B.",color=MUTED)
    chosen=pd.read_json(RUN/"supervised.jsonl",lines=True).sort_values("objective").iloc[0]
    for arm in ("A","B"):
        data=json.loads((RUN/arm/"curve.json").read_text())
        frame=pd.DataFrame([dict(**data["before"],round=0,total_seconds=0)]+data["history"])
        minutes=(frame.total_seconds+(chosen.train_seconds if arm=="B" else 0))/60
        for ax,x,y in zip(axes,(frame["round"],minutes,frame["round"]),("top1","top1","mse")):
            ax.plot(x,frame[y],label=arm,color=COLORS[arm],marker="o",markersize=3)
            ax.grid(axis="y",color=GRID)
    for i,ax in enumerate(axes):
        ax.set_xlabel("Training minutes" if i==1 else "Self-play round")
        ax.set_title("Top-choice agreement" if i<2 else "Value MSE",loc="left",fontsize=12)
        if i<2:
            ax.set_ylim(bottom=0)
            ax.yaxis.set_major_formatter(PercentFormatter(1,0))
        ax.legend(frameon=False,loc="best",ncol=2)
    save(fig,RUN/"figures"/"learning")


def inference():
    fig,axes=plt.subplots(2,2,figsize=(11.2,7.5))
    fig.subplots_adjust(top=.84,bottom=.1,hspace=.48,wspace=.22,left=.08,right=.97)
    fig.text(.08,.96,"The cost and benefit of extra search",fontsize=16,weight="bold")
    fig.text(.08,.91,"Each row holds the network fixed. Each point uses the same 192 validation games. The shaded band shows a 95% game bootstrap interval.",color=MUTED,fontsize=9.5)
    for j,arm in enumerate(("A","B")):
        frame=pd.read_csv(RUN/"sweep"/f"{arm}_summary.csv")
        x=frame[frame["format"]=="pooled"].set_index("variant")
        budgets=[25,50,100,200,400,800]
        d=x.loc[["direct"]+[f"learned_{k}_d32" for k in budgets]]
        vals=x.loc[[f"learned_400_d{d}" for d in [2,4,8,16,32]]]
        for i,(selected,labels) in enumerate([(d,["Policy"]+list(map(str,budgets))),(vals,[2,4,8,16,32])]):
            ax=axes[j,i]
            ax.set_title(f"{arm}   /   "+("Simulation budget" if i==0 else "Depth cap at 400 simulations"),loc="left",fontsize=12)
            ticks=range(len(labels))
            ax.plot(ticks,selected.loss,color=COLORS[arm],marker="o",ms=4)
            ax.fill_between(ticks,selected.lo,selected.hi,color=COLORS[arm],alpha=.12)
            ax.set_xticks(ticks,labels)
            ax.grid(axis="y",color=GRID)
            ax.set_ylabel("Expected points lost")
            for k,(_,r) in enumerate(selected.iterrows()):
                ax.text(k,.03,f"{r.ms:.1f} ms",fontsize=8,color=MUTED,ha="center",transform=ax.get_xaxis_transform())
            ax.set_ylim(bottom=max(0,selected.lo.min()-.04))
            ax.set_xlabel("Simulations per decision" if i==0 else "Maximum half-moves")
    save(fig,RUN/"figures"/"inference")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=OUT)
    p.add_argument("--early",action="store_true")
    args=p.parse_args()
    for kind in ("tactics","personal"):
        heatmaps(args.out,kind)
        alignment(args.out,kind)
    supervisor()
    if not args.early:
        learning()
        inference()
