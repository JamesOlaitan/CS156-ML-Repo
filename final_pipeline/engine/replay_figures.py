"""Companion figures for the supervision-only and mixed replay analyses."""
import numpy as np
import pandas as pd

from ..interpretation.figures import plt, save, RUST, PINE, GRID, MUTED
from .network import RUN
from .sweep import OUT

BLUE="#345884"


def compare():
    data=pd.read_csv(OUT/"checkpoint_quality.csv")
    data=data[data.format=="pooled"]
    fig,axes=plt.subplots(1,2,figsize=(12,4.9))
    fig.subplots_adjust(left=.075,right=.97,top=.74,bottom=.2,wspace=.16)
    fig.text(.075,.94,"Did self-play preserve the head start?",fontsize=16,weight="bold")
    fig.text(.075,.865,"Each point uses the same 192 validation games. The dotted line marks B before self-play.",color=MUTED)
    for ax,sims in zip(axes,[0,400]):
        for name,title,color in [("A","A   Self-play",PINE),("B","B   Supervised start",RUST),
                                 ("anchored","Mixed replay   ·   post hoc",BLUE)]:
            group=data[(data.model==name)&(data.sims==sims)]
            ax.plot(group["round"],group.loss,label=title,color=color,lw=1.6,marker="o",markersize=3)
            if name=="B":
                ax.axhline(group.loss.iloc[0],color=RUST,lw=1,ls=":")
        ax.grid(axis="y",color=GRID)
        ax.set_title("Direct policy" if not sims else "400 search simulations",loc="left")
        ax.set_yticks(np.arange(0,.41,.1))
        ax.set_ylim(0,.40)
        ax.set_xticks(np.arange(0,25,4))
        ax.set_xlabel("Self-play round")
    axes[0].set_ylabel("Mean expected points lost")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",ncol=3,frameon=False)
    save(fig,RUN/"figures"/"checkpoint_quality")


def forks_plot():
    data=pd.read_csv(OUT/"forks_summary.csv")
    lookup=data[data.format=="pooled"].set_index("variant")
    fig,axes=plt.subplots(1,2,figsize=(11.3,4.2))
    fig.subplots_adjust(left=.075,right=.96,top=.7,bottom=.18,wspace=.2)
    fig.text(.075,.945,"Changing the search used to make training examples",fontsize=16,weight="bold")
    fig.text(.075,.85,"All six runs start with B’s supervised weights. All use 400 simulations at evaluation. Intervals resample validation games.",color=MUTED)
    for ax,keys,ticks,title in [
            (axes[0],["s200","base","s800"],[200,400,800],"Simulations per move at depth 32"),
            (axes[1],["cap2","cap4","cap8","base"],[2,4,8,32],"Depth cap in plies at 400 simulations")]:
        values=lookup.loc[keys]
        for j,row in enumerate(values.itertuples()):
            color=RUST if row.Index=="base" else PINE
            ax.errorbar(j,row.loss,yerr=[[row.loss-row.lo],[row.hi-row.loss]],capsize=5,
                        fmt="o",lw=1.5,color=color)
            ax.text(j,row.hi+.01,f"{row.loss:.3f}",ha="center",fontsize=9,color=color)
        ax.grid(axis="y",color=GRID)
        ax.set_xticks(range(len(keys)),ticks)
        ax.set_xlim(-.5,len(keys)-.5)
        ax.set_ylim(.05,.27)
        ax.set_xlabel(title)
    axes[0].set_ylabel("Mean expected points lost")
    fig.text(.50,.02,"Rust marks the shared reference run.",ha="center",fontsize=9,color=RUST)
    save(fig,RUN/"figures"/"training_forks")


def budgets():
    fig,axes=plt.subplots(1,2,figsize=(11.7,4.7))
    fig.subplots_adjust(left=.08,right=.97,top=.74,bottom=.2,wspace=.17)
    fig.text(.08,.94,"How many simulations help each player?",fontsize=16,weight="bold")
    fig.text(.08,.86,"Each panel uses one decision from each of 96 validation games. The depth cap remains 32 plies.",color=MUTED)
    for ax,fmt in zip(axes,["bullet","rapid"]):
        for name,title,color in [("A","A",PINE),("B","B",RUST),("supervised","B before self-play","#a07b13"),
                                 ("anchored","Mixed replay   ·   post hoc",BLUE)]:
            frame=pd.read_csv(OUT/f"{name}_summary.csv")
            variants=["direct"]+[f"learned_{s}_d32" for s in (25,50,100,200,400,800)]
            values=frame[frame.format==fmt].set_index("variant").loc[variants]
            ax.plot(range(7),values.loss,marker="o",lw=1.6,ms=4,color=color,label=title)
        ax.set_xticks(range(7),["Policy",25,50,100,200,400,800])
        ax.set_xlabel("Simulations per decision")
        ax.set_title(fmt.capitalize(),loc="left")
        ax.grid(axis="y",color=GRID)
        ax.set_ylim(0,.45)
    axes[0].set_ylabel("Mean expected points lost")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",ncol=4,frameon=False)
    save(fig,RUN/"figures"/"budgets")


if __name__=="__main__":
    forks_plot()
    compare()
    budgets()
