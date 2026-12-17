"""Report illustrations built from the measured positions and fitted probes."""
import argparse
import json
import os
from pathlib import Path

import chess
import numpy as np
import pandas as pd
from .panel import HERE,OUT
from .probes import LAYERS
from ..engine.trace import cases
from ..engine.network import HERE as ENGINE
os.environ.setdefault("MPLCONFIGDIR",str(ENGINE/".cache"/"mpl"))
from ..transformers.diagrams import (PAPER, INK, SOFT, RULE, PINE, RUST, MOSS, CLAY, LIGHT,
                                     canvas, draw_board, write, line, save, Circle, Rectangle)
from .figures import CM,HEAT

FIG=OUT/"figures"
NAVY="#345477"


def vector(ax,a,b,col,rad=0,pad=7,lw=2,dash=False):
    ax.annotate("",xy=b,xytext=a,arrowprops=dict(
        arrowstyle="-|>",connectionstyle=f"arc3,rad={rad}",color=col,lw=lw,
        ls=(0,(2.6,2.3)) if dash else "-",shrinkA=pad,shrinkB=pad,
        mutation_scale=15),zorder=10)


def sacrifice():
    actual,alternative = cases()[2:]
    fig,ax = canvas(1200,460)
    for i,(_,b,_) in enumerate([actual,actual,alternative]):
        x = 44+398*i
        b = b.copy()
        if i:
            b.push_san("Bxh7+")
            b.push_san("Nxh7")
        hue = RUST if i==2 else PINE
        write(ax,x-9,26,["White to play","After Black takes","If my rook were on b1"][i],27,hue,True)
        highlight = {"c7":"#F1D997","h7":CLAY,("b1" if i==2 else "c1"):MOSS}
        if i!=2:
            highlight.update({"c"+str(k):MOSS for k in range(2,7)})
        if i==0:
            highlight["c2"] = "#F1D997"
        at = draw_board(ax,x,56,39,b.fen(),highlight)
        if i==0:
            vector(ax,at("c2"),at("h7"),RUST)
            vector(ax,at("f6"),at("h7"),NAVY,-.19,dash=True)
        elif i==1:
            vector(ax,at("c1"),at("c7"),PINE,0,11,2.6)
        else:
            vector(ax,at("b1"),at("c1"),RUST,0,5)
        write(ax,x+156,430,["16. Bxh7+   Nxh7","17. Rxc7 wins the queen","17. Rc1 gives it time to run"][i],
              24,hue,True,True)
    save(fig,FIG/"sacrifice")


def fork():
    row = json.loads((OUT/"triplets.json").read_text())[0]
    assert row["row_id"]=="3fiLp"
    fig,ax = canvas(1200,462)
    for i,cond in enumerate(["positive","negative","control"]):
        x = 44+398*i
        b = chess.Board(row[cond]["fen"])
        b.push_uci(row["candidate"])
        square = row[cond]["setup"][2:]
        hue = PINE if i==1 else RUST
        write(ax,x-4,25,["Fork   ·   Rook on a1","No fork   ·   Rook on d2","Control   ·   Rook on b1"][i],
              26,hue,True)
        highlight = {"f1":"#F1D997","h1":"#CFDDEA",square:MOSS if i==1 else CLAY}
        at = draw_board(ax,x,56,39,b.fen(),highlight)
        vector(ax,at("f1"),at("h1"),NAVY,0,9,1.8,True)
        if i!=1:
            vector(ax,at(square),at("f1"),RUST,0,10,2.4)
        else:
            vector(ax,at("h1"),(at("h2")[0],at("h2")[1]-8),PINE,0,7,2.1)
        write(ax,x+156,428,["29. Rxf1   ·   0.00 for Black","29. Kh2   ·   1.00 for Black","29. Rxf1   ·   0.00 for Black"][i],
              22,hue,True,True)
    save(fig,FIG/"fork_trio")


def concepts(folder):
    data = pd.read_csv(folder/"tactics_probes.csv")
    end = int(data["round"].max())
    ticks = [0,1,max(2,end//4),max(3,end//2),end]
    fig,ax=canvas(1240,584)
    for arm,start,color,name in [("A",322,PINE,"A    Self-play"),("B",795,RUST,"B    Supervised start")]:
        write(ax,start+196,25,name,28,color,True,True)
        for col,stage in enumerate(ticks):
            write(ax,start+col*79+40,69,f"R{stage}",21,SOFT,center=True)
        for j,(label,title) in enumerate([("attacked","Piece attacked"),("sole","Only defender"),("checking_line","Check opens a line")]):
            y=90+156*j
            sub=data[data.concept==label]
            if arm=="A":
                write(ax,6,y+27,title,24,INK,True)
                write(ax,6,y+67,f"{int(sub.positive.iloc[0])} of 384",21,SOFT)
                baseline=sub.loc[sub.layer=="raw","auc"].iloc[0]
                write(ax,6,y+102,f"Raw     {baseline:.2f}",21,SOFT)
            table=sub[sub.model==arm].pivot(index="layer",columns="round",values="auc")
            for i,layer in enumerate(LAYERS):
                cy=y+32*i
                write(ax,start-39,cy+16,["Stem","1","2","3"][i],20,SOFT,center=True)
                for col,stage in enumerate(ticks):
                    v=table.loc[layer,stage]
                    x=start+79*col
                    ax.add_patch(Rectangle((x,cy),79,32,fc=HEAT((v-.25)/.75),ec=PAPER,lw=.6))
                    write(ax,x+39,cy+16,f"{v:.2f}",22,LIGHT if v>.88 else INK,center=True)
    write(ax,6,555,"AUROC     0.50 is chance.",21,SOFT)
    for i in range(360):
        ax.add_patch(Rectangle((433+i,546),1,13,fc=HEAT(i/359),ec="none"))
    for val in [.25,.5,.75,1]:
        write(ax,433+360*(val-.25)/.75,573,f"{val:.2f}",17,SOFT,center=True)
    write(ax,846,555,"R counts self-play rounds.",21,SOFT)
    save(fig,FIG/"readout")


def relations(folder):
    data=pd.read_csv(folder/"tactics_cka.csv")
    stage=int(data["round"].max())
    fig,ax=canvas(1240,355)
    for i,(r,title) in enumerate([(-1,"Shared weights"),(0,"After supervision"),
                                   (stage,f"After round {stage}"),(stage,"Shuffled boards")]):
        table=data[(data["round"]==r)&(data.comparison==("initial_initial" if i==0 else "A_B"))]
        matrix=table.pivot(index="left",columns="right",values="cka" if i<3 else "shuffled")
        x=68+303*i
        write(ax,x+118,25,title,25,INK,True,True)
        for k,label in enumerate(["Stem","1","2","3"]):
            write(ax,x+29+59*k,74,label,20,SOFT,center=True)
            if i==0:
                write(ax,x-34,122+58*k,label,20,SOFT,center=True)
        for a,b in np.ndindex((4,4)):
            v=matrix.loc[LAYERS[a],LAYERS[b]]
            ax.add_patch(Rectangle((x+59*b,93+58*a),59,58,fc=CM(v),ec=PAPER,lw=.8))
            write(ax,x+29+59*b,122+58*a,f"{v:.2f}",20,LIGHT if v>.69 else INK,center=True)
    save(fig,FIG/"alignment")


def tree_path(folder):
    row = json.loads((folder/"B_explanation.json").read_text())
    board = chess.Board(row["fen"])
    selected = row["uci"]
    pick = row["surrogate"]
    fig,ax = canvas(1240,466)
    write(ax,43,28,"Black to play",27,INK,True)
    fills={pick[2:4]:CLAY,selected[2:4]:MOSS}
    at=draw_board(ax,43,65,39,row["fen"],fills)
    if pick!=selected:
        vector(ax,at(pick[:2]),at(pick[2:4]),RUST,-.13,7)
    vector(ax,at(selected[:2]),at(selected[2:4]),PINE,.12,7)
    msg1 = board.san(board.parse_uci(selected))
    msg2 = board.san(board.parse_uci(pick))
    write(ax,45,437,"B     "+msg1,24,PINE,True)
    write(ax,217,437,"Tree     "+msg2,24,RUST,True)
    write(ax,427,28,"How the tree scores B’s move",28,INK,True)
    for x,s in [(428,"Test"),(895,"Answer"),(1095,"New score")]:
        write(ax,x,81,s,22,SOFT)
    line(ax,(427,105),(1203,105),RULE,1.)
    simple = {"capture":"Capture", "victim":"Value captured", "mover":"Value of moving piece",
              "square_distance":"Squares moved", "gives_check":"Gives check",
              "captured_guard":"King-zone pawn captured", "castle":"Castles",
              "promotion":"Promotes", "attacked":"Starting piece attacked",
              "defended":"Starting piece defended", "danger":"Destination under attack",
              "supported":"Destination protected", "sole":"Only defender", "opens":"Line opens",
              "fork":"Fork", "targets":"Enemy targets", "king_distance":"Distance to their king",
              "rank":"Relative rank from zero","victim_in_reach":"Highest value attacked"}
    for j,r in enumerate(row["teacher_move_path"]):
        y=140+j*61
        tag=simple[r["feature"]]
        readable = {("targets",.5):"Attacks an enemy piece?",
                    ("rank",.5):"Beyond the home rank?",
                    ("rank",3.5):"Lands in the opponent’s half?",
                    ("victim",2.):"Takes a piece worth 3 or more?",
                    ("victim",.5):"Makes a capture?",
                    ("square_distance",1.5):"Moves at least two squares?",
                    ("victim_in_reach",.5):"Attacks material?"}
        if (r["feature"],r["threshold"]) in readable:
            test=readable[r["feature"],r["threshold"]]
        elif r["feature"] in ("danger","capture","gives_check","captured_guard","castle","promotion",
                           "attacked","defended","supported","sole","opens","fork"):
            if abs(r["threshold"]-.5)>1e-5:
                raise AssertionError(row)
            test=tag+"?"
        else:
            test=tag+f" above {r['threshold']:g}?"
        result="Yes" if r["branch"]==">" else "No"
        write(ax,428,y,test,23)
        write(ax,895,y,result,24,NAVY,True)
        write(ax,1103,y,f"{r['child']:+.2f}".replace("-","−"),24)
    line(ax,(427,362),(1203,362),RULE,1.)
    write(ax,428,408,"B’s score",24,PINE,True)
    write(ax,606,408,f"{row['teacher_log']:+.2f}".replace("-","−"),26,PINE)
    write(ax,875,408,"Tree’s score",24,RUST,True)
    write(ax,1103,408,f"{row['tree_log']:+.2f}".replace("-","−"),26,RUST)
    save(fig,FIG/"tree_path")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path,default=OUT)
    args=p.parse_args()
    FIG.mkdir(exist_ok=True,parents=True)
    sacrifice()
    fork()
    concepts(args.source)
    relations(args.source)
    tree_path(args.source)
