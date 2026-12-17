"""Hand-annotated comparison of the first independently verified help/harm examples."""
import csv
import os
import chess
from .network import HERE, RUN
os.environ.setdefault("MPLCONFIGDIR",str(HERE/".cache"/"mpl"))
from ..transformers.diagrams import (PAPER, INK, SOFT, RULE, PINE, RUST, MOSS, CLAY,
                                     canvas, draw_board, write, line, save, Circle)

NAVY = "#345477"


def curved(ax,start,end,color,rad=0,pad=7,lw=2.25,reply=False):
    ax.annotate("",xy=end,xytext=start,arrowprops=dict(
        arrowstyle="-|>",connectionstyle=f"arc3,rad={rad}",color=color,lw=lw,
        ls=(0,(2.6,2.3)) if reply else "-",shrinkA=pad,shrinkB=pad,
        mutation_scale=15),zorder=10)


def main():
    with (RUN/"sweep"/"worked_deeper.csv").open() as f:
        rows = {(r["effect"],r["line"]):r for r in csv.DictReader(f) if r["model"]=="supervised"}
    fig,ax = canvas(1340,654)
    line(ax,(670,21),(670,580),RULE,1.)
    for i,effect in enumerate(["help","harm"]):
        dx = 670*i
        pair = [rows[effect,k] for k in ("direct","searched")]
        b = chess.Board(pair[0]["fen"])
        same = ["d5c7","e5e6"] if not i else ["b2d2","b2a1"]
        assert [r["uci"] for r in pair]==same
        title = "Search saved the queen" if not i else "Search fell for the rook"
        write(ax,dx+36,36,title,36)
        write(ax,dx+39,82,["Move 29    ·    White to play","Move 16    ·    Black to play"][i],
              25,SOFT,True)
        tint = ({"d5":CLAY,"c7":CLAY,"e5":"#ECD79F","e6":MOSS,"f7":"#D1DFE9"}
                if not i else {"b2":"#ECD79F","d2":MOSS,"a1":CLAY,"d4":"#D1DFE9","b3":"#D1DFE9"})
        pos = draw_board(ax,dx+49,119,38,b.fen(),tint)
        if not i:
            curved(ax,pos("d5"),pos("c7"),RUST,-.14,8)
            curved(ax,pos("e5"),(pos("e6")[0],pos("e6")[1]-8),PINE,0,6)
            curved(ax,pos("f7"),pos("e5"),NAVY,-.28,8,2.,True)
        else:
            curved(ax,pos("b2"),pos("d2"),PINE,.11,8)
            curved(ax,pos("b2"),pos("a1"),RUST,0,7)
            curved(ax,pos("d4"),pos("b3"),NAVY,-.26,8,2.,True)
        txt=dx+388
        for j,r in enumerate(pair):
            top=135+j*164
            col=PINE if j!=i else RUST
            move = b.parse_uci(r["uci"])
            played = b.san(move)
            next_board=b.copy()
            next_board.push(move)
            reply = next_board.san(next_board.parse_san(r["pv"].split()[2]))
            write(ax,txt,top,["Before search","After 400 paths"][j],24,SOFT)
            write(ax,txt,top+41,played,35,col,True)
            write(ax,txt+151,top+41,f"{float(r['expected']):.3f}",32,col)
            notes = [
                [("…Nxe5 takes White’s","queen on e5."),
                 ("…Kf8 follows.","The queen is safe.")],
                [("Nxd2 trades queens.","Black keeps the edge."),
                 ("Nb3 attacks the queen.","White is back in it.")]]
            lines = notes[i][j]
            assert reply in ("Nxe5","Kf8","Nxd2","Nb3")
            for k,phrase in enumerate(lines):
                write(ax,txt,top+88+29*k,phrase,21,NAVY if j==i else INK,hand=(j==i))
        x0,x1=dx+67,dx+604
        y=515
        line(ax,(x0,y),(x1,y),RULE,1.5)
        for k in [0,.5,1]:
            x=x0+k*(x1-x0)
            line(ax,(x,y-6),(x,y+6),SOFT,1)
            write(ax,x,y+30,["0 points","½ point","1 point"][int(k*2)],20,SOFT,center=True)
        a,z = (x0+(x1-x0)*float(r["expected"]) for r in pair)
        color=PINE if not i else RUST
        curved(ax,(a,y),(z,y),color,0,2,2.1)
        ax.add_patch(Circle((a,y),5,fc=PAPER,ec=color,lw=2,zorder=11))
        gain=float(pair[1]["expected"])-float(pair[0]["expected"])
        write(ax,(a+z)/2,y-24,f"{gain:+.3f} points".replace("-","−"),24,color,True,True)
    line(ax,(36,577),(1302,577),RULE,1)
    write(ax,37,601,"B before self-play    ·    Stockfish estimated the mover’s expected points at 250,000 nodes per candidate.",21,INK)
    write(ax,37,633,"The dashed arrow shows the reply to the lower-scoring choice in each position.",21,NAVY,True)
    save(fig,RUN/"figures"/"search_stories")


if __name__=="__main__":
    main()
