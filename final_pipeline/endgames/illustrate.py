"""Draw the first sampled win and save, fixed before comparing models."""
import os
import tempfile
from pathlib import Path
import chess
import json
from .panel import HERE,PANEL
os.environ.setdefault("MPLCONFIGDIR",str(Path(tempfile.gettempdir())/"endgame_plot_156"))
from ..transformers.diagrams import canvas, draw_board, line, write, save, PINE, RUST, MOSS, CLAY, INK, RULE, SOFT


def arrow(ax,start,stop,color,dashed=False):
    ax.annotate("",xy=stop,xytext=start,arrowprops=dict(
        arrowstyle="-|>",color=color,lw=2,shrinkA=8,shrinkB=3,
        ls=(0,(2.8,2.1)) if dashed else "-",mutation_scale=15),zorder=10)


def main():
    one,two = json.loads(PANEL.read_text())[:2]
    assert {one["san"][m] for m,v in one["move_wdl"].items() if v==2}=={"Ke4","Kf4","Kg4"}
    assert {two["san"][m] for m,v in two["move_wdl"].items() if v==0}=={"Kb7"}
    b=chess.Board(two["fen"])
    for move in ["Kb7","c8=Q+","Kxc8"]:
        b.push_san(move)
    assert b.is_insufficient_material()
    fig,ax=canvas(1340,434)
    line(ax,(663,10),(663,423),RULE,1)
    for i,item in enumerate((one,two)):
        x = 43+675*i
        write(ax,x-8,27,["White to play    ·    Keep the win","Black to play    ·    Save the draw"][i],31,INK,True)
        highlights = ({"e4":"#F0D89A","f4":MOSS,"g4":MOSS} if not i else
                      {"a7":CLAY,"b7":MOSS,"c8":"#D6DEED"})
        at=draw_board(ax,x,62,39,item["fen"],highlights)
        if i==0:
            for dest in ["e4","f4","g4"]:
                arrow(ax,at("f3"),at(dest),PINE)
            arrow(ax,at("e3"),at("e4"),RUST)
            notes=[("Ke4, Kf4 or Kg4",["The king gets in","front of the pawn.","All three moves win."]),
                   ("e4",["Moving the pawn to","e4 instead allows","…Ke7 and a draw."])]
        else:
            arrow(ax,at("a8"),at("b7"),PINE)
            arrow(ax,at("a8"),at("a7"),RUST)
            arrow(ax,at("c7"),at("c8"),"#345477",True)
            notes=[("…Kb7",["If White promotes,","c8=Q+ Kxc8 leaves","just the kings."]),
                   ("…Ka7",["After c8=Q, Black","cannot take the","new queen."])]
        for j,(move,words) in enumerate(notes):
            y = 90+164*j
            write(ax,x+354,y,move,31,[PINE,RUST][j],True)
            for k,phrase in enumerate(words):
                write(ax,x+354,y+42+29*k,phrase,23)
    save(fig,HERE/"examples")


if __name__=="__main__":
    main()
