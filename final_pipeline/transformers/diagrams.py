"""Draw signed numeric examples from the trained models, in the talk's board style."""
import json
import math
from pathlib import Path
import chess
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import Rectangle, Polygon, Circle

from .model import RUN

PAPER, INK, SOFT, RULE = "#FBF8F0","#252921","#68685A","#B2AC9A"
PINE,RUST,MOSS,CLAY = "#275B47","#8B4B2B","#DCE7D8","#EBD5C3"
LIGHT,DARK = "#FFFDF6","#DFD7C4"
FONTS = {f.name for f in fm.fontManager.ttflist}
SERIF = "Georgia" if "Georgia" in FONTS else "DejaVu Serif"
HAND = "Bradley Hand" if "Bradley Hand" in FONTS else "DejaVu Sans"
mpl.rcParams.update({"pdf.fonttype":42,"figure.facecolor":PAPER})

# Adapted from James's December 10 lightning talk. All points are local coordinates.
PIECES = {
 "p":[(2.5,19),(4,16),(6.5,15),(8,11),(6.6,9),(6.1,6.7),(7.1,4.4),(9.5,3.5),
      (11.9,4.4),(12.9,6.7),(12.4,9),(11,11),(12.5,15),(15,16),(16.5,19)],
 "n":[(2,19),(4.5,15.4),(8,13),(11,8.5),(6.9,10.2),(3.3,10),(3.1,8.1),(8.1,4.2),
      (9,1.5),(11.5,4),(14,4.6),(16.7,8),(17.2,13.5),(16,19)],
 "b":[(2,19),(4.2,16),(7,14.9),(7.7,13.3),(5,10.8),(5.8,8.4),(9.5,4.3),(13.2,8.4),
      (14,10.8),(11.3,13.3),(12,14.9),(15,16),(17,19)],
 "r":[(2,19),(3.5,16),(5,15.5),(6.6,8.6),(4.3,7),(4.3,2.8),(7,2.8),(7,5),(8.4,5),
      (8.4,2.8),(10.6,2.8),(10.6,5),(12.1,5),(12.1,2.8),(14.7,2.8),(14.7,7),
      (12.4,8.6),(14,15.5),(15.5,16),(17,19)],
 "q":[(2,19),(3.5,16),(5.8,14.5),(3.1,5),(6.6,9),(7,3.4),(9.5,8.5),(12,3.4),
      (12.4,9),(15.9,5),(13.2,14.5),(15.5,16),(17,19)],
 "k":[(2,19),(4,16),(6.1,15),(3.9,9),(4.4,7),(6.4,6.3),(9.5,9),(12.6,6.3),
      (14.6,7),(15.1,9),(12.9,15),(15,16),(17,19)]
}


def canvas(w,h):
    fig = plt.figure(figsize=(w/100,h/100))
    ax=fig.add_axes([0,0,1,1], xlim=(0,w),ylim=(h,0))
    ax.set_axis_off()
    return fig,ax


def write(ax,x,y,text,size=18,color=INK,hand=False,center=False):
    ax.text(x,y,text,fontfamily=HAND if hand else SERIF,fontsize=size*.72,
            fontweight="bold" if hand else "normal",
            ha="center" if center else "left",va="center",color=color)


def line(ax,a,b,color=INK,width=1,**kw):
    ax.plot([a[0],b[0]],[a[1],b[1]],color=color,lw=width,**kw)


def arrow(ax,a,b,color,pad=10,lw=1.7):
    ax.annotate("",xy=b,xytext=a,arrowprops=dict(arrowstyle="-|>",mutation_scale=11,
        color=color,lw=lw,shrinkA=pad,shrinkB=pad))


def draw_board(ax,x,y,c,fen,highlights):
    def pos(s):
        if isinstance(s,str):
            s=chess.parse_square(s)
        return x+c*(chess.square_file(s)+.5),y+c*(7.5-chess.square_rank(s))
    w=8*c
    ax.add_patch(Polygon([(x,y),(x+w,y),(x+w+7,y+8),(x+w+7,y+w+8),
                          (x+7,y+w+8),(x,y+w)],fc="#EEE8D9",ec=INK,lw=.9))
    for j in range(3,int(w),6):
        line(ax,(x+j,y+w),(x+j+6,y+w+7),RULE,.5)
        line(ax,(x+w,y+j),(x+w+6,y+j+7),RULE,.5)
    for r in range(8):
        for f in range(8):
            sq=chess.square_name(chess.square(f,7-r))
            fill=highlights.get(sq,DARK if (r+f)%2 else LIGHT)
            ax.add_patch(Rectangle((x+c*f,y+c*r),c,c,fc=fill,ec="#988F7C",lw=.42))
        write(ax,x+c*(r+.5),y+w+25,chr(97+r),18,SOFT,center=True)
        write(ax,x-18,y+c*(r+.5),str(8-r),18,SOFT,center=True)
    ax.add_patch(Rectangle((x,y),w,w,fc="none",ec=INK,lw=1))
    for sq,pc in chess.Board(fen).piece_map().items():
        px,py = pos(sq)
        trans = lambda a,b:(px+(a-9.5)*c/23,py+(b-10)*c/23)
        fill,edge=(LIGHT,INK) if pc.color else (INK,LIGHT)
        p=pc.symbol().lower()
        ax.add_patch(Polygon([trans(a,b) for a,b in PIECES[p]],fc=fill,ec=INK,lw=.95,joinstyle="round"))
        if p=="n":
            ax.add_patch(Circle(trans(10,6.3),1,fc=edge,ec="none"))
        if p=="b":
            line(ax,trans(8.5,11),trans(11.5,7.5),edge,.9)
            ax.add_patch(Circle(trans(9.5,3),1.7,fc=fill,ec=INK,lw=.8))
        if p=="k":
            line(ax,trans(9.5,.4),trans(9.5,8.7),INK,1.5)
            line(ax,trans(6.3,3.3),trans(12.6,3.3),INK,1.5)
        if p=="q":
            for a,b in ((3,4.5),(7,2.5),(12,2.5),(16,4.5)):
                ax.add_patch(Circle(trans(a,b),1.4,fc=fill,ec=INK,lw=.7))
        line(ax,trans(4.1,16.7),trans(14.9,16.7),edge,.75)
    return pos


def save(fig,path):
    for ext in ["pdf","png"]:
        fig.savefig(path.with_suffix("."+ext),dpi=145)
    plt.close(fig)


def decoder():
    data=json.loads((RUN/"bishop.json").read_text())["decoder"]
    mass=data["original"]["legal_mass"]
    fig,ax=canvas(1280,537)
    write(ax,40,40,"Why did the decoder take with the bishop?",39)
    write(ax,55,93,"White to move, turn 11",23,hand=True)
    at=draw_board(ax,54,116,42,data["fen"],{"g2":MOSS,"e2":CLAY,"f3":"#D8CCAF","c4":"#EDDEC6"})
    # Break the dotted line at the pieces.
    a,b=at("e2"),at("c4")
    line(ax,(a[0]-11,a[1]-11),(b[0]+10,b[1]+10),INK,1.1,ls=(0,(2,3)))
    for s,color in [("e2",RUST),("g2",PINE)]:
        arrow(ax,at(s),at("f3"),color,8)
    columns=(525,755,975,1175)
    for x,title in zip(columns,["Start square","Then choose f3","Whole move","Legal share"]):
        write(ax,x,102,title,22,hand=True,center=True)
    line(ax,(442,129),(1242,129),RULE,.8)
    for i,(src,title,col,explain) in enumerate([
        ("e2","Bishop on e2",RUST,"Once the bishop leaves e2, Black’s knight can take my pawn on c4."),
        ("g2","Pawn on g2",PINE,"The bishop stays on e2 and can take back on c4.")]):
        y=169+155*i
        v=data["moves"][src+"f3"]
        write(ax,442,y,title,25,col,True)
        for x,term in zip(columns,["p_source","p_target","raw_p","legal_p"]):
            write(ax,x,y+43,f"{100*v[term]:.2f}%",28,col,center=True)
        for x,op in [(640,"×"),(865,"≈")]:
            write(ax,x,y+43,op,28,INK,center=True)
        arrow(ax,(1044,y+43),(1105,y+43),col,1)
        write(ax,442,y+86,explain,21,INK)
    line(ax,(442,443),(1242,443),RULE,.8)
    write(ax,442,470,f"The {data['legal_count']} legal moves received {100*mass:.2f}% in total.",21,SOFT)
    write(ax,442,502,"I divided each legal move’s probability by that total.",21,SOFT)
    save(fig,RUN/"decoder_board")


def checks():
    folder=RUN.parents[1]/"clocks/results"
    data=json.loads((folder/"examples.json").read_text())["examples"]
    fig,ax=canvas(1360,583)
    write(ax,38,40,"What did the check cost me?",39)
    line(ax,(680,90),(680,505),RULE,.8)
    for i,(rid,turn) in enumerate([("187564465838:60",31),("187584201078:102",52)]):
        r=data[rid]
        x=58+680*i
        write(ax,x-12,98,f"White to move, turn {turn}",23,hand=True)
        write(ax,x-12,130,f"My clock after moving    {r['own_s']:.1f} s       Opponent    {r['opponent_s']:.1f} s",20,SOFT)
        m,n=r["played_uci"],r["alternative_uci"]
        at=draw_board(ax,x,174,35,r["fen"],{m[2:]:CLAY,n[2:]:MOSS})
        for j,(tag,mv,color) in enumerate([("played",m,RUST),("alternative",n,PINE)]):
            arrow(ax,at(mv[:2]),at(mv[2:]),color,6)
            y=187+153*j
            name="My move" if not j else "Alternative"
            write(ax,x+322,y,name+"   "+r[tag],25,color,True)
            write(ax,x+322,y+40,f"Score   {r[tag+'_deep']['expected']:.3f}",22)
            write(ax,x+322,y+76,f"Reply estimate   {r[tag+'_reply']:.2f} s",21)
        write(ax,x-12,514,f"My opponent took {r['actual_reply_s']:.1f} s to reply. I "+("lost" if i==0 else "won")+" on time.",22)
    line(ax,(38,544),(1322,544),RULE,.8)
    write(ax,38,565,"Stockfish estimated my expected game points at 250,000 nodes. The reply model used the same clocks for both moves.",18,SOFT)
    save(fig,folder/"checks")


if __name__=="__main__":
    decoder()
    checks()
