"""A worked, reproducible diagram of e2 reading c4 and the downstream intervention."""
import json
from matplotlib.patches import Rectangle, Circle
from .model import RUN
from .diagrams import PAPER, INK, SOFT, RULE, PINE, RUST, MOSS, CLAY
from .diagrams import canvas, write, line, arrow, draw_board, save


def num(v,n=4):
    return f"{v:.{n}f}".replace("-", "−")


def percent(v):
    return f"{100*v:.2f}%"


def board_example(d):
    e,c = d["squares"]["e2"],d["squares"]["c4"]
    a = d["e2_reads_c4"]
    fig,ax=canvas(1100,820)
    write(ax,32,40,"What does the bishop on e2 read from c4?",37)
    write(ax,49,87,f"First block, head {d['head']+1} of 4",23,hand=True)
    pos=draw_board(ax,49,119,35,d["fen"],{"e2":CLAY,"c4":MOSS,"f3":"#D6CCB3"})
    arrow(ax,pos("c4"),pos("e2"),PINE,pad=9)
    # Two nonzero entries, and two learned offsets, yield a single token component.
    write(ax,379,93,"1    Turn each square’s 18 flags into 40 numbers.",26,RUST,True)
    write(ax,379,137,"Only the bishop and constant flags are on at e2.",23)
    terms=[*e["embedding_terms"],e["embedding_bias"],e["position"],e["token"][0]]
    tx=[431,565,698,835,999]
    for j,(x,title,term) in enumerate(zip(tx,["Bishop","Constant","Bias","Square e2","First number"],terms)):
        write(ax,x,180,title,20,SOFT,center=True)
        write(ax,x,219,num(term if j in [0,4] else abs(term)),25,RUST if j==4 else INK,center=True)
        if j>0:
            op = "=" if j==4 else "−" if term<0 else "+"
            write(ax,(x+tx[j-1])/2,219,op,26,center=True)
    write(ax,379,267,"After normalizing all 40 together, that entry is "+num(e["normalized"][0])+".",22)
    line(ax,(379,298),(1065,298),RULE,.7)
    write(ax,379,332,"2    Compare the bishop’s query with the pawn’s key.",25,PINE,True)
    write(ax,379,376,"I rounded the projections below for display.",23)
    write(ax,379,411,"Multiply the aligned entries and add all ten products.",23)
    # Keep all coordinates legible at page width.
    for i,(label,row,ink,fill) in enumerate([("e2 query",e["query"],RUST,CLAY),("c4 key",c["key"],PINE,MOSS)]):
        y = 476+47*i
        write(ax,38,y,label,25,ink,True)
        for j,v in enumerate(row):
            x=191+87.3*j
            ax.add_patch(Rectangle((x,y-21),84.3,42,fc=fill,ec="none"))
            write(ax,x+42,y,num(v,2),22,ink,center=True)
    write(ax,38,584,"Score",25,hand=True)
    write(ax,191,584,f"{num(a['dot'])} / √10  +  {num(a['relative_bias'])}  =  {num(a['attention_score'])}",25)
    write(ax,617,584,"The extra term is for two left, two up.",22,SOFT)
    write(ax,38,631,"Weight",25,PINE,True)
    write(ax,191,631,f"exp({num(a['attention_score'])})  /  {num(a['denominator'])}  =  {percent(a['weight'])}",25,PINE)
    write(ax,617,631,"All 64 squares share the denominator.",22,SOFT)
    line(ax,(35,670),(1065,670),RULE,.7)
    write(ax,38,706,"3    Weight the value from c4, then add the other 63 contributions.",26,hand=True)
    write(ax,38,750,"First entry of this head",22,SOFT)
    write(ax,350,750,f"{num(a['weight'])} × ({num(a['value0'])})   +   {num(a['other_63'],5)} from the other 63   =   {num(a['context0'],5)}",23,PINE)
    write(ax,38,790,"New first entry at e2",22,SOFT)
    write(ax,350,790,f"{num(e['token'][0])}   +   {num(e['attention_out'])} from all heads   +   {num(e['mix_out'])} from the MLP   =   {num(e['block_out'])}",22,RUST)
    save(fig,RUN/"attention_board")


def changes(d):
    # Show the two source queries, largest removals, and high-weight controls.
    bishop,pawn=d["controls"]
    cases=[d["change_c4_weight"][0],bishop["largest_effect"],bishop["highest_weight"],pawn["largest_effect"]]
    old=d["normal"]["bishop_p"]
    fig,ax=canvas(1120,478)
    write(ax,34,40,"Does more attention mean more influence?",35)
    write(ax,36,88,"I removed one connection at a time and let the other 63 weights add up to one again.",23)
    for x,title in [(37,"Square pair"),(210,"Head"),(323,"Original weight"),(665,"Chance of Bxf3 after removal")]:
        write(ax,x,140,title,25,hand=True)
    line(ax,(35,168),(1085,168),RULE,.8)
    # Common scale, 40–75%, for the before/after comparison.
    xx=lambda v:661+(v-.4)*1050
    origin=xx(old)
    line(ax,(origin,172),(origin,362),SOFT,.85,ls=(0,(3,3)))
    for i,r in enumerate(cases):
        y=199+47*i
        ink=RUST if r["query"]=="e2" else PINE
        write(ax,37,y,f"{r['query']} reads {r['key']}",23,ink)
        write(ax,237,y,str(r["head"]+1),23,center=True)
        write(ax,319,y,percent(r["weight"]),23)
        ax.add_patch(Rectangle((417,y-7.6),155,15.2,fc="#E6DFCF",ec="none"))
        ax.add_patch(Rectangle((417,y-7.6),155*r["weight"],15.2,fc=ink,ec="none"))
        end=xx(r["bishop_p"])
        side=1 if end>origin else -1
        line(ax,(origin,y),(end,y),ink,2.1)
        ax.add_patch(Circle((end,y),5.4,fc=ink,ec="none",zorder=4))
        # Leave the shared baseline visible for the tiny d1 effect.
        write(ax,end+side*56,y,percent(r["bishop_p"]),23,ink,center=True)
    write(ax,origin,382,"Original  "+percent(old),21,SOFT,center=True)
    line(ax,(35,409),(1085,409),RULE,.8)
    changes=sum(x["new_choice"] for x in d["controls"])
    assert changes==1 and cases[-1]["winner"]=="g2f3"
    write(ax,36,444,"Of 512 connections I tested, only the last one shown here switched the top move to gxf3.",23)
    save(fig,RUN/"attention_changes")


if __name__=="__main__":
    data=json.loads((RUN/"attention.json").read_text())
    board_example(data)
    changes(data)
