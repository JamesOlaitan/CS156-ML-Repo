"""Generate editable Excalidraw scene and matching hand-drawn print export."""
from pathlib import Path
import json
import math
import os
import random

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Polygon

HERE = Path(__file__).resolve().parent
rng = random.Random(156)
WIDTH, HEIGHT = 1160, 490
colors = {"archive": ("#35665c", "#eaf2ed"), "model": ("#39598a", "#edf1f7"),
          "coach": ("#925137", "#fbefe5"), "extension": ("#6a6762", "#f7f5ef")}
elements = []
fig, ax = plt.subplots(figsize=(12, 12 * HEIGHT / WIDTH))
fig.subplots_adjust(0, 0, 1, 1)
ax.set(xlim=(0, WIDTH), ylim=(HEIGHT, 0), aspect="equal")
ax.axis("off")
font_path = Path(os.environ.get("VIRGIL_TTF", HERE / "Virgil.ttf"))
font = FontProperties(fname=font_path) if font_path.is_file() else FontProperties(family="DejaVu Sans")


def element(ident, kind, x, y, width, height, stroke, fill="transparent", **more):
    data = dict(id=ident, type=kind, x=x, y=y, width=width, height=height, angle=0,
                strokeColor=stroke, backgroundColor=fill, fillStyle="solid", strokeWidth=2,
                strokeStyle="solid", roughness=1.25, opacity=100, groupIds=[], frameId=None,
                index=f"a{len(elements):02d}", roundness=None, seed=rng.randrange(1,2**31),
                version=1, versionNonce=rng.randrange(1,2**31), isDeleted=False,
                boundElements=[], updated=0, link=None, locked=False)
    data.update(more)
    elements.append(data)


def text(ident, x, y, content, size, color):
    width = max(len(line) for line in content.splitlines()) * size * .57
    element(ident, "text", x, y, width, size * 1.25 * len(content.splitlines()), color,
            text=content, originalText=content, fontSize=size, fontFamily=1, textAlign="left",
            verticalAlign="top", containerId=None, autoResize=True, lineHeight=1.25)
    for i, line in enumerate(content.splitlines()):
        ax.text(x, y+size*1.25*i+1.5, line, fontproperties=font, size=size*.73,
                color=color, va="top", ha="left")


def sketch(points, color, width=1.3, dashed=False):
    pts = []
    for (x,y), (j,k) in zip(points, points[1:]):
        pts.append((x,y))
        for i in range(1, max(2, round(math.hypot(j-x, k-y)/42))):
            parts = max(2, round(math.hypot(j-x, k-y)/42))
            ratio = i/parts
            pts.append((x+(j-x)*ratio+rng.uniform(-1.3,1.3),
                        y+(k-y)*ratio+rng.uniform(-1.3,1.3)))
    pts.append(points[-1])
    ax.plot(*zip(*pts), color=color, lw=width, linestyle="--" if dashed else "-",
            solid_capstyle="round", solid_joinstyle="round")


boxes = {}


def box(ident, x, y, heading, body, style, width=306, height=105):
    stroke, fill = colors[style]
    dashed = style == "extension"
    corners = [(x,y),(x+width,y),(x+width,y+height),(x,y+height),(x,y)]
    ax.add_patch(Polygon(corners, color=fill, linewidth=0))
    sketch(corners, stroke, dashed=dashed)
    element(ident, "rectangle", x, y, width, height, stroke, fill, roundness={"type":3},
            strokeStyle="dashed" if dashed else "solid")
    text(ident+"-heading", x+15, y+9, heading, 23, stroke)
    text(ident+"-body", x+15, y+43, body, 18, "#222e30")
    boxes[ident] = (x,y,width,height)


def arrow(ident, points, dashed=False):
    color = "#675f50"
    sketch(points, color, width=1.4, dashed=dashed)
    x,y = points[0]
    a,b = points[-1]
    p,q = points[-2]
    angle = math.atan2(b-q, a-p)
    tip = [(a-11*math.cos(angle-.55),b-11*math.sin(angle-.55)), (a,b),
           (a-11*math.cos(angle+.55),b-11*math.sin(angle+.55))]
    sketch(tip, color, width=1.3)
    element(ident, "arrow", x, y, max(i for i,j in points)-min(i for i,j in points),
            max(j for i,j in points)-min(j for i,j in points), color,
            points=[[i-x,j-y] for i,j in points], lastCommittedPoint=None, startBinding=None,
            endBinding=None, startArrowhead=None, endArrowhead="arrow", elbowed=False,
            strokeStyle="dashed" if dashed else "solid")


text("archive-label", 34, 17, "Rebuild my games", 29, colors["archive"][0])
text("model-label", 425, 17, "Compare predictions", 29, colors["model"][0])
text("coach-label", 816, 17, "Review and practice", 29, colors["coach"][0])

box("archive", 35, 59, "Chess.com archive", "My Bullet and Rapid games\nwith clock annotations", "archive")
box("replay", 35, 209, "Replay each move", "Pre-move board and clock\nStockfish grades my move", "archive")
box("split", 35, 359, "Split by whole games", "Train on older games\nSave recent games for test", "archive")

box("scratch", 427, 59, "Train risk models", "Dense, trees and CNN\nAdd move history and graphs", "model")
box("maia", 427, 209, "Adapt Maia-2", "Frozen or fine-tuned encoder\nPredict risk and likely moves", "model")
box("heldout", 427, 359, "Compare on new games", "Pick settings on validation\nScore the same test positions", "model")

box("weakness", 819, 59, "Map recurring mistakes", "Compare tactical situations\nCheck moves with Stockfish", "coach")
box("time", 819, 209, "Study decision time", "Read my rated puzzle history\nPlan a fresh deadline test", "coach")
box("curriculum", 819, 359, "Test practice over time", "Choose drills and record gains\nLearn from repeated practice", "extension")

for i, x in enumerate((188,580,972)):
    arrow(f"vertical-{i}-a", [(x,171),(x,202)])
    arrow(f"vertical-{i}-b", [(x,321),(x,352)], dashed=i == 2)
arrow("from-split", [(348,412),(378,412),(378,112),(419,112)])
arrow("to-map", [(740,412),(770,412),(770,112),(811,112)])
scene = {"type":"excalidraw", "version":2, "source":"https://excalidraw.com",
         "elements":elements, "appState":{"viewBackgroundColor":"#ffffff","gridSize":None}, "files":{}}
(HERE / "workflow.excalidraw").write_text(json.dumps(scene, indent=2) + "\n")
fig.savefig(HERE / "workflow.png", dpi=200, facecolor="white")
