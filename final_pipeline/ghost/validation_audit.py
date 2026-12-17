"""Paired validation sensitivity. A one-board change can reverse a 64-game average."""
import pandas as pd

from .costs import THEMES
from .evaluate import comparative
from .player import HERE


def run():
    frame = pd.read_csv(HERE/"validation_isolated.csv.gz",dtype={"id":str,"source_game":str})
    out = []
    for (fmt,theme),group in frame[frame.theme.isin(THEMES)].groupby(["format","theme"]):
        for teacher in ("A","B"):
            isolate = teacher+"_"+theme
            for a,b in [(isolate,"original"),(isolate,"general_"+teacher),("teacher_"+teacher,"original")]:
                stats = comparative(group,a,b)
                tab = group.pivot(index="id",columns="model",values="move")
                losses = group.pivot(index="id",columns="model",values="loss")
                diff = losses[b]-losses[a]
                left_out = (diff.sum()-diff)/(len(diff)-1)
                out.append({"format":fmt,"theme":theme,**stats,
                            "different_choices":int((tab[a]!=tab[b]).sum()),
                            "min_omit_one_gain":left_out.min(),"max_omit_one_gain":left_out.max()})
    pd.DataFrame(out).to_csv(HERE/"validation_contrasts.csv",index=False)


if __name__=="__main__":
    run()
