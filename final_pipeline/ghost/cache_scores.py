"""Optional CPU preparation after validation. Cache move scores without aggregating any outcomes."""
import json

import pandas as pd
import torch

from .history import HERE,read
from .player import Ghost, FORMATS
from .referee import Referee
from .prepare import EVAL
from .study import Panel
from .costs import THEMES


def run():
    # Only policies already frozen at the end of isolated teaching are used here.
    assert (HERE/"selection.json").is_file()
    archive = read().set_index("row_id")
    initial = pd.read_csv(HERE/"imitation_rows.csv.gz")
    with Referee() as sf:
        for j,(rid,grp) in enumerate(initial[initial.split.eq("test")].groupby("row_id"),1):
            row = archive.loc[rid]
            for code in sorted(set(grp.top_uci)|{row.move_uci}):
                sf.score(row.fen,code)
            if j%250==0:
                print("Historical boards",j,flush=True)
        panel = Panel(EVAL)
        idx = panel.data.index.to_numpy()
        for label in ("A","B","encoder","decoder"):
            for p,code in zip(panel.rows,panel.teacher(label)["moves"],strict=True):
                sf.score(p["fen"],code)
            print("Teacher roots cached",label,flush=True)
        for label in ["original","general_A","general_B",*[f"{t}_{theme}" for t in ("A","B") for theme in THEMES]]:
            player = Ghost(label)
            for fmt in FORMATS:
                for p,code in zip(panel.rows,panel.choices(fmt,idx,player.model),strict=True):
                    sf.score(p["fen"],code)
            print("Frozen roots cached",label,flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    run()
