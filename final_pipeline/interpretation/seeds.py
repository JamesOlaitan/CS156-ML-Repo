"""Same-route and cross-route CKA for the two independent early seeds."""
import torch

from ..engine import load_model
from ..engine.network import RUN
from .panel import OUT, Panel
from .probes import cka, features, write, score


def run():
    torch.set_num_threads(1)
    records,similarity = [],[]
    for kind in ["personal","tactics"]:
        panel = Panel(kind)
        for stage in [0,1,2]:
            matrices = {}
            for arm in ["A","B"]:
                for seed,root in [(156,RUN),(8156,RUN/"replicate")]:
                    path = root/arm/f"r{stage:03}.pt" if stage else (
                        root/"init.pt" if arm=="A" else root/"supervised.pt")
                    model = load_model(path)
                    name = f"{arm}{seed}"
                    matrices[name] = []
                    for layer,x,gram in features(model,panel):
                        rows,_ = score(panel,x,name,stage,layer)
                        records.extend(rows)
                        matrices[name].append(gram)
            for a,b in [("A156","A8156"),("B156","B8156"),("A156","B156"),
                        ("A8156","B8156"),("A156","B8156"),("A8156","B156")]:
                similarity.extend(cka(panel,matrices[a],matrices[b],stage,f"{a}_{b}"))
    write(OUT/"seeds_probes.csv",records)
    write(OUT/"seeds_cka.csv",similarity)


if __name__=="__main__":
    run()
