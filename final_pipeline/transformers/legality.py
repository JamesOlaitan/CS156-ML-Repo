"""Sensitivity to output vocabulary and to the extra unrestricted loss."""
import chess
import numpy as np
import pandas as pd
import torch

from final_pipeline.clocks.evaluate import cluster_info
from final_pipeline.engine import MOVES, encode
from . import load_model, absolute
from .audit import unseen
from .model import RUN


@torch.inference_mode()
def run():
    torch.set_num_threads(2)
    table = pd.read_csv(RUN/"moves.csv.gz")
    table = table[table.split=="test"].copy()
    raw = {r["row_id"]:chess.Board(r["fen"]) for r in unseen() if r["split"]=="test"}
    # Every encoder score already belongs to the 1,880-move vocabulary.
    table["same_vocab_uci"]=table.raw_uci.copy()
    for variant in ("primary","masked"):
        net=load_model("decoder",variant=variant)
        which=table.model.eq("decoder_"+variant)
        boards=[raw[key] for key in table.loc[which,"row_id"]]
        batch=torch.from_numpy(np.stack([encode(b) for b in boards]))
        indices=[]
        for block in batch.split(128):
            logits=net(block)[0]
            indices.extend(logits.index_select(1,net.slots).argmax(1).tolist())
        table.loc[which,"same_vocab_uci"]=[absolute(MOVES[i],b) for i,b in zip(indices,boards)]
    table["same_vocab_legal"]=[b.is_legal(chess.Move.from_uci(move)) for b,move in
        ((raw[row.row_id],row.same_vocab_uci) for row in table.itertuples())]
    table["raw_legal"]=~table.repaired
    assert (table.same_vocab_legal | ~table.raw_legal).all()
    summary=[]
    for name,group in table.groupby("model"):
        data=dict(model=name,positions=len(group),common_legal=int(group.same_vocab_legal.sum()),
                  raw_legal=int(group.raw_legal.sum()),matches=int(group.top1.sum()),
                  median_first_legal_rank=group.legal_rank.median())
        data.update(group.raw_reason.value_counts().to_dict())
        summary.append(data)
    output=pd.DataFrame(summary).fillna(0)
    output.to_csv(RUN/"legality.csv",index=False)
    print(output.to_string(index=False))
    groups={n:g.set_index("row_id").sort_index() for n,g in table.groupby("model")}
    pairs=[]
    for u,v in [("encoder_primary","encoder_masked"),("decoder_primary","decoder_masked"),
                ("encoder_primary","decoder_primary")]:
        a,b=groups[u],groups[v]
        assert a.index.equals(b.index)
        for field in ["raw_legal","same_vocab_legal","top1","top3","nll"]:
            diff=a[field].astype(float)-b[field].astype(float)
            paired=cluster_info(a,diff)
            pairs.append(dict(model=u,reference=v,field=field,n=len(diff),games=a.game_id.nunique(),
                            difference=paired["mean"],low=paired["ci95"][0],high=paired["ci95"][1]))
    pd.DataFrame(pairs).to_csv(RUN/"legality_contrasts.csv",index=False)


if __name__=="__main__":
    run()
