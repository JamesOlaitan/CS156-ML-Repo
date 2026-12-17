"""Compare the immutable original, a recent update, and generic Maia-2 on new games."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..ghost.choices import pairs
from ..ghost.fit import (SEED, BATCH, HEAD_LR, TAIL_LR, MOVE_WEIGHT, CLOCKS, batches, predictions, scores,
                         binary_loss, move_loss)
from ..ghost.player import (Ghost, HERE as GHOST, FORMATS, VOCAB, backbone, mirror_move, context,
                           snapshot,restore)
from .ingest import HERE,CACHE
from maia_features import get_cache,load_rows

SOURCE = GHOST/"weights"/"original.pt"
UPDATED = HERE/"weights"/"updated.pt"


class NewGames:
    """A different data directory and frozen historical transformations."""
    def __init__(self):
        self.rows = load_rows(HERE/"positions.csv.gz")
        assert self.rows.player_elo.notna().all()
        self.cache = get_cache(self.rows,backbone(),CACHE,64,"cpu")
        self.labels = torch.tensor(self.rows.substantial_mistake.to_numpy(),dtype=torch.float32)
        self.extra = {}
        for fmt,info in Ghost().metadata.items():
            self.extra[fmt] = context(self.rows[CLOCKS].to_numpy(),info["clock"])

    def ids(self,fmt,split=None,novel=False):
        mask = self.rows["format"].eq(fmt)
        if split:
            mask &= self.rows.split.eq(split)
        if novel:
            mask &= self.rows.novel
        return np.flatnonzero(mask)

    def inputs(self,idx):
        x = self.cache["prefix_tokens"][self.cache["indices"][idx]]
        fmt = self.rows["format"].iat[int(idx[0])]
        return x,self.extra[fmt][idx],self.cache["legal"][idx],self.cache["target"][idx]


def update(data,fmt,train=None,val=None):
    torch.manual_seed(SEED)
    order = np.random.default_rng(SEED)
    base = Ghost().model
    model = Ghost().model
    if train is None:
        train = data.ids(fmt,"train",True)
    if val is None:
        val = data.ids(fmt,"validation",True)
    opt = torch.optim.AdamW([
        {"params":list(model.risk[fmt].parameters())+list(model.moves[fmt].parameters()),
         "lr":HEAD_LR,"weight_decay":.01},
        {"params":model.tails[fmt].parameters(),"lr":TAIL_LR,"weight_decay":0.},
    ],foreach=False)
    baseline = scores(predictions(data,base,fmt,val))
    curve = [{"format":fmt,"epoch":0,**baseline}]
    best = (float("inf"),None,None)
    for epoch in range(1,13):
        model.train()
        for ids in batches(order.permutation(train)):
            tokens,time,mask,target = data.inputs(ids)
            risk,policy = model(fmt,time,tokens)
            loss = binary_loss(risk,data.labels[ids])+ MOVE_WEIGHT * move_loss(policy,mask,target).mean()
            opt.zero_grad(set_to_none=True)
            (len(ids)/BATCH*loss).backward()
            opt.step()
        metrics = scores(predictions(data,model,fmt,val))
        curve.append({"format":fmt,"epoch":epoch,**metrics})
        if metrics["nll"]<best[0]:
            best = (metrics["nll"],epoch,{k:v for k,v in snapshot(model).items() if f".{fmt}." in k})
    info = dict(epoch=best[1],train_turns=len(train),validation_turns=len(val),
                validation_original=baseline["nll"],validation_updated=best[0],
                validation_preferred="updated" if best[0]<baseline["nll"] else "original")
    return best[2],curve,info


def run():
    digest = sha256(SOURCE.read_bytes()).hexdigest()
    data = NewGames()
    history,extension,arms = [],{},{}
    for fmt in FORMATS:
        state,curve,info = update(data,fmt)
        history.extend(curve)
        arms.update(state)
        extension[fmt] = info
    pd.DataFrame(history).to_csv(HERE/"epochs.csv",index=False)
    # A separate candidate even if every positive update epoch loses to epoch zero.
    # Never write to the original adapter directory.
    payload = torch.load(SOURCE,weights_only=True,map_location="cpu")
    assert payload["state"].keys()==arms.keys()
    payload["state"] = arms
    payload["experiment"] = {"fresh":extension,"source_sha256":digest,"seed":SEED}
    UPDATED.parent.mkdir(exist_ok=True)
    tmp = UPDATED.with_suffix(".part")
    torch.save(payload,tmp)
    tmp.replace(UPDATED)
    original = Ghost()
    candidate = Ghost(str(UPDATED.with_suffix("")))
    frames = []
    for fmt in FORMATS:
        for model,name in [(None,"generic"),(original.model,"original"),(candidate.model,"updated")]:
            idx = data.ids(fmt,"test" if name=="updated" else None)
            pred = predictions(data,model,fmt,idx)
            pred["top_uci"] = [mirror_move(VOCAB[slot]) if flip else VOCAB[slot]
                               for slot,flip in zip(pred.choice,data.cache["black"][idx])]
            fields = ["row_id","game_id","format","split","novel","move_uci","substantial_mistake"]
            frames.append(data.rows.loc[idx,fields].join(pred.drop(columns="choice")).assign(model=name))
    forecasts = pd.concat(frames,ignore_index=True)
    forecasts.to_csv(HERE/"forecasts.csv.gz",index=False)
    summaries,contrasts = [],[]
    for period in ["all_recent","last_quarter"]:
        part = forecasts[forecasts.model.ne("updated")] if period=="all_recent" else forecasts[forecasts.split.eq("test")]
        for scope in ["sampled","novel"]:
            subset = part if scope=="sampled" else part[part.novel]
            for (fmt,model),rows in subset.groupby(["format","model"]):
                for label,chunk in [("all",rows),("mistake",rows[rows.substantial_mistake.eq(1)])]:
                    if len(chunk):
                        summaries.append(dict(period=period,scope=scope,format=fmt,model=model,subset=label,
                                              games=chunk.game_id.nunique(),**scores(chunk)))
            paired = pairs(subset,["format"],["top1","top3","nll"],reference="original")
            contrasts.append(paired.assign(period=period,scope=scope))
    pd.DataFrame(summaries).to_csv(HERE/"metrics.csv",index=False)
    pd.concat(contrasts).to_csv(HERE/"paired.csv",index=False)
    assert digest==sha256(SOURCE.read_bytes()).hexdigest()
    detail = dict(extension=extension,original_sha256=digest,updated_sha256=sha256(UPDATED.read_bytes()).hexdigest(),
                  seed=SEED,active_ratings="observed earlier same-format games",
                  clocks="frozen source transforms",train_filter="exclude earlier sampled boards")
    (HERE/"update.json").write_text(json.dumps(detail,indent=2)+"\n")
    print(detail,flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    run()
