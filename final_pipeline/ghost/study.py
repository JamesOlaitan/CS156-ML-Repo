"""Training and evaluation primitives shared by concept, style and general students."""
from pathlib import Path
import json
import time

import chess
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from . import teachers
from .costs import THEMES
from .fit import Historic, SEED, batches
from .player import (Ghost, HERE, FORMATS, VOCAB, MOVE_INDEX, mirror_move, save, backbone,
                     new_player, restore, snapshot)
from .prepare import TRAIN, EVAL, read_trials, cache_name
from .referee import Referee
from maia_features import finish_embedding

EPOCHS = 4
LESSONS = 32
WEIGHT = 1.
WEIGHTS = {"unconstrained":0., "light":.25, "combined":WEIGHT, "heavy":4.}
STYLE_BAND = .02
STYLE_TOLERANCE = .01


def side_index(move, black):
    return MOVE_INDEX[mirror_move(move) if black else move]


class Panel:
    def __init__(self, splits=TRAIN):
        self.splits = splits
        self.rows = read_trials(splits)
        self.ids = [p["id"] for p in self.rows]
        self.inputs = {fmt:torch.load(cache_name(fmt,splits),weights_only=True,mmap=True)
                       for fmt in FORMATS}
        assert all(x["ids"]==self.ids for x in self.inputs.values())
        self.data = pd.DataFrame(self.rows)
        self.has = {}

    def select(self, split, themes=()):
        mask = self.data.split.eq(split)
        if themes:
            mask &= self.data.theme.isin(themes)
        return np.flatnonzero(mask)

    def teacher(self, name):
        if name not in self.has:
            self.has[name] = teachers.load(name,self.splits,self.ids)
            prob = self.has[name]["prob"]
            assert (prob[~self.inputs["rapid"]["legal"]]==0).all()
        return self.has[name]

    def targets(self, assignments):
        prob = torch.zeros_like(self.inputs["rapid"]["legal"],dtype=torch.float32)
        for theme,teacher in assignments.items():
            idx = self.select("train",[theme])
            prob[idx] = self.teacher(teacher)["prob"][idx]
        return prob

    @torch.no_grad()
    def choices(self, fmt, ids, model):
        x = self.inputs[fmt]
        output = []
        for idx in batches(ids):
            _,logits = model.eval()(fmt,x["extra"][idx],x["tokens"][idx])
            actions = logits.masked_fill(~x["legal"][idx],-torch.inf).argmax(1).tolist()
            for i,slot in zip(idx,actions):
                output.append(VOCAB[slot] if self.rows[i]["fen"].split()[1]=="w" else mirror_move(VOCAB[slot]))
        return output

    def assess(self, referee, name, fmt, ids, model=None, teacher=None):
        if teacher:
            policy = self.teacher(teacher)
            moves = [policy["moves"][i] for i in ids]
        else:
            moves = self.choices(fmt,ids,model)
        out = []
        for i,m in zip(ids,moves):
            p = self.rows[i]
            result = referee.score(p["fen"],m)
            out.append({"model":name, "format":fmt, "split":p["split"], "theme":p["theme"],
                        "id":p["id"],"source_game":p["source_game"],"triplet":p.get("triplet",""),
                        "direct":p["direct"],"rating":p["rating"],"move":m,
                        "solution_match":int(m==p["solution"]), **result})
        return pd.DataFrame(out)


def style_frame(data,fmt,split,band=STYLE_BAND):
    table = pd.read_csv(HERE/f"style_{split}_{fmt}.csv",dtype={"game_id":str})
    rows = data.rows.reset_index().set_index("row_id")
    out = []
    for r in table.itertuples():
        good = [k for k,v in json.loads(r.scores).items() if v>=r.max-band-1e-8]
        if not (.2<=r.max<=.8 and len(good)>=2 and r.played in good):
            continue
        row = rows.loc[r.row_id]
        assert row.split==split and row.format==fmt and row.use
        black = row.player_color=="black"
        out.append({"i": int(row["index"]), "row_id":r.row_id, "game_id":r.game_id,
                    "sound":[side_index(m,black) for m in good]})
    return pd.DataFrame(out)


@torch.no_grad()
def personal_probs(data,fmt,idx,model):
    results = []
    net = backbone()
    for sub in batches(idx):
        tok,game,legal,target = data.inputs(sub)
        if model is None:
            vectors = finish_embedding(tok,net.transformer.elo_layers[-1][-1],
                                       net.transformer.norm,net.last_ln)
            logits = net.fc_1(vectors)
        else:
            _,logits = model.eval()(fmt,game,tok)
        results.append(logits.masked_fill(~legal,-torch.inf).softmax(-1))
    return torch.cat(results)


def style_values(data,fmt,frame,model):
    ids = frame.i.to_numpy()
    prob = personal_probs(data,fmt,ids,model)
    actual = prob.gather(1,data.cached["target"][ids,None]).flatten()
    sound = torch.stack([p[s].sum() for p,s in zip(prob,frame.sound)])
    return frame.drop(columns="sound").assign(sound=sound.numpy(),preference=(actual/sound).numpy(),
                                                actual=actual.numpy(),nll=-actual.log().numpy())


def fresh():
    return Ghost().model


def student_optimizer(model,fmt):
    return torch.optim.AdamW([
        {"params":model.moves[fmt].parameters(),"lr":.0005,"weight_decay":.01},
        {"params":model.tails[fmt].parameters(),"lr":.00002,"weight_decay":0.},
    ],foreach=False)


def transfer_loss(logits,mask,targets,target,weight):
    logp = logits.masked_fill(~mask,-torch.inf).log_softmax(-1)
    distill = -(logp[:LESSONS].masked_fill(~mask[:LESSONS],0.)*targets).sum(1).mean()
    personal = F.nll_loss(logp[LESSONS:],target)
    loss = (distill+weight*personal)/(1+weight)
    return loss,distill,personal


def teach(panel, data, fmt, assignments, weight=WEIGHT, pick=None, general=False, auxiliary=None):
    """One lesson includes one policy target and one personal example. No opponent oracle."""
    start = time.perf_counter()
    torch.manual_seed(SEED)
    model = fresh()
    rng = np.random.default_rng(SEED)
    # A second independent RNG keeps the replay stream fixed across lesson selectors.
    replay = np.random.default_rng(SEED+1)
    train = panel.select("train",list(assignments)) if pick is None else np.asarray(pick)
    if general:
        train = panel.select("train",["general"])
    assert len(train)%LESSONS==0
    support = style_frame(data,fmt,"train").i.to_numpy()
    targets = panel.targets(assignments)
    if general:
        # Match the number of labels from each teacher in the combined curriculum.
        for theme,idx in zip(THEMES,np.split(train,4)):
            targets[idx] = panel.teacher(assignments[theme])["prob"][idx]
    assert torch.allclose(targets[train].sum(1), torch.ones(len(train)))
    x = panel.inputs[fmt]
    opt = student_optimizer(model,fmt)
    hidden = []
    if auxiliary is not None:
        # Regress a held-out teacher concept probability from the last board representation.
        # This head is removed after training and has no inputs at play time.
        readout = torch.nn.Linear(model.policy.in_features, 1)
        opt.add_param_group({"params":readout.parameters(),"lr":.001,"weight_decay":.01})
    losses = []
    # Keep the original inference-mode backbone; no stochastic dropout during transfer.
    model.eval()
    for epoch in range(EPOCHS):
        for group in rng.permutation(train).reshape(-1,LESSONS):
            remembered = replay.choice(support,LESSONS,replace=True)
            tok,extra,legal,target = data.inputs(remembered)
            if auxiliary is not None:
                hidden.clear()
                handle = model.policy.register_forward_pre_hook(lambda module,args: hidden.append(args[0]))
            try:
                _,logits = model(fmt,torch.cat([x["extra"][group],extra]),torch.cat([x["tokens"][group],tok]))
            finally:
                if auxiliary is not None:
                    handle.remove()
            mask = torch.cat([x["legal"][group],legal])
            loss,distill,personal = transfer_loss(logits,mask,targets[group],target,weight)
            if auxiliary is not None:
                concept = readout(hidden[0][:LESSONS]).flatten()
                loss = loss + .25*F.binary_cross_entropy_with_logits(concept,auxiliary[group])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append((float(distill.detach()),float(personal.detach())))
    if not np.isfinite(losses).all():
        raise ValueError("Diverged")
    detail = {"format":fmt, "weight":weight,"lessons":len(train),"replay_pool":len(support),
              "epochs":EPOCHS,"updates":len(losses),"seconds":time.perf_counter()-start,
              "mean_transfer_loss":np.mean(losses,axis=0)[0].item(),
              "mean_replay_loss":np.mean(losses,axis=0)[1].item()}
    return model,detail


def merge(states, name, info):
    combined = new_player()
    for fmt in FORMATS:
        restore(combined,states[fmt])
    save(name,combined,info,seed=SEED,epochs=EPOCHS)


def part(model,fmt):
    return {k:v for k,v in snapshot(model).items() if f".{fmt}." in k}


if __name__ == "__main__":
    torch.set_num_threads(1)
    panel = Panel()
    idx = panel.select("validation")
    data = Historic()
    player = Ghost()
    with Referee() as referee:
        for fmt in FORMATS:
            data.use_norm(player.metadata[fmt])
            for split in ("train","validation"):
                frame = style_frame(data,fmt,split)
                print(fmt,split,len(frame),frame.game_id.nunique(),flush=True)
            result = panel.assess(referee,"original",fmt,idx,model=player.model)
            result.to_csv(HERE/f"validation_{fmt}_original.csv",index=False)
            print(result.groupby("theme").loss.mean(),flush=True)
