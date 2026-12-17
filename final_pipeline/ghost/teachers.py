"""Freeze legal teacher policies and move ordering before independent student training."""
import argparse
import hashlib
import json
import time

import chess
import numpy as np
import torch

from .player import HERE, MOVE_INDEX, mirror_move
from .prepare import CACHE, read_trials, STUDY_HASH, TRAIN, EVAL


def path(name,splits):
    return CACHE / f"policy_{name}_{splits[0]}.pt"


def generate(name, splits, device="cpu", sims=400, depth=32):
    from .. import engine, transformers
    az = name in ("A","B","supervised","init")
    api = engine if az else transformers
    checkpoint = HERE.parent/"engine"/"results"/name/"r024.pt" if name in ("A","B") else name
    model = api.load_model(checkpoint,device=device)
    model_hash = hashlib.sha256(b"".join(v.detach().cpu().numpy().tobytes()
                                for v in model.state_dict().values())).hexdigest()
    options = {"sims":sims,"depth":depth,"width":8} if az else {}
    rows = read_trials(splits)
    boards = [chess.Board(p["fen"]) for p in rows]
    dist = torch.zeros(len(rows),len(MOVE_INDEX))
    choices = []
    started = time.perf_counter()
    for i in range(0,len(boards),64):
        group = boards[i:i+64]
        results = api.policies(model,group,**options)
        assert len(results)==len(group)
        for j,(b,p) in enumerate(zip(group,results)):
            assert set(p)=={m.uci() for m in b.legal_moves}, (b.fen(),p)
            assert min(p.values())>=0 and abs(sum(p.values())-1)<1e-4
            choices.append(max(p,key=p.get))
            idx = [MOVE_INDEX[m if b.turn else mirror_move(m)] for m in p]
            dist[i+j,idx] = torch.tensor(list(p.values()),dtype=torch.float32)
        if i%512==0:
            print(name, i, round(time.perf_counter()-started,1), flush=True)
    dist /= dist.sum(1,keepdims=True)
    assert torch.isfinite(dist).all()
    details = {"model":name, "round":24 if name in ("A","B") else None, "hash_state":model_hash, "trial_hash":STUDY_HASH, "settings":options,
               "device":device, "seconds":time.perf_counter()-started, "n":len(rows)}
    CACHE.mkdir(exist_ok=True)
    payload = {"info":details,"ids":[p["id"] for p in rows],"prob":dist,"moves":choices}
    target = path(name,splits)
    torch.save(payload,target.with_suffix(".part"))
    target.with_suffix(".part").replace(target)
    print(details,flush=True)
    (HERE / f"policy_{name}_{splits[0]}.json").write_text(json.dumps(details,indent=2)+"\n")


def load(name, splits, ids):
    data = torch.load(path(name,splits),weights_only=True,mmap=True)
    assert data["info"]["trial_hash"]==STUDY_HASH and data["ids"]==ids
    if splits == EVAL:
        source = json.loads((HERE / f"policy_{name}_train.json").read_text())
        assert source["hash_state"]==data["info"]["hash_state"]
        assert source["settings"]==data["info"]["settings"]
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("models",nargs="+")
    p.add_argument("--final",action="store_true")
    p.add_argument("--device",default="cpu")
    args = p.parse_args()
    torch.set_num_threads(1)
    for model in args.models:
        generate(model,EVAL if args.final else TRAIN,args.device)
