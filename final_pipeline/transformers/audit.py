"""Hold out all previously seen board keys and audit raw and constrained choices."""
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path

import chess
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from final_pipeline.engine import move_id, encode, load_model as engine_model
from final_pipeline.engine.network import EXCLUDED
from final_pipeline.engine.supervise import CORPUS
from final_pipeline.ghost.history import key
from . import decisions, load_model
from .model import RUN, HEADS, WIDTH, MOVES

BISHOP = "rn1q1rk1/pp2ppbp/3p2p1/2pPn3/2P1P3/2N2b2/PP2BPPP/R1BQR1K1 w - - 0 11"


def unseen():
    with gzip.open(CORPUS,"rt") as f:
        rows = list(csv.DictReader(f))
    earlier = set()
    for split in ("train","validation","test"):
        current = [r for r in rows if r["split"]==split]
        if split!="train":
            yield from (r for r in current if r["game_id"] not in EXCLUDED and key(r["fen"]) not in earlier)
        earlier.update(key(r["fen"]) for r in current)


def history():
    out = []
    for kind in ["encoder","decoder"]:
        for variant in ["primary","masked"]:
            root = RUN / variant
            logs = [json.loads(s) for s in (root/f"{kind}.jsonl").read_text().splitlines()]
            for row in logs:
                row.update(variant=variant, selected=row["epoch"]==logs[-1]["best_epoch"])
                row.setdefault("auxiliary",0.)
            assert len(logs)==61 or logs[-1]["epoch"]-logs[-1]["best_epoch"]==10
            out.extend(logs)
    return pd.DataFrame(out)


def choices(model, rows, boards, label):
    out = []
    for r,s,board in zip(rows,decisions(model,boards),boards):
        policy, picked = s.pop("policy"), s["uci"]
        assert picked in policy and board.is_legal(chess.Move.from_uci(picked))
        truth = r["best_move_uci"]
        ordered = sorted(policy, key=policy.get, reverse=True)
        assert s["repaired"] == (s["raw_uci"] not in policy)
        if s["raw_uci"][:2]==s["raw_uci"][2:4]:
            reason = "stationary"
        else:
            move = chess.Move.from_uci(s["raw_uci"])
            if s["raw_uci"] in policy:
                reason = "legal"
            elif board.color_at(move.from_square)!=board.turn:
                reason = "no_friendly_piece"
            elif board.color_at(move.to_square)==board.turn:
                reason = "occupied_by_friend"
            else:
                reason = "other_illegal"
        out.append(dict(model=label,row_id=r["row_id"],game_id=r["game_id"],split=r["split"],
                        format=r["format"],best_uci=truth,top1=int(picked==truth),raw_reason=reason,
                        top3=int(truth in ordered[:3]),nll=-math.log(max(1e-30,policy[truth])),
                        mse=(s["value"]-(2*float(r["best_expected_score"])-1))**2,**s))
    return out


def summary(df):
    out = []
    for (model,split,fmt), g in df.groupby(["model","split","format"]):
        out.append(dict(model=model,split=split,format=fmt,n=len(g),games=g.game_id.nunique(),
                        nll=g.nll.mean(), mse=g.mse.mean(), top1=g.top1.mean(), top3=g.top3.mean(),
                        raw_legal=(~g.repaired).mean(), repairs=g.repaired.sum(),
                        legal_mass=g.legal_mass.mean(), median_first_legal_rank=g.legal_rank.median(),
                        mean_amortized_ms=g.latency_ms.mean(), mean_mask_ms=g.repair_ms.mean()))
    return pd.DataFrame(out)


def trace(model):
    """Reproduce the bishop board without updating any weights."""
    board = chess.Board(BISHOP)
    x = torch.tensor(encode(board)).unsqueeze(0)
    src, dst = chess.E2,chess.F3
    legal = torch.tensor([[move_id(board,m) for m in board.legal_moves]])
    target = move_id(board,board.parse_uci("g2f3"))
    with torch.no_grad():
        h = model.token(x.flatten(2).transpose(1,2)) + model.position
        layer = model.layers[0]
        z = layer.norm(h)
        q = layer.attend.q(z)
        k,v = layer.attend.kv(z).chunk(2,dim=2)
        head = WIDTH//HEADS
        products = q[0,src,:head]*k[0,dst,:head]
        logits = k[0,:,:head] @ q[0,src,:head] /math.sqrt(head)
        bias = model.relative[0,model.offset.view(64,64)[src]]
        weights = torch.softmax(logits+bias,0)
        through = weights @ v[0,:,0]
        tilt = model.relative.index_select(1,model.offset).view(1,HEADS,64,64)
        resid = h + layer.attend(z,z,tilt)
        out = resid + layer.mix(resid)
        torch.testing.assert_close(out,layer(h,bias=tilt))
        mem = model.memory(x)
        obs = decisions(model,[board])[0]
        policy = obs.pop("policy")
        active = x[0,:,1,4].nonzero().flatten()
        data = dict(fen=board.fen(),example="Bishop on e2, head 0, layer 0, activation 0",
                    original=obs,input_planes=active.tolist(),
                    projection=model.token.weight[0,active].tolist(),bias=model.token.bias[0].item(),
                    position=model.position[0,src,0].item(),token=h[0,src,0].item(),
                    products=products.tolist(), q_dot_k=products.sum().item(),
                    scaled=logits[dst].item(),relative=bias[dst].item(),
                    normalization=(logits+bias).exp().sum().item(),weight=weights[dst].item(),
                    value_f3=v[0,dst,0].item(),context=through.item(),skip=resid[0,src,0].item(),
                    output=out[0,src,0].item(),final_memory=mem[0,src,0].item(),moves={})
    raw, value = model(x)
    y = (legal==target).long().argmax(1)
    nll = F.cross_entropy(model.legal(raw,legal),y)
    aux = F.cross_entropy(raw,model.slots[legal[:,y].flatten()])
    grad = torch.autograd.grad(nll+.10*aux,raw)[0].detach()
    raw = raw.detach()
    data.update(legal_nll=nll.item(),unmasked_nll=aux.item(),legal_count=len(policy))
    for uci in ("e2f3","g2f3"):
        mv = board.parse_uci(uci)
        mi = move_id(board,mv)
        s = model.slots[mi].item()
        p = policy[uci]
        prior = raw.softmax(1)[0,s].item()
        g = grad[0,s].item()
        expected = p+.1*prior-1.1*(mi==target)
        assert abs(expected-g)<1e-5
        entry = dict(uci=uci, slot=s,score=raw[0,s].item(),legal_p=p,raw_p=prior,
                     score_gradient=g)
        with torch.no_grad():
            if model.kind=="encoder":
                a,b,c,d=model.policy.head(mem).split((8,8,1,1),dim=2)
                i,j=mv.from_square,mv.to_square
                entry.update(dot=(a[0,i]*b[0,j]).sum().item(),start=c[0,i,0].item(),
                             end=d[0,j,0].item(),bias=model.policy.bias[mi].item())
            else:
                a,b,_=model.policy.components(mem)
                i,j=mv.from_square,mv.to_square
                entry.update(p_source=a[0,i].exp().item(),p_target=b[0,i,j].exp().item())
        data["moves"][uci]=entry
    return data


def run():
    torch.set_num_threads(2)
    logs=history()
    logs.to_csv(RUN/"learning.csv",index=False)
    rows=list(unseen())
    boards=[chess.Board(r["fen"]) for r in rows]
    print(len(rows),"unseen boards",flush=True)
    traces, predictions, checksums = {}, [], {}
    for kind in ("encoder","decoder"):
        for variant in ("primary","masked"):
            name = f"{kind}_{variant}"
            model=load_model(kind,variant=variant)
            checksums[name]=hashlib.sha256((RUN/variant/f"{kind}.pt").read_bytes()).hexdigest()
            if variant=="primary":
                traces[kind]=trace(model)
            predictions.extend(choices(model,rows,boards,name))
            print(name,model.epoch,flush=True)
    # B before self-play provides the closest supervised control.
    engine = engine_model("supervised")
    engine.kind="encoder"
    engine.slots=torch.arange(len(MOVES))
    predictions.extend(choices(engine,rows,boards,"B_supervised"))
    df = pd.DataFrame(predictions)
    df.to_csv(RUN/"moves.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    table=summary(df)
    table.to_csv(RUN/"comparison.csv",index=False)
    (RUN/"bishop.json").write_text(json.dumps(traces,indent=2)+"\n")
    (RUN/"checkpoints.json").write_text(json.dumps(checksums,indent=2)+"\n")
    print(table[table.split=="test"].to_string(index=False))


if __name__=="__main__":
    run()
