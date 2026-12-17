"""Trace one input patch through the shared trunk and two output heads."""
import argparse
import json
import math

import chess
import numpy as np
import torch
from torch.nn import functional as F

from .network import RUN, load_model, encode, move_id
from .search import search
from .trace import cases
from .sweep import write_records


@torch.inference_mode()
def activations(model, b, uci):
    x = torch.from_numpy(encode(b)[None])
    move = b.parse_uci(uci)
    a = move.from_square ^ (0 if b.turn else 56)
    dest = move.to_square ^ (0 if b.turn else 56)
    row, col = divmod(a,8)
    raw = model.stem[0](x)
    stem = model.stem(x)
    channel = int(stem[0,:,row,col].argmax())
    bn = model.stem[1]
    pixel = raw[0,channel,row,col]
    patch = F.pad(x[0],(1,1,1,1))[:,row:row+3,col:col+3]
    terms = (patch*model.stem[0].weight[channel]).numpy()
    assert abs(terms.sum()-pixel.item())<1e-5
    info = dict(channel=channel,
                contributions=[dict(plane=int(i),dr=int(j)-1,df=int(k)-1,w=float(terms[i,j,k]))
                               for i,j,k in np.argwhere(terms!=0)],
                pre=pixel.item(),mean=bn.running_mean[channel].item(),
                var=bn.running_var[channel].item(),eps=bn.eps,gamma=bn.weight[channel].item(),
                beta=bn.bias[channel].item(),activation=stem[0,channel,row,col].item())
    z = stem
    residuals = []
    for block in model.blocks:
        branch = block.branch(z)
        updated = block(z)
        residuals.append(dict(input=z[0,channel,row,col].item(),
                              residual=branch[0,channel,row,col].item(),
                              result=updated[0,channel,row,col].item()))
        z = updated
    policy = []
    for head,square in [(0,a),(8,dest),(16,a),(17,dest)]:
        local = z[0].flatten(1)[:,square]
        weights = model.policy.weight[head,:,0,0]
        bias = model.policy.bias[head]
        vector = model.policy(z)[0].flatten(1)[head,square]
        assert abs((weights@local+bias-vector).item())<1e-5
        policy.append(dict(square=chess.square_name(square),channel=head,activation=local.tolist(),
                           weights=weights.tolist(),bias=bias.item(),result=vector.item()))
    v = model.value
    pooled = v[1](v[0](z))[0]
    hidden = v[3](v[2](pooled))
    contributions = hidden*v[4].weight[0]
    pre = contributions.sum()+v[4].bias[0]
    output = model.value(z).item()
    assert abs(math.tanh(pre.item())-output)<1e-5
    value = dict(hidden=hidden.tolist(),weights=v[4].weight[0].tolist(),contributions=contributions.tolist(),
                 bias=v[4].bias.item(),pre=pre.item(),tanh=output)
    return dict(fen=b.fen(),move=uci,action_id=move_id(b,move),stem=info,
                residuals=residuals,policy=policy,value=value)


def examples(rounds):
    torch.set_num_threads(1)
    positions = cases()
    boards = [b for _,b,_ in positions]
    folder = RUN/"trace"
    folder.mkdir(exist_ok=True)
    data, details = [], {}
    for name in ["A","B"]:
        for stage in range(rounds+1):
            initial = "init" if name=="A" else "supervised"
            model = load_model(RUN/name/f"r{stage:03}.pt" if stage else initial)
            if stage in (0,rounds):
                details[f"{name}_{stage}"] = [activations(model,boards[0],uci) for uci in positions[0][2]]
            for (case,b,moves),r in zip(positions,search(model,boards,sims=400)):
                for m in moves:
                    data.append(dict(model=name,round=stage,case=case,fen=b.fen(),candidate=m,
                                     prior=r.priors[m],visits=r.visits[m],value=r.value,q=r.q[m],
                                     direct=max(r.priors,key=r.priors.get),
                                     searched=max(r.visits,key=r.visits.get),
                                     breadth=sum(v>0 for v in r.visits.values())))
    write_records(folder/"examples.csv",data)
    (folder/"network.json").write_text(json.dumps(details,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--rounds",type=int,default=24)
    examples(parser.parse_args().rounds)
