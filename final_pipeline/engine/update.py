"""Reconstruct B's first optimizer step from its real self-play buffer."""
import argparse
import json
import math

import chess
import numpy as np
import torch
from torch.nn import functional as F

from .network import MOVES, RUN, encode, load_model, move_id
from .search import REVERSED
from .selfplay import replay_rows
from .supervise import legal_scores


def run(device):
    torch.set_num_threads(1)
    ckpt = torch.load(RUN/"B"/"r001.pt",map_location="cpu",weights_only=True)
    h = ckpt["settings"]
    labels = ckpt["state"]["outcomes"]
    rows = replay_rows([RUN/"B"/"r001.jsonl.gz"],h["replay"])
    n = h["batch"]
    indices = np.random.default_rng(h["seed"]+1).integers(len(rows), size=n)
    batch = [rows[i] for i in indices]
    max_moves = max(len(r["ids"]) for r in rows)
    ids = np.full((n,max_moves),-1,np.int64)
    p = np.zeros_like(ids,np.float32)
    z = np.zeros(n,np.float32)
    mask = np.zeros(n,np.float32)
    boards = [chess.Board(r["fen"]) for r in batch]
    for i,(r,b) in enumerate(zip(batch,boards)):
        k = len(r["ids"])
        ids[i,:k] = r["ids"]
        p[i,:k] = r["visits"]
        out = labels.get(r["game"])
        if out and out["reason"]!="CUT":
            mask[i] = 1.
            if out["winner"] is not None:
                z[i] = 1. if out["winner"]==b.turn else -1.
    p /= p.sum(1,keepdims=True)
    sample = int(np.flatnonzero(mask)[0])
    b,r = boards[sample],batch[sample]
    x = np.stack([encode(b) for b in boards])
    x,ids,p,z,mask = (torch.from_numpy(t).to(device) for t in (x,ids,p,z,mask))
    model = load_model("supervised",device).train()
    opt = torch.optim.AdamW(model.parameters(),lr=h["lr"],weight_decay=.001)
    logits,v = model(x)
    legal = legal_scores(logits,ids)
    ll = legal.log_softmax(1)
    raw = logits.log_softmax(1)
    policy_loss = -(p*ll).sum(1)
    aux = -(p*raw.gather(1,ids.clamp_min(0))).sum(1)
    errors = mask*(v-z).square()
    loss = policy_loss.mean()+errors.sum()/mask.sum()+.1*aux.mean()
    loss.backward()
    action = move_id(b,b.parse_uci(r["uci"]))
    slot = r["ids"].index(action)
    target = p[sample,slot].item()
    local_p = ll[sample,slot].exp().item()
    global_p = raw[sample,action].exp().item()
    term = local_p-target+.1*(global_p-target)
    terms = (((ll.detach().exp()-1.1*p)*(ids==action)).sum(1)+.1*raw.detach().exp()[:,action])
    original = model.action_bias[action].item()
    grad = model.action_bias.grad[action].item()
    assert abs(terms.mean().item()-grad)<1e-6 and abs(terms[sample].item()-term)<1e-6
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(),max_norm=2.).item()
    clipped = model.action_bias.grad[action].item()
    with torch.no_grad():
        # Select the strongest active channel at the source square.
        raw_patch = model.stem[0](x)
        bn = model.stem[1]
        mean = raw_patch.mean((0,2,3))
        var = raw_patch.var((0,2,3),unbiased=False)
        src = chess.Move.from_uci(MOVES[action]).from_square
        y,xcoord = divmod(src,8)
        pixel = raw_patch[sample,:,y,xcoord]
        post = bn.weight*(pixel-mean)/torch.sqrt(var+bn.eps)+bn.bias
        channel = int(post.argmax().item())
        patch = F.pad(x[sample],(1,1,1,1))[:,y:y+3,xcoord:xcoord+3]
        terms_patch = (patch*model.stem[0].weight[channel]).cpu().numpy()
        assert abs(terms_patch.sum()-pixel[channel].item())<1e-5
        conv = dict(channel=channel, normalized_source=chess.square_name(src),
                    active_terms=[dict(plane=int(i),rank_offset=int(j)-1,file_offset=int(k)-1,
                                       weight=float(terms_patch[i,j,k]))
                                  for i,j,k in np.argwhere(terms_patch!=0)],
                    pre=pixel[channel].item(), mean=mean[channel].item(), variance=var[channel].item(),
                    gamma=bn.weight[channel].item(), beta=bn.bias[channel].item(), eps=bn.eps,
                    post_relu=post[channel].relu().item())
    opt.step()
    after = model.action_bias[action].item()
    predicted = original*(1-h["lr"]*.001)-h["lr"]*clipped/(abs(clipped)+1e-8)
    assert abs(predicted-after)<1e-6
    table = {}
    for j,idx in enumerate(r["ids"]):
        move = (MOVES if b.turn else REVERSED)[idx]
        table[move] = dict(san=b.san(b.parse_uci(move)), visits=r["visits"][j],
                           target=p[sample,j].item(), logit=logits[sample,idx].item(),
                           legal_p=ll[sample,j].exp().item(), raw_p=raw[sample,idx].exp().item())
    record = dict(arm="B",round=1,step=1,device=device,game=r["game"],ply=r["ply"],fen=r["fen"],
                  batch=n,labeled=int(mask.sum().item()),sample_slot=sample,replay_row=int(indices[sample]),
                  move=r["uci"],san=b.san(b.parse_uci(r["uci"])),index=action,oriented=MOVES[action],
                  reused=r["reused"],new=h["sims"],outcome=labels[r["game"]],value=v[sample].item(),
                  z=z[sample].item(), legal_count=len(table),target=target,raw_p=global_p,legal_p=local_p,
                  policy_loss=policy_loss[sample].item(),raw_loss=aux[sample].item(),
                  value_loss=errors[sample].item(),batch_loss=loss.item(),grad_example=term,
                  grad_contribution=term/n,grad_batch=grad,grad_norm=norm,grad_clipped=clipped,
                  lr=h["lr"],weight_decay=.001,epsilon=1e-8,parameter="action_bias",
                  before=original,after=after,calculated_after=predicted,conv=conv)
    print(json.dumps(record,indent=2))
    (RUN/"trace").mkdir(exist_ok=True)
    (RUN/"trace"/"update.json").write_text(json.dumps(dict(**record,legal=table), indent=2))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device",default="cpu")
    run(parser.parse_args().device)
