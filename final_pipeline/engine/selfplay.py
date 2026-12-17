"""Matched A/B self-play with checkpointed game histories and delayed outcome labels.

A starts at random weights and B at the validation-selected supervised checkpoint.
No engine or human evaluation enters the games or the replay targets.
"""
import argparse
import csv
import gzip
import functools
import json
from pathlib import Path
import random
import time

import chess
import numpy as np
import torch
from torch.nn import functional as F

from .network import HERE, RUN, SEED, MOVES, load_model, encode, save
from .search import Trees, REVERSED
from .supervise import CORPUS, rows, encoded, evaluate, legal_scores


def key(fen):
    pieces, turn, rights, ep = fen.split()[:4]
    if turn == "b":
        pieces = "/".join(reversed(pieces.swapcase().split("/")))
        rights = "".join(c for c in "KQkq" if c in rights.swapcase()) or "-"
        if ep != "-":
            ep = ep[0] + str(9-int(ep[1]))
    return pieces, rights, ep


def fresh_ids(split):
    previous = {"train", "validation"} if split == "test" else {"train"}
    with gzip.open(CORPUS, "rt") as f:
        seen = {key(r["fen"]) for r in csv.DictReader(f) if r["split"] in previous}
    return [i for i,r in enumerate(rows(split)) if key(r["fen"]) not in seen]


def validation(device):
    keep = torch.tensor(fresh_ids("validation"))
    return tuple(a.index_select(0, keep).to(device) for a in encoded("validation"))


def opening(slot, game, seed):
    rng = random.Random(f"chess:{seed}:{slot}:{game}")
    b = chess.Board()
    for _ in range(rng.choice([0, 2, 4, 6])):
        if b.is_game_over():
            return chess.Board()
        b.push(rng.choice(list(b.legal_moves)))
    return b if not b.is_game_over() else chess.Board()


def ending(b, plies, limit):
    out = b.outcome()
    if out is not None:
        return out.termination.name, None if out.winner is None else int(out.winner)
    if b.is_repetition(3):
        return "THREEFOLD", None
    if b.is_fifty_moves():
        return "FIFTY_MOVES", None
    if plies >= limit:
        return "CUT", None
    return None


def generate(model, opts, round_id, state):
    """Generate an exact number of moves, carrying unfinished games across rounds."""
    start = time.perf_counter()
    n = opts.games
    seed = opts.seed + round_id * 10007
    rng = np.random.default_rng(seed)
    count = state.get("count", [0]*n)
    lengths = state.get("lengths", [0]*n)
    boards = []
    for i in range(n):
        if "history" in state:
            b = chess.Board()
            for uci in state["history"][i]:
                b.push_uci(uci)
        else:
            b = opening(i, count[i], opts.seed)
        boards.append(b)
    trees = Trees(boards, seed=seed)
    data, finished = [], {}
    model.eval()
    for step in range(opts.plies):
        stats, edges = trees.run(model, sims=opts.sims, depth=opts.depth, width=opts.width, noise=.25)
        for i, (b, info) in enumerate(zip(boards, stats.tolist())):
            size, value, old, total, high, caps, evals, hits = info
            entries = edges[i, :int(size)]
            visits = entries[:, 1].astype(np.int32)
            if not size or visits.sum() != opts.sims+old:
                raise AssertionError((b.fen(), info, visits))
            prob = visits.astype("f8") ** (1. if lengths[i] < 30 else 2.5)
            choice = int(rng.choice(len(prob), p=prob/prob.sum()))
            action = int(entries[choice, 0])
            gid = f"{i}:{count[i]}"
            uci = (MOVES if b.turn else REVERSED)[action]
            data.append(dict(game=gid, ply=lengths[i], fen=b.fen(en_passant="fen"),
                             uci=uci, ids=entries[:, 0].astype(np.int32).tolist(),
                             visits=visits.tolist(), reused=int(old), value=value,
                             mean_depth=total/opts.sims, max_depth=int(high),
                             cap_hits=int(caps), leaves=int(evals), terminal_hits=int(hits)))
            b.push_uci(uci)
            lengths[i] += 1
            end = ending(b, lengths[i], opts.limit)
            if end:
                reason, winner = end
                finished[gid] = dict(reason=reason, winner=winner, plies=lengths[i])
                count[i] += 1
                lengths[i] = 0
                boards[i] = opening(i, count[i], opts.seed)
                trees.reset(i, boards[i])
            else:
                trees.advance(i, action)
        if step==3 or (step+1)%32==0:
            secs = time.perf_counter()-start
            print(f"{opts.arm} r{round_id} ply {step+1}/{opts.plies}: "
                  f"{len(data)*opts.sims/secs:.0f} sims/s, {len(finished)} finished", flush=True)
    trees.close()
    state.update(count=count, lengths=lengths,
                 history=[[m.uci() for m in b.move_stack] for b in boards])
    state.setdefault("outcomes", {}).update(finished)
    elapsed = time.perf_counter()-start
    return data, finished, elapsed


def replay_rows(paths, capacity):
    data = []
    for path in reversed(paths):
        with gzip.open(path, "rt") as f:
            data[:0] = [json.loads(line) for line in f]
        if len(data) >= capacity:
            break
    return data[-capacity:]


@functools.lru_cache(maxsize=1)
def anchor_rows(device):
    # Deliberately isolated to the additional, post hoc replay experiment.
    return encoded("train",device)


def train(model, opt, data, outcomes, opts, round_id):
    """Only completed games contribute to value loss. All visits supervise the policy."""
    model.train()
    n = len(data)
    max_moves = max(len(r["ids"]) for r in data)
    anchored = getattr(opts, "anchor", False)
    if anchored:
        if opts.arm!="anchored" or opts.batch%2:
            raise ValueError("Mixed replay is reserved for the extra anchored player.")
        sx, sid, sy, sz = anchor_rows(opts.device)
        max_moves = max(max_moves, sid.shape[1])
    legal = np.full((n,max_moves), -1, np.int64)
    p = np.zeros_like(legal, dtype=np.float32)
    z = np.zeros(n, np.float32)
    has_outcome = np.zeros(n, np.float32)
    x = np.empty((n,18,8,8), np.float32)
    for i, r in enumerate(data):
        b = chess.Board(r["fen"])
        x[i] = encode(b)
        k = len(r["ids"])
        legal[i,:k] = r["ids"]
        p[i,:k] = r["visits"]
        outcome = outcomes.get(r["game"])
        if outcome and outcome["reason"] != "CUT":
            has_outcome[i] = 1.
            if outcome["winner"] is not None:
                z[i] = 1. if outcome["winner"] == b.turn else -1.
    p /= p.sum(1,keepdims=True)
    tensors = [torch.from_numpy(t).to(opts.device) for t in (x,legal,p,z,has_outcome)]
    rng = np.random.default_rng(opts.seed+round_id)
    losses = []
    replay_batch = opts.batch//2 if anchored else opts.batch
    anchor_rng = np.random.default_rng(opts.seed+round_id+90000)
    for _ in range(opts.updates):
        idx = torch.from_numpy(rng.integers(n, size=replay_batch)).to(opts.device)
        xs, ids, target, result, mask = (t.index_select(0,idx) for t in tensors)
        if anchored:
            ix = torch.from_numpy(anchor_rng.integers(len(sx),size=replay_batch)).to(opts.device)
            xs = torch.cat([xs,sx.index_select(0,ix)])
            ids = torch.cat([ids,F.pad(sid.index_select(0,ix),(0,max_moves-sid.shape[1]),value=-1)])
            anchors = F.one_hot(sy.index_select(0,ix),num_classes=max_moves).float()
            target = torch.cat([target,anchors])
            result = torch.cat([result,sz.index_select(0,ix)])
        logits, value = model(xs)
        lp = legal_scores(logits, ids).log_softmax(1)
        policy = -(target*lp).sum(1).mean()
        unmasked = -(target*logits.log_softmax(1).gather(1,ids.clamp_min(0))).sum(1).mean()
        errors = (value-result).square()
        mse = (mask*errors[:replay_batch]).sum()/mask.sum().clamp_min(1)
        if anchored:
            mse = .5*(mse+errors[replay_batch:].mean())
        loss = policy + mse + .10*unmasked
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.)
        opt.step()
        losses.append(torch.stack([policy.detach(), mse.detach(), unmasked.detach()]))
    policy, mse, unmasked = torch.stack(losses).mean(0).cpu().tolist()
    if not np.isfinite(policy+mse+unmasked):
        raise ArithmeticError("Nonfinite loss")
    return dict(policy_loss=policy, value_loss=mse, unmasked_loss=unmasked,
                replay=n, labeled=int(has_outcome.sum()))


def one_round(opts, valid, round_id):
    folder = Path(opts.run)/opts.arm
    folder.mkdir(exist_ok=True, parents=True)
    prefix = folder/f"r{round_id:03}"
    path = prefix.with_suffix(".pt")
    if path.exists():
        return
    previous = folder/f"r{round_id-1:03}.pt"
    initial = opts.start or ("init" if opts.arm=="A" else "supervised")
    source = initial if round_id==1 else previous
    model = load_model(source, device=opts.device)
    opt = torch.optim.AdamW(model.parameters(), lr=opts.lr, weight_decay=.001)
    if round_id==1:
        state = {}
        before = evaluate(model, valid)
        history = []
    else:
        ckpt = torch.load(previous, map_location="cpu", weights_only=True)
        state, history, before = ckpt["state"], ckpt["history"], ckpt["before"]
        if ckpt["settings"] != {k:v for k,v in vars(opts).items() if k!="rounds"}:
            raise ValueError(f"Cannot resume {previous} with changed configuration")
        opt.load_state_dict(ckpt["optimizer"])
    data, finished, seconds = generate(model, opts, round_id, state)
    with gzip.open(prefix.with_suffix(".jsonl.gz"), "wt", compresslevel=4) as f:
        for r in data:
            print(json.dumps(r, separators=(",", ":")), file=f)
    start = time.perf_counter()
    paths = [folder/f"r{i:03}.jsonl.gz" for i in range(1,round_id)]
    replay = (replay_rows(paths, opts.replay-len(data)) if len(data)<opts.replay else []) + data
    losses = train(model, opt, replay, state["outcomes"], opts, round_id)
    learning = time.perf_counter()-start
    row = dict(round=round_id, arm=opts.arm, seed=opts.seed, generated=len(data)*round_id,
               simulations=opts.sims*len(data)*round_id, updates=opts.updates*round_id,
               sims=opts.sims, depth=opts.depth, width=opts.width,
               total_seconds=(history[-1]["total_seconds"] if history else 0)+seconds+learning,
               generation_s=seconds, learning_s=learning,
               active=sum(bool(x) for x in state["lengths"]), ended=len(finished),
               cut=sum(f["reason"]=="CUT" for f in finished.values()),
               decisive=sum(f["winner"] is not None for f in finished.values()),
               max_depth=max(r["max_depth"] for r in data),
               mean_depth=float(np.mean([r["mean_depth"] for r in data])),
               cap_fraction=sum(r["cap_hits"] for r in data)/(len(data)*opts.sims),
               mean_breadth=float(np.mean([np.count_nonzero(r["visits"]) for r in data])),
               reused=sum(r["reused"] for r in data), leaves=sum(r["leaves"] for r in data),
               **losses, **evaluate(model, valid))
    history.append(row)
    meta = dict(optimizer=opt.state_dict(), state=state, history=history, before=before,
                settings={k:v for k,v in vars(opts).items() if k!="rounds"})
    save(model, path, **meta)
    save(model, Path(opts.run)/f"{opts.arm}.pt", round=round_id, **meta)
    (folder/"curve.json").write_text(json.dumps(dict(before=before,history=history,
                                                      settings=meta["settings"]), indent=2))
    print(json.dumps(row), flush=True)


def main():
    p = argparse.ArgumentParser()
    for fld, default in {"games":64,"plies":96,"rounds":24,"sims":400,"depth":32,"width":8,
                         "limit":512,"seed":SEED,"batch":128,"updates":96,"replay":24576}.items():
        p.add_argument("--"+fld, type=int, default=default)
    p.add_argument("--device",default="cpu")
    p.add_argument("--arms", nargs="+", default=["A","B"])
    p.add_argument("--start",default=None)
    p.add_argument("--run",default=str(RUN))
    p.add_argument("--lr",type=float,default=.00035)
    options = p.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(options.seed)
    valid = validation(options.device)
    for i in range(1, options.rounds+1):
        for arm in options.arms:
            one_round(argparse.Namespace(**vars(options), arm=arm), valid, i)


if __name__ == "__main__":
    main()
