"""Inference interface. All API move strings are in the original board orientation."""
import json
import time

import chess
import numpy as np
import torch

from final_pipeline.engine import encode, move_id, MOVES
from .model import BoardTransformer, PLAIN, RUN

_ALL_PAIRS = tuple(chess.square_name(i//64)+chess.square_name(i%64) for i in range(4096))
_VOCAB = {"encoder": MOVES, "decoder": _ALL_PAIRS+MOVES[PLAIN:]}


def load_model(name, device="cpu", variant="primary"):
    """'best' denotes validation loss. Use an explicit name for a match qualifier winner."""
    if variant not in ("primary", "masked"):
        raise ValueError(variant)
    root = RUN / variant
    if name == "best":
        name = min(("encoder", "decoder"), key=lambda k: min(
            json.loads(r)["objective"] for r in (root/f"{k}.jsonl").read_text().splitlines()))
    model = BoardTransformer(name)
    state = torch.load(root/f"{name}.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"])
    model.epoch = state["epoch"]
    return model.to(device).eval()


def absolute(uci, board):
    # Do not call chess.Move.from_uci on a raw decoder pair such as a1a1.
    if board.turn:
        return uci
    return uci[0]+str(9-int(uci[1]))+uci[2]+str(9-int(uci[3]))+uci[4:]


@torch.inference_mode()
def decisions(model, boards, batch=256):
    """Batch MAP predictions over all tokens, then the best legal alternative.

    A terminal board gives uci=None, repaired=False and an empty policy.
    repair_ms is the cost of legality checks and normalization, paid on every
    board. No second network call is needed. All timings include CPU transfers.
    """
    result = []
    boards = list(boards)
    device = next(model.parameters()).device
    vocab = _VOCAB[model.kind]
    slots = model.slots.cpu().numpy()
    for i in range(0, len(boards), batch):
        group = boards[i:i+batch]
        start = time.perf_counter()
        x = torch.from_numpy(np.stack([encode(b) for b in group])).to(device)
        output, value = model(x)
        scores = output.cpu().numpy()
        values = value.cpu().tolist()
        raw = [absolute(vocab[j], bd) for j, bd in zip(scores.argmax(1), group)]
        before_mask = time.perf_counter()
        per_prediction = 1000*(before_mask - start)/len(group)
        for b, row, unc, v in zip(group, scores, raw, values):
            then = time.perf_counter()
            moves = list(b.legal_moves)
            policy, selected, mass, rank = {}, None, 0., None
            if moves:
                ix = slots[[move_id(b, m) for m in moves]]
                legal = row[ix].astype(float)
                choice = int(legal.argmax())
                if legal[choice] == row.max() and unc != moves[choice].uci():
                    choice = next((k for k,m in enumerate(moves) if m.uci() == unc), choice)
                selected = moves[choice].uci()
                weights = np.exp(legal - legal.max())
                probs = weights/weights.sum()
                policy = {m.uci(): float(p) for m,p in zip(moves, probs)}
                rank = int((row > legal[choice]).sum()) + 1
                mass = float(weights.sum()*np.exp(legal.max()-row.max())/np.exp(row-row.max()).sum())
            repair_ms = (time.perf_counter()-then)*1000
            result.append(dict(raw_uci=unc, uci=selected,
                               repaired=selected is not None and unc!=selected,
                               legal_rank=rank, legal_mass=mass, latency_ms=per_prediction+repair_ms,
                               repair_ms=repair_ms, value=v, policy=policy))
    return result


def policies(model, boards, batch=256):
    return [r["policy"] for r in decisions(model, boards, batch)]
