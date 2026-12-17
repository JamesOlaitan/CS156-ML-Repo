"""Batched PUCT with virtual loss, root noise during learning, and optional tree reuse."""
import ctypes as ct
from dataclasses import dataclass
import functools
import hashlib
import os
import subprocess
import sys

import chess
import numpy as np
import torch

from .network import HERE, MOVES, MOVE_MAP, encode, move_id

REVERSED = tuple(chess.Move(m.from_square ^ 56, m.to_square ^ 56, m.promotion).uci()
                 for m in map(chess.Move.from_uci, MOVES))


@functools.lru_cache(maxsize=1)
def library():
    """Compile only at first search; no compiled binaries need to be distributed."""
    src = HERE / "tree.cpp"
    tag = hashlib.sha256(src.read_bytes() + (HERE / "position.hpp").read_bytes()).hexdigest()[:10]
    path = HERE / ".cache" / ("tree_" + tag + (".dylib" if sys.platform == "darwin" else ".so"))
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(f".{os.getpid()}.tmp")
        subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O3", "-fPIC",
                        "-shared", str(src), "-o", str(temporary)], check=True)
        temporary.replace(path)
    lib = ct.CDLL(str(path))
    ptr, i, f = ct.c_void_p, ct.c_int, ct.c_float
    for fn, ret, *args in [
            ("setup", None, ptr), ("make", ptr, i, i, ct.c_uint64),
            ("release", None, ptr), ("reset", None, ptr, i, ptr, i),
            ("gather", i, ptr, ptr, i, i, f, i), ("apply", None, ptr, ptr, ptr),
            ("begin_search", None, ptr, f), ("result", None, ptr, ptr, ptr),
            ("advance", i, ptr, i, i), ("inspect", i, ptr, ptr, ptr, ptr)]:
        function = getattr(lib, fn)
        function.restype, function.argtypes = ret, args
    lib.setup(MOVE_MAP.ctypes.data)
    return lib


def position(b):
    if b.chess960 or not b.is_valid():
        raise ValueError(f"Expected a valid standard chess position, got {b.fen()}")
    out = np.zeros(70, dtype=np.int8)
    for sq, pc in b.piece_map().items():
        out[sq] = pc.piece_type if pc.color else -pc.piece_type
    castle = sum((1 << i) for i, s in enumerate((7, 0, 63, 56)) if b.castling_rights & 1 << s)
    out[64:] = [int(b.turn), castle, b.ep_square if b.ep_square is not None else -1,
                b.king(False), b.king(True), (min(b.halfmove_clock, 254)+128)%256-128]
    return out


@dataclass
class Result:
    visits: dict
    policy: dict
    priors: dict
    value: float
    q: dict
    reused: int
    mean_depth: float
    max_depth: int
    cap_hits: int
    inputs: int
    terminal_hits: int


class Trees:
    """A fixed-width pool; call advance or reset on each slot before searching a new move."""
    def __init__(self, boards, uniform=False, seed=156):
        self.lib = library()
        self.n = len(boards)
        self.handle = self.lib.make(self.n, uniform, seed)
        self.turn = [None] * self.n
        for i, board in enumerate(boards):
            self.reset(i, board)

    def close(self):
        if self.handle:
            self.lib.release(self.handle)
            self.handle = None

    def __del__(self):
        if getattr(self, "handle", None):
            self.close()

    def reset(self, slot, board):
        history = [position(board)]
        if board.halfmove_clock and board.move_stack:
            b = board.copy(stack=board.halfmove_clock)
            while b.move_stack:
                b.pop()
                history.append(position(b))
        source = np.stack(history[::-1])
        self.lib.reset(self.handle, slot, source.ctypes.data, len(source))
        self.turn[slot] = board.turn

    def advance(self, slot, action_id):
        if not self.lib.advance(self.handle, slot, action_id):
            raise ValueError(f"Cannot advance slot {slot} with action {action_id}")
        self.turn[slot] = not self.turn[slot]

    @torch.inference_mode()
    def run(self, model, sims=400, depth=32, width=8, noise=0., cpuct=1.6):
        if sims < 1 or width < 1 or depth < 1 or not 0 <= noise <= 1:
            raise ValueError("Positive simulations, width and depth required. Noise must be in [0,1].")
        if model.training:
            raise ValueError("Call model.eval() before search.")
        x = torch.empty(self.n * min(width, sims), 18, 8, 8)
        device = next(model.parameters()).device
        for offset in range(-width, sims, width):
            initial = offset < 0
            k = 1 if initial else min(width, sims - offset)
            n = self.lib.gather(self.handle, x.data_ptr(), k, depth, cpuct, initial)
            if n:
                logits, values = model(x[:n].to(device))
                logits, values = logits.float().contiguous().cpu(), values.float().contiguous().cpu()
                self.lib.apply(self.handle, logits.data_ptr(), values.data_ptr())
            else:
                self.lib.apply(self.handle, None, None)
            if initial:
                self.lib.begin_search(self.handle, noise)
        stats = np.empty((self.n, 8), dtype=np.float32)
        edges = np.empty((self.n, 256, 4), dtype=np.float32)
        self.lib.result(self.handle, stats.ctypes.data, edges.ctypes.data)
        return stats, edges

    def results(self, model, sims=400, **options):
        stats, edges = self.run(model, sims=sims, **options)
        results = []
        for turn, row, entry in zip(self.turn, stats.tolist(), edges):
            n, value, old, total, high, caps, inputs, hits = row
            moves = MOVES if turn else REVERSED
            visits, policy, priors, q = {}, {}, {}, {}
            for action, count, p, score in entry[:int(n)].tolist():
                uci = moves[int(action)]
                visits[uci] = int(count)
                policy[uci] = count/(sims+old)
                priors[uci] = p
                q[uci] = score/count if count else None
            results.append(Result(visits, policy, priors, value, q, int(old),
                                  total/sims, int(high), int(caps), int(inputs), int(hits)))
        return results


def search(model, boards, sims=400, depth=32, uniform=False, width=8, **kwargs):
    if not boards:
        return []
    batch = Trees(boards, uniform=uniform)
    try:
        return batch.results(model, sims=sims, depth=depth, width=width, **kwargs)
    finally:
        batch.close()


@torch.inference_mode()
def policies(model, boards, sims=0, depth=32, uniform=False, width=8):
    """Legal distributions, original UCI coordinates, insertion order breaks ties."""
    if not boards:
        return []
    if sims:
        return [r.policy for r in search(model, boards, sims, depth, uniform, width)]
    x = torch.from_numpy(np.stack([encode(b) for b in boards])).to(next(model.parameters()).device)
    logits = model(x)[0].cpu().numpy()
    result = []
    for row, b in zip(logits, boards):
        moves = list(b.legal_moves)
        if not moves:
            result.append({})
            continue
        scores = row[[move_id(b, m) for m in moves]]
        prob = np.ones_like(scores) if uniform else np.exp(scores - scores.max())
        result.append(dict(zip((m.uci() for m in moves), (prob / prob.sum()).tolist())))
    return result
