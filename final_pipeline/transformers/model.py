"""Search-free move classifiers on the engine's exact side-to-move board planes."""
import math
from pathlib import Path

import chess
import torch
from torch import nn

from final_pipeline.engine import MOVES

HERE = Path(__file__).resolve().parent
RUN = HERE / "results"
WIDTH, HEADS, DEPTH = 40, 4, 3
PARSED = tuple(map(chess.Move.from_uci, MOVES))
PAIR = [64*m.from_square + m.to_square for m in PARSED]
PLAIN = sum(m.promotion is None for m in PARSED)
PROMOTION = PAIR[PLAIN::4]  # 22 origins/destinations, each in order q,r,b,n
assert all(m.promotion is None for m in PARSED[:PLAIN])
assert len(PROMOTION) == 22 and len(MOVES) == PLAIN + 88
# The decoder can emit impossible geometry and even a stationary pair.
# Its extra 88 slots stand for explicit promotion suffixes.
DECODER_INDEX = PAIR[:PLAIN] + list(range(4096, 4096 + 88))


class Attention(nn.Module):
    """Multi-head dot-product attention. A board query can inspect every square."""
    def __init__(self):
        super().__init__()
        self.q = nn.Linear(WIDTH, WIDTH, bias=False)
        self.kv = nn.Linear(WIDTH, 2*WIDTH, bias=False)
        self.out = nn.Linear(WIDTH, WIDTH)

    def forward(self, query, memory, bias=None):
        def heads(x):
            return x.reshape(len(x), -1, HEADS, WIDTH//HEADS).transpose(1, 2)
        q = heads(self.q(query))
        k, v = self.kv(memory).chunk(2, dim=-1)
        scores = (q @ heads(k).transpose(-1, -2)) / math.sqrt(WIDTH//HEADS)
        if bias is not None:
            scores = scores + bias
        context = scores.softmax(-1) @ heads(v)
        return self.out(context.transpose(1, 2).reshape(query.shape))


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(WIDTH)
        self.attend = Attention()
        self.mix = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 2*WIDTH),
                                 nn.GELU(), nn.Linear(2*WIDTH, WIDTH))

    def forward(self, x, bias=None, memory=None):
        z = self.norm(x)
        x = x + self.attend(z, z if memory is None else memory, bias)
        return x + self.mix(x)


class WholeMove(nn.Module):
    """A single classification over the same 1,880 move slots as engine B."""
    def __init__(self):
        super().__init__()
        self.head = nn.Linear(WIDTH, 18)
        self.bias = nn.Parameter(torch.zeros(len(MOVES)))
        self.register_buffer("pair", torch.tensor(PAIR), persistent=False)

    def forward(self, x):
        src, dst, start, end = self.head(x).split((8, 8, 1, 1), -1)
        scores = src @ dst.transpose(1, 2) / math.sqrt(8) + start + end.transpose(1, 2)
        return scores.flatten(1).index_select(1, self.pair) + self.bias


class PrefixDecoder(nn.Module):
    """Autoregressive source, destination given source, suffix given both.

    Evaluate all possible source prefixes in parallel. The queries access the
    encoded board only, never each other's next token or a future position.
    """
    def __init__(self):
        super().__init__()
        self.bos = nn.Parameter(torch.randn(1, 1, WIDTH)*.02)
        self.decode = Layer()
        self.to_query = nn.Linear(WIDTH, WIDTH)
        self.to_key = nn.Linear(WIDTH, WIDTH)
        self.suffix = nn.Linear(WIDTH, 5)
        self.register_buffer("origins", torch.tensor([p//64+1 for p in PROMOTION]), persistent=False)
        self.register_buffer("targets", torch.tensor([p%64 for p in PROMOTION]), persistent=False)
        self.register_buffer("pairs", torch.tensor(PROMOTION), persistent=False)
        # The ordinary token gets log P(no promotion) on the 22 ambiguous pairs.
        self.register_buffer("suffix_id", torch.tensor(
            [PROMOTION.index(i)+1 if i in PROMOTION else 0 for i in range(4096)]), persistent=False)

    def components(self, memory):
        prefix = torch.cat((self.bos.expand(len(memory), -1, -1), memory), 1)
        state = self.decode(prefix, memory=memory)
        scores = self.to_query(state) @ self.to_key(memory).transpose(1, 2)
        logp = (scores / math.sqrt(WIDTH)).log_softmax(-1)
        pair = state.index_select(1, self.origins) + memory.index_select(1, self.targets)
        suffix = self.suffix(torch.tanh(pair)).log_softmax(-1)
        return logp[:, 0], logp[:, 1:], suffix

    def forward(self, memory):
        src, dst, suffix = self.components(memory)
        pair = (src.unsqueeze(2) + dst).flatten(1)
        none = torch.cat((torch.zeros_like(src[:, :1]), suffix[:, :, 0]), 1)
        plain = pair + none.index_select(1, self.suffix_id)
        promo = pair.index_select(1, self.pairs).unsqueeze(-1) + suffix[:, :, 1:]
        return torch.cat((plain, promo.flatten(1)), 1)


class BoardTransformer(nn.Module):
    def __init__(self, kind):
        super().__init__()
        if kind not in ("encoder", "decoder"):
            raise ValueError(kind)
        self.kind = kind
        self.token = nn.Linear(18, WIDTH)
        self.position = nn.Parameter(torch.randn(1, 64, WIDTH)*.05)
        s = torch.arange(64)
        offset = s // 8 * 15 + s % 8
        # Sharing a displacement bias lets the model learn the geometry of a move.
        self.register_buffer("offset", (offset[:, None]-offset[None, :]+112).flatten(),
                             persistent=False)
        self.relative = nn.Parameter(torch.zeros(HEADS, 225))
        self.layers = nn.ModuleList(Layer() for _ in range(DEPTH))
        self.norm = nn.LayerNorm(WIDTH)
        self.value = nn.Sequential(nn.Linear(WIDTH, 4), nn.ReLU(), nn.Flatten(),
                                   nn.Linear(256, 32), nn.ReLU(), nn.Linear(32, 1), nn.Tanh())
        self.policy = WholeMove() if kind == "encoder" else PrefixDecoder()
        index = list(range(len(MOVES))) if kind == "encoder" else DECODER_INDEX
        self.register_buffer("slots", torch.tensor(index), persistent=False)

    def memory(self, x):
        h = self.token(x.flatten(2).transpose(1, 2)) + self.position
        bias = self.relative.index_select(1, self.offset).reshape(1, HEADS, 64, 64)
        for layer in self.layers:
            h = layer(h, bias)
        return self.norm(h)

    def forward(self, x):
        h = self.memory(x)
        return self.policy(h), self.value(h).flatten()

    def legal(self, raw, ids):
        slots = self.slots[ids.clamp_min(0)]
        return raw.gather(1, slots).masked_fill(ids < 0, -1e9)
