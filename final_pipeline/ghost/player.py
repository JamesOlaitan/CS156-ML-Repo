"""Reload the original or taught Maia-2 adapters without training data or teachers."""
from functools import lru_cache
from pathlib import Path
import sys

import chess
from maia2.inference import prepare
from maia2.utils import board_to_tensor, map_to_category, mirror_move
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parents[1] / "pipeline_2"
# Pipeline 2 used script-level imports. Keep its modules at the end of the search path.
if str(PREVIOUS) not in sys.path:
    sys.path.append(str(PREVIOUS))
from maia_features import (CHECKPOINT_DIR, CHECKPOINT_SHA256, FORMATS, load_maia,
                           prefix_forward)
from maia_transfer import PersonalMaia, restore, snapshot

MOVE_INDEX, ELO, VOCAB = prepare()
BASE = dict(bullet=60., rapid=600.)


@lru_cache(maxsize=2)
def _backbone(device):
    return load_maia(CHECKPOINT_DIR, device)


def backbone(device="cpu"):
    return _backbone(device)


def new_player(device="cpu"):
    return PersonalMaia("maia_separate", backbone(device), 10).to(device).eval()


def save(name, model, metadata, **experiment):
    path = HERE / "weights" / (name + ".pt")
    path.parent.mkdir(exist_ok=True)
    # Save the fitted parameters. The original non-trainable base is checksum verified separately.
    state = {"state": snapshot(model), "metadata": metadata, "experiment": experiment,
             "base": CHECKPOINT_SHA256, "vocabulary": VOCAB, "version": 1}
    part = path.with_suffix(".pt.part")
    torch.save(state, part)
    part.replace(path)


def context(inputs, norm):
    """Apply the train-only pre-move transform, preserving missing-value indicators."""
    x = np.asarray(inputs, float)
    missing = ~np.isfinite(x)
    filled = np.where(missing, norm["log1p_train_medians"], np.log1p(np.maximum(x, 0)))
    scaled = (filled - norm["filled_train_mean"]) / norm["filled_train_std"]
    return torch.from_numpy(np.column_stack((scaled.clip(-8, 8), missing))).float()


def external_inputs(boards, fmt, info, own=None, opp=None, elo=None, opp_elo=None,
                    base=None, increment=None, device="cpu"):
    n = len(boards)
    base = [BASE[fmt]] * n if base is None else base
    own = base if own is None else own
    opp = base if opp is None else opp
    increment = [0.] * n if increment is None else increment
    elo = [info["rating"]] * n if elo is None else elo
    opp_elo = elo if opp_elo is None else opp_elo
    game = context(np.column_stack((own, opp, base, increment, [b.ply() for b in boards])),
                   info["clock"])
    legal = torch.zeros((n, len(VOCAB)), dtype=torch.bool)
    encoded = []
    for i, raw in enumerate(boards):
        board = raw if raw.turn else raw.mirror()
        moves = [MOVE_INDEX[m.uci()] for m in board.legal_moves]
        if not moves:
            raise ValueError("Cannot play a finished position without legal moves")
        legal[i, moves] = True
        encoded.append(board_to_tensor(board))

    def ratings(values):
        return torch.tensor([map_to_category(int(value), ELO) for value in values])

    with torch.no_grad():
        prefix = prefix_forward(backbone(device), torch.stack(encoded).to(device),
                                ratings(elo).to(device), ratings(opp_elo).to(device))
    return prefix, game, legal


class Ghost:
    """Policy emits absolute UCI probabilities. Tournament defaults are 60+0 and 600+0."""

    def __init__(self, name="original", device="cpu"):
        payload = torch.load(HERE / "weights" / f"{name}.pt", weights_only=True, map_location="cpu")
        if payload["base"] != CHECKPOINT_SHA256 or payload["vocabulary"] != VOCAB or payload["version"] != 1:
            raise ValueError("Incompatible Maia-2 build or adapter")
        self.device = device
        self.model = new_player(device)
        if payload["state"].keys() != snapshot(self.model).keys():
            raise ValueError("Adapter parameters incomplete")
        restore(self.model, payload["state"])
        self.name = name
        self.metadata = payload["metadata"]

    @torch.inference_mode()
    def policies(self, boards, fmt, own=None, opp=None, **pregame):
        if not boards:
            return []
        fmt = fmt.lower()
        tokens, extra, legal = external_inputs(boards, fmt, self.metadata[fmt], own, opp, device=self.device, **pregame)
        _, logits = self.model(fmt, extra.to(self.device), tokens)
        probs = logits.cpu().masked_fill(~legal, -torch.inf).softmax(-1)
        out = []
        for board, row, mask in zip(boards, probs, legal):
            out.append({(VOCAB[i] if board.turn else mirror_move(VOCAB[i])): float(row[i])
                        for i in mask.nonzero().flatten().tolist()})
        return out

    def policy(self, board, fmt, own=None, opp=None, **pregame):
        def single(x):
            return None if x is None else [x]
        return self.policies([board], fmt, single(own), single(opp),
                             **{k: single(v) for k, v in pregame.items()})[0]

    def play(self, board, fmt, own=None, opp=None, **pregame):
        p = self.policy(board, fmt, own, opp, **pregame)
        return chess.Move.from_uci(max(p, key=p.get))
