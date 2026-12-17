"""Official Maia-2 loading, player-relative encoding, and cached forward passes."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import chess
from maia2 import inference, model
from maia2.utils import board_to_tensor, map_to_category, mirror_move
import numpy as np
import pandas as pd
import torch


ROOT = Path(__file__).resolve().parent
FORMATS = ("bullet", "rapid")
CHECKPOINT_SHA256 = "65aae8465eed5e65df66a24ea7370715579f9e5435098d06fe18bdb1e267e997"
CHECKPOINT_URL = "https://drive.google.com/uc?id=1gbC1-c7c0EQOPPAVpGWubezeEW8grVwc"
CHECKPOINT_DIR = ROOT / ".cache" / "maia"
CACHE_VERSION = 1
INPUT_COLUMNS = ["row_id", "game_id", "split", "format", "fen", "move_uci", "player_elo", "opponent_elo"]


def load_rows(path):
    if Path(path).suffix == ".parquet":
        rows = pd.read_parquet(path)
    else:
        rows = pd.read_csv(path, dtype={"row_id": str, "game_id": str})
    missing = set(INPUT_COLUMNS) - set(rows)
    if missing:
        raise ValueError(f"Input positions are missing columns: {sorted(missing)}")
    rows = rows.sort_values("row_id").reset_index(drop=True)
    if rows.row_id.isna().any() or rows.row_id.duplicated().any():
        raise ValueError("Maia rows must have non-null, unique row IDs.")
    if set(rows["format"]) != set(FORMATS) or set(rows.split) != {"train", "validation", "test"}:
        raise ValueError("Maia requires bullet and rapid rows and all three study splits.")
    if rows.groupby("game_id").split.nunique().max() != 1:
        raise ValueError("Maia requires a whole-game split.")
    return rows


def rating_inputs(rows):
    """Use observed pregame proxies, then the active rating for unknown opponents."""
    own = pd.to_numeric(rows.player_elo, errors="coerce")
    opponent = pd.to_numeric(rows.opponent_elo, errors="coerce")
    previous = rows.loc[rows.split.eq("train"), ["format", "game_id"]].assign(
        rating=own[rows.split.eq("train")]
    ).drop_duplicates("game_id")
    medians = previous.groupby("format").rating.median()
    median = previous.rating.median()
    fallback = int(median) if np.isfinite(median) else 1200
    prior = rows["format"].map(medians).fillna(fallback)
    own_input = own.fillna(prior).astype(int)
    opponent_input = opponent.fillna(own_input).astype(int)
    return own_input, opponent_input, {
        "active_train_medians": {name: int(medians.get(name, fallback)) if np.isfinite(medians.get(name, fallback)) else fallback for name in FORMATS},
        "missing_active_rows": int(own.isna().sum()),
        "missing_opponent_rows": int(opponent.isna().sum()),
        "missing_by_format_split": [
            {"format": fmt, "split": split, "n": len(index),
             "missing_active_rows": int(own.loc[index].isna().sum()),
             "missing_opponent_rows": int(opponent.loc[index].isna().sum())}
            for (fmt, split), index in rows.groupby(["format", "split"]).groups.items()
        ],
    }


def encode_position(fen, move_uci, move_index):
    """Keep active pieces on Maia's White planes, including for Black games."""
    board = chess.Board(fen)
    black = board.turn == chess.BLACK
    canonical = board.mirror() if black else board
    played = mirror_move(move_uci) if black else move_uci
    legal = [move_index[move.uci()] for move in canonical.legal_moves]
    if move_index.get(played) not in legal:
        raise ValueError(f"Recorded move {move_uci} is not legal from {fen}.")
    return canonical, black, move_index[played], legal


def prefix_forward(maia, boards, active_elo, opponent_elo):
    """Return the eight tokens after the final pretrained attention residual."""
    patches = maia.chess_cnn(boards).flatten(2)
    tokens = maia.dropout(maia.to_patch_embedding(patches) + maia.pos_embedding)
    ratings = torch.cat((maia.elo_embedding(active_elo), maia.elo_embedding(opponent_elo)), dim=1)

    for attention, feed_forward in maia.transformer.elo_layers[:-1]:
        tokens = tokens + attention(tokens, ratings)
        tokens = tokens + feed_forward(tokens)

    attention, _ = maia.transformer.elo_layers[-1]
    return tokens + attention(tokens, ratings)


def finish_embedding(prefix_tokens, feed_forward, token_norm, board_norm):
    """Finish the last residual block, pool tokens, and normalize the board vector."""
    tokens = prefix_tokens + feed_forward(prefix_tokens)
    return board_norm(token_norm(tokens).mean(dim=1))


def load_maia(checkpoint_dir, device):
    # maia2 0.11 verifies the released asset against its published SHA-256 before loading.
    maia = model.from_pretrained("rapid", device=device, save_root=checkpoint_dir)
    maia.eval().requires_grad_(False)
    return maia


def cache_path(rows, checkpoint_dir):
    # Labels and Stockfish fields do not enter this key or the pretrained encoder.
    digest = hashlib.sha256(CHECKPOINT_SHA256.encode())
    digest.update(rows[INPUT_COLUMNS].to_csv(index=False).encode())
    key = digest.hexdigest()[:16]
    return checkpoint_dir / f"positions_v{CACHE_VERSION}_{key}.pt"


def encoder_key(canonical, active, opponent):
    return (canonical.board_fen(), canonical.castling_rights, canonical.ep_square, active, opponent)


def reusable_prefixes(source_positions, checkpoint_dir):
    """Index prior verified activations by every input that can change the prefix."""
    if source_positions is None:
        return {}, None
    rows = load_rows(source_positions)
    path = cache_path(rows, checkpoint_dir)
    if not path.exists():
        raise ValueError(f"No verified Maia cache for reuse source {source_positions}")
    cache = torch.load(path, weights_only=True, mmap=True)
    if cache["row_ids"] != rows.row_id.astype(str).tolist():
        raise ValueError("Maia cache row IDs differ from the requested reuse source")
    active, opponent, _ = rating_inputs(rows)
    _, elo_classes, _ = inference.prepare()
    keys = {}
    for fen, active_elo, opponent_elo, index in zip(rows.fen, active, opponent, cache["indices"].tolist()):
        board = chess.Board(fen)
        canonical = board if board.turn == chess.WHITE else board.mirror()
        key = encoder_key(canonical, map_to_category(active_elo, elo_classes), map_to_category(opponent_elo, elo_classes))
        keys[key] = index
    return keys, cache["prefix_tokens"]


def build_cache(rows, maia, path, batch_size, device, reuse_source=None):
    move_index, elo_classes, _ = inference.prepare()
    own_ratings, opponent_ratings, rating_audit = rating_inputs(rows)
    legal_masks = torch.zeros((len(rows), len(move_index)), dtype=torch.bool)
    targets = torch.empty(len(rows), dtype=torch.long)
    black = torch.empty(len(rows), dtype=torch.bool)
    # Early openings and repetitions can share a forward pass when both Elo bins agree.
    old_keys, old_tokens = reusable_prefixes(reuse_source, path.parent)
    unique_keys, source_indices, inputs, reused_pairs = {}, [], [], []
    for i, (fen, move_uci) in enumerate(rows[["fen", "move_uci"]].itertuples(index=False, name=None)):
        canonical, black[i], targets[i], legal = encode_position(fen, move_uci, move_index)
        legal_masks[i, legal] = True
        active = map_to_category(own_ratings.iat[i], elo_classes)
        opponent = map_to_category(opponent_ratings.iat[i], elo_classes)
        key = encoder_key(canonical, active, opponent)
        if key not in unique_keys:
            index = len(unique_keys)
            unique_keys[key] = index
            if key in old_keys:
                reused_pairs.append((index, old_keys[key]))
            else:
                inputs.append((index, board_to_tensor(canonical), active, opponent))
        source_indices.append(unique_keys[key])

    tokens = torch.empty((len(unique_keys), maia.cfg.vit_length, maia.cfg.dim_vit), dtype=torch.float32)
    started = time.monotonic()
    for start in range(0, len(reused_pairs), batch_size):
        new, old = zip(*reused_pairs[start:start + batch_size])
        tokens[list(new)] = old_tokens[list(old)]
    with torch.no_grad():
        for start in range(0, len(inputs), batch_size):
            positions, boards, active, opponent = zip(*inputs[start:start + batch_size])
            args = (
                torch.stack(boards).to(device),
                torch.tensor(active, device=device),
                torch.tensor(opponent, device=device),
            )
            prefix_tokens = prefix_forward(maia, *args)
            if start == 0:
                embedding = finish_embedding(
                    prefix_tokens, maia.transformer.elo_layers[-1][-1],
                    maia.transformer.norm, maia.last_ln,
                )
                reference, _, _ = maia(*args)
                torch.testing.assert_close(maia.fc_1(embedding), reference, rtol=1e-4, atol=1e-5)
            tokens[list(positions)] = prefix_tokens.cpu()
            if (start // batch_size + 1) % 20 == 0:
                print(f"Maia encoder: {min(start + batch_size, len(inputs)):,}/{len(inputs):,} new unique inputs", flush=True)

    result = {
        "row_ids": rows.row_id.astype(str).tolist(),
        "prefix_tokens": tokens,
        "indices": torch.tensor(source_indices),
        "legal": legal_masks,
        "target": targets,
        "black": black,
        "rating_audit": rating_audit,
        "prefix_reused_inputs": len(reused_pairs),
        "prefix_device": device,
        "prefix_seconds": time.monotonic() - started,
    }
    temporary = path.with_suffix(f".{time.time_ns()}.part")
    torch.save(result, temporary)
    temporary.replace(path)
    print(f"Cached Maia prefixes for {len(rows):,} moves ({len(unique_keys):,} unique inputs; "
          f"{len(reused_pairs):,} reused).", flush=True)
    return result


def get_cache(rows, maia, checkpoint_dir, batch_size, device, reuse_source=None):
    path = cache_path(rows, checkpoint_dir)
    if path.exists():
        cached = torch.load(path, weights_only=True, mmap=True)
        if cached["row_ids"] != rows.row_id.astype(str).tolist():
            raise ValueError("Maia cache row IDs differ from requested rows.")
        return cached
    return build_cache(rows, maia, path, batch_size, device, reuse_source)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("positions", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--checkpoint-dir", type=Path, default=CHECKPOINT_DIR)
    parser.add_argument("--reuse-prefix-from", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(3)
    rows = load_rows(args.positions)
    maia = load_maia(args.checkpoint_dir, args.device)
    result = get_cache(rows, maia, args.checkpoint_dir, args.batch_size, args.device, args.reuse_prefix_from)
    print(json.dumps(result["rating_audit"], indent=2))


if __name__ == "__main__":
    main()
