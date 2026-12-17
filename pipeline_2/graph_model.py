"""Learn mistake risk from a graph of attacks and protection on the current board."""

import argparse
import hashlib
import json
from pathlib import Path

import chess
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from baseline_features import Standardizer, board_features, canonical_board, clock_context
from baselines import collect_predictions, validate_dataset, validation_average_precision
from evaluate_risk import bootstrapped_metrics, confidence_interval, game_draws


ROOT = Path(__file__).resolve().parent
POSITIONS = ROOT / "data" / "processed" / "positions.csv.gz"
RESULTS = ROOT / "results"
TRACE_ROW = "187888491336:20"
NODE_COUNT = 32
SEED = 156
WIDTH = 16
HEAD_WIDTH = 24
MAX_EPOCHS = 20
BATCH = 192
LEARNING_RATE = 0.002
WEIGHT_DECAY = 0.03
PATIENCE = 5
ATTACK, PROTECT = 1, 2
GRAPH, MIXED = "Graph GNN", "Side-mixing GNN"


def encode_pieces(board):
    """Encode occupied squares and directed, geometric incoming relationships."""
    squares = sorted(board.piece_map())
    nodes = np.zeros((NODE_COUNT, 14), dtype=np.float32)
    edges = np.zeros((NODE_COUNT, NODE_COUNT), dtype=np.uint8)
    slots = {square: i for i, square in enumerate(squares)}
    for source, slot in slots.items():
        piece = board.piece_at(source)
        side_offset = 0 if piece.color == chess.WHITE else 6
        nodes[slot, side_offset + piece.piece_type - 1] = 1
        nodes[slot, 12] = (2 * chess.square_file(source) - 7) / 7
        nodes[slot, 13] = (2 * chess.square_rank(source) - 7) / 7
        for target in chess.scan_forward(board.attacks_mask(source) & board.occupied):
            friendly = piece.color == board.color_at(target)
            edges[slots[target], slot] = PROTECT if friendly else ATTACK
    return nodes, edges, squares


def collect_inputs(rows):
    nodes = np.empty((len(rows), NODE_COUNT, 14), dtype=np.float32)
    edges = np.empty((len(rows), NODE_COUNT, NODE_COUNT), dtype=np.uint8)
    tabular = []
    for i, fen in enumerate(rows["fen"]):
        board = canonical_board(fen)
        nodes[i], edges[i], _ = encode_pieces(board)
        tabular.append(board_features(board))
    tabular = np.column_stack((clock_context(rows), np.asarray(tabular, dtype=np.float32)))
    return nodes, edges, tabular


def mean_weights(links):
    counts = links.sum(dim=-1, keepdim=True)
    return links.to(torch.float32) / counts.clamp_min(1)


class GraphLayer(nn.Module):
    """One learned self update and one matrix per incoming relationship."""

    def __init__(self, width):
        super().__init__()
        self.self_weight = nn.Parameter(torch.empty(width, width))
        self.attack_weight = nn.Parameter(torch.empty(width, width))
        self.protect_weight = nn.Parameter(torch.empty(width, width))
        self.bias = nn.Parameter(torch.zeros(width))
        for weight in (self.self_weight, self.attack_weight, self.protect_weight):
            nn.init.xavier_uniform_(weight)

    def updates(self, hidden, attack, protect):
        return (
            hidden @ self.self_weight,
            (attack @ hidden) @ self.attack_weight,
            (protect @ hidden) @ self.protect_weight,
        )

    def forward(self, hidden, attack, protect):
        own, attacked, defended = self.updates(hidden, attack, protect)
        return torch.relu(own + attacked + defended + self.bias)


def pool_side(hidden, side):
    """Keep the side's typical response and the strongest response per channel."""
    mask = side.unsqueeze(dim=-1)
    average = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
    maximum = hidden.masked_fill(~mask, 0).amax(dim=1)
    return average, maximum


class BoardGraph(nn.Module):
    """Predict from the position graph plus the same 54 inputs as the dense net."""

    def __init__(self, rounds, mix, prior_logit, tabular_width=54):
        super().__init__()
        self.mix = mix
        self.input = nn.Linear(14, WIDTH)
        self.layers = nn.ModuleList(GraphLayer(WIDTH) for _ in range(rounds))
        self.readout = nn.Linear(4 * WIDTH + tabular_width, HEAD_WIDTH)
        self.output = nn.Linear(HEAD_WIDTH, 1)
        with torch.no_grad():
            self.output.bias.fill_(prior_logit)

    def relationship_weights(self, nodes, edges):
        own = nodes[:, :, :6].sum(dim=2).bool()
        opponent = nodes[:, :, 6:12].sum(dim=2).bool()
        if self.mix:
            # Equal capacity. Replace geometric edges by all allowed same/opposite-side pairs.
            different = ((own[:, :, None] & opponent[:, None, :])
                         | (opponent[:, :, None] & own[:, None, :]))
            same = ((own[:, :, None] & own[:, None, :])
                    | (opponent[:, :, None] & opponent[:, None, :]))
            diagonal = torch.eye(nodes.shape[1], dtype=torch.bool, device=nodes.device)
            attack, protect = different, same & ~diagonal
        else:
            attack, protect = edges == ATTACK, edges == PROTECT
        return mean_weights(attack), mean_weights(protect), own, opponent

    def forward(self, nodes, edges, tabular):
        attack, protect, own, opponent = self.relationship_weights(nodes, edges)
        hidden = torch.relu(self.input(nodes))
        for layer in self.layers:
            hidden = layer(hidden, attack, protect)
        summary = torch.cat((*pool_side(hidden, own), *pool_side(hidden, opponent), tabular), dim=1)
        return self.output(torch.relu(self.readout(summary))).squeeze(dim=1)


def load_graph(checkpoint, rounds, mix=False):
    """Restore the fitted model and training normalizer from the NPZ archive."""
    model = BoardGraph(rounds, mix, prior_logit=0.0)
    prefix = "mixed" if mix else "graph"
    with np.load(checkpoint) as saved:
        state = {key: torch.from_numpy(saved[f"{prefix}__{key}"]) for key in model.state_dict()}
        scaler = Standardizer(**{key: saved[f"scaler_{key}"] for key in Standardizer.__annotations__})
    model.load_state_dict(state)
    return model.eval(), scaler


@torch.inference_mode()
def probabilities(model, inputs, indices):
    model.eval()
    chunks = [model(*(x[batch] for x in inputs)).sigmoid().cpu().numpy()
              for batch in np.array_split(indices, max(1, (len(indices) + BATCH - 1) // BATCH))]
    return np.concatenate(chunks)


def fit(rows, inputs, labels, rounds, mix, prior_logit, history):
    torch.manual_seed(SEED)
    generator = np.random.default_rng(SEED)
    model = BoardGraph(rounds, mix, prior_logit)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    training = np.flatnonzero(rows["split"].eq("train"))
    validation = np.flatnonzero(rows["split"].eq("validation"))
    validation_format = rows["format"].to_numpy()[validation]
    model_name = MIXED if mix else GRAPH
    best_ap, best_epoch = -np.inf, 0
    best_state = None
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        shuffled = generator.permutation(training)
        mean_loss = 0.0
        for batch in np.array_split(shuffled, (len(shuffled) + BATCH - 1) // BATCH):
            optimizer.zero_grad()
            logits = model(*(x[batch] for x in inputs))
            loss = F.binary_cross_entropy_with_logits(logits, labels[batch])
            loss.backward()
            optimizer.step()
            mean_loss += len(batch) * loss.detach().item() / len(training)
        validation_ap = validation_average_precision(
            labels[validation].numpy(), probabilities(model, inputs, validation), validation_format, "pooled",
        )
        history.append({"model": model_name, "rounds": rounds, "epoch": epoch,
                        "train_loss": mean_loss, "validation_macro_ap": validation_ap})
        if validation_ap > best_ap:
            best_ap, best_epoch = validation_ap, epoch
            best_state = {name: values.detach().clone() for name, values in model.state_dict().items()}
        print(f"{model_name}, rounds {rounds}, epoch {epoch}: AP {validation_ap:.4f}", flush=True)
        if epoch >= 8 and epoch >= best_epoch + PATIENCE:
            break
    model.load_state_dict(best_state)
    return model, {
        "model": model_name, "rounds": rounds, "selected_epoch": best_epoch,
        "validation_macro_ap": best_ap, "parameters": sum(p.numel() for p in model.parameters()),
    }


def pair_intervals(predictions, repeats):
    records = []
    rng = np.random.default_rng(SEED)
    for fmt, group in predictions.loc[predictions.split.eq("test")].groupby("format", sort=True):
        first = group.loc[group.model.eq(GRAPH)].set_index("row_id")
        second = group.loc[group.model.eq(MIXED)].set_index("row_id").reindex(first.index)
        if not first.game_id.equals(second.game_id) or not first.substantial_mistake.equals(second.substantial_mistake):
            raise ValueError("Graph and control predictions do not share the same test turns")
        labels = first.substantial_mistake.to_numpy()
        game_of_row, multiplicities = game_draws(first.game_id.to_numpy(), rng, repeats)
        graph = bootstrapped_metrics(labels, first.probability.to_numpy(), game_of_row, multiplicities)
        mixed = bootstrapped_metrics(labels, second.probability.to_numpy(), game_of_row, multiplicities)
        for metric, samples in graph.items():
            for name, values in ((GRAPH, samples), (MIXED, mixed[metric]), ("Graph minus side mixing", samples - mixed[metric])):
                lo, hi, used = confidence_interval(values)
                records.append({"model_or_difference": name, "format": fmt, "metric": metric,
                                "ci_low": lo, "ci_high": hi, "draws": used})
    return pd.DataFrame(records)


@torch.inference_mode()
def trace_rapid(rows, model, inputs):
    i, = np.flatnonzero(rows["row_id"].eq(TRACE_ROW))
    nodes, edges, tabular = (x[i:i + 1] for x in inputs)
    board = canonical_board(rows.iloc[i].fen)
    _, check_edges, squares = encode_pieces(board)
    target = squares.index(chess.C4)
    bishop = squares.index(chess.E2)
    if check_edges[target, bishop] != PROTECT:
        raise ValueError("Expected the bishop on e2 to defend c4")
    attack, protect, _, _ = model.relationship_weights(nodes, edges)
    hidden = torch.relu(model.input(nodes))
    layer = model.layers[0]
    own, attacked, defended = layer.updates(hidden, attack, protect)

    def channel_trace(channel):
        bias = layer.bias[channel]
        components = (own[0, target, channel], attacked[0, target, channel], defended[0, target, channel], bias)
        return {
            "channel_zero_indexed": channel, "own_term": float(components[0]),
            "attack_term": float(components[1]), "protect_term": float(components[2]), "bias": float(bias),
            "first_layer_preactivation": float(sum(components)),
            "first_layer_activation": float(sum(components).relu()),
        }

    def ordered_edges(role):
        return [chess.square_name(sq) for j, sq in enumerate(squares) if check_edges[target, j] == role]

    channel = int(defended[0, target].abs().argmax())
    active = (own[0, target] + attacked[0, target] + defended[0, target] + layer.bias) > 0
    active_candidates = torch.where(active)[0]
    strongest_active = (
        channel_trace(int(active_candidates[defended[0, target, active_candidates].abs().argmax()]))
        if len(active_candidates) else None
    )
    logit = model(nodes, edges, tabular)[0]
    return {
        "row_id": TRACE_ROW, "fen": board.fen(), "label": int(rows.iloc[i].substantial_mistake),
        "protected_square": "c4", "incoming_attackers": ordered_edges(ATTACK),
        "incoming_protectors": ordered_edges(PROTECT), "ply_input": "board before the move",
        **channel_trace(channel), "strongest_active_protection_channel": strongest_active,
        "logit": float(logit), "probability": float(logit.sigmoid()),
    }


def save_results(rows, labels, inputs, scaler, fits, candidates, history, output, positions_path, repeats):
    path = output
    path.mkdir(parents=True, exist_ok=True)
    val_mask = rows.split.eq("validation").to_numpy()
    test_mask = rows.split.eq("test").to_numpy()
    all_predictions, all_metrics = [], []
    weights = {f"scaler_{name}": values for name, values in vars(scaler).items()}
    for model, settings in fits:
        name = settings["model"]
        predictions, metrics = collect_predictions(
            rows, labels.numpy(), (name, "pooled"),
            {"validation": probabilities(model, inputs, np.flatnonzero(val_mask)),
             "test": probabilities(model, inputs, np.flatnonzero(test_mask))},
            val_mask, test_mask,
        )
        all_predictions.extend(predictions)
        all_metrics.extend(metrics)
        prefix = "mixed" if model.mix else "graph"
        weights.update({f"{prefix}__{key}": value.cpu().numpy() for key, value in model.state_dict().items()})
    all_predictions = pd.concat(all_predictions, ignore_index=True)
    all_predictions.to_csv(path / "graph_predictions.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    pd.DataFrame(all_metrics).to_csv(path / "graph_metrics.csv", index=False)
    pair_intervals(all_predictions, repeats).to_csv(path / "graph_heldout_intervals.csv", index=False)
    pd.DataFrame(history).to_csv(path / "graph_history.csv", index=False)
    np.savez_compressed(path / "graph_checkpoints.npz", **weights)
    trace = trace_rapid(rows, fits[0][0], inputs)
    (path / "graph_trace.json").write_text(json.dumps(trace, indent=2) + "\n")
    run = {
        "positions_sha256": hashlib.sha256(positions_path.read_bytes()).hexdigest(),
        "target": "Stockfish expected points loss at least 0.10, identical to main dataset",
        "node_features": "12 side and piece-type indicators and 2 rank/file coordinates in [-1, 1]",
        "relation_orientation": "edges[receiver, source] on geometrically reachable occupied squares",
        "control": "All opposite-side pieces replace geometric attackers. All other same-side pieces replace protectors.",
        "pooling": "Componentwise mean and maximum over occupied pieces, split by side",
        "selection": "Equal-format validation AP. Try 1 and 2 graph rounds. Use winning depth in the matched side-mixing control.",
        "chronological_rows": rows.split.value_counts().to_dict(),
        "candidates": candidates, "selected": [settings for _, settings in fits],
        "optimizer": {"name": "AdamW", "seed": SEED, "batch_size_limit": BATCH,
                      "learning_rate": LEARNING_RATE, "weight_decay": WEIGHT_DECAY,
                      "max_epochs": MAX_EPOCHS, "patience": PATIENCE},
        "graph_width": WIDTH, "readout_width": HEAD_WIDTH,
        "bootstrap": {"unit": "Whole test games within each format", "draws": repeats, "seed": SEED},
    }
    (path / "graph_run.json").write_text(json.dumps(run, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--positions", type=Path, default=POSITIONS)
    parser.add_argument("--output", type=Path, default=RESULTS)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=4000)
    args = parser.parse_args()
    if args.repeats < 1:
        raise ValueError("Need at least one bootstrap draw")
    torch.set_num_threads(args.threads)
    rows = pd.read_csv(args.positions, dtype={"row_id": str, "game_id": str})
    validate_dataset(rows)
    nodes, edges, tabular = collect_inputs(rows)
    training = rows.split.eq("train").to_numpy()
    scaler = Standardizer.fit(tabular[training])
    inputs = tuple(map(torch.from_numpy, (nodes, edges, scaler.transform(tabular))))
    labels = torch.from_numpy(rows.substantial_mistake.to_numpy(dtype=np.float32))
    prevalence = labels[training].mean().item()
    prior_logit = float(np.log(prevalence / (1 - prevalence)))
    history = []
    candidates = [fit(rows, inputs, labels, rounds, False, prior_logit, history) for rounds in (1, 2)]
    selected = max(candidates, key=lambda item: item[1]["validation_macro_ap"])
    control = fit(rows, inputs, labels, selected[1]["rounds"], True, prior_logit, history)
    save_results(rows, labels, inputs, scaler, [selected, control], [b for _, b in candidates],
                 history, args.output, args.positions, args.repeats)


if __name__ == "__main__":
    main()
