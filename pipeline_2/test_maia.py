"""Focused checks for Maia's move encoding, masking, and pregame ratings."""

import chess
from maia2.inference import prepare
import pandas as pd
import pytest
import torch

from maia_features import encode_position, rating_inputs
from maia_transfer import legal_move_summary, move_loss


@pytest.mark.parametrize(("fen", "move", "canonical"), [
    (chess.STARTING_FEN, "e2e4", "e2e4"),
    ("7k/8/8/8/8/8/7p/K7 b - - 0 1", "h2h1n", "h7h8n"),
    ("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1", "e8g8", "e1g1"),
    ("7k/8/8/8/4Pp2/8/8/K7 b - e3 0 1", "f4e3", "f5e6"),
])
def test_legal_move_from_both_colors_and_special_moves(fen, move, canonical):
    vocabulary, _, _ = prepare()
    board, black, index, legal = encode_position(fen, move, vocabulary)
    assert board.turn == chess.WHITE
    assert black == (fen.split()[1] == "b")
    assert index == vocabulary[canonical]
    assert index in legal


def test_move_likelihood_masks_illegal_logits_and_breaks_legal_ties():
    logits = torch.tensor([[0.0, 2.0, 1000.0, 2.0, 2.0]], requires_grad=True)
    legal = torch.tensor([[False, True, False, True, True]])
    chosen = torch.tensor([4])
    loss = move_loss(logits, legal, chosen)
    assert loss.item() == pytest.approx(1.0986123)
    loss.backward()
    assert logits.grad[0, 2].item() == 0.0
    scores = legal_move_summary(logits.detach(), legal, chosen)
    assert scores["top_indices"].tolist() == [[1, 3, 4]]
    assert scores["rank"].tolist() == [3]


def test_rating_fallback_uses_training_game_medians():
    rows = pd.DataFrame({
        "game_id": ["a", "a", "b", "c", "d", "e"],
        "format": ["bullet", "bullet", "bullet", "bullet", "rapid", "rapid"],
        "split": ["train", "train", "train", "test", "train", "test"],
        "player_elo": [1000, 1000, 1400, None, 1100, 2300],
        "opponent_elo": [1000, 1000, 1300, None, 1150, None],
    })
    active, opponent, audit = rating_inputs(rows)
    assert active.tolist() == [1000, 1000, 1400, 1200, 1100, 2300]
    assert opponent.tolist() == [1000, 1000, 1300, 1200, 1150, 2300]
    assert audit["active_train_medians"] == {"bullet": 1200, "rapid": 1100}
