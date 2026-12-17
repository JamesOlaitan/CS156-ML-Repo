"""Check the hand-written derivatives and the pre-move boundary."""

import unittest

import chess
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from sklearn.metrics import average_precision_score

from baseline_features import Standardizer, board_planes, canonical_board
from evaluate_risk import bootstrapped_metrics
from manual_models import (
    HistogramBinner, ManualCNN, ManualMLP, ManualXGBoost, cross_correlate, sigmoid,
)


def numerical_gradient(function, weights, position, epsilon=1e-5):
    original = weights[position]
    weights[position] = original + epsilon
    high = function()
    weights[position] = original - epsilon
    low = function()
    weights[position] = original
    return (high - low) / (2 * epsilon)


class ManualModelChecks(unittest.TestCase):
    def assert_model_gradient(self, model, x, y):
        model.parameters = {name: weight.astype(float) for name, weight in model.parameters.items()}

        def loss():
            logits = model.forward(x)[0]
            return np.mean(np.logaddexp(0, logits) - y * logits)

        analytic = model.gradients(x, y)
        for name, gradient in analytic.items():
            with self.subTest(parameter=name):
                position = np.unravel_index(np.argmax(np.abs(gradient)), gradient.shape)
                computed = numerical_gradient(loss, model.parameters[name], position)
                assert_allclose(gradient[position], computed, rtol=1e-5, atol=1e-8)

    def test_dense_backprop_matches_finite_differences(self):
        generator = np.random.default_rng(156)
        model = ManualMLP(6, (8, 4), -0.5, 156)
        self.assert_model_gradient(model, generator.normal(size=(5, 6)), np.array([0, 1, 0, 0, 1]))

    def test_convolution_backprop_matches_finite_differences(self):
        generator = np.random.default_rng(156)
        board = generator.normal(size=(5, 8, 8, 3))
        context = generator.normal(size=(5, 2))
        model = ManualCNN(3, 2, 4, 3, -0.5, 156)
        self.assert_model_gradient(model, (board, context), np.array([0, 1, 0, 0, 1]))

    def test_shared_kernel_scans_all_squares_with_zero_padding(self):
        generator = np.random.default_rng(156)
        board = generator.normal(size=(2, 3, 5, 3))
        weights = generator.normal(size=(3, 3, 3, 2))
        bias = generator.normal(size=2)
        observed, _ = cross_correlate(board, weights, bias)
        padded = np.pad(board, ((0, 0), (1, 1), (1, 1), (0, 0)))
        expected = np.empty((2, 3, 5, 2))
        for game, row, col, filter_index in np.ndindex(expected.shape):
            square = padded[game, row:row+3, col:col+3] * weights[:, :, :, filter_index]
            expected[game, row, col, filter_index] = square.sum() + bias[filter_index]
        assert_allclose(observed, expected, atol=1e-10)

    def test_tree_newton_step_and_split(self):
        features = np.arange(8).reshape(-1, 1)
        targets = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        binner = HistogramBinner(features, 8)
        binned = binner.transform(features)
        model = ManualXGBoost(binner, 0, depth=1, learning_rate=0.5,
                              regularization=1, split_cost=0.1, min_leaf=2)
        list(model.rounds(binned, targets, 1))
        # At p=0.5, both children have summed curvature 4 * 0.25 = 1.
        # Their gradients are +2 and -2, hence the leaf search returns -1 and +1.
        assert_allclose(model.trees[0].predict(binned), [-1]*4 + [1]*4)
        assert_allclose(model.predict_proba(features), sigmoid(np.array([-0.5]*4 + [0.5]*4)))

    def test_black_is_mirrored_without_changing_file(self):
        board = chess.Board()
        board.push_san("e4")
        planes = board_planes(canonical_board(board.fen()))
        self.assertEqual(planes[1, 4, 0], 1)  # Black e7 pawn is the moving side's e2 pawn.
        self.assertEqual(planes[4, 4, 6], 1)  # White e4 pawn is the opponent's e5 pawn.
        self.assertEqual(planes[0, 4, 5], 1)  # King stays on the e-file.
        self.assertEqual(planes[:, :, :12].sum(), 32)

    def test_train_scope_constants_and_missing_values(self):
        train = np.array([[0, np.nan], [0, 2], [0, 4]], dtype=np.float32)
        standardizer = Standardizer.fit(train)
        assert_array_equal(standardizer.transform(np.array([[1, np.nan]])), np.zeros((1, 2)))
        assert_allclose(standardizer.medians, [0, 3])

    def test_bootstrapped_average_precision_equivalent_to_game_replication(self):
        game_of_row = np.array([0, 0, 1, 1, 1, 2])
        labels = np.array([0, 0, 0, 1, 1, 1])
        risk = np.array([0.6, 0.1, 0.3, 0.6, 0.3, 0.1])
        draws = np.array([[1, 1, 1], [0, 2, 1], [3, 0, 0]])
        actual = bootstrapped_metrics(labels, risk, game_of_row, draws)
        for position, draw in enumerate(draws[:2]):
            repeats = draw[game_of_row]
            replicated_y = np.repeat(labels, repeats)
            replicated_p = np.repeat(risk, repeats)
            assert_allclose(actual["ap"][position], average_precision_score(replicated_y, replicated_p))
            assert_allclose(actual["brier"][position], np.mean((replicated_y - replicated_p)**2))
        self.assertTrue(np.isnan(actual["ap"][2]))


if __name__ == "__main__":
    unittest.main()
