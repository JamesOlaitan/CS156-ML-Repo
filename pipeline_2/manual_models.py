"""Manual training and prediction for the tabular and spatial chess baselines."""

from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def sigmoid(logits):
    """Evaluate a logistic probability without overflowing for large logits."""
    return np.exp(-np.logaddexp(0, -logits))


def logit_prevalence(labels):
    prevalence = np.clip(float(labels.mean()), 1e-5, 1 - 1e-5)
    return float(np.log(prevalence / (1 - prevalence)))


def he_weights(generator, dimensions):
    input_width = int(np.prod(dimensions[:-1]))
    return (generator.standard_normal(dimensions) * np.sqrt(2 / input_width)).astype(np.float32)


class Adam:
    """Elementwise first and second moments, with bias correction."""

    def __init__(self, parameters, learning_rate, weight_decay):
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.first_moment = {name: np.zeros_like(w) for name, w in parameters.items()}
        self.second_moment = {name: np.zeros_like(w) for name, w in parameters.items()}
        self.step_count = 0

    def step(self, parameters, gradients):
        self.step_count += 1
        for name, weight in parameters.items():
            gradient = gradients[name]
            mean = self.first_moment[name]
            variance = self.second_moment[name]
            mean *= 0.9
            mean += 0.1 * gradient
            variance *= 0.999
            variance += 0.001 * gradient**2
            mean_corrected = mean / (1 - 0.9**self.step_count)
            var_corrected = variance / (1 - 0.999**self.step_count)
            if name.endswith("_weight"):
                weight *= 1 - self.learning_rate * self.weight_decay
            weight -= self.learning_rate * mean_corrected / (np.sqrt(var_corrected) + 1e-8)


def dense_backward(inputs, weight, delta):
    """Given dL/doutput, return dL/dinputs, dL/dweight, and dL/dbias."""
    return delta @ weight.T, inputs.T @ delta, delta.sum(axis=0)


class ManualMLP:
    """Two fully connected ReLU layers and one scalar mistake logit."""

    def __init__(self, input_width, hidden, prior_logit, seed):
        generator = np.random.default_rng(seed)
        width1, width2 = hidden
        self.parameters = {
            "first_weight": he_weights(generator, (input_width, width1)),
            "first_bias": np.zeros(width1, dtype=np.float32),
            "second_weight": he_weights(generator, (width1, width2)),
            "second_bias": np.zeros(width2, dtype=np.float32),
            "output_weight": 0.1 * he_weights(generator, (width2, 1)),
            "output_bias": np.full(1, prior_logit, dtype=np.float32),
        }

    def forward(self, x):
        p = self.parameters
        first = np.maximum(x @ p["first_weight"] + p["first_bias"], 0)
        second = np.maximum(first @ p["second_weight"] + p["second_bias"], 0)
        logits = second @ p["output_weight"] + p["output_bias"]
        return logits.ravel(), first, second

    def predict_proba(self, x):
        logits, _, _ = self.forward(x)
        return sigmoid(logits)

    def gradients(self, x, labels):
        logits, first, second = self.forward(x)
        p = self.parameters
        gradients = {}
        # The derivative of mean binary cross-entropy with respect to each logit.
        delta = ((sigmoid(logits) - labels) / len(labels))[:, None]
        back, gradients["output_weight"], gradients["output_bias"] = dense_backward(
            second, p["output_weight"], delta,
        )
        back, gradients["second_weight"], gradients["second_bias"] = dense_backward(
            first, p["second_weight"], back * (second > 0),
        )
        _, gradients["first_weight"], gradients["first_bias"] = dense_backward(
            x, p["first_weight"], back * (first > 0),
        )
        return gradients


def cross_correlate(inputs, kernels, bias):
    """Slide the same 3×3 weight array across every square, without flipping it."""
    batch, rows, cols, channels = inputs.shape
    padded = np.pad(inputs, ((0, 0), (1, 1), (1, 1), (0, 0)))
    windows = sliding_window_view(padded, (3, 3), axis=(1, 2))
    patches = windows.transpose(0, 1, 2, 4, 5, 3).reshape(batch * rows * cols, 9 * channels)
    outputs = patches @ kernels.reshape(9 * channels, -1) + bias
    return outputs.reshape(batch, rows, cols, len(bias)), patches


def cross_correlate_backward(patches, kernels, delta, propagate=True):
    """Add all spatial uses of a kernel into its gradient and backpropagate."""
    batch, rows, cols, filters = delta.shape
    channels = kernels.shape[2]
    flat_delta = delta.reshape(-1, filters)
    kernel_grad = (patches.T @ flat_delta).reshape(kernels.shape)
    bias_grad = flat_delta.sum(axis=0)
    input_grad = None
    if propagate:
        flat_kernel = kernels.reshape(-1, filters)
        patch_grad = (flat_delta @ flat_kernel.T).reshape(batch, rows, cols, 3, 3, channels)
        padded_grad = np.zeros((batch, rows + 2, cols + 2, channels), dtype=delta.dtype)
        for row in range(3):
            for col in range(3):
                padded_grad[:, row:row+rows, col:col+cols, :] += patch_grad[:, :, :, row, col, :]
        input_grad = padded_grad[:, 1:-1, 1:-1, :]
    return input_grad, kernel_grad, bias_grad


def mean_pool(board):
    batch, rows, cols, channels = board.shape
    return board.reshape(batch, rows//2, 2, cols//2, 2, channels).mean(axis=(2, 4))


def mean_pool_backward(delta):
    return delta.repeat(2, axis=1).repeat(2, axis=2) / 4


class ManualCNN:
    """Two layers of shared 3×3 filters, pooling, and a context-aware readout."""

    def __init__(self, channels, context_width, filters, hidden, prior_logit, seed):
        generator = np.random.default_rng(seed)
        self.parameters = {
            "first_weight": he_weights(generator, (3, 3, channels, filters)),
            "first_bias": np.zeros(filters, dtype=np.float32),
            "second_weight": he_weights(generator, (3, 3, filters, filters)),
            "second_bias": np.zeros(filters, dtype=np.float32),
            "dense_weight": he_weights(generator, (4*4*filters + context_width, hidden)),
            "dense_bias": np.zeros(hidden, dtype=np.float32),
            "output_weight": 0.1 * he_weights(generator, (hidden, 1)),
            "output_bias": np.full(1, prior_logit, dtype=np.float32),
        }

    def forward(self, x):
        planes, context = x
        p = self.parameters
        conv1, patches1 = cross_correlate(planes, p["first_weight"], p["first_bias"])
        act1 = np.maximum(conv1, 0)
        conv2, patches2 = cross_correlate(act1, p["second_weight"], p["second_bias"])
        act2 = np.maximum(conv2, 0)
        pooled = mean_pool(act2)
        joined = np.column_stack((pooled.reshape(len(planes), -1), context))
        hidden = np.maximum(joined @ p["dense_weight"] + p["dense_bias"], 0)
        logits = hidden @ p["output_weight"] + p["output_bias"]
        return logits.ravel(), (act1, act2, pooled, joined, hidden, patches1, patches2)

    def predict_proba(self, x):
        planes, context = x
        chunks = []
        for start in range(0, len(planes), 128):
            logits, _ = self.forward((planes[start:start+128], context[start:start+128]))
            chunks.append(sigmoid(logits))
        return np.concatenate(chunks) if chunks else np.empty(0, dtype=np.float32)

    def gradients(self, x, labels):
        logits, state = self.forward(x)
        act1, act2, pooled, joined, hidden, patches1, patches2 = state
        p = self.parameters
        gradients = {}
        delta = ((sigmoid(logits) - labels) / len(labels))[:, None]
        back, gradients["output_weight"], gradients["output_bias"] = dense_backward(
            hidden, p["output_weight"], delta,
        )
        back, gradients["dense_weight"], gradients["dense_bias"] = dense_backward(
            joined, p["dense_weight"], back * (hidden > 0),
        )
        pooled_width = int(np.prod(pooled.shape[1:]))
        spatial_back = mean_pool_backward(back[:, :pooled_width].reshape(pooled.shape))
        spatial_back, gradients["second_weight"], gradients["second_bias"] = cross_correlate_backward(
            patches2, p["second_weight"], spatial_back * (act2 > 0),
        )
        _, gradients["first_weight"], gradients["first_bias"] = cross_correlate_backward(
            patches1, p["first_weight"], spatial_back * (act1 > 0), propagate=False,
        )
        return gradients


def subset(x, index):
    if isinstance(x, tuple):
        return x[0][index], x[1][index]
    return x[index]


def neural_epochs(model, x, y, learning_rate, weight_decay, batch_size, epochs, seed):
    optimizer = Adam(model.parameters, learning_rate, weight_decay)
    order = np.random.default_rng(seed)
    for epoch in range(1, epochs + 1):
        shuffled = order.permutation(len(y))
        for start in range(0, len(y), batch_size):
            indices = shuffled[start:start + batch_size]
            gradients = model.gradients(subset(x, indices), y[indices])
            optimizer.step(model.parameters, gradients)
        yield epoch


@dataclass
class TreeNode:
    value: float
    feature: int | None = None
    boundary: int | None = None
    left: "TreeNode | None" = None
    right: "TreeNode | None" = None

    def predict(self, bins):
        if self.feature is None:
            return np.full(len(bins), self.value)
        left = bins[:, self.feature] <= self.boundary
        result = np.empty(len(bins))
        result[left] = self.left.predict(bins[left])
        result[~left] = self.right.predict(bins[~left])
        return result


class HistogramBinner:
    """Approximate candidate thresholds with training quantiles."""

    def __init__(self, values, max_bins):
        quantiles = np.linspace(0, 1, max_bins + 1)[1:-1]
        self.edges = [
            np.unique(edges[edges < maximum])
            for edges, maximum in zip(np.quantile(values, quantiles, axis=0).T, values.max(axis=0))
        ]
        self.max_bins = max_bins

    def transform(self, values):
        return np.column_stack([
            np.searchsorted(edges, values[:, column], side="left")
            for column, edges in enumerate(self.edges)
        ]).astype(np.int32)


class ManualXGBoost:
    """Histogram-split trees for regularized second-order logistic boosting."""

    def __init__(self, binner, prior_logit, depth, learning_rate, regularization, split_cost, min_leaf):
        self.binner = binner
        self.prior_logit = prior_logit
        self.depth = depth
        self.learning_rate = learning_rate
        self.regularization = regularization
        self.split_cost = split_cost
        self.min_leaf = min_leaf
        self.trees = []

    def grow(self, bins, gradients, curvature, remaining_depth):
        gradient = gradients.sum()
        hessian = curvature.sum()
        leaf = TreeNode(float(-gradient / (hessian + self.regularization)))
        if remaining_depth == 0 or len(bins) < 2 * self.min_leaf:
            return leaf

        # One set of histograms per feature. The offsets keep their bins disjoint.
        features = bins.shape[1]
        max_bins = self.binner.max_bins
        positions = (bins.T + max_bins * np.arange(features)[:, None]).ravel()
        histogram_shape = (features, max_bins)
        counts = np.bincount(positions, minlength=features*max_bins).reshape(histogram_shape)
        g_hist = np.bincount(positions, weights=np.tile(gradients, features),
                             minlength=features*max_bins).reshape(histogram_shape)
        h_hist = np.bincount(positions, weights=np.tile(curvature, features),
                             minlength=features*max_bins).reshape(histogram_shape)
        n_left = counts.cumsum(axis=1)
        g_left = g_hist.cumsum(axis=1)
        h_left = h_hist.cumsum(axis=1)
        n_right = len(bins) - n_left
        g_right = gradient - g_left
        h_right = hessian - h_left
        reg = self.regularization
        gain = 0.5 * (g_left**2 / (h_left + reg) + g_right**2 / (h_right + reg)
                      - gradient**2 / (hessian + reg)) - self.split_cost
        valid = (n_left >= self.min_leaf) & (n_right >= self.min_leaf)
        gain[~valid] = -np.inf
        feature, boundary = np.unravel_index(gain.argmax(), gain.shape)
        if gain[feature, boundary] <= 0:
            return leaf
        left = bins[:, feature] <= boundary
        return TreeNode(
            leaf.value, int(feature), int(boundary),
            self.grow(bins[left], gradients[left], curvature[left], remaining_depth - 1),
            self.grow(bins[~left], gradients[~left], curvature[~left], remaining_depth - 1),
        )

    def rounds(self, bins, labels, rounds):
        logits = np.full(len(labels), self.prior_logit, dtype=float)
        for turn in range(1, rounds + 1):
            p = sigmoid(logits)
            gradients = p - labels
            curvature = p * (1 - p)
            tree = self.grow(bins, gradients, curvature, self.depth)
            logits += self.learning_rate * tree.predict(bins)
            self.trees.append(tree)
            yield turn

    def predict_binned(self, bins):
        logits = np.full(len(bins), self.prior_logit, dtype=float)
        for tree in self.trees:
            logits += self.learning_rate * tree.predict(bins)
        return sigmoid(logits)

    def predict_proba(self, x):
        return self.predict_binned(self.binner.transform(x))
