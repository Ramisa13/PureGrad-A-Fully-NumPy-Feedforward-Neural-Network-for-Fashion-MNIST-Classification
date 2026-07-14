"""Activation functions used by the network, plus their derivatives where
a closed form is convenient for backprop (see model.py for how these are
used inline during backward_propagation).
"""

import numpy as np


def tanh(x: np.ndarray) -> np.ndarray:
    return (np.exp(x) - np.exp(-x)) / (np.exp(x) + np.exp(-x))


def tanh_derivative(a: np.ndarray) -> np.ndarray:
    """Given a = tanh(z), returns d(tanh)/dz = 1 - a^2."""
    return 1 - np.power(a, 2)


def relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0)


def relu_derivative(a: np.ndarray) -> np.ndarray:
    """Given a = relu(z), returns d(relu)/dz as a 0/1 mask."""
    return (a > 0).astype(int)


def softmax(x: np.ndarray) -> np.ndarray:
    """Softmax over axis 0 (class axis), input shape (num_classes, batch)."""
    shifted = x - np.max(x, axis=0, keepdims=True)  # numerical stability
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=0, keepdims=True)
