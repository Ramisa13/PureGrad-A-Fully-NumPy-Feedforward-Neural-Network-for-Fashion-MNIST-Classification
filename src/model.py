"""The from-scratch feedforward network: parameter init, forward pass,
cross-entropy (+ optional L2) loss, and backpropagation.

Architecture (no biases, by design):
    Input (784) -> W1 -> ReLU -> W2 -> tanh -> W3 -> Softmax -> 10 classes
"""

import numpy as np

from activations import relu, relu_derivative, softmax, tanh, tanh_derivative


def init_parameters(num_inputs: int, num_hidden_1: int, num_hidden_2: int, num_outputs: int):
    """Randomly initializes weights (no biases) and zeroed momentum velocity.

    Weight shapes follow (out_dim, in_dim) so that Z = W @ X works directly.
    """
    w1 = np.random.randn(num_hidden_1, num_inputs)
    w2 = np.random.randn(num_hidden_2, num_hidden_1)
    w3 = np.random.randn(num_outputs, num_hidden_2)
    parameters = (w1, w2, w3)

    v_dw1 = np.zeros_like(w1)
    v_dw2 = np.zeros_like(w2)
    v_dw3 = np.zeros_like(w3)
    velocity = (v_dw1, v_dw2, v_dw3)

    return parameters, velocity


def forward_propagation(x: np.ndarray, parameters: tuple):
    w1, w2, w3 = parameters

    z1 = np.matmul(w1, x)
    a1 = relu(z1)
    z2 = np.matmul(w2, a1)
    a2 = tanh(z2)
    z3 = np.matmul(w3, a2)
    a3 = softmax(z3)

    return z1, a1, z2, a2, z3, a3


def cross_entropy_loss(y: np.ndarray, y_pred: np.ndarray) -> float:
    m = y.shape[1]
    # Small epsilon avoids log(0) if a predicted probability underflows to zero.
    eps = 1e-12
    return -np.sum(np.multiply(y, np.log(y_pred + eps))) / m


def weight_decay_loss(parameters: tuple, lambd: float) -> float:
    w1, w2, w3 = parameters
    return (lambd / 2) * (np.sum(np.square(w1)) + np.sum(np.square(w2)) + np.sum(np.square(w3)))


def backward_propagation(x: np.ndarray, y: np.ndarray, parameters: tuple, outputs: tuple):
    m = x.shape[1]
    w1, w2, w3 = parameters
    z1, a1, z2, a2, z3, a3 = outputs

    dz3 = a3 - y
    dw3 = (1.0 / m) * np.dot(dz3, a2.T)

    da2 = np.dot(w3.T, dz3)
    dz2 = da2 * tanh_derivative(a2)
    dw2 = (1.0 / m) * np.dot(dz2, a1.T)

    da1 = np.dot(w2.T, dz2)
    dz1 = da1 * relu_derivative(a1)
    dw1 = (1.0 / m) * np.dot(dz1, x.T)

    return dw1, dw2, dw3


def backward_propagation_with_weight_decay(x: np.ndarray, y: np.ndarray, parameters: tuple, outputs: tuple, lambd: float):
    w1, w2, w3 = parameters
    dw1, dw2, dw3 = backward_propagation(x, y, parameters, outputs)

    dw1 = dw1 + lambd * w1
    dw2 = dw2 + lambd * w2
    dw3 = dw3 + lambd * w3

    return dw1, dw2, dw3
