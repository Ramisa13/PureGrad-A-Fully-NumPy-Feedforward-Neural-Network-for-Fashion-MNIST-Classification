"""Verifies backward_propagation's analytical gradients against a
finite-difference numerical approximation. If these agree to within a
small tolerance, the calculus in model.py is implemented correctly.

Run directly:
    python src/gradient_check.py
"""

import numpy as np

from model import backward_propagation, cross_entropy_loss, forward_propagation, init_parameters


def numerical_gradient(x, y, parameters, param_index, epsilon=1e-4):
    """Perturbs a single weight matrix by +/- epsilon and estimates its
    gradient via central finite differences:
        df/dW ~= (f(W + eps) - f(W - eps)) / (2 * eps)
    Returns a matrix the same shape as parameters[param_index].
    """
    params = list(parameters)
    original = params[param_index]
    grad = np.zeros_like(original)

    it = np.nditer(original, flags=["multi_index"])
    while not it.finished:
        idx = it.multi_index

        original_value = original[idx]

        original[idx] = original_value + epsilon
        outputs_plus = forward_propagation(x, tuple(params))
        loss_plus = cross_entropy_loss(y, outputs_plus[-1])

        original[idx] = original_value - epsilon
        outputs_minus = forward_propagation(x, tuple(params))
        loss_minus = cross_entropy_loss(y, outputs_minus[-1])

        original[idx] = original_value  # restore
        grad[idx] = (loss_plus - loss_minus) / (2 * epsilon)

        it.iternext()

    return grad


def check_gradients(num_inputs=20, num_hidden_1=4, num_hidden_2=3, num_outputs=5, num_samples=3, seed=1):
    """Runs a small-scale gradient check (small dims keep the O(params) finite-diff loop fast)."""
    np.random.seed(seed)
    x = np.random.randn(num_inputs, num_samples)
    y_int = np.random.randint(0, num_outputs, num_samples)
    y = np.eye(num_outputs)[y_int].T

    parameters, _ = init_parameters(num_inputs, num_hidden_1, num_hidden_2, num_outputs)
    outputs = forward_propagation(x, parameters)
    analytical_grads = backward_propagation(x, y, parameters, outputs)

    max_rel_error = 0.0
    for i, (analytical, name) in enumerate(zip(analytical_grads, ["dW1", "dW2", "dW3"])):
        numerical = numerical_gradient(x, y, parameters, i)
        numerator = np.linalg.norm(analytical - numerical)
        denominator = np.linalg.norm(analytical) + np.linalg.norm(numerical) + 1e-12
        rel_error = numerator / denominator
        max_rel_error = max(max_rel_error, rel_error)
        status = "OK" if rel_error < 1e-5 else "CHECK"
        print(f"{name}: relative error = {rel_error:.2e}  [{status}]")

    print(f"\nMax relative error: {max_rel_error:.2e}")
    if max_rel_error < 1e-5:
        print("Gradient check passed: analytical and numerical gradients agree.")
    else:
        print("Gradient check FAILED: investigate backward_propagation.")


if __name__ == "__main__":
    check_gradients()
