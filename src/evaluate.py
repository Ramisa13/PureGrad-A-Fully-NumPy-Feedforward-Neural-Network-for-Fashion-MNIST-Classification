"""Loads a trained checkpoint and reports confusion matrix + test accuracy.

Example:
    python src/evaluate.py --checkpoint assets/trained_params.npz
"""

import argparse

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix

from data import LABEL_NAMES, load_fashion_mnist
from model import forward_propagation


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default="assets/trained_params.npz")
    return parser.parse_args()


def testing_model(x, y_true_onehot, parameters):
    a3 = forward_propagation(x, parameters)[-1]

    predictions = np.argmax(a3, axis=0)
    labels = np.argmax(y_true_onehot, axis=0)

    cm = confusion_matrix(labels, predictions)
    acc = accuracy_score(labels, predictions)

    print(f"Confusion matrix (rows=true, cols=predicted; classes: {LABEL_NAMES}):\n{cm}\n")
    print(f"Test accuracy: {acc:.4f}")
    return cm, acc


def main():
    args = parse_args()
    _, _, x_test, y_test, _ = load_fashion_mnist()

    checkpoint = np.load(args.checkpoint)
    parameters = (checkpoint["w1"], checkpoint["w2"], checkpoint["w3"])

    testing_model(x_test, y_test, parameters)


if __name__ == "__main__":
    main()
