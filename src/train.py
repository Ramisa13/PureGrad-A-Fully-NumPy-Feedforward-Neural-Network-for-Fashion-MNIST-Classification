"""Mini-batch gradient descent with momentum, optional L2 weight decay.

Example:
    python src/train.py --epochs 30 --batch_size 128 --learning_rate 0.25 --beta 0.5
    python src/train.py --epochs 50 --batch_size 64 --learning_rate 0.1 --beta 0.5 \
        --num_hidden_1 20 --num_hidden_2 10 --weight_decay 0.01
"""

import argparse
import os
import time

import matplotlib.pyplot as plt
import numpy as np

from data import load_fashion_mnist
from model import (
    backward_propagation,
    backward_propagation_with_weight_decay,
    cross_entropy_loss,
    forward_propagation,
    init_parameters,
    weight_decay_loss,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_hidden_1", type=int, default=10)
    parser.add_argument("--num_hidden_2", type=int, default=6)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--learning_rate", type=float, default=0.25)
    parser.add_argument("--beta", type=float, default=0.5, help="Momentum coefficient")
    parser.add_argument("--weight_decay", type=float, default=0.0, help="L2 regularization strength")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out_dir", type=str, default="assets")
    return parser.parse_args()


def training_step(x, y, parameters, velocity, learning_rate, beta, weight_decay_lambda=0.0):
    w1, w2, w3 = parameters
    outputs = forward_propagation(x, parameters)
    a3 = outputs[-1]

    if weight_decay_lambda == 0.0:
        loss = cross_entropy_loss(y, a3)
        dw1, dw2, dw3 = backward_propagation(x, y, parameters, outputs)
    else:
        loss = cross_entropy_loss(y, a3) + weight_decay_loss(parameters, weight_decay_lambda)
        dw1, dw2, dw3 = backward_propagation_with_weight_decay(x, y, parameters, outputs, weight_decay_lambda)

    v_dw1, v_dw2, v_dw3 = velocity
    v_dw1 = beta * v_dw1 + (1 - beta) * dw1
    v_dw2 = beta * v_dw2 + (1 - beta) * dw2
    v_dw3 = beta * v_dw3 + (1 - beta) * dw3

    w1 = w1 - learning_rate * v_dw1
    w2 = w2 - learning_rate * v_dw2
    w3 = w3 - learning_rate * v_dw3

    return loss, (w1, w2, w3), (v_dw1, v_dw2, v_dw3)


def training_model(x_train, y_train, parameters, velocity, batch_size, epochs, learning_rate, beta, weight_decay_lambda=0.0):
    num_trains = x_train.shape[1]
    num_batches = num_trains // batch_size
    print("Start training the model:")
    print(f"Number of training samples: {num_trains}")
    print(f"Number of batches: {num_batches}")

    loss_log = []

    for epoch in range(epochs):
        start_t = time.time()
        indices = np.random.permutation(num_trains)
        x_shuffled, y_shuffled = x_train[:, indices], y_train[:, indices]

        for j in range(num_batches):
            start_idx = j * batch_size
            end_idx = min(start_idx + batch_size, num_trains - 1)
            x_batch, y_batch = x_shuffled[:, start_idx:end_idx], y_shuffled[:, start_idx:end_idx]

            loss, parameters, velocity = training_step(
                x_batch, y_batch, parameters, velocity, learning_rate, beta, weight_decay_lambda
            )
            loss_log.append(loss)

            if j > 0 and j % 200 == 0:
                print(f"[Epoch][Iterations]:[{epoch}/{epochs}][{j}/{num_batches}], loss: {loss}")

        print(f"=> Epoch {epoch}, elapsed time: {time.time() - start_t:.2f} seconds")

    return parameters, loss_log


def main():
    args = parse_args()
    np.random.seed(args.seed)

    x_train, y_train, x_test, y_test, num_classes = load_fashion_mnist()

    parameters, velocity = init_parameters(
        num_inputs=x_train.shape[0],
        num_hidden_1=args.num_hidden_1,
        num_hidden_2=args.num_hidden_2,
        num_outputs=num_classes,
    )

    trained_parameters, loss_log = training_model(
        x_train,
        y_train,
        parameters,
        velocity,
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        beta=args.beta,
        weight_decay_lambda=args.weight_decay,
    )

    os.makedirs(args.out_dir, exist_ok=True)
    plt.figure()
    plt.title("Training loss")
    plt.plot(loss_log)
    plt.xlabel("Iteration")
    plt.ylabel("Loss")
    plt.savefig(os.path.join(args.out_dir, "training_loss.png"), dpi=150, bbox_inches="tight")

    w1, w2, w3 = trained_parameters
    np.savez(os.path.join(args.out_dir, "trained_params.npz"), w1=w1, w2=w2, w3=w3)
    print(f"\nSaved trained parameters to {args.out_dir}/trained_params.npz")


if __name__ == "__main__":
    main()
