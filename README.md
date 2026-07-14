<div align="center">

# 🧠 PureGrad
### A Fully NumPy Feedforward Neural Network for Fashion-MNIST Classification

*No autograd. No `nn.Module`. Every forward pass, every gradient, every weight update — derived by hand and written in raw NumPy.*

![Python](https://img.shields.io/badge/Python-3.8+-3776AB?style=flat&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-Core-013243?style=flat&logo=numpy&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green.svg)
![Test Accuracy](https://img.shields.io/badge/Test%20Accuracy-82.6%25-brightgreen)

</div>

---

## 🔍 What this is

Frameworks like PyTorch and TensorFlow compute gradients for you. This
project doesn't use them for the core network — it's a two-hidden-layer
feedforward neural network where **forward propagation, backpropagation,
momentum, and L2 regularization are all implemented from first
principles in NumPy**, then validated against a finite-difference
gradient check to prove the calculus is actually correct.

It classifies Fashion-MNIST images (10 clothing categories, 28×28
grayscale) and reaches **82.65% test accuracy** after hyperparameter
tuning — comfortably above the 80% target.

```
Input (784) → [W1] → ReLU → [W2] → tanh → [W3] → Softmax → 10-class output
```

## ✨ Highlights

| | |
|---|---|
| 🔢 **Hand-derived backprop** | Every gradient (`dW1`, `dW2`, `dW3`) follows explicitly from the chain rule — no `.backward()` |
| ✅ **Gradient-verified** | Finite-difference approximation confirms analytical gradients match numerically |
| 🚀 **Momentum optimizer** | Mini-batch gradient descent with velocity-based momentum, implemented manually |
| 🛡️ **L2 regularization** | Weight decay added to both the loss and its backward pass |
| 📈 **Real, reported results** | 75.6% baseline → 82.6% after tuning — both runs logged, not cherry-picked |

## 🗂️ Project Structure
```
puregrad-fashion-mnist/
├── README.md
├── requirements.txt
├── .gitignore
├── LICENSE
├── src/
│   ├── data.py              # download, reshape, normalize, one-hot encode
│   ├── activations.py        # tanh, relu, softmax (+ derivatives)
│   ├── model.py                # init_parameters, forward/backward propagation, losses
│   ├── gradient_check.py        # finite-difference gradient verification
│   ├── train.py                   # mini-batch SGD + momentum training loop, CLI entrypoint
│   └── evaluate.py                # confusion matrix + test accuracy
├── notebooks/
│   └── puregrad_walkthrough.ipynb  # original assignment notebook, cleaned up
└── assets/
    └── (generated plots — gitignored)
```

## 🚀 Quick Start
```bash
git clone https://github.com/<your-username>/puregrad-fashion-mnist.git
cd puregrad-fashion-mnist
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
python src/train.py --epochs 30 --batch_size 128 --learning_rate 0.25 --beta 0.5
python src/evaluate.py
```

## 📦 Data
[Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist): 60,000
training and 10,000 test grayscale 28×28 images across 10 clothing
categories. `src/data.py` downloads the `.npy` arrays automatically from
the course-provided OneDrive link on first run, caching them in
`data_hw2/fashion_mnist_npy/` (gitignored).

If the link expires, substitute your own Fashion-MNIST `.npy` files with
matching shapes (`train_data.npy`: `(60000, 28, 28)`, `train_labels.npy`:
`(60000,)`, and analogous test files).

## 🛠️ Usage

**Train:**
```bash
python src/train.py [OPTIONS]
```

| Flag | Default | Description |
|---|---|---|
| `--num_hidden_1` | `10` | Neurons in first hidden layer |
| `--num_hidden_2` | `6` | Neurons in second hidden layer |
| `--batch_size` | `128` | Mini-batch size |
| `--epochs` | `30` | Training epochs |
| `--learning_rate` | `0.25` | SGD step size (α) |
| `--beta` | `0.5` | Momentum coefficient (β) |
| `--weight_decay` | `0.0` | L2 regularization strength (λ) |
| `--seed` | `1` | RNG seed for reproducibility |
| `--out_dir` | `assets` | Where the loss-curve plot is saved |

**Evaluate:**
```bash
python src/evaluate.py --checkpoint assets/trained_params.npz
```
Prints a confusion matrix and test accuracy.

**Verify the gradients:**
```bash
python src/gradient_check.py
```
Compares analytical gradients from `backward_propagation` against a
finite-difference numerical approximation — if these match to within
tolerance, backprop is implemented correctly.

## 🧮 Method

**Forward pass:**
```
Z1 = W1 · X        A1 = ReLU(Z1)
Z2 = W2 · A1        A2 = tanh(Z2)
Z3 = W3 · A2        A3 = softmax(Z3)
```

**Loss:** cross-entropy, optionally with L2 weight decay:
```
L = cross_entropy(Y, A3) + (λ/2) · (‖W1‖² + ‖W2‖² + ‖W3‖²)
```

**Backward pass:** gradients derived via the chain rule for every layer
(`dW3 → dW2 → dW1`), each verified with a finite-difference check.

**Optimizer:** mini-batch gradient descent with momentum:
```
v_dW = β · v_dW + (1 − β) · dW
W = W − α · v_dW
```

No biases are used (by design, per the assignment spec) — only weight
matrices `W1 (10×784)`, `W2 (6×10)`, `W3 (10×6)` in the default
configuration.

## 📊 Results

| Configuration | Hidden Layers | Epochs | Test Accuracy |
|---|---|---|---|
| Baseline | 10 → 6 | 30 | **75.6%** |
| Tuned | 20 → 10 | 50 | **82.6%** |

Tuning changes: larger hidden layers (20, 10), smaller batch size (64),
lower learning rate (0.1), and L2 weight decay (λ = 0.01) added to
control overfitting from the larger network.

The confusion matrix shows the model's main confusion is between visually
similar classes — shirts vs. T-shirts/pullovers/coats — which is the
expected failure mode for a shallow network without convolutional
structure, since it has no way to represent local spatial patterns.

## 📄 License
MIT — see `LICENSE`. The Fashion-MNIST dataset is provided under the
[MIT license by Zalando Research](https://github.com/zalandoresearch/fashion-mnist);
course-provided download links are for course use.
