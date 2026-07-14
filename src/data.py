"""Downloads (if needed) and preprocesses Fashion-MNIST for the from-scratch
NumPy network: reshape to (features, samples), scale to [0, 1], and
one-hot encode labels.
"""

import os

import numpy as np

DATA_LINK = (
    "https://unioulu-my.sharepoint.com/:u:/g/personal/jukmaatt_univ_yo_oulu_fi/"
    "Ebf8gdfru91OngYyFwRtAaYB6MNFdx-HExiy8RApgVwnwA?e=FuS4GI"
)
DEFAULT_DIR = os.path.join("data_hw2", "fashion_mnist_npy")

LABEL_NAMES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]


def download_if_missing(data_dir: str = DEFAULT_DIR, link: str = DATA_LINK) -> str:
    if os.path.exists(data_dir):
        return data_dir

    os.makedirs(data_dir, exist_ok=True)
    try:
        from onedrivedownloader import download

        download(link, filename=f"{data_dir}.zip", unzip=True, unzip_path=data_dir)
    except Exception as exc:  # pragma: no cover - network-dependent
        raise RuntimeError(
            f"Could not download Fashion-MNIST automatically ({exc}). "
            f"Place train_data.npy / train_labels.npy / test_data.npy / "
            f"test_labels.npy manually in '{data_dir}'."
        ) from exc
    return data_dir


def reshape_data(x: np.ndarray) -> np.ndarray:
    """(samples, H, W) -> (features, samples), scaled to [0, 1]."""
    samples, height, width = x.shape
    return x.reshape(samples, height * width).T / 255.0


def one_hot(labels: np.ndarray, num_classes: int) -> np.ndarray:
    """(samples,) integer labels -> (num_classes, samples) one-hot."""
    return np.eye(num_classes)[labels].T


def load_fashion_mnist(data_dir: str = DEFAULT_DIR):
    """Returns X_train, Y_train, X_test, Y_test, num_classes -- all ready
    for the network (features-first layout, one-hot labels).
    """
    data_dir = download_if_missing(data_dir)

    x_train = np.load(os.path.join(data_dir, "train_data.npy"))
    x_test = np.load(os.path.join(data_dir, "test_data.npy"))
    y_train = np.load(os.path.join(data_dir, "train_labels.npy"))
    y_test = np.load(os.path.join(data_dir, "test_labels.npy"))

    num_classes = len(LABEL_NAMES)

    x_train = reshape_data(x_train)
    x_test = reshape_data(x_test)
    y_train = one_hot(y_train, num_classes)
    y_test = one_hot(y_test, num_classes)

    return x_train, y_train, x_test, y_test, num_classes
