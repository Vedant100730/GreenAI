"""MNIST loading with normalized NCHW float32 images."""
from pathlib import Path
import numpy as np

def load_mnist(train_limit: int = 3000, test_limit: int = 1000, root: str = "datasets"):
    """Load bounded MNIST train/test subsets; downloads data on first use."""
    try:
        from torchvision.datasets import MNIST
        from torchvision.transforms import ToTensor
    except ImportError as exc:
        raise RuntimeError("MNIST support requires the torchvision package.") from exc
    train = MNIST(Path(root), train=True, download=True, transform=ToTensor())
    test = MNIST(Path(root), train=False, download=True, transform=ToTensor())
    train_n, test_n = min(train_limit, len(train)), min(test_limit, len(test))
    x_train = np.stack([np.asarray(train[i][0]) for i in range(train_n)])
    y_train = np.asarray([train[i][1] for i in range(train_n)], dtype=np.int64)
    x_test = np.stack([np.asarray(test[i][0]) for i in range(test_n)])
    y_test = np.asarray([test[i][1] for i in range(test_n)], dtype=np.int64)
    return x_train, y_train, x_test, y_test
