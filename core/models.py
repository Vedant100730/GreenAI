"""Built-in MNIST models and training helpers."""
import time
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

class MLP(nn.Module):
    """Small fully connected classifier for 28x28 grayscale images."""
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.Sequential(nn.Flatten(), nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10))
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)

class CNN(nn.Module):
    """Compact convolutional classifier for 28x28 grayscale images."""
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten())
        self.classifier = nn.Sequential(nn.Linear(32 * 7 * 7, 64), nn.ReLU(), nn.Linear(64, 10))
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))

def build_classical_model(name: str):
    """Create a scikit-learn baseline for normalized flattened pixels."""
    if name == "Logistic Regression":
        from sklearn.linear_model import LogisticRegression
        return LogisticRegression(max_iter=300, solver="lbfgs")
    if name == "Decision Tree":
        from sklearn.tree import DecisionTreeClassifier
        return DecisionTreeClassifier(max_depth=20, random_state=42)
    raise ValueError(f"Unsupported classical model: {name}")

def train_torch_model(model: nn.Module, x, y, epochs: int = 2, batch_size: int = 128, seed: int = 42):
    """Train on CPU and return the model and elapsed wall time."""
    original_threads = torch.get_num_threads()
    torch.set_num_threads(max(1, min(original_threads, 4)))
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    dataset = TensorDataset(torch.as_tensor(x, dtype=torch.float32), torch.as_tensor(y, dtype=torch.long))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, generator=generator)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.CrossEntropyLoss()
    model.train()
    started = time.perf_counter()
    try:
        for _ in range(epochs):
            for inputs, labels in loader:
                optimizer.zero_grad(set_to_none=True)
                loss = loss_fn(model(inputs), labels)
                loss.backward()
                optimizer.step()
    finally:
        torch.set_num_threads(original_threads)
    return model.eval(), time.perf_counter() - started
