import numpy as np
import pytest
import torch
from core.benchmark import benchmark_model
from core.models import CNN, MLP

@pytest.mark.parametrize("model", [MLP(), CNN()])
def test_torch_models_return_ten_class_logits(model):
    assert model(torch.zeros(2, 1, 28, 28)).shape == (2, 10)

def test_torch_benchmark_reports_accuracy_and_rates():
    class Constant(torch.nn.Module):
        def forward(self, x):
            return torch.tensor([[0.0, 2.0]]).repeat(len(x), 1)
    result = benchmark_model(Constant(), np.zeros((8, 1), dtype=np.float32), np.ones(8), "torch", repeats=2)
    assert result["accuracy"] == 1.0
    assert result["examples"] == 8
    assert result["mean_latency_ms"] >= 0
    assert result["throughput_per_second"] >= 0

def test_benchmark_rejects_empty_input():
    with pytest.raises(ValueError):
        benchmark_model(MLP(), np.empty((0, 1, 28, 28)), np.array([]), "torch")
