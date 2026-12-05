import numpy as np
import pytest
import torch

from core.benchmark import benchmark_model
from core.models import MLP
from core.optimizer import dynamic_int8_quantize, model_size_bytes
from core.optimizer import export_onnx, onnx_dynamic_int8, open_onnx


def test_dynamic_int8_returns_a_distinct_working_copy():
    original = MLP().eval()
    quantized = dynamic_int8_quantize(original)
    assert quantized is not original
    assert any(type(layer).__module__ == "torch.ao.nn.quantized.dynamic.modules.linear"
               for layer in quantized.modules())
    result = benchmark_model(quantized, np.zeros((4, 1, 28, 28), dtype=np.float32), np.zeros(4), "torch", repeats=1)
    assert 0 <= result["accuracy"] <= 1
    assert model_size_bytes(quantized) > 0


def test_dynamic_quantization_rejects_unsupported_model():
    with pytest.raises(ValueError):
        dynamic_int8_quantize(torch.nn.Conv2d(1, 1, 3))


def test_onnx_export_runtime_graph_optimization_and_int8(tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    model = MLP().eval()
    inputs = torch.rand(4, 1, 28, 28)
    labels = model(inputs).argmax(1).numpy()
    source = export_onnx(model, inputs[:1], tmp_path / "original.onnx")
    runtime = open_onnx(source, tmp_path / "graph_optimized.onnx")
    original_result = benchmark_model(runtime, inputs.numpy(), labels, "onnx", repeats=1)
    assert original_result["accuracy"] == 1.0
    int8_path = onnx_dynamic_int8(source, tmp_path / "dynamic_int8.onnx")
    int8_result = benchmark_model(open_onnx(int8_path), inputs.numpy(), labels, "onnx", repeats=1)
    assert int8_result["accuracy"] == 1.0
