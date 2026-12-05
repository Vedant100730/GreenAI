"""Copy based PyTorch and ONNX optimization helpers."""
from __future__ import annotations

import io
from pathlib import Path

import torch
from torch import nn


def model_size_bytes(model: nn.Module) -> int:
    """Serialize model weights to memory and report their portable payload size."""
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    return buffer.tell()


def dynamic_int8_quantize(model: nn.Module) -> nn.Module:
    """Return a dynamic INT8 copy when the model has supported Linear/LSTM layers."""
    supported = any(isinstance(layer, (nn.Linear, nn.LSTM)) for layer in model.modules())
    if not supported:
        raise ValueError("Dynamic INT8 quantization supports models with Linear or LSTM layers.")
    quantized = torch.ao.quantization.quantize_dynamic(
        model.cpu().eval(), {nn.Linear, nn.LSTM}, dtype=torch.qint8,
    )
    if quantized is model:
        raise RuntimeError("PyTorch did not produce a quantized model copy.")
    return quantized.eval()


def serialize_model(model: nn.Module) -> bytes:
    """Serialize an optimized model artifact for download without touching originals."""
    buffer = io.BytesIO()
    torch.save(model, buffer)
    return buffer.getvalue()


class ONNXClassifier:
    """Small adapter exposing ONNX Runtime outputs as class predictions."""
    def __init__(self, session, interpretation: str = "Class scores (argmax)"):
        self.session = session
        self.input_name = session.get_inputs()[0].name
        self.interpretation = interpretation

    def predict(self, inputs):
        tensor_type = self.session.get_inputs()[0].type
        dtype = ("float32" if "float" in tensor_type else "float64" if "double" in tensor_type
                 else "int64" if "int64" in tensor_type else "int32" if "int32" in tensor_type else None)
        if dtype is None:
            raise ValueError(f"Unsupported ONNX input type: {tensor_type}.")
        outputs = self.session.run(None, {self.input_name: inputs.astype(dtype)})[0]
        if self.interpretation == "Class scores (argmax)":
            if outputs.ndim < 2 or outputs.shape[-1] < 2:
                raise ValueError("Class scores need a class dimension with at least two values.")
            return outputs.argmax(axis=-1).reshape(-1)
        if outputs.ndim != 1 and not (outputs.ndim == 2 and outputs.shape[1] == 1):
            raise ValueError("Class-ID output must have one value per example.")
        return outputs.reshape(-1).astype("int64")


def export_onnx(model: nn.Module, sample: torch.Tensor, destination: str | Path) -> Path:
    """Export a PyTorch model to a new ONNX file, never overwriting its source."""
    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(model.cpu().eval(), sample[:1].cpu(), str(target),
                      input_names=["input"], output_names=["logits"],
                      dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
                      opset_version=17, dynamo=False)
    return target


def open_onnx(path: str | Path, optimized_path: str | Path | None = None,
              optimization_level: str = "all", interpretation: str = "Class scores (argmax)") -> ONNXClassifier:
    """Create a CPU ONNX Runtime session at a selected graph optimization level."""
    import onnxruntime as ort
    options = ort.SessionOptions()
    levels = {"disabled": ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
              "basic": ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
              "extended": ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED,
              "all": ort.GraphOptimizationLevel.ORT_ENABLE_ALL}
    if optimization_level not in levels:
        raise ValueError(f"Unknown ONNX optimization level: {optimization_level}")
    options.graph_optimization_level = levels[optimization_level]
    if optimized_path is not None:
        optimized_target = Path(optimized_path)
        optimized_target.parent.mkdir(parents=True, exist_ok=True)
        options.optimized_model_filepath = str(optimized_target)
    return ONNXClassifier(ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"]), interpretation)


def onnx_dynamic_int8(source: str | Path, destination: str | Path) -> Path:
    """Apply ONNX Runtime dynamic weight quantization into a distinct artifact."""
    from onnxruntime.quantization import QuantType, quantize_dynamic
    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)
    quantize_dynamic(str(source), str(target), weight_type=QuantType.QInt8)
    return target
