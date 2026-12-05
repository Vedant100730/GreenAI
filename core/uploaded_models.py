"""Safe adapters and validation for user supplied ONNX and supported PyTorch models."""
from __future__ import annotations

import io
import hashlib
import re
import tempfile
import zipfile
from pathlib import Path

import numpy as np

MAX_MODEL_BYTES = 100 * 1024 * 1024
MAX_DATA_BYTES = 200 * 1024 * 1024
UPLOADED_MODEL_DIR = Path(__file__).resolve().parents[1] / "uploaded_models"
SUPPORTED_ARCHITECTURES = ("MLP", "CNN")


def save_uploaded_model(payload: bytes, filename: str, directory: str | Path = UPLOADED_MODEL_DIR) -> Path:
    """Persist a supported model using a sanitized, content-addressed filename."""
    suffix = Path(filename).suffix.lower()
    if suffix not in (".onnx", ".pt", ".pth"):
        raise ValueError("Only .onnx, .pt, and .pth model files can be stored.")
    if not payload or len(payload) > MAX_MODEL_BYTES:
        raise ValueError("Model file is empty or exceeds the 100 MB upload limit.")
    safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(filename).stem).strip("._")[:80] or "uploaded_model"
    digest = hashlib.sha256(payload).hexdigest()
    folder = Path(directory).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    destination = folder / f"{safe_stem}-{digest[:12]}{suffix}"
    if not destination.exists():
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=folder, prefix=f".{safe_stem}-", suffix=".tmp", delete=False) as stream:
                temporary = Path(stream.name)
                stream.write(payload)
            temporary.replace(destination)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    return destination


def inspect_onnx_bytes(payload: bytes):
    """Check ONNX structure and build a CPU session from a temporary copy."""
    if not payload or len(payload) > MAX_MODEL_BYTES:
        raise ValueError("Model file is empty or exceeds the 100 MB upload limit.")
    try:
        import onnx
        model_proto = onnx.load_model_from_string(payload)
        onnx.checker.check_model(model_proto)
        import onnxruntime as ort
        session = ort.InferenceSession(payload, providers=["CPUExecutionProvider"])
    except Exception as exc:
        raise ValueError(f"This file is not a valid, runnable ONNX model: {exc}") from exc
    if len(session.get_inputs()) != 1:
        raise ValueError("Only single-input ONNX models are supported currently.")
    if not session.get_outputs():
        raise ValueError("The ONNX model has no output tensors.")
    return session


def supports_onnx_dynamic_int8(payload: bytes) -> bool:
    """Return whether the graph contains a common dynamically quantizable dense op."""
    import onnx
    model_proto = onnx.load_model_from_string(payload)
    return any(node.op_type in {"Gemm", "MatMul"} for node in model_proto.graph.node)


class UploadedONNXClassifier:
    """ONNX classifier with configurable logits/probabilities or class-ID output."""
    def __init__(self, session, interpretation: str = "Class scores (argmax)"):
        self.session = session
        self.input_name = session.get_inputs()[0].name
        self.output_name = session.get_outputs()[0].name
        self.interpretation = interpretation

    def predict(self, inputs):
        tensor_type = self.session.get_inputs()[0].type
        dtype = (np.float32 if "float" in tensor_type else np.float64 if "double" in tensor_type
                 else np.int64 if "int64" in tensor_type else np.int32 if "int32" in tensor_type else None)
        if dtype is None:
            raise ValueError(f"Unsupported ONNX input type: {tensor_type}.")
        output = np.asarray(self.session.run([self.output_name], {self.input_name: np.asarray(inputs, dtype=dtype)})[0])
        if not np.isfinite(output).all():
            raise ValueError("Model returned NaN or infinite predictions.")
        if output.ndim == 0:
            raise ValueError("Model output must include a batch dimension.")
        if self.interpretation == "Class scores (argmax)":
            if output.ndim < 2 or output.shape[-1] < 2:
                raise ValueError("Class scores need a class dimension with at least two values.")
            return np.argmax(output, axis=-1).reshape(-1)
        if output.ndim != 1 and not (output.ndim == 2 and output.shape[1] == 1):
            raise ValueError("Class-ID output must have one value per example.")
        return output.reshape(-1).astype(np.int64)


def load_supported_torch_checkpoint(payload: bytes, architecture: str):
    """Load tensor-only state dictionaries for the app's explicitly supported models."""
    import torch
    from core.models import CNN, MLP
    if architecture not in SUPPORTED_ARCHITECTURES:
        raise ValueError("Choose one of the supported architectures: MLP or CNN.")
    if not payload or len(payload) > MAX_MODEL_BYTES:
        raise ValueError("Model file is empty or exceeds the 100 MB upload limit.")
    try:
        checkpoint = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ValueError(f"Could not safely read this weights-only PyTorch checkpoint: {exc}") from exc
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint and isinstance(checkpoint["state_dict"], dict):
        checkpoint = checkpoint["state_dict"]
    if not isinstance(checkpoint, dict) or not checkpoint or not all(torch.is_tensor(value) for value in checkpoint.values()):
        raise ValueError("Checkpoint must contain only a tensor state_dict. Full Python model objects are not loaded.")
    model = MLP() if architecture == "MLP" else CNN()
    try:
        model.load_state_dict(checkpoint, strict=True)
    except Exception as exc:
        raise ValueError(f"Weights do not match the selected {architecture} architecture: {exc}") from exc
    return model.eval()


def load_test_data(payload: bytes, filename: str, label_column: str | None = None):
    """Read labeled or unlabeled test arrays from NPZ or CSV without executing code."""
    if not payload or len(payload) > MAX_DATA_BYTES:
        raise ValueError("Dataset file is empty or exceeds the 200 MB upload limit.")
    suffix = Path(filename).suffix.lower()
    try:
        if suffix == ".npz":
            with zipfile.ZipFile(io.BytesIO(payload)) as archive:
                uncompressed_size = sum(member.file_size for member in archive.infolist())
                if uncompressed_size > MAX_DATA_BYTES:
                    raise ValueError("Expanded NPZ contents exceed the 200 MB dataset limit.")
            with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
                keys = set(archive.files)
                input_key = "x" if "x" in keys else "inputs" if "inputs" in keys else None
                if input_key is None:
                    raise ValueError("NPZ must contain an 'x' or 'inputs' array.")
                x = np.asarray(archive[input_key])
                label_key = "y" if "y" in keys else "labels" if "labels" in keys else None
                y = np.asarray(archive[label_key]) if label_key else None
        elif suffix == ".csv":
            import pandas as pd
            frame = pd.read_csv(io.BytesIO(payload))
            if frame.empty:
                raise ValueError("CSV has no examples.")
            if label_column and label_column in frame.columns:
                y = frame[label_column].to_numpy()
                x = frame.drop(columns=[label_column]).to_numpy()
            else:
                y, x = None, frame.to_numpy()
        else:
            raise ValueError("Dataset format must be .npz or .csv. Image folders are not supported in this build.")
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Could not read the test dataset: {exc}") from exc
    if x.ndim < 2 or not len(x):
        raise ValueError("Input data must have a batch dimension and at least one example.")
    if x.dtype.kind not in "biuf" or not np.isfinite(x).all():
        raise ValueError("Input data must contain finite numeric values.")
    if y is not None:
        y = np.asarray(y).reshape(-1)
        if len(x) != len(y):
            raise ValueError(f"Found {len(x)} inputs but {len(y)} labels. They must match.")
        if y.dtype.kind not in "biuf" or not np.isfinite(y).all():
            raise ValueError("Labels must contain finite numeric class IDs.")
        if not np.equal(y, np.floor(y)).all():
            raise ValueError("Classification labels must be integer class IDs.")
        y = y.astype(np.int64)
    return x, y


def prepare_inputs(inputs: np.ndarray, preprocessing: str, shape: tuple[int, ...] | None = None) -> np.ndarray:
    """Apply an explicit, non-code preprocessing choice to numeric inputs."""
    x = np.asarray(inputs)
    if preprocessing == "Scale pixels 0–255 to 0–1":
        x = x.astype(np.float32) / 255.0
    elif preprocessing == "Flatten each example":
        x = x.reshape(len(x), -1)
    elif preprocessing == "Reshape to model input":
        if not shape or any(value <= 0 for value in shape):
            raise ValueError("The model input shape must be fully specified before reshaping.")
        expected = int(np.prod(shape))
        if x[0].size != expected:
            raise ValueError(f"Each example has {x[0].size} values; model input requires {expected}.")
        x = x.reshape((len(x), *shape))
    return np.ascontiguousarray(x)


def validate_onnx_input_shape(inputs: np.ndarray, declared_shape) -> None:
    """Reject rank and static-dimension mismatches before calling ONNX Runtime."""
    if inputs.ndim != len(declared_shape):
        raise ValueError(f"Input rank {inputs.ndim} does not match ONNX input rank {len(declared_shape)} ({declared_shape}).")
    for axis, (actual, declared) in enumerate(zip(inputs.shape, declared_shape)):
        if isinstance(declared, int) and declared > 0 and actual != declared:
            raise ValueError(f"Input shape mismatch on axis {axis}: received {actual}, model requires {declared}.")


def validate_prediction(model, inputs: np.ndarray, expected_shape: tuple[int, ...] | None = None):
    """Run one example and check finite, batch-aligned predictions."""
    if len(inputs) < 1:
        raise ValueError("Upload at least one input example before validation.")
    sample = inputs[:1]
    import torch
    if isinstance(model, torch.nn.Module):
        with torch.inference_mode():
            output = model(torch.as_tensor(sample, dtype=torch.float32)).detach().cpu().numpy()
    else:
        output = model.predict(sample)
    output = np.asarray(output)
    if output.ndim == 0 or output.shape[0] != 1:
        raise ValueError(f"Prediction output must have batch dimension 1; received {output.shape}.")
    if not np.isfinite(output).all():
        raise ValueError("Model returned NaN or infinite predictions.")
    if expected_shape and tuple(sample.shape[1:]) != expected_shape:
        raise ValueError(f"Input shape mismatch: dataset has {tuple(sample.shape[1:])}, model expects {expected_shape}.")
    return tuple(output.shape)
