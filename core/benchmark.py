"""Accuracy and CPU inference benchmark helpers."""
import time
import numpy as np

def benchmark_model(model, x, y, kind: str, repeats: int = 5, batch_size: int | None = None):
    """Measure accuracy and repeated per-example inference latency."""
    if len(x) == 0 or len(x) != len(y):
        raise ValueError("Inputs and labels must have the same non-zero length.")
    if repeats < 1 or (batch_size is not None and batch_size < 1):
        raise ValueError("Repeats and batch size must be positive.")
    size = batch_size or len(x)
    durations = []
    if kind == "torch":
        import torch
        inputs = torch.as_tensor(x, dtype=torch.float32)
        model.eval()
        with torch.inference_mode():
            model(inputs[:min(16, len(inputs))])
            for _ in range(repeats):
                start = time.perf_counter()
                chunks = [model(inputs[offset:offset + size]).argmax(dim=1).cpu().numpy()
                          for offset in range(0, len(inputs), size)]
                durations.append(time.perf_counter() - start)
                predictions = np.concatenate(chunks)
    elif kind == "sklearn":
        model.predict(x[:min(16, len(x))])
        for _ in range(repeats):
            start = time.perf_counter()
            predictions = np.concatenate([model.predict(x[offset:offset + size])
                                          for offset in range(0, len(x), size)])
            durations.append(time.perf_counter() - start)
    elif kind == "onnx":
        model.predict(x[:min(16, len(x))])
        for _ in range(repeats):
            start = time.perf_counter()
            predictions = np.concatenate([np.asarray(model.predict(x[offset:offset + size])).reshape(-1)
                                          for offset in range(0, len(x), size)])
            durations.append(time.perf_counter() - start)
    else:
        raise ValueError("kind must be 'torch', 'sklearn', or 'onnx'.")
    if len(predictions) != len(y) or not np.isfinite(predictions).all():
        raise ValueError("Model predictions must be finite and have one class per input example.")
    mean_ms = float(np.mean(durations) * 1000 / len(y))
    return {"accuracy": float(np.mean(predictions == y)), "mean_latency_ms": mean_ms,
            "median_latency_ms": float(np.median(durations) * 1000 / len(y)),
            "throughput_per_second": float(1000 / mean_ms) if mean_ms > 0 else 0.0,
            "examples": len(y), "inference_count": len(y) * repeats}
