"""Batch and CPU thread count experiment helpers."""
from __future__ import annotations

import time

import numpy as np
import torch

from core.benchmark import benchmark_model
from core.carbon_tracker import measure_with_codecarbon


def benchmark_in_batches(model, inputs, labels, batch_size: int, repeats: int = 3, kind: str = "torch") -> dict:
    """Benchmark a model in batches and normalize work to predictions."""
    if batch_size < 1 or len(inputs) == 0 or len(inputs) != len(labels):
        raise ValueError("Use a positive batch size and equally sized non-empty inputs and labels.")
    values = np.asarray(inputs)
    if kind == "torch":
        values = torch.as_tensor(values, dtype=torch.float32)
        model.eval()
        model(values[:min(batch_size, len(values))])
    elif kind == "onnx":
        model.predict(values[:min(batch_size, len(values))])
    elif kind == "sklearn":
        model.predict(values[:min(batch_size, len(values))])
    else:
        raise ValueError("Batch sweeps support torch, sklearn, or onnx inference models.")
    durations = []
    last_predictions = None
    for _ in range(repeats):
        predictions = []
        started = time.perf_counter()
        for offset in range(0, len(values), batch_size):
            batch = values[offset:offset + batch_size]
            if kind == "torch":
                with torch.inference_mode():
                    output = model(batch)
                predictions.append(output.argmax(1).cpu().numpy())
            else:
                predictions.append(np.asarray(model.predict(batch)))
        durations.append(time.perf_counter() - started)
        last_predictions = np.concatenate(predictions)
    mean_ms = float(np.mean(durations) * 1000 / len(labels))
    return {"accuracy": float(np.mean(last_predictions == labels)), "mean_latency_ms": mean_ms,
            "median_latency_ms": float(np.median(durations) * 1000 / len(labels)),
            "throughput_per_second": 1000 / mean_ms if mean_ms > 0 else 0.0,
            "examples": len(labels), "inference_count": len(labels) * repeats,
            "batch_size": batch_size}


def batch_size_sweep(model, inputs, labels, batch_sizes: list[int]) -> list[dict]:
    """Run batch settings independently; this function does not alter global settings."""
    if not batch_sizes:
        raise ValueError("Select at least one batch size.")
    return [benchmark_in_batches(model, inputs, labels, size) for size in batch_sizes]


def thread_count_sweep(model, inputs, labels, thread_counts: list[int]) -> list[dict]:
    """Run a PyTorch thread sweep and always restore the process's original count."""
    if not thread_counts or any(value < 1 for value in thread_counts):
        raise ValueError("Thread counts must be positive.")
    previous = torch.get_num_threads()
    results = []
    try:
        for count in thread_counts:
            torch.set_num_threads(count)
            result, energy = measure_with_codecarbon(lambda: benchmark_model(model, inputs, labels, "torch"))
            result.update(energy)
            result["energy_wh_per_1000_inferences"] = (energy["energy_wh"] * 1000 / result["inference_count"]) if energy["available"] else None
            result["thread_count"] = count
            results.append(result)
    finally:
        torch.set_num_threads(previous)
    return results


def pareto_frontier(records: list[dict], dataset: str = "MNIST", task: str = "classification") -> list[dict]:
    """Return nondominated records on compatible dataset/task/hardware only."""
    candidates = []
    for record in records:
        result, hardware = record.get("result", {}), record.get("hardware", {})
        if record.get("dataset", dataset) != dataset or record.get("task", task) != task:
            continue
        energy = result.get("energy_wh_per_1000_inferences")
        accuracy = result.get("accuracy")
        if energy is None or accuracy is None or energy <= 0:
            continue
        candidates.append((record, str(hardware.get("platform")), str(hardware.get("processor"))))
    if not candidates:
        return []
    # Do not overlay runs from different hardware; select the largest compatible group.
    groups: dict[tuple[str, str], list[dict]] = {}
    for record, platform, processor in candidates:
        groups.setdefault((platform, processor), []).append(record)
    candidates = max(groups.values(), key=len)
    efficient = []
    for candidate in candidates:
        accuracy = candidate["result"]["accuracy"]
        energy = candidate["result"]["energy_wh_per_1000_inferences"]
        dominated = any(
            other is not candidate
            and other["result"]["accuracy"] >= accuracy
            and other["result"]["energy_wh_per_1000_inferences"] <= energy
            and (other["result"]["accuracy"] > accuracy
                 or other["result"]["energy_wh_per_1000_inferences"] < energy)
            for other in candidates
        )
        if not dominated:
            efficient.append(candidate)
    return efficient
