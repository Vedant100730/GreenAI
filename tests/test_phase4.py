import numpy as np
import torch

from core.break_even import break_even_inferences
from core.experiments import benchmark_in_batches, pareto_frontier, thread_count_sweep


def test_batch_benchmark_processes_all_inputs_and_labels():
    model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(4, 2))
    inputs = np.zeros((5, 1, 2, 2), dtype=np.float32)
    labels = np.zeros(5, dtype=np.int64)
    result = benchmark_in_batches(model, inputs, labels, batch_size=2, repeats=1)
    assert result["examples"] == 5
    assert result["inference_count"] == 5
    assert result["batch_size"] == 2


def test_thread_sweep_restores_original_setting(monkeypatch):
    from core import experiments
    monkeypatch.setattr(experiments, "measure_with_codecarbon", lambda fn: (fn(), {"available": False, "energy_wh": None}))
    original = torch.get_num_threads()
    inputs = np.zeros((4, 1, 2, 2), dtype=np.float32)
    labels = np.zeros(4, dtype=np.int64)
    model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(4, 2))
    results = thread_count_sweep(model, inputs, labels, [1])
    assert results[0]["thread_count"] == 1
    assert torch.get_num_threads() == original


def test_pareto_frontier_only_returns_nondominated_comparable_records():
    def record(name, accuracy, energy):
        return {"model_name": name, "dataset": "MNIST", "result": {"accuracy": accuracy, "energy_wh_per_1000_inferences": energy},
                "hardware": {"platform": "same", "processor": "cpu"}}
    records = [record("A", .90, .20), record("B", .92, .30), record("C", .89, .25)]
    assert {row["model_name"] for row in pareto_frontier(records)} == {"A", "B"}


def test_break_even_requires_positive_measured_savings():
    assert break_even_inferences(.2, .001, .0005) == 400
    assert break_even_inferences(.2, .001, .001) is None
    assert break_even_inferences(None, .001, .0005) is None
