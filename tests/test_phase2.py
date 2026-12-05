import sys

from core.carbon_tracker import measure_with_codecarbon
from database.db_manager import list_experiments, save_experiment


def test_measurement_failure_keeps_workload_result_and_marks_energy_missing(monkeypatch):
    monkeypatch.setitem(sys.modules, "codecarbon", None)
    value, reading = measure_with_codecarbon(lambda: "workload complete")
    assert value == "workload complete"
    assert reading["available"] is False
    assert reading["energy_wh"] is None
    assert reading["co2_kg"] is None


def test_sqlite_saves_and_reads_experiment(tmp_path):
    db_path = tmp_path / "runs.sqlite3"
    experiment_id = save_experiment("MLP", {"accuracy": 0.9, "energy_wh": None},
                                    {"processor": "test CPU"}, {"epochs": 2}, path=db_path)
    records = list_experiments(db_path)
    assert records[0]["id"] == experiment_id
    assert records[0]["result"]["accuracy"] == 0.9
    assert records[0]["result"]["energy_wh"] is None
