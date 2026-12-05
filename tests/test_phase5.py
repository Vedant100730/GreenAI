import json

from core.advisor import advise
from core.green_score import green_ai_score
from core.recommendation import recommend_models
from utils.export import export_csv, export_json
from utils.report_generator import generate_pdf_report


def sample_record(run_id, model, accuracy, energy):
    return {"id": run_id, "created_at": "2026-01-01T00:00:00+00:00", "model_name": model,
            "dataset": "MNIST", "result": {"accuracy": accuracy, "energy_wh_per_1000_inferences": energy,
                                                  "energy_wh": None, "co2_kg": None},
            "hardware": {"platform": "test", "processor": "CPU"}, "config": {"epochs": 1}}


def test_green_score_refuses_unavailable_energy_and_uses_peers():
    one = sample_record(1, "A", .90, .2)
    two = sample_record(2, "B", .95, .4)
    assert green_ai_score(one["result"], [one["result"], two["result"]]) is not None
    assert green_ai_score({"accuracy": .9}, [one["result"]]) is None


def test_recommendations_choose_low_energy_from_accuracy_eligible_models():
    rows = [sample_record(1, "good", .94, .4), sample_record(2, "efficient", .92, .2)]
    ranked = recommend_models(rows, .90)
    assert ranked[0]["model"] == "efficient"
    assert ranked[0]["meets_accuracy"] is True


def test_advisor_labels_missing_energy_without_substitution():
    advice = advise({"accuracy": .95, "available": False})
    assert any("unavailable" in line.lower() for line in advice)


def test_json_csv_and_pdf_exports_are_generated_from_records():
    record = sample_record(4, "MLP", .9, .3)
    assert json.loads(export_json([record]))[0]["id"] == 4
    assert b"MLP" in export_csv([record])
    assert generate_pdf_report(record).startswith(b"%PDF")
