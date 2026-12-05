"""CSV and JSON export for saved experiment records."""
import csv
import io
import json


def export_json(records: list[dict]) -> bytes:
    return json.dumps(records, indent=2, sort_keys=True, allow_nan=False).encode("utf-8")


def export_csv(records: list[dict]) -> bytes:
    """Flatten each experiment's result and host fields into CSV columns."""
    output = io.StringIO(newline="")
    fields = ["id", "created_at", "model_name", "dataset", "accuracy", "mean_latency_ms",
              "throughput_per_second", "energy_wh", "energy_wh_per_1000_inferences", "co2_kg",
              "platform", "processor", "config_json"]
    writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    for row in records:
        result, hardware = row.get("result", {}), row.get("hardware", {})
        writer.writerow({"id": row.get("id"), "created_at": row.get("created_at"),
                         "model_name": row.get("model_name"), "dataset": row.get("dataset"),
                         **{key: result.get(key) for key in (
                             "accuracy", "mean_latency_ms", "throughput_per_second", "energy_wh",
                             "energy_wh_per_1000_inferences", "co2_kg")},
                         "platform": hardware.get("platform"), "processor": hardware.get("processor"),
                         "config_json": json.dumps(row.get("config", {}), sort_keys=True)})
    return output.getvalue().encode("utf-8")
