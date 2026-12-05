"""Deterministic, explainable model recommendations."""

def recommend_models(records: list[dict], required_accuracy: float = 0.90) -> list[dict]:
    """Rank same-dataset/host records with valid energy and mark accuracy eligibility."""
    reference = next((row for row in records if row.get("hardware")), None)
    hardware_key = None if reference is None else (
        reference.get("hardware", {}).get("platform"), reference.get("hardware", {}).get("processor"))
    dataset = reference.get("dataset", "MNIST") if reference else "MNIST"
    candidates = []
    for row in records:
        result = row.get("result", {})
        host = row.get("hardware", {})
        if row.get("dataset", "MNIST") != dataset or (hardware_key is not None and
                (host.get("platform"), host.get("processor")) != hardware_key):
            continue
        energy = result.get("energy_wh_per_1000_inferences")
        accuracy = result.get("accuracy")
        if energy is None or accuracy is None or energy <= 0:
            continue
        candidates.append({"model": row.get("model_name", "Model"), "accuracy": accuracy,
                           "energy_wh_per_1000": energy, "meets_accuracy": accuracy >= required_accuracy,
                           "dataset": row.get("dataset", "MNIST"), "hardware": row.get("hardware", {})})
    eligible = [item for item in candidates if item["meets_accuracy"]]
    ranked = sorted(eligible or candidates,
                    key=lambda item: (item["energy_wh_per_1000"], -item["accuracy"]))
    for rank, item in enumerate(ranked, start=1):
        item["rank"] = rank
        item["basis"] = "lowest measured energy among models meeting the requested accuracy" if eligible else "highest accuracy; no candidate met the requested accuracy"
    return ranked
