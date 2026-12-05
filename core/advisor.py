"""API-free Green AI Advisor based on measured experiment fields."""

def advise(result: dict, required_accuracy: float = 0.90) -> list[str]:
    """Return concise guidance without inventing missing energy values."""
    advice = []
    accuracy = result.get("accuracy")
    if accuracy is not None:
        advice.append("The model meets the requested accuracy." if accuracy >= required_accuracy
                      else "The model is below the requested accuracy; improve accuracy before selecting it for deployment.")
    else:
        advice.append("Run evaluation with labeled test data to calculate accuracy.")
    if not result.get("available") or result.get("energy_wh_per_1000_inferences") is None:
        advice.append("Energy is unavailable for this run, so energy efficiency and carbon comparisons cannot be ranked.")
    elif result.get("warning"):
        advice.append("Repeat a longer workload: this energy estimate has a short-workload reliability warning.")
    if result.get("mean_latency_ms") is not None:
        advice.append("Compare latency under the same CPU, test set, and batch settings before choosing a model.")
    advice.append("Consider a smaller model or dynamic INT8 only when the measured accuracy remains acceptable and energy improves.")
    return advice
