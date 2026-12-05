"""Accuracy and energy score with an explicit peer-relative definition."""

def green_ai_score(result: dict, comparable_results: list[dict]) -> float | None:
    """Return 0..100 from 70% accuracy and 30% energy vs comparable candidates.

    Missing energy, or an empty candidate set, produces no score rather than a
    substituted value. Energy efficiency is best peer energy divided by this run.
    """
    energy = result.get("energy_wh_per_1000_inferences")
    accuracy = result.get("accuracy")
    energies = [row.get("energy_wh_per_1000_inferences") for row in comparable_results]
    energies = [value for value in energies if isinstance(value, (int, float)) and value > 0]
    if energy is None or accuracy is None or energy <= 0 or not energies:
        return None
    energy_component = min(1.0, min(energies) / energy)
    return round(100 * (0.7 * max(0.0, min(float(accuracy), 1.0)) + 0.3 * energy_component), 2)
