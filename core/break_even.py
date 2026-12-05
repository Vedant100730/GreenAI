"""Energy break-even calculations for optimization runs."""
import math


def break_even_inferences(optimization_energy_wh: float | None,
                          original_energy_wh_per_inference: float | None,
                          optimized_energy_wh_per_inference: float | None) -> int | None:
    """Return inferences needed to recover optimization energy, or None if not viable."""
    values = (optimization_energy_wh, original_energy_wh_per_inference, optimized_energy_wh_per_inference)
    if any(value is None for value in values):
        return None
    cost, original, optimized = values
    if not all(math.isfinite(value) and value >= 0 for value in values):
        return None
    savings = original - optimized
    if cost < 0 or savings <= 0:
        return None
    return math.ceil(cost / savings)
