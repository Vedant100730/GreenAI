"""Best-effort CodeCarbon tracking with explicit unavailable states."""
from __future__ import annotations

import logging
import math
import tempfile
import time
from typing import Callable, TypeVar

T = TypeVar("T")
LOGGER = logging.getLogger(__name__)


def measure_with_codecarbon(workload: Callable[[], T], measure_power_secs: int = 1) -> tuple[T, dict]:
    """Run workload regardless of tracker availability; return only valid readings.

    CodeCarbon reports estimated energy/carbon. Very short runs are retained with
    a warning because their estimates can be dominated by sampling resolution.
    """
    tracker = None
    try:
        from codecarbon import EmissionsTracker
        tracker = EmissionsTracker(
            project_name="green-ai-optimizer", measure_power_secs=measure_power_secs,
            output_dir=tempfile.gettempdir(), save_to_file=False, log_level="error",
        )
        tracker.start()
    except Exception as exc:
        LOGGER.warning("CodeCarbon could not start: %s", exc)
        tracker = None

    workload_start = time.perf_counter()
    try:
        result = workload()
    except Exception:
        if tracker is not None:
            try:
                tracker.stop()
            except Exception:
                LOGGER.exception("CodeCarbon failed while stopping after workload error")
        raise

    duration = time.perf_counter() - workload_start
    reading = {"energy_wh": None, "co2_kg": None, "duration_seconds": duration,
               "available": False, "warning": "Energy measurement unavailable."}
    if tracker is not None:
        try:
            emissions_kg = tracker.stop()
            data = tracker.final_emissions_data
            energy_kwh = float(data.energy_consumed)
            emissions_kg = float(emissions_kg) if emissions_kg is not None else float(data.emissions)
            if math.isfinite(energy_kwh) and energy_kwh > 0 and math.isfinite(emissions_kg) and emissions_kg >= 0:
                reading.update(energy_wh=energy_kwh * 1000, co2_kg=emissions_kg,
                               available=True, warning=None)
                if duration < 10:
                    reading["warning"] = "Short workload: energy estimate may be dominated by sampling resolution."
            else:
                reading["warning"] = "CodeCarbon returned no valid energy or carbon estimate."
        except Exception as exc:
            reading["warning"] = f"Energy measurement unavailable: {exc}"
            LOGGER.warning("CodeCarbon returned no usable measurement: %s", exc)
    return result, reading
