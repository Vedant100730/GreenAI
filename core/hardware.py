"""Portable host and process resource metadata."""
import os
import platform

import psutil


def hardware_info() -> dict:
    """Return available host metadata without implying direct power readings."""
    memory = psutil.virtual_memory()
    return {
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "logical_cpu_count": psutil.cpu_count(logical=True) or os.cpu_count(),
        "physical_cpu_count": psutil.cpu_count(logical=False),
        "memory_total_gb": round(memory.total / (1024 ** 3), 2),
        "python_version": platform.python_version(),
    }


def process_resources() -> dict:
    """Snapshot process CPU percentage and resident memory in MB."""
    process = psutil.Process()
    return {"cpu_percent": process.cpu_percent(interval=0.1),
            "rss_mb": round(process.memory_info().rss / (1024 ** 2), 2)}
