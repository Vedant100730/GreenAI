# Architecture

## Modules

- `app.py`: Streamlit dashboard and controls.
- `core/models.py`, `core/mnist.py`: model definitions, training, and dataset workflow.
- `core/benchmark.py`, `core/experiments.py`: accuracy, inference timing, batch and thread experiments.
- `core/carbon_tracker.py`, `core/hardware.py`: CodeCarbon, psutil, and host metadata.
- `core/optimizer.py`, `core/optional_models.py`: INT8/ONNX/pruning copies and optional image architectures.
- `core/green_score.py`, `core/recommendation.py`, `core/advisor.py`: explainable derived outputs.
- `database/db_manager.py`: local SQLite persistence.
- `utils/export.py`, `utils/report_generator.py`: CSV, JSON, and PDF.

## Data flow

The app downloads MNIST lazily, trains the selected model on a bounded training subset, then evaluates held-out examples. Inference timing and energy tracking surround inference; training duration is separate. Results/configuration are stored in SQLite with host details. Optimization actions create separate artifacts and reuse the same test inputs and labels.

## Database

SQLite initializes an `experiments` table on app startup. It stores timestamp, model/dataset, JSON configuration/results, and JSON host metadata. The local database is ignored by Git and may be ephemeral on hosted environments.

## Benchmark method

Inference benchmarks warm up the model and execute five passes, calculate accuracy from ground-truth labels, and report per-example mean/median latency and throughput. CodeCarbon energy is normalized by the measured inference count. Runs shorter than ten seconds carry a reliability warning. Runs without a valid positive estimate expose null energy fields.
