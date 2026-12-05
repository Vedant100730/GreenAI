# Green AI Optimizer

A local, CPU-compatible Streamlit application for measuring model accuracy, inference latency, throughput, and estimated energy/carbon on a labeled MNIST workload. Experiments run on the machine that launches the app. CodeCarbon readings are estimates and are shown as unavailable when the tracker cannot produce a valid reading.

## Features

- MNIST workflows for MLP, CNN, Logistic Regression, and Decision Tree.
- Held-out accuracy plus warm-up and repeated CPU inference benchmarks.
- CodeCarbon and psutil monitoring, host metadata, and SQLite experiment history.
- Energy per 1,000 predictions, accuracy per Wh, and estimated CO2 when valid.
- Dynamic INT8, ONNX Runtime graph optimization, ONNX dynamic INT8, and structured pruning copies.
- Batch and CPU thread sweeps, a hardware-filtered Pareto view, and break-even analysis.
- Deterministic recommendations, Green AI Score, CSV/JSON exports, and PDF reports.
- Grouped beginner-friendly navigation across Dashboard, Analyze, Optimize, and Insights sections.

## Windows setup

Install 64-bit Python 3.11, run `setup.bat` once, then run `run.bat`. The setup creates `.venv`, installs `requirements.txt`, creates local folders, and initializes SQLite. You can also run `streamlit run app.py` from the activated environment.

The first MNIST run downloads the public dataset into `datasets/`; the first download needs internet access. Training and test sizes are configurable for CPU use.

The Upload Model destination supports self-contained ONNX classifiers and tensor-only PyTorch checkpoints matching the built-in MLP or CNN. Validated models are stored under `uploaded_models/` with sanitized content-addressed filenames, and can be selected from that folder again for analysis and optimization. The folder is created with the project; uploaded binaries are excluded from version control. The workflow accepts NPZ (`x`/`y`) and CSV feature/label test data, validates a sample prediction, and records uploaded-model runs in the same experiment history. Model uploads are limited to 100 MB and datasets to 200 MB. Full Python model objects, pickle/joblib files, image-folder datasets, and arbitrary PyTorch architectures are not loaded. The four built-in MNIST workflows remain available through Model Library.

## Tests

```powershell
.venv\Scripts\activate
python -m pytest -q
ruff check .
```

## Streamlit Community Cloud

Push the repository to GitHub and choose `app.py` as the Streamlit Community Cloud entry point. `requirements.txt` contains runtime packages. No API key is required. Cloud experiments measure the cloud host, not a visitor's personal computer. SQLite and local files on ephemeral cloud storage may not persist across restarts; no persistent service is configured.

See [docs/GITHUB_DEPLOYMENT_GUIDE.md](docs/GITHUB_DEPLOYMENT_GUIDE.md) for PowerShell commands, safe staging checks, and deployment steps.

## Measurement notes

- Inference timing excludes model loading and dataset download. Training time is separate.
- CodeCarbon values are estimates, not laboratory measurements. Short runs are flagged because sampling resolution may dominate.
- Missing energy is not treated as zero. CPU utilization is not treated as energy.
- Compare only the same dataset/task and compatible host conditions. Background work affects results.
- Optimization outcomes vary; improvements are reported only when measured.
- Classical baselines use normalized flattened 28x28 pixels from the MNIST split.
- Optional MobileNetV2 and ResNet18 helpers expect RGB 224x224 inputs. Pretrained weights download only when explicitly requested; ImageNet scores are not mixed with MNIST results.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/PROJECT_REPORT.md](docs/PROJECT_REPORT.md), and [docs/SEMINAR_PRESENTATION.md](docs/SEMINAR_PRESENTATION.md).
