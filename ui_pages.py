"""Streamlit views. Each view reuses the shared product components."""
import hashlib
import tempfile
import time
from types import SimpleNamespace
from pathlib import Path

import pandas as pd
import numpy as np
import plotly.express as px
import streamlit as st
import torch

from core.advisor import advise
from core.benchmark import benchmark_model
from core.break_even import break_even_inferences
from core.carbon_tracker import measure_with_codecarbon
from core.experiments import benchmark_in_batches, pareto_frontier, thread_count_sweep
from core.green_score import green_ai_score
from core.hardware import hardware_info, process_resources
from core.mnist import load_mnist
from core.models import CNN, MLP, build_classical_model, train_torch_model
from core.optimizer import (dynamic_int8_quantize, export_onnx, model_size_bytes,
                            onnx_dynamic_int8, open_onnx, serialize_model)
from core.uploaded_models import (MAX_DATA_BYTES, MAX_MODEL_BYTES, SUPPORTED_ARCHITECTURES,
                                  UPLOADED_MODEL_DIR,
                                  UploadedONNXClassifier, inspect_onnx_bytes,
                                  load_supported_torch_checkpoint, load_test_data,
                                  prepare_inputs, save_uploaded_model, supports_onnx_dynamic_int8,
                                  validate_onnx_input_shape, validate_prediction)
from core.optional_models import structured_prune_copy
from core.recommendation import recommend_models
from database.db_manager import list_experiments, save_experiment
from ui_components import empty_state, info_card, metric_card, page_header, recommendation_card
from utils.export import export_csv, export_json
from utils.report_generator import generate_pdf_report

PALETTE = ["#173F35", "#387653", "#A8C8A0", "#C7A66A", "#78958A"]


def _parse_input_shape(value: str) -> tuple[int, ...] | None:
    if not value.strip():
        return None
    try:
        shape = tuple(int(part.strip()) for part in value.split(","))
    except ValueError as exc:
        raise ValueError("Enter input dimensions as comma-separated positive integers, excluding batch (for example 1, 28, 28).") from exc
    if not shape or any(dimension <= 0 for dimension in shape):
        raise ValueError("Input shape dimensions must be positive integers.")
    return shape


def styled_chart(figure):
    figure.update_layout(template="plotly_white", colorway=PALETTE, paper_bgcolor="rgba(0,0,0,0)",
                         plot_bgcolor="#FFFFFF", font={"color": "#202923", "family": "Arial"},
                         margin={"l": 10, "r": 10, "t": 48, "b": 12},
                         legend={"orientation": "h", "y": -0.2})
    figure.update_xaxes(gridcolor="#E8EDE5", zerolinecolor="#E8EDE5")
    figure.update_yaxes(gridcolor="#E8EDE5", zerolinecolor="#E8EDE5")
    return figure


def _latest(records: list[dict]) -> dict | None:
    return records[0] if records else None


def _same_host_records(records: list[dict]) -> list[dict]:
    reference = _latest(records)
    if not reference:
        return []
    host = reference.get("hardware", {})
    return [row for row in records if row.get("dataset") == reference.get("dataset")
            and row.get("hardware", {}).get("platform") == host.get("platform")
            and row.get("hardware", {}).get("processor") == host.get("processor")]


def _show_advanced(result: dict, config: dict | None = None) -> None:
    with st.expander("Advanced performance details"):
        col_a, col_b, col_c, col_d = st.columns(4)
        col_a.write(f"Typical prediction time: {result.get('median_latency_ms', 'Unavailable')} ms/example")
        col_b.write(f"Processor usage: {result.get('resources', {}).get('cpu_percent', 'Unavailable')}%")
        col_c.write(f"Memory usage: {result.get('resources', {}).get('rss_mb', 'Unavailable')} MB")
        correct_per_wh = result.get("correct_predictions_per_wh")
        col_d.write(f"Correct predictions per Wh: {correct_per_wh:.5g}" if correct_per_wh is not None else "Correct predictions per Wh: unavailable")
        st.json(config or {k: result.get(k) for k in ("examples", "inference_count", "duration_seconds", "warning")})


def dashboard() -> None:
    records = list_experiments()
    latest = _latest(records)
    st.markdown('<div class="hero"><div class="eyebrow">Sustainable machine learning</div>'
                '<h1>Make AI Smarter.<br>Make AI Greener.</h1>'
                '<p>Measure, optimize, and compare machine learning models to discover more energy-efficient AI.</p></div>',
                unsafe_allow_html=True)

    st.markdown("#### Where would you like to start?")
    columns = st.columns(3)
    actions = [("Analyze a model", "Measure accuracy and prediction performance on MNIST.", "Model Analysis", "🔎"),
               ("Optimize a model", "Test a separate optimized copy and compare measured results.", "Optimization", "⚙️"),
               ("Compare models", "Review compatible experiments and energy trade-offs.", "Model Comparison", "↔️")]
    for column, (title, description, target, icon) in zip(columns, actions):
        with column:
            info_card(title, description, icon)
            if st.button(f"Open {title.lower()}", key=f"home_{target}", use_container_width=True):
                st.session_state.current_page = target
                st.rerun()

    st.markdown("### Latest experiment")
    if latest:
        result = latest["result"]
        energy = result.get("energy_wh_per_1000_inferences")
        co2 = result.get("co2_kg")
        cols = st.columns(4)
        with cols[0]:
            metric_card("Model accuracy", f"{result.get('accuracy', 0):.1%}", "Share of test predictions that matched the labels.")
        with cols[1]:
            metric_card("Energy for 1,000 predictions", f"{energy:.5g} Wh" if energy is not None else "Unavailable", "Estimated electricity required for 1,000 predictions. Lower is better.")
        with cols[2]:
            metric_card("Average prediction time", f"{result.get('mean_latency_ms', 0):.3f} ms", "Average time per prediction on the recorded host.")
        with cols[3]:
            metric_card("Estimated carbon", f"{co2 * 1000:.5g} g CO₂" if co2 is not None else "Unavailable", "CodeCarbon estimate for this measured workload.")
        comparable = _same_host_records(records)
        score = green_ai_score(result, [row["result"] for row in comparable])
        latest_accuracy = result.get("accuracy")
        recommendation = ("Energy is unavailable for this run, so a greener model cannot be identified yet."
                          if energy is None else
                          "This run meets the 90% accuracy target; compare its energy with other runs on this same host."
                          if latest_accuracy >= .90 else
                          "This run is below 90% accuracy. Improve or retrain it before choosing it as a greener option.")
        recommendation_card(recommendation)
        if score is not None:
            st.caption(f"Green AI Score: {score:.1f}/100 — relative to saved experiments on this dataset and host.")
        _show_advanced(result, latest.get("config"))
    else:
        empty_state("No experiments yet", "Start with Analyze a Model. Your first run will create an accuracy and performance baseline.")

    st.markdown("### Recent experiments")
    if records:
        st.dataframe(_history_frame(records[:5]), use_container_width=True, hide_index=True)
    else:
        st.caption("Saved measurements will appear here after your first run.")
    with st.expander("Why measure energy?"):
        st.write("AI models use electricity whenever they make predictions. Measuring energy helps compare models that do the same task under similar conditions.")
        st.write("A greener model meets the required accuracy with less measured energy on comparable hardware.")


def model_library() -> None:
    page_header("Model Library", "Choose a built-in model for the shared MNIST digit-recognition task.")
    models = [("MLP", "A compact fully connected neural network for 28×28 grayscale digits."),
              ("CNN", "A convolutional model designed to recognize spatial patterns in digit images."),
              ("Logistic Regression", "A simple linear baseline using normalized, flattened pixels."),
              ("Decision Tree", "A rule-based baseline using the same normalized MNIST pixels.")]
    for start in range(0, len(models), 2):
        cols = st.columns(2)
        for col, (name, description) in zip(cols, models[start:start + 2]):
            with col:
                info_card(name, description)
                if st.button(f"Use {name}", key=f"library_{name}", use_container_width=True):
                    st.session_state.model_choice = name
                    st.session_state.current_page = "Model Analysis"
                    st.rerun()
    st.caption("All four options use the same MNIST train/test workflow, so their accuracy comparisons stay task-matched.")


def upload_model() -> None:
    page_header("Upload Model", "Validate a supported model, provide compatible test examples, and measure it on this computer.")
    st.markdown("ONNX is recommended. PyTorch uploads are limited to tensor-only weights for the app’s MLP and CNN models. Full Python model files and pickle/joblib formats are not loaded.")
    with st.expander("Supported files and test data", expanded=False):
        st.markdown("**Models:** `.onnx` up to 100 MB; `.pt`/`.pth` weights-only checkpoints for MLP or CNN, up to 100 MB.\n\n**Test data:** `.npz` containing `x` or `inputs`, and optionally `y` or `labels`; or `.csv` with numeric feature columns and an optional numeric class label column. Dataset limit: 200 MB. Image-folder uploads are not supported yet.\n\nUse the same input shape, scaling, and label numbering expected by your model. Accuracy is available only when ground-truth labels are present.")
    UPLOADED_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_source = st.radio("Model source", ["Upload a new model", "Choose a saved model"], horizontal=True)
    saved_model_path = None
    if model_source == "Choose a saved model":
        saved_models = sorted(path for path in UPLOADED_MODEL_DIR.iterdir()
                              if path.is_file() and path.suffix.lower() in (".onnx", ".pt", ".pth"))
        if not saved_models:
            st.info("No saved models yet. Upload and validate a model to add it to the uploaded_models folder.")
            model_file = None
            format_choice = "ONNX (.onnx)"
        else:
            saved_model_path = st.selectbox("Saved models in uploaded_models", saved_models,
                                            format_func=lambda path: f"{path.name} · {path.stat().st_size / (1024 * 1024):.2f} MB")
            saved_model_bytes = saved_model_path.read_bytes()
            model_file = SimpleNamespace(name=saved_model_path.name, getvalue=lambda: saved_model_bytes)
            format_choice = "ONNX (.onnx)" if saved_model_path.suffix.lower() == ".onnx" else "PyTorch weights (.pt / .pth)"
            st.caption(f"Selected from {saved_model_path.relative_to(Path(__file__).resolve().parent).as_posix()}")
    else:
        format_choice = st.selectbox("Model format", ["ONNX (.onnx)", "PyTorch weights (.pt / .pth)"])
        expected_ext = ".onnx" if format_choice.startswith("ONNX") else ".pt or .pth"
        model_file = st.file_uploader("Upload model file", key="uploaded_model_file", help=f"Choose a {expected_ext} model. Maximum size 100 MB.")
    model_name_default = Path(model_file.name).stem if model_file else "My uploaded model"
    if saved_model_path:
        model_name_default = model_name_default.rsplit("-", 1)[0]
    model_name = st.text_input("Model name", value=model_name_default, max_chars=80)
    architecture = None
    interpretation = "Class scores (argmax)"
    if format_choice.startswith("PyTorch"):
        architecture = st.selectbox("Checkpoint architecture", SUPPORTED_ARCHITECTURES, help="Checkpoint keys and tensor shapes must match this app architecture exactly.")
        st.caption("Supported input: float32 MNIST-shaped images (batch, 1, 28, 28), scaled to 0–1. Output: 10 class scores.")
    else:
        interpretation = st.selectbox("Model output", ["Class scores (argmax)", "Class IDs"], help="Choose class scores for logits/probabilities, or Class IDs if the model already returns one class number per example.")
    input_shape_text = st.text_input("Input shape excluding batch (optional)", placeholder="Example: 1, 28, 28", help="ONNX static dimensions are inferred. Enter dimensions when your ONNX model uses a dynamic shape, or choose reshape preprocessing.") if format_choice.startswith("ONNX") else "1, 28, 28"
    data_file = st.file_uploader("Upload test examples (.npz or .csv)", type=["npz", "csv"], key="uploaded_test_file", help="Use NPZ arrays x and y, or CSV feature columns and a numeric label column.")
    label_column = None
    if data_file and data_file.name.lower().endswith(".csv"):
        try:
            import io
            columns = list(pd.read_csv(io.BytesIO(data_file.getvalue()), nrows=0).columns)
            choices = ["No labels — validation only", *columns]
            selected_label = st.selectbox("Ground-truth label column", choices)
            label_column = None if selected_label.startswith("No labels") else selected_label
        except Exception as exc:
            st.error(f"Could not inspect CSV columns: {exc}")
    preprocessing = st.selectbox("Input preprocessing", ["As uploaded", "Scale pixels 0–255 to 0–1", "Flatten each example", "Reshape to model input"], help="Only choose a transformation that matches how this model was trained.")
    batch_size = st.number_input("Analysis batch size", min_value=1, max_value=4096, value=64, step=1)
    class_names_text = st.text_input("Class names (optional)", placeholder="Example: cat, dog, bird", help="Optional display labels in class-ID order. Test labels must still be numeric IDs starting at 0.")
    if model_file:
        model_bytes = model_file.getvalue()
        valid_extension = Path(model_file.name).suffix.lower() == ".onnx" if format_choice.startswith("ONNX") else Path(model_file.name).suffix.lower() in (".pt", ".pth")
        st.caption(f"Model file: {model_file.name} · {len(model_bytes) / (1024 * 1024):.2f} MB · " + ("Supported extension" if valid_extension else "Unsupported extension"))
        if len(model_bytes) > MAX_MODEL_BYTES:
            st.error("Model exceeds the 100 MB size limit.")
    if data_file:
        st.caption(f"Test data: {data_file.name} · {len(data_file.getvalue()) / (1024 * 1024):.2f} MB")
        if len(data_file.getvalue()) > MAX_DATA_BYTES:
            st.error("Test dataset exceeds the 200 MB size limit.")

    if st.button("Validate uploaded model", key="validate_upload"):
        try:
            if not model_file or not data_file:
                raise ValueError("Upload a model and at least one test input file first.")
            extension = Path(model_file.name).suffix.lower()
            if format_choice.startswith("ONNX") and extension != ".onnx":
                raise ValueError("Selected format is ONNX, but the uploaded file does not have a .onnx extension.")
            if format_choice.startswith("PyTorch") and extension not in (".pt", ".pth"):
                raise ValueError("Selected format is PyTorch weights, but the uploaded file must end in .pt or .pth.")
            raw_data, labels = load_test_data(data_file.getvalue(), data_file.name, label_column)
            configured_shape = _parse_input_shape(input_shape_text) if format_choice.startswith("ONNX") else (1, 28, 28)
            if preprocessing == "Scale pixels 0–255 to 0–1" and (raw_data.min() < 0 or raw_data.max() > 255):
                raise ValueError("Pixel scaling expects input values in the range 0–255.")
            if format_choice.startswith("ONNX"):
                session = inspect_onnx_bytes(model_file.getvalue())
                input_meta = session.get_inputs()[0]
                static_shape = tuple(int(dim) for dim in input_meta.shape[1:] if isinstance(dim, int) and dim > 0)
                full_static = len(static_shape) == len(input_meta.shape) - 1
                desired_shape = configured_shape or (static_shape if full_static else None)
                inputs = prepare_inputs(raw_data, preprocessing, desired_shape)
                declared = input_meta.shape
                validate_onnx_input_shape(inputs, declared)
                if configured_shape and tuple(inputs.shape[1:]) != configured_shape:
                    raise ValueError(f"Prepared input shape {tuple(inputs.shape[1:])} does not match configured shape {configured_shape}.")
                uploaded = UploadedONNXClassifier(session, interpretation)
                details = {"input_name": input_meta.name, "input_shape": declared, "input_type": input_meta.type,
                           "output_name": session.get_outputs()[0].name, "output_shape": session.get_outputs()[0].shape}
                model_kind = "onnx"
            else:
                if Path(model_file.name).suffix.lower() not in (".pt", ".pth"):
                    raise ValueError("PyTorch weights require a .pt or .pth file.")
                uploaded = load_supported_torch_checkpoint(model_file.getvalue(), architecture)
                inputs = prepare_inputs(raw_data, preprocessing)
                expected_shape = (1, 28, 28)
                if inputs.ndim == 2:
                    inputs = inputs.reshape(len(inputs), 1, 28, 28)
                if tuple(inputs.shape[1:]) != expected_shape:
                    raise ValueError(f"{architecture} expects inputs shaped (batch, 1, 28, 28); received {inputs.shape}.")
                details = {"architecture": architecture, "input_shape": ("batch", 1, 28, 28), "input_type": "float32", "output_shape": ("batch", 10)}
                model_kind = "torch"
            output_shape = validate_prediction(uploaded, inputs)
            predictions = (uploaded.predict(inputs[:min(8, len(inputs))]) if model_kind == "onnx" else
                           uploaded(torch.as_tensor(inputs[:min(8, len(inputs))], dtype=torch.float32)).detach().cpu().numpy().argmax(axis=1))
            if len(predictions) != min(8, len(inputs)) or not np.isfinite(predictions).all():
                raise ValueError("Model predictions are not valid class IDs for each example.")
            if labels is not None and labels.min() < 0:
                raise ValueError("Classification labels must be non-negative integer class IDs starting at 0.")
            if labels is not None and model_kind == "torch" and labels.max() >= 10:
                raise ValueError("Labels must be class IDs from 0 through 9 for the selected 10-class architecture.")
            if labels is not None and model_kind == "onnx" and interpretation == "Class scores (argmax)":
                class_count = session.get_outputs()[0].shape[-1] if len(session.get_outputs()[0].shape) > 1 else None
                if isinstance(class_count, int) and class_count > 0 and labels.max() >= class_count:
                    raise ValueError(f"Labels must be below the model's {class_count} output classes.")
            stored_model_path = saved_model_path or save_uploaded_model(model_file.getvalue(), model_file.name)
            stored_model_bytes = stored_model_path.read_bytes()
            if model_kind == "onnx":
                uploaded = UploadedONNXClassifier(inspect_onnx_bytes(stored_model_bytes), interpretation)
            else:
                uploaded = load_supported_torch_checkpoint(stored_model_bytes, architecture)
            output_shape = validate_prediction(uploaded, inputs)
            predictions = (uploaded.predict(inputs[:min(8, len(inputs))]) if model_kind == "onnx" else
                           uploaded(torch.as_tensor(inputs[:min(8, len(inputs))], dtype=torch.float32)).detach().cpu().numpy().argmax(axis=1))
            st.session_state.upload_validation = {"model": uploaded, "inputs": inputs, "labels": labels,
                "model_kind": model_kind, "model_name": model_name.strip() or Path(model_file.name).stem,
                "dataset_name": data_file.name, "model_filename": model_file.name, "model_bytes": stored_model_bytes,
                "model_path": str(stored_model_path),
                "model_digest": hashlib.sha256(stored_model_bytes).hexdigest(),
                "data_digest": hashlib.sha256(data_file.getvalue()).hexdigest(),
                "details": details, "output_shape": output_shape, "batch_size": int(batch_size),
                "preprocessing": preprocessing, "architecture": architecture, "interpretation": interpretation}
            st.session_state.upload_validation["configured_shape"] = configured_shape
            st.session_state.upload_validation["class_names"] = [item.strip() for item in class_names_text.split(",") if item.strip()]
            st.session_state.upload_validation["class_names_text"] = class_names_text
            st.success(f"Model validated successfully. Input {tuple(inputs.shape)} → output {output_shape}; first predictions: {np.asarray(predictions).tolist()}.")
            st.json(details)
            if labels is None:
                st.warning("No ground-truth labels were found. Validation succeeded, but accuracy analysis is disabled until labels are supplied.")
        except Exception as exc:
            st.session_state.pop("upload_validation", None)
            st.error(f"Validation failed: {exc}")

    validated = st.session_state.get("upload_validation")
    try:
        current_shape = _parse_input_shape(input_shape_text) if format_choice.startswith("ONNX") else (1, 28, 28)
    except ValueError:
        current_shape = "invalid"
    still_valid = (validated and data_file and model_file
                   and validated.get("dataset_name") == data_file.name
                   and validated.get("model_filename") == model_file.name
                   and validated.get("data_digest") == hashlib.sha256(data_file.getvalue()).hexdigest()
                   and validated.get("model_digest") == hashlib.sha256(model_file.getvalue()).hexdigest()
                   and validated.get("model_name") == (model_name.strip() or Path(model_file.name).stem)
                   and validated.get("preprocessing") == preprocessing
                   and validated.get("configured_shape") == current_shape
                   and validated.get("class_names_text") == class_names_text
                   and validated.get("batch_size") == int(batch_size)
                   and validated.get("architecture") == architecture
                   and validated.get("interpretation") == interpretation)
    if still_valid:
        labels = validated["labels"]
        if labels is None:
            st.button("Analyze Model", disabled=True, help="Add ground-truth labels to calculate accuracy and compare predictions.")
        elif st.button("Analyze Model", type="primary", key="analyze_upload"):
            try:
                model = validated["model"]
                inputs = validated["inputs"]
                benchmark, energy = measure_with_codecarbon(lambda: benchmark_model(model, inputs, labels, validated["model_kind"], batch_size=validated["batch_size"]))
                benchmark.update(energy)
                benchmark["resources"] = process_resources()
                benchmark["energy_wh_per_1000_inferences"] = energy["energy_wh"] * 1000 / benchmark["inference_count"] if energy["available"] else None
                benchmark["accuracy_per_wh"] = benchmark["accuracy"] / energy["energy_wh"] if energy["available"] else None
                benchmark["correct_predictions_per_wh"] = benchmark["accuracy"] * benchmark["inference_count"] / energy["energy_wh"] if energy["available"] else None
                benchmark["batch_size"] = validated["batch_size"]
                config = {"source": "upload", "model_format": "ONNX" if validated["model_kind"] == "onnx" else "PyTorch state_dict",
                          "model_file": validated["model_filename"], "architecture": validated["architecture"],
                          "model_storage_path": Path(validated["model_path"]).relative_to(Path(__file__).resolve().parent).as_posix(),
                          "dataset_file": validated["dataset_name"], "test_examples": len(labels),
                          "input_shape": list(inputs.shape[1:]), "preprocessing": validated["preprocessing"],
                          "batch_size": validated["batch_size"], "output_interpretation": validated["interpretation"]}
                config["class_names"] = validated["class_names"]
                dataset_label = f"Uploaded: {validated['dataset_name']}"
                experiment_id = save_experiment(validated["model_name"], benchmark, hardware_info(), config, dataset=dataset_label)
                result = {"model": validated["model_name"], "train_seconds": 0, "experiment_id": experiment_id, **benchmark}
                st.session_state.update(last_model=model, last_test_inputs=inputs, last_test_labels=labels,
                    last_result=result, last_model_kind=validated["model_kind"], last_model_artifact=validated["model_bytes"],
                    last_model_path=validated["model_path"],
                    last_dataset_name=dataset_label, last_model_config=config)
                for key in ("optimized_result", "pruned_result", "onnx_result", "onnx_int8", "uploaded_onnx_optimized",
                            "batch_results", "thread_results"):
                    st.session_state.pop(key, None)
                st.success(f"Analysis saved as experiment #{experiment_id}. Model and dataset are identified in history.")
                _show_result_metrics(result)
                if result.get("warning"):
                    st.warning(result["warning"])
            except Exception as exc:
                st.error(f"Analysis failed: {exc}")
    elif validated and model_file and data_file:
        st.info("Your files or settings changed. Validate the model again before analysis.")


def model_analysis() -> None:
    page_header("Model Analysis", "Train a model on MNIST, then evaluate it on held-out labeled images.", "ANALYZE")
    st.write("Choose a model and workload size. Training and prediction measurements are reported separately.")
    names = ["MLP", "CNN", "Logistic Regression", "Decision Tree"]
    selected = st.selectbox("Model", names, index=names.index(st.session_state.get("model_choice", "MLP")))
    st.session_state.model_choice = selected
    with st.expander("Experiment configuration", expanded=True):
        cols = st.columns(3)
        train_limit = cols[0].slider("Training images", 500, 10000, 3000, step=500)
        test_limit = cols[1].slider("Test images", 200, 2000, 1000, step=200)
        epochs = cols[2].slider("Training epochs", 1, 8, 2, help="Used by MLP and CNN only.")
    if st.button("Run analysis", type="primary", use_container_width=True):
        try:
            with st.spinner("Loading MNIST images…"):
                x_train, y_train, x_test, y_test = load_mnist(train_limit, test_limit)
            progress = st.progress(0, text="Preparing model")
            if selected in ("MLP", "CNN"):
                model = MLP() if selected == "MLP" else CNN()
                model, train_seconds = train_torch_model(model, x_train, y_train, epochs)
                benchmark, energy = measure_with_codecarbon(lambda: benchmark_model(model, x_test, y_test, "torch"))
            else:
                model = build_classical_model(selected)
                started = time.perf_counter()
                model.fit(x_train.reshape(len(x_train), -1), y_train)
                train_seconds = time.perf_counter() - started
                benchmark, energy = measure_with_codecarbon(
                    lambda: benchmark_model(model, x_test.reshape(len(x_test), -1), y_test, "sklearn"))
            benchmark.update(energy)
            host = hardware_info()
            benchmark["resources"] = process_resources()
            benchmark["energy_wh_per_1000_inferences"] = (energy["energy_wh"] * 1000 / benchmark["inference_count"]) if energy["available"] else None
            benchmark["accuracy_per_wh"] = (benchmark["accuracy"] / energy["energy_wh"]) if energy["available"] else None
            benchmark["correct_predictions_per_wh"] = (benchmark["accuracy"] * benchmark["inference_count"] / energy["energy_wh"]) if energy["available"] else None
            config = {"train_examples": train_limit, "test_examples": test_limit, "epochs": epochs, "seed": 42}
            experiment_id = save_experiment(selected, benchmark, host, config)
            st.session_state.update(last_model=model, last_test_inputs=x_test, last_test_labels=y_test,
                                   last_result={"model": selected, "train_seconds": train_seconds,
                                                "experiment_id": experiment_id, **benchmark},
                                   last_model_kind="torch" if selected in ("MLP", "CNN") else "sklearn",
                                   last_model_artifact=None, last_model_path=None, last_dataset_name="MNIST", last_model_config=config)
            st.session_state.pop("optimized_result", None)
            st.session_state.pop("pruned_result", None)
            st.session_state.pop("onnx_result", None)
            st.session_state.pop("onnx_int8", None)
            st.session_state.pop("uploaded_onnx_optimized", None)
            st.session_state.pop("batch_results", None)
            st.session_state.pop("thread_results", None)
            progress.progress(100, text="Analysis complete")
            st.success("Analysis saved to experiment history.")
        except Exception as exc:
            st.error(f"Analysis could not be completed: {exc}")
            st.info("MNIST downloads on first use. Check the connection, then try again.")
    result = st.session_state.get("last_result")
    if result:
        st.markdown("### Latest result")
        _show_result_metrics(result)
        st.caption(f"Training time: {result['train_seconds']:.2f}s · Experiment #{result['experiment_id']}")
        if result.get("warning"):
            st.warning(result["warning"])
        _show_advanced(result)
        with st.expander("Energy measurement methodology"):
            st.write("The app warms up the model and repeats the same inference workload. CodeCarbon estimates energy/carbon for the local host; short workloads are flagged because the sampling interval can dominate.")


def _show_result_metrics(result: dict) -> None:
    energy = result.get("energy_wh_per_1000_inferences")
    carbon = result.get("co2_kg")
    cols = st.columns(4)
    with cols[0]:
        metric_card("Model accuracy", f"{result.get('accuracy', 0):.1%}", "Correct labeled predictions divided by test predictions.")
    with cols[1]:
        metric_card("Energy for 1,000 predictions", f"{energy:.5g} Wh" if energy is not None else "Unavailable", "Estimated electricity for 1,000 predictions. Lower is better.")
    with cols[2]:
        metric_card("Average prediction time", f"{result.get('mean_latency_ms', 0):.3f} ms", "Average time per prediction on this host.")
    with cols[3]:
        metric_card("Estimated carbon", f"{carbon * 1000:.5g} g CO₂" if carbon is not None else "Unavailable", "An estimate from the energy workload, not a lab measurement.")


def energy_monitoring() -> None:
    page_header("Energy Monitoring", "Review estimated electricity, carbon, and host measurements from saved runs.", "ANALYZE")
    records = _same_host_records(list_experiments())
    valid = [row for row in records if row["result"].get("energy_wh_per_1000_inferences") is not None]
    if not valid:
        empty_state("No valid energy readings yet", "Run an analysis long enough for CodeCarbon to estimate energy. Unsupported readings remain unavailable.")
    else:
        frame = pd.DataFrame([{"Experiment": f"#{row['id']} · {row['model_name']}",
                               "Energy (Wh / 1,000 predictions)": row["result"]["energy_wh_per_1000_inferences"],
                               "Estimated CO₂ (g)": row["result"].get("co2_kg") * 1000 if row["result"].get("co2_kg") is not None else None,
                               "Accuracy": row["result"].get("accuracy")} for row in reversed(valid)])
        st.plotly_chart(styled_chart(px.bar(frame, x="Experiment", y="Energy (Wh / 1,000 predictions)",
                                             color="Experiment", title="Estimated energy by saved run")), use_container_width=True)
        st.caption("Only experiments with a valid energy estimate are plotted. Runs shown here share the latest host and dataset.")
        st.dataframe(frame, use_container_width=True, hide_index=True)
    with st.expander("Technical measurements"):
        st.json(hardware_info())
        latest = _latest(records)
        if latest:
            st.json(latest["result"].get("resources", {}))


def batch_experiments() -> None:
    page_header("Batch and CPU Thread Experiments", "See how grouping predictions or changing CPU threads affects performance and estimated energy.", "ANALYZE")
    model = st.session_state.get("last_model")
    inputs = st.session_state.get("last_test_inputs")
    labels = st.session_state.get("last_test_labels")
    if model is None or inputs is None:
        empty_state("Run a model analysis first", "Batch and thread experiments reuse that model and its labeled test examples.")
        return
    model_kind = st.session_state.get("last_model_kind", "torch")
    st.info("Sweep results use the most recent model and identical labeled test examples. Other background activity can affect measurements.")
    with st.expander("Batch-size experiment", expanded=True):
        choices = [size for size in (1, 8, 16, 32, 64) if size <= len(inputs)]
        batches = st.multiselect("Images processed together", choices, default=choices[:3])
        if st.button("Run batch experiment", key="run_batch", type="primary") and batches:
            results = []
            for batch_size in batches:
                benchmark, energy = measure_with_codecarbon(
                    lambda size=batch_size: benchmark_in_batches(model, inputs, labels, size, kind=model_kind))
                benchmark.update(energy)
                benchmark["energy_wh_per_1000_inferences"] = (energy["energy_wh"] * 1000 / benchmark["inference_count"]) if energy["available"] else None
                save_experiment(f"{st.session_state.last_result['model']} · batch {batch_size}", benchmark,
                                hardware_info(), {**st.session_state.get("last_model_config", {}), "batch_size": batch_size},
                                dataset=st.session_state.get("last_dataset_name", "MNIST"))
                results.append(benchmark)
            st.session_state.batch_results = results
        if st.session_state.get("batch_results"):
            st.dataframe(st.session_state.batch_results, use_container_width=True, hide_index=True)
    if model_kind != "torch":
        st.caption("CPU thread-count sweeps currently apply only to PyTorch models.")
    else:
        with st.expander("CPU thread experiment"):
            max_threads = hardware_info().get("logical_cpu_count") or 1
            thread_options = [value for value in (1, 2, 4, 8) if value <= max_threads]
            threads = st.multiselect("Threads to compare", thread_options, default=thread_options[:3])
            if st.button("Run thread experiment", key="run_threads") and threads:
                results = thread_count_sweep(model, inputs, labels, threads)
                for item in results:
                    save_experiment(f"{st.session_state.last_result['model']} · {item['thread_count']} threads",
                                    item, hardware_info(), {**st.session_state.get("last_model_config", {}), "threads": item["thread_count"]},
                                    dataset=st.session_state.get("last_dataset_name", "MNIST"))
                st.session_state.thread_results = results
            if st.session_state.get("thread_results"):
                st.dataframe(st.session_state.thread_results, use_container_width=True, hide_index=True)


def _optimization_candidates(model_kind: str) -> list[dict]:
    """Return measured optimization results for the current analysis session."""
    candidates = []
    if model_kind == "onnx":
        saved = st.session_state.get("uploaded_onnx_optimized") or {}
        graph = saved.get("graph")
        if graph and graph.get("result"):
            candidates.append({"key": "uploaded_graph", "name": "ONNX Runtime graph optimization",
                               "result": graph["result"], "artifact": graph.get("artifact"),
                               "artifact_size_is_optimized": True})
        int8 = saved.get("int8")
        if int8 and int8.get("result"):
            candidates.append({"key": "uploaded_int8", "name": "ONNX dynamic INT8", "result": int8["result"],
                               "artifact": int8.get("artifact"), "artifact_size_is_optimized": True})
        return candidates

    optimized = st.session_state.get("optimized_result")
    if optimized:
        candidates.append({"key": "dynamic_int8", "name": "PyTorch dynamic INT8", "result": optimized,
                           "artifact": optimized.get("artifact"), "artifact_size_is_optimized": True})
    onnx_graph = st.session_state.get("onnx_result")
    if onnx_graph:
        candidates.append({"key": "onnx_graph", "name": "ONNX Runtime graph optimization",
                           "result": onnx_graph.get("result", {}), "artifact": onnx_graph.get("artifact"),
                           "artifact_size_is_optimized": False})
    onnx_int8 = st.session_state.get("onnx_int8")
    if onnx_int8:
        candidates.append({"key": "onnx_int8", "name": "ONNX dynamic INT8",
                           "result": onnx_int8.get("result", {}), "artifact": onnx_int8.get("artifact"),
                           "artifact_size_is_optimized": True})
    pruned = st.session_state.get("pruned_result")
    if pruned:
        candidates.append({"key": "pruned", "name": "Structured pruning", "result": pruned.get("result", {}),
                           "artifact": pruned.get("artifact"), "artifact_size_is_optimized": True})
    return candidates


def _valid_positive_number(value) -> bool:
    return isinstance(value, (int, float, np.number)) and np.isfinite(value) and value > 0


def _change_label(original: float | None, optimized: float | None, lower_is_better: bool = True) -> str:
    if not (_valid_positive_number(original) and _valid_positive_number(optimized)):
        return "Unavailable"
    savings = (original - optimized) / original * 100 if lower_is_better else (optimized - original) / original * 100
    if abs(savings) < 0.05:
        return "No material change"
    return f"{abs(savings):.1f}% {'lower' if savings > 0 else 'higher'}"


def _render_optimization_comparison(baseline: dict, candidate: dict, model_size_bytes_value: int | None) -> dict:
    """Render a compact comparison using only measured or serialized backend values."""
    result = candidate["result"]
    base_energy = baseline.get("energy_wh_per_1000_inferences") if baseline.get("available") else None
    optimized_energy = result.get("energy_wh_per_1000_inferences") if result.get("available") else None
    base_size = baseline.get("model_size_bytes") or model_size_bytes_value
    optimized_size = result.get("optimized_size_bytes")
    if not _valid_positive_number(optimized_size) and candidate.get("artifact_size_is_optimized"):
        artifact = candidate.get("artifact")
        optimized_size = len(artifact) if isinstance(artifact, (bytes, bytearray)) else None
    st.markdown("#### Headline changes")
    first, second = st.columns(2)
    with first:
        st.metric("Model size reduction", _change_label(base_size, optimized_size))
    with second:
        st.metric("Energy consumption change", _change_label(base_energy, optimized_energy))

    st.markdown("#### Model size")
    if _valid_positive_number(base_size) and _valid_positive_number(optimized_size):
        def size_text(value):
            return f"{value / 1_000_000:.4f} MB" if value < 1_000_000 else f"{value / 1_000_000:.2f} MB"
        sizes = pd.DataFrame({"Model": ["Original", "Optimized"],
                              "Size (MB)": [base_size / 1_000_000, optimized_size / 1_000_000],
                              "Size label": [size_text(base_size), size_text(optimized_size)]})
        figure = px.bar(sizes, x="Size (MB)", y="Model", orientation="h", color="Model", text="Size label",
                        color_discrete_map={"Original": "#173F35", "Optimized": "#A8C8A0"},
                        hover_data={"Size label": False, "Size (MB)": ":.4f"})
        figure.update_traces(textposition="outside", cliponaxis=False)
        figure.update_layout(height=190, showlegend=False, margin={"l": 4, "r": 70, "t": 4, "b": 4,
                             "pad": 0}, xaxis_title="File size (MB)", yaxis_title=None,
                             paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(figure, use_container_width=True, config={"displayModeBar": False})
    else:
        st.caption("Model size comparison is unavailable for this optimization result.")

    base_accuracy = baseline.get("accuracy")
    optimized_accuracy = result.get("accuracy")
    st.markdown("#### Accuracy")
    if isinstance(base_accuracy, (int, float)) and isinstance(optimized_accuracy, (int, float)):
        accuracy_delta = (optimized_accuracy - base_accuracy) * 100
        st.write(f"Original **{base_accuracy:.1%}**  ·  Optimized **{optimized_accuracy:.1%}**  ·  Change **{accuracy_delta:+.2f} percentage points**")
    else:
        st.caption("Accuracy comparison is unavailable because one run has no valid labeled result.")

    st.markdown("#### Energy per 1,000 predictions")
    energy_comparable = _valid_positive_number(base_energy) and _valid_positive_number(optimized_energy)
    if energy_comparable:
        energies = pd.DataFrame({"Model": ["Original", "Optimized"],
                                 "Energy (Wh / 1,000 predictions)": [base_energy, optimized_energy]})
        energy_figure = px.bar(energies, x="Model", y="Energy (Wh / 1,000 predictions)", color="Model",
                               color_discrete_map={"Original": "#173F35", "Optimized": "#A8C8A0"},
                               text_auto=".3g")
        energy_figure.update_layout(height=210, showlegend=False,
            margin={"l": 4, "r": 12, "t": 4, "b": 4}, xaxis_title=None,
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        energy_figure.update_yaxes(title="Wh / 1,000", rangemode="tozero")
        st.plotly_chart(styled_chart(energy_figure), use_container_width=True,
                        config={"displayModeBar": False})
    else:
        st.caption("Energy comparison is unavailable because one or both runs have no valid energy estimate.")

    if not energy_comparable:
        verdict = "No energy-saving conclusion is available from these runs because a valid estimate is missing."
    else:
        saved_pct = (base_energy - optimized_energy) / base_energy * 100
        acc_change = ((optimized_accuracy - base_accuracy) * 100) if isinstance(base_accuracy, (int, float)) and isinstance(optimized_accuracy, (int, float)) else None
        if saved_pct > 0 and (acc_change is None or acc_change >= 0):
            verdict = f"The optimized model used {saved_pct:.1f}% less estimated energy and maintained or improved accuracy on this test set."
        elif saved_pct > 0:
            verdict = f"The optimized model used {saved_pct:.1f}% less estimated energy, while accuracy changed by {acc_change:+.2f} percentage points. Check that the lower accuracy still meets your needs."
        elif saved_pct < 0:
            verdict = f"The optimized model used {abs(saved_pct):.1f}% more estimated energy on this workload. It may not be a better choice for this use."
        else:
            verdict = "The measured energy was effectively unchanged for this workload."
    warning = result.get("warning") or baseline.get("warning")
    if warning:
        verdict += f" Measurement note: {warning}"
    st.markdown("#### Verdict")
    st.write(verdict)
    return {"baseline_size": base_size, "optimized_size": optimized_size,
            "baseline_energy": base_energy, "optimized_energy": optimized_energy}


def optimization() -> None:
    page_header("Optimization", "Compare an optimized copy with its original using measured size, accuracy, and energy.", "OPTIMIZE")
    model = st.session_state.get("last_model")
    inputs = st.session_state.get("last_test_inputs")
    labels = st.session_state.get("last_test_labels")
    baseline = st.session_state.get("last_result")
    if st.session_state.get("last_model_kind") == "sklearn":
        st.info("The selected scikit-learn estimator supports analysis and comparison. The current optimization options apply to compatible PyTorch and ONNX models.")
        return
    if st.session_state.get("last_model_kind") == "onnx" and model is not None and inputs is not None and labels is not None:
        stored_path = st.session_state.get("last_model_path")
        model_artifact = Path(stored_path).read_bytes() if stored_path and Path(stored_path).is_file() else st.session_state.last_model_artifact
        int8_supported = supports_onnx_dynamic_int8(model_artifact)
        st.info("This uploaded ONNX model supports ONNX Runtime graph optimization. " +
                ("Its Gemm/MatMul operators also support a dynamic INT8 attempt." if int8_supported else
                 "Dynamic INT8 is unavailable because the graph has no supported Gemm/MatMul operators."))
        level = st.session_state.get("uploaded_onnx_level", "all")
        if st.button("Optimize and measure ONNX copy", type="primary", key="uploaded_onnx_optimize"):
            try:
                interpretation = st.session_state.get("last_model_config", {}).get("output_interpretation", "Class scores (argmax)")
                with tempfile.TemporaryDirectory(prefix="green-ai-upload-onnx-") as folder:
                    source = Path(folder) / "uploaded.onnx"
                    graph_path = Path(folder) / "optimized.onnx"
                    int8_path = Path(folder) / "optimized-int8.onnx"
                    source.write_bytes(model_artifact)
                    optimized_runtime, graph_opt_energy = measure_with_codecarbon(lambda: open_onnx(source, graph_path, level, interpretation))
                    upload_batch_size = st.session_state.get("last_model_config", {}).get("batch_size")
                    graph_result, graph_energy = measure_with_codecarbon(lambda: benchmark_model(optimized_runtime, inputs, labels, "onnx", batch_size=upload_batch_size))
                    graph_result.update(graph_energy)
                    graph_result["energy_wh_per_1000_inferences"] = graph_energy["energy_wh"] * 1000 / graph_result["inference_count"] if graph_energy["available"] else None
                    graph_result["original_size_bytes"] = len(model_artifact)
                    graph_result["optimized_size_bytes"] = graph_path.stat().st_size if graph_path.exists() else None
                    graph_result["optimization_energy_wh"] = graph_opt_energy.get("energy_wh")
                    graph_artifact = graph_path.read_bytes() if graph_path.exists() else model_artifact
                    int8_data, int8_result, int8_error = None, None, None
                    if int8_supported:
                        try:
                            _, int8_opt_energy = measure_with_codecarbon(lambda: onnx_dynamic_int8(source, int8_path))
                            int8_runtime = open_onnx(int8_path, interpretation=interpretation)
                            int8_result, int8_energy = measure_with_codecarbon(lambda: benchmark_model(int8_runtime, inputs, labels, "onnx", batch_size=upload_batch_size))
                            int8_result.update(int8_energy)
                            int8_result["energy_wh_per_1000_inferences"] = int8_energy["energy_wh"] * 1000 / int8_result["inference_count"] if int8_energy["available"] else None
                            int8_result["original_size_bytes"] = len(model_artifact)
                            int8_result["optimized_size_bytes"] = int8_path.stat().st_size
                            int8_result["optimization_energy_wh"] = int8_opt_energy.get("energy_wh")
                            int8_data = int8_path.read_bytes()
                        except Exception as exc:
                            int8_error = str(exc)
                    else:
                        int8_error = "No compatible Gemm or MatMul operations were found in this graph."
                base_name = baseline["model"]
                config = st.session_state.get("last_model_config", {})
                graph_id = save_experiment(f"{base_name} · ONNX graph optimized", graph_result, hardware_info(),
                    {**config, "optimization": "onnx_graph", "base_model": base_name, "graph_level": level}, dataset=st.session_state.get("last_dataset_name", "Uploaded dataset"))
                if int8_data is not None and int8_result is not None:
                    save_experiment(f"{base_name} · ONNX dynamic INT8", int8_result, hardware_info(),
                        {**config, "optimization": "onnx_dynamic_int8", "base_model": base_name}, dataset=st.session_state.get("last_dataset_name", "Uploaded dataset"))
                st.session_state.uploaded_onnx_optimized = {"graph": {"result": graph_result, "artifact": graph_artifact, "id": graph_id},
                    "int8": {"result": int8_result, "artifact": int8_data} if int8_data else None, "int8_error": int8_error,
                    "model_digest": hashlib.sha256(model_artifact).hexdigest(),
                    "dataset_name": st.session_state.get("last_dataset_name")}
                st.success(f"ONNX optimization measurements saved to experiment history (#{graph_id}).")
            except Exception as exc:
                st.error(f"ONNX optimization failed: {exc}")
        optimized_upload = st.session_state.get("uploaded_onnx_optimized")
        current_artifact_path = st.session_state.get("last_model_path")
        current_artifact = Path(current_artifact_path).read_bytes() if current_artifact_path and Path(current_artifact_path).is_file() else st.session_state.last_model_artifact
        if optimized_upload and (optimized_upload.get("model_digest") != hashlib.sha256(current_artifact).hexdigest()
                                 or optimized_upload.get("dataset_name") != st.session_state.get("last_dataset_name")):
            optimized_upload = None
        if optimized_upload:
            candidates = _optimization_candidates("onnx")
            selected = candidates[0]
            if len(candidates) > 1:
                selected_key = st.selectbox("Optimization result", [item["key"] for item in candidates],
                    format_func=lambda key: next(item["name"] for item in candidates if item["key"] == key), key="uploaded_optimization_choice")
                selected = next(item for item in candidates if item["key"] == selected_key)
            st.caption(f"Comparing the original upload with **{selected['name']}**")
            _render_optimization_comparison(baseline, selected, len(model_artifact))
            with st.expander("Technical details"):
                st.selectbox("ONNX Runtime graph optimization level", ["disabled", "basic", "extended", "all"], index=3, key="uploaded_onnx_level")
                st.write("INT8 uses reduced-precision weights where this ONNX graph has compatible operators. It may change accuracy and is only offered when the graph supports it.")
                st.write(f"Benchmark configuration: batch size {st.session_state.get('last_model_config', {}).get('batch_size', 'default')}; dataset {st.session_state.get('last_dataset_name', 'Uploaded dataset')}; labeled examples {len(labels)}.")
                for item in candidates:
                    if item["artifact"]:
                        fname = "green_ai_optimized_int8.onnx" if item["key"] == "uploaded_int8" else "green_ai_optimized.onnx"
                        st.download_button(f"Download {item['name']} model", item["artifact"], fname, key=f"download_{item['key']}")
                if optimized_upload.get("int8_error"):
                    st.caption(f"Dynamic INT8 unavailable: {optimized_upload['int8_error']}")
                st.json(st.session_state.get("last_model_config", {}))
        else:
            with st.expander("Technical details"):
                st.selectbox("ONNX Runtime graph optimization level", ["disabled", "basic", "extended", "all"], index=3, key="uploaded_onnx_level")
                st.write("Graph optimization rewrites compatible ONNX operations while keeping the model in ONNX format. INT8 is available only for compatible operators.")
                st.json(st.session_state.get("last_model_config", {}))
        return
    if model is None or inputs is None or labels is None:
        empty_state("Analyze a model first", "Optimization uses the model and test examples from the latest analysis.")
        return
    st.caption("The original model stays unchanged. Results below use saved measurements from this test set.")
    if st.button("Measure dynamic INT8 copy", type="primary", key="quantize"):
        try:
            optimized, optimization_energy = measure_with_codecarbon(lambda: dynamic_int8_quantize(model))
            result, energy = measure_with_codecarbon(lambda: benchmark_model(optimized, inputs, labels, "torch"))
            result.update(energy)
            result["energy_wh_per_1000_inferences"] = (energy["energy_wh"] * 1000 / result["inference_count"]) if energy["available"] else None
            result["optimization_energy_wh"] = optimization_energy.get("energy_wh")
            result["original_size_bytes"] = model_size_bytes(model)
            result["optimized_size_bytes"] = model_size_bytes(optimized)
            st.session_state.optimized_result = {**result, "artifact": serialize_model(optimized)}
            save_experiment(f"{baseline['model']} · dynamic INT8", result, hardware_info(),
                            {"optimization": "dynamic_int8", "base_model": baseline["model"], "test_examples": len(labels)})
            st.success("The INT8 copy was measured and saved separately.")
        except Exception as exc:
            st.error(f"Dynamic INT8 could not be completed: {exc}")
    candidates = _optimization_candidates(st.session_state.get("last_model_kind", "torch"))
    if candidates:
        selected = candidates[-1]
        if len(candidates) > 1:
            selected_key = st.selectbox("Optimization result", [item["key"] for item in candidates],
                format_func=lambda key: next(item["name"] for item in candidates if item["key"] == key), key="optimization_choice")
            selected = next(item for item in candidates if item["key"] == selected_key)
        st.caption(f"Comparing the original model with **{selected['name']}**")
        _render_optimization_comparison(baseline, selected, model_size_bytes(model))
        if selected.get("artifact"):
            extension = ".onnx" if selected["key"].startswith("onnx") else ".pt"
            st.download_button(f"Download {selected['name']} model", selected["artifact"], f"green_ai_optimized{extension}", key="download_selected_optimization")
    else:
        st.info("Measure an optimized copy to see its comparison here. Measurements appear only after a successful benchmark.")

    with st.expander("Technical details and other optimization methods"):
        st.write("Dynamic INT8 reduces eligible weights to 8-bit integers. Support depends on the model architecture and operators; accuracy is measured again on the same labeled test data.")
        st.write(f"Benchmark configuration: batch size {st.session_state.get('last_model_config', {}).get('batch_size', 'default')}; dataset {st.session_state.get('last_dataset_name', 'MNIST')}; labeled examples {len(labels)}.")
        if st.session_state.get("last_model_kind") == "torch":
            st.caption("ONNX export and structured pruning are also available for compatible PyTorch models below.")
    with st.expander("ONNX Runtime optimization"):
        level = st.selectbox("Graph optimization level", ["disabled", "basic", "extended", "all"], index=3)
        if st.button("Export and compare ONNX", key="onnx"):
            try:
                with tempfile.TemporaryDirectory(prefix="green-ai-onnx-") as folder:
                    source = Path(folder) / "model.onnx"
                    graph_copy = Path(folder) / "model.optimized.onnx"
                    int8 = Path(folder) / "model.int8.onnx"
                    export_onnx(model, torch.as_tensor(inputs[:1], dtype=torch.float32), source)
                    runtime = open_onnx(source, graph_copy, level)
                    ort_result, ort_energy = measure_with_codecarbon(lambda: benchmark_model(runtime, inputs, labels, "onnx"))
                    ort_result.update(ort_energy)
                    ort_result["energy_wh_per_1000_inferences"] = (ort_energy["energy_wh"] * 1000 / ort_result["inference_count"]) if ort_energy["available"] else None
                    onnx_artifact = graph_copy.read_bytes() if graph_copy.exists() else source.read_bytes()
                    ort_result["original_size_bytes"] = source.stat().st_size
                    ort_result["optimized_size_bytes"] = graph_copy.stat().st_size if graph_copy.exists() else None
                    int8_result = None
                    int8_artifact = None
                    try:
                        onnx_dynamic_int8(source, int8)
                        quant_model = open_onnx(int8)
                        int8_result, int8_energy = measure_with_codecarbon(lambda: benchmark_model(quant_model, inputs, labels, "onnx"))
                        int8_result.update(int8_energy)
                        int8_result["energy_wh_per_1000_inferences"] = (int8_energy["energy_wh"] * 1000 / int8_result["inference_count"]) if int8_energy["available"] else None
                        int8_artifact = int8.read_bytes()
                        int8_result["original_size_bytes"] = source.stat().st_size
                        int8_result["optimized_size_bytes"] = len(int8_artifact)
                    except Exception as exc:
                        st.caption(f"Optional ONNX INT8 unavailable: {exc}")
                st.session_state.onnx_result = {"result": ort_result, "artifact": onnx_artifact}
                save_experiment(f"{baseline['model']} · ONNX Runtime", ort_result, hardware_info(),
                                {"optimization": "onnx_graph", "base_model": baseline["model"], "graph_level": level})
                if int8_result is not None and int8_artifact is not None:
                    st.session_state.onnx_int8 = {"result": int8_result, "artifact": int8_artifact}
                    save_experiment(f"{baseline['model']} · ONNX INT8", int8_result, hardware_info(),
                                    {"optimization": "onnx_dynamic_int8", "base_model": baseline["model"], "graph_level": level})
                st.success("ONNX comparisons are ready. Energy remains unavailable if the tracker could not measure it.")
            except Exception as exc:
                st.error(f"ONNX export or execution failed: {exc}")
        ort = st.session_state.get("onnx_result")
        if ort:
            st.write(f"ONNX Runtime: {ort['result']['accuracy']:.1%} accuracy · {ort['result']['mean_latency_ms']:.3f} ms/prediction · {ort['result'].get('energy_wh_per_1000_inferences') if ort['result'].get('available') else 'energy unavailable'} Wh/1,000")
            st.download_button("Download ONNX model", ort["artifact"], "green_ai_model.onnx")
        ort_int8 = st.session_state.get("onnx_int8")
        if ort_int8:
            st.write(f"ONNX INT8: {ort_int8['result']['accuracy']:.1%} accuracy · {ort_int8['result']['mean_latency_ms']:.3f} ms/prediction")
            st.download_button("Download ONNX INT8 model", ort_int8["artifact"], "green_ai_model_int8.onnx")

    with st.expander("Structured pruning"):
        amount = st.slider("Channels to prune", .05, .50, .20, .05)
        if st.button("Measure a pruned copy", key="prune"):
            try:
                pruned = structured_prune_copy(model, amount)
                result, energy = measure_with_codecarbon(lambda: benchmark_model(pruned, inputs, labels, "torch"))
                result.update(energy)
                result["energy_wh_per_1000_inferences"] = (energy["energy_wh"] * 1000 / result["inference_count"]) if energy["available"] else None
                pruned_artifact = serialize_model(pruned)
                result["original_size_bytes"] = model_size_bytes(model)
                result["optimized_size_bytes"] = len(pruned_artifact)
                st.session_state.pruned_result = {"result": result, "artifact": pruned_artifact}
                save_experiment(f"{baseline['model']} · structured pruning", result, hardware_info(),
                                {"optimization": "structured_pruning", "base_model": baseline["model"], "amount": amount})
            except Exception as exc:
                st.error(f"Pruning could not be completed: {exc}")
        pruned_result = st.session_state.get("pruned_result")
        if pruned_result:
            st.write(f"Pruned copy: {pruned_result['result']['accuracy']:.1%} accuracy · {pruned_result['result']['mean_latency_ms']:.3f} ms/prediction")
            st.caption("Structured pruning keeps dense tensors; lower size or energy is not assumed.")
            st.download_button("Download pruned copy", pruned_result["artifact"], "green_ai_pruned.pt")


def model_comparison() -> None:
    page_header("Model Comparison", "Compare saved runs that use the same dataset and recorded host.", "OPTIMIZE")
    records = _same_host_records(list_experiments())
    if len(records) < 2:
        empty_state("More comparable runs needed", "Run at least two analyses on this host before comparing models.")
        return
    frame = pd.DataFrame([{"Experiment": f"#{row['id']} · {row['model_name']}",
                           "Accuracy": row["result"].get("accuracy"),
                           "Average prediction time (ms)": row["result"].get("mean_latency_ms"),
                           "Energy / 1,000 (Wh)": row["result"].get("energy_wh_per_1000_inferences"),
                           "Estimated carbon (g)": row["result"].get("co2_kg") * 1000 if row["result"].get("co2_kg") is not None else None,
                           "Host": row["hardware"].get("processor")} for row in records])
    st.dataframe(frame, use_container_width=True, hide_index=True)
    st.caption("Unavailable energy values remain blank. Short workload warnings are shown in each experiment's details.")


def pareto_page() -> None:
    page_header("Best Balance Between Accuracy and Energy", "Find runs that balance prediction quality with estimated electricity use.", "OPTIMIZE")
    records = _same_host_records(list_experiments())
    frontier = pareto_frontier(records, dataset=records[0]["dataset"] if records else "MNIST")
    if len(records) < 2 or len(frontier) < 2:
        empty_state("More comparable measurements needed", "Run at least two same-dataset experiments with valid energy estimates to see a useful frontier.")
        return
    frame = pd.DataFrame([{"Model": row["model_name"], "Accuracy": row["result"]["accuracy"],
                           "Energy for 1,000 predictions (Wh)": row["result"]["energy_wh_per_1000_inferences"],
                           "Experiment": row["id"]} for row in records if row in frontier])
    fig = px.scatter(frame, x="Energy for 1,000 predictions (Wh)", y="Accuracy", color="Model",
                     hover_data=["Experiment"], title="Accuracy and estimated energy on this host")
    fig.update_traces(marker={"size": 14, "line": {"width": 1, "color": "white"}})
    st.plotly_chart(styled_chart(fig), use_container_width=True)
    st.caption("Only non-dominated runs are shown: no other plotted run has both equal-or-higher accuracy and equal-or-lower energy.")


def break_even_page() -> None:
    page_header("Break-even Analysis", "Estimate how many predictions it takes to recover the energy spent optimizing a model.", "OPTIMIZE")
    records = _same_host_records(list_experiments())
    candidates = [row for row in records if row.get("config", {}).get("optimization") in ("dynamic_int8", "onnx_dynamic_int8")]
    if not candidates:
        empty_state("No measured optimization yet", "Run a baseline analysis, then measure its dynamic INT8 copy in Optimization.")
        return
    for optimized in candidates:
        config, result = optimized["config"], optimized["result"]
        baseline_name = config.get("base_model")
        original = next((row for row in records if row["model_name"] == baseline_name and row["id"] < optimized["id"]), None)
        if not original:
            continue
        base_energy = original["result"].get("energy_wh_per_1000_inferences")
        opt_energy = result.get("energy_wh_per_1000_inferences")
        volume = break_even_inferences(result.get("optimization_energy_wh"), base_energy / 1000 if base_energy is not None else None,
                                       opt_energy / 1000 if opt_energy is not None else None)
        st.markdown(f"### {optimized['model_name']}")
        if volume is None:
            st.warning("Break-even is unavailable: a required energy measurement is missing or the optimized model did not save energy.")
        else:
            recommendation_card(f"At the measured savings rate, about {volume:,} future predictions recover the energy used for optimization.")


def recommendations_page() -> None:
    page_header("Recommendations", "Find the lowest-energy model that meets your accuracy target on this host.", "INSIGHTS")
    records = _same_host_records(list_experiments())
    target = st.slider("Required accuracy", .50, 1.0, .90, .01)
    recommendations = recommend_models(records, target)
    if not recommendations:
        empty_state("No ranked runs yet", "Run analyses with valid energy readings to receive an energy-aware recommendation.")
        return
    top = recommendations[0]
    if top["meets_accuracy"]:
        recommendation_card(f"{top['model']} is the lowest-energy saved run that meets your {target:.0%} accuracy target, at {top['energy_wh_per_1000']:.5g} Wh per 1,000 predictions.")
    else:
        recommendation_card(f"No saved run meets {target:.0%}. {top['model']} has the highest accuracy among the available energy-measured options ({top['accuracy']:.1%}).")
    st.dataframe(recommendations, use_container_width=True, hide_index=True)


def advisor_page() -> None:
    page_header("AI Green Advisor", "Get straightforward guidance based only on your saved measurements.", "INSIGHTS")
    result = st.session_state.get("last_result")
    if not result:
        latest = _latest(list_experiments())
        result = latest["result"] if latest else None
    if not result:
        empty_state("Run an experiment to get advice", "The advisor does not invent model or energy values.")
        return
    target = st.slider("Required accuracy", .50, 1.0, .90, .01, key="advisor_target")
    for item in advise(result, target):
        recommendation_card(item, "What this result suggests")
        st.write("")
    st.caption("Advice is rule-based and runs locally; it does not call an external AI service.")


def history_page() -> None:
    page_header("Experiment History", "Review and export saved measurements. Each row records the host and experiment settings.", "INSIGHTS")
    records = list_experiments()
    if not records:
        empty_state("Your history is empty", "Completed analyses and optimization runs will appear here.")
        return
    st.dataframe(_history_frame(records), use_container_width=True, hide_index=True)
    col1, col2 = st.columns(2)
    col1.download_button("Download CSV", export_csv(records), "green_ai_experiments.csv", "text/csv", use_container_width=True)
    col2.download_button("Download JSON", export_json(records), "green_ai_experiments.json", "application/json", use_container_width=True)
    with st.expander("Technical measurements"):
        selected = st.selectbox("Experiment", [row["id"] for row in records], format_func=lambda value: f"#{value} · {next(row['model_name'] for row in records if row['id']==value)}")
        st.json(next(row for row in records if row["id"] == selected))


def reports_page() -> None:
    page_header("Reports", "Create a PDF summary from a saved experiment, including its real measurements and limitations.", "INSIGHTS")
    records = list_experiments()
    if not records:
        empty_state("No reports to generate", "Run an experiment first; reports only use saved results.")
        return
    selected_id = st.selectbox("Choose an experiment", [row["id"] for row in records],
                               format_func=lambda value: f"#{value} · {next(row['model_name'] for row in records if row['id']==value)}")
    selected = next(row for row in records if row["id"] == selected_id)
    st.write(f"Report preview · {selected['model_name']} · {selected['dataset']} · accuracy {selected['result'].get('accuracy', 0):.1%}")
    st.download_button("Download PDF report", generate_pdf_report(selected),
                       f"green_ai_experiment_{selected_id}.pdf", "application/pdf", type="primary")


def _history_frame(records: list[dict]) -> pd.DataFrame:
    return pd.DataFrame([{"ID": row["id"], "Date": row["created_at"], "Model": row["model_name"],
                          "Dataset": row["dataset"], "Accuracy": row["result"].get("accuracy"),
                          "Average prediction time (ms)": row["result"].get("mean_latency_ms"),
                          "Energy / 1,000 (Wh)": row["result"].get("energy_wh_per_1000_inferences"),
                          "Estimated carbon (g)": row["result"].get("co2_kg") * 1000 if row["result"].get("co2_kg") is not None else None}
                         for row in records])


VIEWS = {"Dashboard": dashboard, "Model Library": model_library, "Upload Model": upload_model,
         "Model Analysis": model_analysis, "Energy Monitoring": energy_monitoring,
         "Batch Experiments": batch_experiments, "Optimization": optimization,
         "Model Comparison": model_comparison, "Pareto Frontier": pareto_page,
         "Break-even Analysis": break_even_page, "Recommendations": recommendations_page,
         "AI Green Advisor": advisor_page, "Experiment History": history_page, "Reports": reports_page}
