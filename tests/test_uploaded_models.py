import io

import numpy as np
import pytest
import torch

from core.benchmark import benchmark_model
from core.models import MLP
from core.uploaded_models import (
    UploadedONNXClassifier,
    inspect_onnx_bytes,
    load_supported_torch_checkpoint,
    load_test_data,
    prepare_inputs,
    save_uploaded_model,
    supports_onnx_dynamic_int8,
    validate_onnx_input_shape,
    validate_prediction,
)


def tiny_onnx_model():
    pytest.importorskip("onnx")
    from onnx import TensorProto, helper

    input_info = helper.make_tensor_value_info("features", TensorProto.FLOAT, [None, 2])
    output_info = helper.make_tensor_value_info("scores", TensorProto.FLOAT, [None, 2])
    node = helper.make_node("Identity", ["features"], ["scores"])
    graph = helper.make_graph([node], "uploaded-test", [input_info], [output_info])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 9
    return model.SerializeToString()


def test_valid_onnx_upload_validates_and_benchmarks(tmp_path):
    model_path = save_uploaded_model(tiny_onnx_model(), "uploaded.onnx", tmp_path)
    session = inspect_onnx_bytes(model_path.read_bytes())
    model = UploadedONNXClassifier(session)
    x = np.array([[0, 1], [1, 0]], dtype=np.float32)
    y = np.array([1, 0])
    assert validate_prediction(model, x) == (1,)
    result = benchmark_model(model, x, y, "onnx", repeats=1)
    assert result["accuracy"] == 1.0
    assert result["examples"] == 2


def test_invalid_model_file_is_rejected():
    with pytest.raises(ValueError, match="valid, runnable ONNX"):
        inspect_onnx_bytes(b"not an onnx model")


def test_dynamic_int8_support_is_inferred_from_graph_operators():
    pytest.importorskip("onnx")
    from onnx import TensorProto, helper

    input_info = helper.make_tensor_value_info("x", TensorProto.FLOAT, [None, 2])
    output_info = helper.make_tensor_value_info("y", TensorProto.FLOAT, [None, 2])
    graph = helper.make_graph([helper.make_node("Gemm", ["x", "w"], ["y"])], "dense", [input_info], [output_info])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    assert supports_onnx_dynamic_int8(model.SerializeToString())
    assert not supports_onnx_dynamic_int8(tiny_onnx_model())


def test_supported_torch_weights_only_checkpoint_loads():
    buffer = io.BytesIO()
    torch.save(MLP().state_dict(), buffer)
    model = load_supported_torch_checkpoint(buffer.getvalue(), "MLP")
    with torch.inference_mode():
        assert model(torch.zeros(1, 1, 28, 28)).shape == (1, 10)


def test_full_python_torch_model_object_is_rejected_safely():
    buffer = io.BytesIO()
    torch.save(MLP(), buffer)
    with pytest.raises(ValueError, match="safely read"):
        load_supported_torch_checkpoint(buffer.getvalue(), "MLP")


def test_uploaded_models_are_saved_with_safe_repeatable_names(tmp_path):
    path = save_uploaded_model(b"model bytes", "../../unsafe model.onnx", tmp_path)
    same_path = save_uploaded_model(b"model bytes", "../../unsafe model.onnx", tmp_path)
    assert path == same_path
    assert path.parent == tmp_path.resolve()
    assert path.name.endswith(".onnx")
    assert ".." not in path.name
    assert path.read_bytes() == b"model bytes"


def test_npz_without_labels_is_validation_only():
    stream = io.BytesIO()
    np.savez(stream, x=np.ones((3, 2), dtype=np.float32))
    x, y = load_test_data(stream.getvalue(), "data.npz")
    assert x.shape == (3, 2)
    assert y is None


def test_mismatched_npz_labels_are_rejected():
    stream = io.BytesIO()
    np.savez(stream, x=np.ones((3, 2)), y=np.array([0, 1]))
    with pytest.raises(ValueError, match="inputs but 2 labels"):
        load_test_data(stream.getvalue(), "data.npz")


def test_incompatible_static_input_shape_is_rejected():
    with pytest.raises(ValueError, match="axis 1"):
        validate_onnx_input_shape(np.zeros((4, 3), dtype=np.float32), [None, 2])


def test_reshape_preprocessing_checks_element_count():
    with pytest.raises(ValueError, match="requires 6"):
        prepare_inputs(np.ones((2, 4)), "Reshape to model input", (2, 3))


def test_non_finite_predictions_are_rejected():
    class BadClassifier:
        def predict(self, _inputs):
            return np.array([np.nan])

    with pytest.raises(ValueError, match="NaN or infinite"):
        validate_prediction(BadClassifier(), np.ones((1, 2), dtype=np.float32))
