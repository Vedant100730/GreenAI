import pytest
import torch

from core.models import MLP
from core.optional_models import build_optional_image_model, structured_prune_copy


def test_pruning_returns_copy_with_same_output_shape_and_valid_fraction():
    model = MLP().eval()
    pruned = structured_prune_copy(model, 0.25)
    assert pruned is not model
    assert pruned(torch.zeros(2, 1, 28, 28)).shape == (2, 10)
    with pytest.raises(ValueError):
        structured_prune_copy(model, 1.0)


@pytest.mark.parametrize("name", ["MobileNetV2", "ResNet18"])
def test_optional_image_model_construction_without_pretrained_download(name):
    pytest.importorskip("torchvision")
    model = build_optional_image_model(name, pretrained=False)
    with torch.inference_mode():
        assert model(torch.zeros(1, 3, 224, 224)).shape[1] == 1000
