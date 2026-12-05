"""Optional image classifiers and structured pruning experiments."""
from copy import deepcopy
from torch import nn

def build_optional_image_model(name: str, pretrained: bool = False) -> nn.Module:
    """Create an RGB 224x224 classifier; pretrained weights download only on request."""
    from torchvision import models
    if name == "MobileNetV2":
        weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
        return models.mobilenet_v2(weights=weights).eval()
    if name == "ResNet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        return models.resnet18(weights=weights).eval()
    raise ValueError("Optional model must be MobileNetV2 or ResNet18.")

def structured_prune_copy(model: nn.Module, amount: float = 0.2) -> nn.Module:
    """Zero structured channels on a copy; dense layout and size are retained."""
    if not 0 < amount < 1:
        raise ValueError("Prune amount must be between zero and one.")
    import torch.nn.utils.prune as prune
    candidate = deepcopy(model).cpu().eval()
    targets = [(name, module) for name, module in candidate.named_modules()
               if name and isinstance(module, (nn.Conv2d, nn.Linear))]
    if not targets:
        raise ValueError("No convolutional or linear layers are available to prune.")
    for _, module in targets:
        prune.ln_structured(module, name="weight", amount=amount, n=2, dim=0)
        prune.remove(module, "weight")
    return candidate
