from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import nn
import torchvision

if TYPE_CHECKING:
    from collections.abc import Sequence

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class CardNet(nn.Module):
    """A torchvision backbone with its last linear layer resized to the unit classes.

    The input is an RGB image in [0, 1]; the ImageNet normalisation is part of the module, so the exported ONNX model takes plain pixels divided by 255.

    Args:
        num_classes: Number of unit classes.
        backbone: A `torchvision.models` name, such as `resnet18` or `efficientnet_b0`.
        pretrained: Whether to start from the backbone's default ImageNet weights.
        mean: Per-channel mean of the normalisation.
        std: Per-channel standard deviation of the normalisation.
    """

    mean: torch.Tensor
    std: torch.Tensor

    def __init__(
        self,
        num_classes: int,
        backbone: str = "resnet18",
        pretrained: bool = True,
        mean: Sequence[float] = IMAGENET_MEAN,
        std: Sequence[float] = IMAGENET_STD,
    ) -> None:
        super().__init__()
        self.backbone = torchvision.models.get_model(
            backbone, weights="DEFAULT" if pretrained else None
        )
        path, last = next(
            (name, module)
            for name, module in reversed(list(self.backbone.named_modules()))
            if isinstance(module, nn.Linear)
        )
        parent = (
            self.backbone.get_submodule(path.rpartition(".")[0]) if "." in path else self.backbone
        )
        setattr(parent, path.rpartition(".")[2], nn.Linear(last.in_features, num_classes))
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return the class logits of a batch of `[0, 1]` RGB images.

        Args:
            x: A `(batch, 3, height, width)` tensor.

        Returns:
            A `(batch, num_classes)` tensor of logits.
        """
        return self.backbone((x - self.mean) / self.std)
