from __future__ import annotations

from typing import TYPE_CHECKING
from collections import OrderedDict

import torch
from torch import nn
from torch.nn import functional as F  # noqa: N812
import torchvision
from torchvision.ops import FeaturePyramidNetwork
from torchvision.models._utils import IntermediateLayerGetter

from coc_vision.models.components.card_net import IMAGENET_STD, IMAGENET_MEAN

if TYPE_CHECKING:
    from collections.abc import Sequence

Maps = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


class DetectNet(nn.Module):
    """An anchor-free single-stage detector: an object-centre heatmap, a box and class logits at every cell.

    A torchvision ResNet feeds a feature pyramid whose stride-8 level carries three heads: the centre heatmap (one channel, any class), the distances from the cell's centre to the box's four sides, and the class logits. `forward` decodes them: the heatmap's local maxima (3x3) are the detections, the strongest `max_detections` of them in order of score, each with its box and the class logits of its cell; a detection whose box overlaps a stronger one's by more than `nms_iou`, or that scores under `min_score`, is a row of zeros. The input is an RGB image in [0, 1] whose sides are multiples of 32, normalised inside the module, so the exported model takes plain pixels divided by 255.

    Args:
        num_classes: Number of classes.
        backbone: A torchvision ResNet name, such as `resnet18` or `resnet50`.
        pretrained: Whether to start from the backbone's default ImageNet weights.
        width: Channels of the feature pyramid and the heads.
        max_detections: Most detections `forward` returns per image.
        min_score: Centre score under which `forward` zeroes a detection.
        nms_iou: Overlap (IoU) with a stronger detection's box above which `forward` zeroes a detection.
        mean: Per-channel mean of the normalisation.
        std: Per-channel standard deviation of the normalisation.
    """

    stride = 8
    mean: torch.Tensor
    std: torch.Tensor

    def __init__(  # noqa: PLR0913, PLR0917
        self,
        num_classes: int,
        backbone: str = "resnet18",
        pretrained: bool = True,
        width: int = 128,
        max_detections: int = 100,
        min_score: float = 0.05,
        nms_iou: float = 0.5,
        mean: Sequence[float] = IMAGENET_MEAN,
        std: Sequence[float] = IMAGENET_STD,
    ) -> None:
        super().__init__()
        resnet = torchvision.models.get_model(backbone, weights="DEFAULT" if pretrained else None)
        self.body = IntermediateLayerGetter(
            resnet, return_layers={"layer2": "c3", "layer3": "c4", "layer4": "c5"}
        )
        with torch.no_grad():
            channels = [f.shape[1] for f in self.body(torch.zeros(1, 3, 64, 64)).values()]
        self.fpn = FeaturePyramidNetwork(channels, width)
        self.tower = nn.Sequential(
            *(
                layer
                for _ in range(2)
                for layer in (
                    nn.Conv2d(width, width, 3, padding=1, bias=False),
                    nn.BatchNorm2d(width),
                    nn.ReLU(inplace=True),
                )
            )
        )
        self.heat = nn.Conv2d(width, 1, 1)
        self.box = nn.Conv2d(width, 4, 1)
        self.cls = nn.Conv2d(width, num_classes, 1)
        # A prior of about 1% on every cell being a centre.
        self.heat.bias = nn.Parameter(torch.full((1,), -4.6))
        self.num_classes = num_classes
        self.max_detections = max_detections
        self.min_score = min_score
        self.nms_iou = nms_iou
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1), persistent=False)

    def maps(self, x: torch.Tensor) -> Maps:
        """Return the raw head outputs on the stride-8 grid.

        Args:
            x: A `(batch, 3, height, width)` tensor in [0, 1].

        Returns:
            The centre heatmap logits `(batch, 1, h, w)`, the box side distances in input pixels `(batch, 4, h, w)` (left, top, right, bottom of the cell's centre), and the class logits `(batch, num_classes, h, w)`.
        """
        features = self.body((x - self.mean) / self.std)
        p3 = self.fpn(OrderedDict(features))["c3"]
        t = self.tower(p3)
        return self.heat(t), F.softplus(self.box(t)) * self.stride, self.cls(t)

    def decode(
        self, maps: Maps, height: int, width: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Turn head outputs into the strongest detections.

        Args:
            maps: The output of `maps`.
            height: The input's height in pixels.
            width: The input's width in pixels.

        Returns:
            `boxes` `(batch, k, 4)` as `x1, y1, x2, y2` in [0, 1] of the input, centre `scores` `(batch, k)` in descending order, and `class_logits` `(batch, k, num_classes)`.
        """
        heat_logits, box, cls = (m.float() for m in maps)
        _b, _, h, w = heat_logits.shape
        heat = heat_logits.sigmoid()
        heat = heat * (F.max_pool2d(heat, 3, stride=1, padding=1) == heat)
        scores, index = heat.flatten(1).topk(min(self.max_detections, h * w), dim=1)
        cx = (index % w).to(box.dtype).add(0.5).mul(self.stride)
        cy = torch.div(index, w, rounding_mode="floor").to(box.dtype).add(0.5).mul(self.stride)
        sides = box.flatten(2).gather(2, index.unsqueeze(1).expand(-1, 4, -1))
        scale = torch.tensor([width, height, width, height], dtype=box.dtype, device=box.device)
        boxes = (
            torch.stack(
                (cx - sides[:, 0], cy - sides[:, 1], cx + sides[:, 2], cy + sides[:, 3]), dim=2
            )
            / scale
        )
        logits = cls.flatten(2).gather(2, index.unsqueeze(1).expand(-1, self.num_classes, -1))
        valid = scores >= self.min_score
        # Neighbouring cells can tie as peaks (often in half precision) and box the same object twice: drop every box that overlaps a stronger valid one too much.
        lo = torch.maximum(boxes.unsqueeze(2), boxes.unsqueeze(1))[..., :2]
        hi = torch.minimum(boxes.unsqueeze(2), boxes.unsqueeze(1))[..., 2:]
        inter = (hi - lo).clamp(min=0).prod(dim=3)
        area = (boxes[..., 2:] - boxes[..., :2]).clamp(min=0).prod(dim=2)
        iou = inter / (area.unsqueeze(2) + area.unsqueeze(1) - inter).clamp(min=1e-9)
        stronger = (iou * valid.unsqueeze(2)).triu(diagonal=1)
        keep = (valid & (stronger.amax(dim=1) <= self.nms_iou)).to(box.dtype)
        return (
            boxes.clamp(0, 1) * keep.unsqueeze(2),
            scores * keep,
            logits.transpose(1, 2) * keep.unsqueeze(2),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Detect objects in a batch of `[0, 1]` RGB images.

        Args:
            x: A `(batch, 3, height, width)` tensor, both sides multiples of 32.

        Returns:
            `boxes`, `scores` and `class_logits` as `decode` describes them.
        """
        return self.decode(self.maps(x), x.shape[-2], x.shape[-1])
