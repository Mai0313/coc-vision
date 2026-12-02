from __future__ import annotations

from typing import TYPE_CHECKING, Any
from collections import OrderedDict

import timm
import torch
from torch import nn
from torch.nn import functional as F  # noqa: N812
import torchvision
from torchvision.ops import FeaturePyramidNetwork
from torchvision.models._utils import IntermediateLayerGetter

if TYPE_CHECKING:
    from collections.abc import Sequence

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
Maps = tuple[torch.Tensor, torch.Tensor, torch.Tensor]

_TORCHVISION_RESNETS = frozenset({
    "resnet18",
    "resnet34",
    "resnet50",
    "resnet101",
    "resnet152",
    "wide_resnet50_2",
    "wide_resnet101_2",
})


def _fuse_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> tuple[torch.Tensor, torch.Tensor]:
    """Fold a BatchNorm layer into its preceding Conv2d layer."""
    var, mean = bn.running_var, bn.running_mean
    if var is None or mean is None:
        msg = "BatchNorm running statistics are required before fusion."
        raise RuntimeError(msg)
    std = (var + bn.eps).sqrt()
    scale = bn.weight / std
    weight = conv.weight * scale.view(-1, 1, 1, 1)
    bias = bn.bias - mean * scale
    if conv.bias is not None:
        bias = bias + conv.bias * scale
    return weight, bias


class _RepDWBranches(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.channels = channels
        self.dw5 = nn.Conv2d(channels, channels, 5, padding=2, groups=channels, bias=False)
        self.bn5 = nn.BatchNorm2d(channels)
        self.dw3 = nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False)
        self.bn3 = nn.BatchNorm2d(channels)
        self.bn_id = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bn5(self.dw5(x)) + self.bn3(self.dw3(x)) + self.bn_id(x)

    def fuse(self) -> nn.Conv2d:
        var_id, mean_id = self.bn_id.running_var, self.bn_id.running_mean
        if var_id is None or mean_id is None:
            msg = "BatchNorm running statistics are required before fusion."
            raise RuntimeError(msg)
        w5, b5 = _fuse_conv_bn(self.dw5, self.bn5)
        w3, b3 = _fuse_conv_bn(self.dw3, self.bn3)
        w3_pad = F.pad(w3, (1, 1, 1, 1))
        id_kernel = torch.zeros_like(w5)
        id_kernel[:, 0, 2, 2] = 1.0
        scale_id = self.bn_id.weight / (var_id + self.bn_id.eps).sqrt()
        w_id = id_kernel * scale_id.view(-1, 1, 1, 1)
        b_id = self.bn_id.bias - mean_id * scale_id
        conv = nn.Conv2d(
            self.channels,
            self.channels,
            5,
            padding=2,
            groups=self.channels,
            bias=True,
            device=w5.device,
            dtype=w5.dtype,
        )
        with torch.no_grad():
            conv.weight.copy_(w5 + w3_pad + w_id)
            if conv.bias is not None:
                conv.bias.copy_(b5 + b3 + b_id)
        return conv


class RepDWConv(nn.Module):
    """Multi-branch depthwise 5x5 + 3x3 + identity block that re-parameterizes into one 5x5 Conv2d."""

    def __init__(self, channels: int) -> None:
        """Build the training branches.

        Args:
            channels: Number of input and output channels.
        """
        super().__init__()
        self.channels = channels
        self.branches: _RepDWBranches | None = _RepDWBranches(channels)
        self.fused: nn.Conv2d | None = None

    def reparameterize(self) -> None:
        """Fuse the training branches into a single depthwise 5x5 convolution in place."""
        if self.fused is not None or self.branches is None:
            return
        self.fused = self.branches.fuse()
        self.branches = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the multi-branch depthwise block or its fused equivalent.

        Args:
            x: Feature map `(batch, channels, h, w)`.

        Returns:
            Output feature map of the same shape.

        Raises:
            RuntimeError: If neither fused convolution nor training branches exist.
        """
        if self.fused is not None:
            return self.fused(x)
        if self.branches is None:
            msg = "RepDWConv has neither training branches nor a fused layer."
            raise RuntimeError(msg)
        return self.branches(x)


class _SeparableTower(nn.Sequential):
    def __init__(self, width: int, depth: int = 2, reparam: bool = False) -> None:
        layers: list[nn.Module] = []
        for _ in range(depth):
            spatial: nn.Module = (
                RepDWConv(width)
                if reparam
                else nn.Sequential(
                    nn.Conv2d(width, width, 5, padding=2, groups=width, bias=False),
                    nn.BatchNorm2d(width),
                )
            )
            layers.extend([
                spatial,
                nn.SiLU(inplace=True),
                nn.Conv2d(width, width, 1, bias=False),
                nn.BatchNorm2d(width),
                nn.SiLU(inplace=True),
            ])
        super().__init__(*layers)


class _TopDownP3(nn.Module):
    def __init__(
        self, channels: Sequence[int], width: int, c2_channels: int | None = None
    ) -> None:
        super().__init__()
        c3, c4, c5 = channels
        self.lat5 = nn.Conv2d(c5, width, 1, bias=False)
        self.lat4 = nn.Conv2d(c4, width, 1, bias=False)
        self.lat3 = nn.Conv2d(c3, width, 1, bias=False)
        self.c2_proj: nn.Module | None = None
        if c2_channels is not None:
            mid = max(16, width // 2)
            self.c2_proj = nn.Sequential(
                nn.Conv2d(c2_channels, mid, 1, bias=False),
                nn.BatchNorm2d(mid),
                nn.SiLU(inplace=True),
                nn.Conv2d(mid, mid, 3, stride=2, padding=1, groups=mid, bias=False),
                nn.BatchNorm2d(mid),
                nn.SiLU(inplace=True),
                nn.Conv2d(mid, width, 1, bias=False),
                nn.BatchNorm2d(width),
            )
        self.out3 = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1, bias=False),
            nn.BatchNorm2d(width),
            nn.SiLU(inplace=True),
        )

    def forward(
        self, c3: torch.Tensor, c4: torch.Tensor, c5: torch.Tensor, c2: torch.Tensor | None = None
    ) -> torch.Tensor:
        p5 = self.lat5(c5)
        p4 = self.lat4(c4) + F.interpolate(p5, size=c4.shape[-2:], mode="nearest")
        p3 = self.lat3(c3) + F.interpolate(p4, size=c3.shape[-2:], mode="nearest")
        if self.c2_proj is not None and c2 is not None:
            p3 = p3 + self.c2_proj(c2)
        return self.out3(p3)


def _build_backbone(
    backbone: str, *, pretrained: bool, detail_fusion: bool
) -> tuple[nn.Module, Sequence[float], Sequence[float]]:
    """Build a torchvision ResNet or `timm` feature extractor and return its normalisation stats."""
    backbone_name = backbone.removeprefix("timm/")
    if backbone in _TORCHVISION_RESNETS:
        resnet = torchvision.models.get_model(backbone, weights="DEFAULT" if pretrained else None)
        layers = (
            {"layer1": "c2", "layer2": "c3", "layer3": "c4", "layer4": "c5"}
            if detail_fusion
            else {"layer2": "c3", "layer3": "c4", "layer4": "c5"}
        )
        return IntermediateLayerGetter(resnet, return_layers=layers), IMAGENET_MEAN, IMAGENET_STD

    probe = timm.create_model(backbone_name, pretrained=False, features_only=True)
    feature_info: Any = probe.feature_info
    reductions: list[int] = list(feature_info.reduction())
    target_strides = (4, 8, 16, 32) if detail_fusion else (8, 16, 32)
    if any(s not in reductions for s in target_strides):
        msg = f"Backbone {backbone_name} reductions {reductions} lack {target_strides}."
        raise ValueError(msg)
    out_indices = tuple(reductions.index(s) for s in target_strides)
    body = timm.create_model(
        backbone_name, pretrained=pretrained, features_only=True, out_indices=out_indices
    )
    pcfg: dict[str, Any] = dict(getattr(body, "pretrained_cfg", None) or {})
    return body, tuple(pcfg.get("mean", IMAGENET_MEAN)), tuple(pcfg.get("std", IMAGENET_STD))


class DetectNet(nn.Module):
    """An anchor-free single-stage detector: an object-centre heatmap, a box and class logits at every cell.

    A torchvision ResNet or `timm` feature extractor feeds a feature pyramid whose stride-8 level carries the centre heatmap (one channel, any class), the distances from the cell's centre to the box's four sides, and the class logits. When `decoupled` is true (default), a trimmed top-down stride-8 neck feeds separate depthwise-separable localization and classification towers, and `forward` projects only the `max_detections` peak cells through `cls`. `forward` decodes them: the heatmap's local maxima (3x3) are the detections, the strongest `max_detections` of them in order of score, each with its box and the class logits of its cell; a detection whose box overlaps a stronger one's by more than `nms_iou`, or that scores under `min_score`, is a row of zeros. The input is an RGB image in [0, 1] whose sides are multiples of 32, normalised inside the module, so the exported model takes plain pixels divided by 255.

    Args:
        num_classes: Number of classes.
        backbone: A torchvision ResNet name or a `timm` backbone name (with optional `timm/` prefix).
        pretrained: Whether to start from ImageNet pretrained weights.
        width: Channels of the neck and head towers.
        max_detections: Most detections `forward` returns per image.
        min_score: Centre score under which `forward` zeroes a detection.
        nms_iou: Overlap (IoU) with a stronger detection's box above which `forward` zeroes a detection.
        mean: Per-channel mean of the normalisation, or `None` for the backbone's default.
        std: Per-channel standard deviation of the normalisation, or `None` for the backbone's default.
        decoupled: Whether to use the trimmed stride-8 neck with separate depthwise-separable localization and classification towers; `False` retains the legacy `FeaturePyramidNetwork` and shared tower layout.
        detail_fusion: Whether to fuse stride-4 `c2` features down into stride-8 `p3` inside the decoupled neck.
        reparam_head: Whether to use re-parameterizable multi-branch `RepDWConv` blocks in the decoupled towers.

    Raises:
        ValueError: If `detail_fusion` or `reparam_head` is enabled while `decoupled` is `False`, or if the chosen backbone lacks the required feature strides.
    """

    stride = 8
    output_names: tuple[str, str, str] = ("boxes", "scores", "class_logits")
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
        mean: Sequence[float] | None = None,
        std: Sequence[float] | None = None,
        decoupled: bool = True,
        detail_fusion: bool = False,
        reparam_head: bool = False,
    ) -> None:
        super().__init__()
        if not decoupled and (detail_fusion or reparam_head):
            msg = "detail_fusion and reparam_head require decoupled=True."
            raise ValueError(msg)
        self.decoupled = decoupled
        self.detail_fusion = detail_fusion
        self.body, default_mean, default_std = _build_backbone(
            backbone, pretrained=pretrained, detail_fusion=detail_fusion
        )

        with torch.no_grad():
            channels = [f.shape[1] for f in self._extract_raw(torch.zeros(1, 3, 64, 64))]
        c2_channels = channels[0] if detail_fusion else None
        p_channels = channels[1:] if detail_fusion else channels

        self.fpn: FeaturePyramidNetwork | None = None
        self.tower: nn.Sequential | None = None
        self.neck: _TopDownP3 | None = None
        self.reg_tower: _SeparableTower | None = None
        self.cls_tower: _SeparableTower | None = None
        if decoupled:
            self.neck = _TopDownP3(p_channels, width, c2_channels)
            self.reg_tower = _SeparableTower(width, depth=2, reparam=reparam_head)
            self.cls_tower = _SeparableTower(width, depth=2, reparam=reparam_head)
        else:
            self.fpn = FeaturePyramidNetwork(p_channels, width)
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
        self.register_buffer(
            "mean",
            torch.tensor(default_mean if mean is None else mean).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "std",
            torch.tensor(default_std if std is None else std).view(1, 3, 1, 1),
            persistent=False,
        )

    def _extract_raw(self, normalised: torch.Tensor) -> list[torch.Tensor]:
        raw = self.body(normalised)
        return list(raw.values()) if isinstance(raw, dict) else list(raw)

    def _stem(self, x: torch.Tensor) -> Maps:
        feats = self._extract_raw((x - self.mean) / self.std)
        c2, p_feats = (feats[0], feats[1:]) if self.detail_fusion else (None, feats)
        if self.neck is not None and self.reg_tower is not None and self.cls_tower is not None:
            p3 = self.neck(p_feats[0], p_feats[1], p_feats[2], c2)
            reg_feat = self.reg_tower(p3)
            cls_feat = self.cls_tower(p3)
            return self.heat(reg_feat), F.softplus(self.box(reg_feat)) * self.stride, cls_feat
        if self.fpn is None or self.tower is None:
            msg = "DetectNet head modules are not initialized."
            raise RuntimeError(msg)
        p3 = self.fpn(OrderedDict(zip(("c3", "c4", "c5"), p_feats, strict=True)))["c3"]
        shared = self.tower(p3)
        return self.heat(shared), F.softplus(self.box(shared)) * self.stride, shared

    def maps(self, x: torch.Tensor) -> Maps:
        """Return the raw head outputs on the stride-8 grid.

        Args:
            x: A `(batch, 3, height, width)` tensor in [0, 1].

        Returns:
            The centre heatmap logits `(batch, 1, h, w)`, the box side distances in input pixels `(batch, 4, h, w)` (left, top, right, bottom of the cell's centre), and the class logits `(batch, num_classes, h, w)`.
        """
        heat_logits, box, cls_feat = self._stem(x)
        return heat_logits, box, self.cls(cls_feat)

    def _decode_peaks(
        self, maps: Maps, size: tuple[int, int], *, project_cls: bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        heat_logits, box, feat_or_logits = (t.float() for t in maps)
        height, width = size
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
        channels = feat_or_logits.shape[1]
        gathered = feat_or_logits.flatten(2).gather(2, index.unsqueeze(1).expand(-1, channels, -1))
        if project_cls:
            bias = self.cls.bias.float() if self.cls.bias is not None else None
            logits = F.linear(gathered.transpose(1, 2), self.cls.weight.flatten(1).float(), bias)
        else:
            logits = gathered.transpose(1, 2)
        valid = scores >= self.min_score
        # Neighbouring cells can tie as peaks (often in half precision) and box the same object twice: drop every box that overlaps a stronger valid one too much.
        lo = torch.maximum(boxes.unsqueeze(2), boxes.unsqueeze(1))[..., :2]
        hi = torch.minimum(boxes.unsqueeze(2), boxes.unsqueeze(1))[..., 2:]
        inter = (hi - lo).clamp(min=0).prod(dim=3)
        area = (boxes[..., 2:] - boxes[..., :2]).clamp(min=0).prod(dim=2)
        iou = inter / (area.unsqueeze(2) + area.unsqueeze(1) - inter).clamp(min=1e-9)
        stronger = (iou * valid.unsqueeze(2)).triu(diagonal=1)
        keep = (valid & (stronger.amax(dim=1) <= self.nms_iou)).to(box.dtype)
        return (boxes.clamp(0, 1) * keep.unsqueeze(2), scores * keep, logits * keep.unsqueeze(2))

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
        return self._decode_peaks(maps, (height, width), project_cls=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Detect objects in a batch of `[0, 1]` RGB images.

        Args:
            x: A `(batch, 3, height, width)` tensor, both sides multiples of 32.

        Returns:
            `boxes`, `scores` and `class_logits` as `decode` describes them.
        """
        return self._decode_peaks(self._stem(x), (x.shape[-2], x.shape[-1]), project_cls=True)
