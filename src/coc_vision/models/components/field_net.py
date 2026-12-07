"""Lightweight FPN segmentation network for CoC deployable-field and wall masks."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import timm
import torch
from torch import nn
from torch.nn import functional as F  # noqa: N812

from coc_vision.models.components.detect_net import IMAGENET_STD, IMAGENET_MEAN, RepDWConv

if TYPE_CHECKING:
    from collections.abc import Sequence


class _FPNBlock(nn.Module):
    """Depthwise-separable FPN refinement block using `RepDWConv`."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            RepDWConv(channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class FieldNet(nn.Module):
    """Multi-scale FPN/U-Net segmentation network outputting `(B, 3, H//s, W//s)` logits.

    Args:
        num_channels: Number of output segmentation channels (`3` for playable, no_deploy, wall).
        backbone: `timm` backbone name (with optional `timm/` prefix).
        pretrained: Whether to load ImageNet pretrained backbone weights.
        out_stride: Output spatial stride (`2` or `4`).
        fpn_channels: Feature width inside the top-down FPN pyramid.
        head_channels: Feature width of the final segmentation head (and stride-2 skip fusion).
        mean: Optional per-channel RGB normalization mean.
        std: Optional per-channel RGB normalization standard deviation.

    Raises:
        ValueError: If `out_stride` is not `2` or `4`.
    """

    output_names: tuple[str, ...] = ("field_logits",)
    mean: torch.Tensor
    std: torch.Tensor

    def __init__(  # noqa: PLR0913, PLR0917
        self,
        num_channels: int = 3,
        backbone: str = "resnet18",
        pretrained: bool = True,
        out_stride: int = 4,
        fpn_channels: int = 64,
        head_channels: int = 32,
        mean: Sequence[float] | None = None,
        std: Sequence[float] | None = None,
    ) -> None:
        super().__init__()
        if out_stride not in (2, 4):
            msg = f"out_stride must be 2 or 4, got {out_stride}."
            raise ValueError(msg)

        self.num_channels = int(num_channels)
        self.out_stride = int(out_stride)
        backbone_name = backbone.removeprefix("timm/")
        out_indices = (0, 1, 2, 3, 4) if self.out_stride == 2 else (1, 2, 3, 4)
        self.body = timm.create_model(
            backbone_name, pretrained=pretrained, features_only=True, out_indices=out_indices
        )

        with torch.no_grad():
            feat_channels = [int(f.shape[1]) for f in self.body(torch.zeros(1, 3, 64, 64))]

        if self.out_stride == 2:
            c1_ch, c2_ch, c3_ch, c4_ch, c5_ch = feat_channels
        else:
            c1_ch = None
            c2_ch, c3_ch, c4_ch, c5_ch = feat_channels

        self.lat5 = nn.Conv2d(c5_ch, fpn_channels, 1, bias=False)
        self.lat4 = nn.Conv2d(c4_ch, fpn_channels, 1, bias=False)
        self.lat3 = nn.Conv2d(c3_ch, fpn_channels, 1, bias=False)
        self.lat2 = nn.Conv2d(c2_ch, fpn_channels, 1, bias=False)

        self.smooth4 = _FPNBlock(fpn_channels)
        self.smooth3 = _FPNBlock(fpn_channels)
        self.smooth2 = _FPNBlock(fpn_channels)

        self.skip1: nn.Conv2d | None = (
            nn.Conv2d(c1_ch, head_channels, 1, bias=False) if c1_ch is not None else None
        )
        self.head_proj = nn.Sequential(
            nn.Conv2d(fpn_channels, head_channels, 1, bias=False),
            nn.BatchNorm2d(head_channels),
            nn.SiLU(inplace=True),
        )
        self.head_refine = nn.Sequential(
            RepDWConv(head_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(head_channels, head_channels, 1, bias=False),
            nn.BatchNorm2d(head_channels),
            nn.SiLU(inplace=True),
        )
        self.classifier = nn.Conv2d(head_channels, self.num_channels, 1)

        pcfg: dict[str, Any] = dict(getattr(self.body, "pretrained_cfg", None) or {})
        norm_mean = mean if mean is not None else pcfg.get("mean", IMAGENET_MEAN)
        norm_std = std if std is not None else pcfg.get("std", IMAGENET_STD)
        self.register_buffer("mean", torch.tensor(norm_mean, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(norm_std, dtype=torch.float32).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Predict per-pixel field logits from `[0, 1]` RGB images.

        Args:
            x: Input RGB tensor of shape `(batch, 3, height, width)` in `[0, 1]`.

        Returns:
            Logit tensor of shape `(batch, num_channels, height // out_stride, width // out_stride)`.
        """
        normed = (x - self.mean) / self.std
        feats = self.body(normed)
        if self.out_stride == 2:
            c1, c2, c3, c4, c5 = feats
        else:
            c1 = None
            c2, c3, c4, c5 = feats

        p5 = self.lat5(c5)
        p4 = self.smooth4(self.lat4(c4) + F.interpolate(p5, size=c4.shape[-2:], mode="nearest"))
        p3 = self.smooth3(self.lat3(c3) + F.interpolate(p4, size=c3.shape[-2:], mode="nearest"))
        p2 = self.smooth2(self.lat2(c2) + F.interpolate(p3, size=c2.shape[-2:], mode="nearest"))

        out = self.head_proj(p2)
        if self.skip1 is not None and c1 is not None:
            out = F.interpolate(out, size=c1.shape[-2:], mode="bilinear", align_corners=False)
            out = out + self.skip1(c1)
        out = self.head_refine(out)
        return self.classifier(out)
