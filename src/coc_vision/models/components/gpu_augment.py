"""GPU-accelerated batch image degradation and color jitter for training screens."""

from __future__ import annotations

import math
import functools

import torch
from torch.nn import functional as F  # noqa: N812

_LUMA_Q = (
    (16, 11, 10, 16, 24, 40, 51, 61),
    (12, 12, 14, 19, 26, 58, 60, 55),
    (14, 13, 16, 24, 40, 57, 69, 56),
    (14, 17, 22, 29, 51, 87, 80, 62),
    (18, 22, 37, 56, 68, 109, 103, 77),
    (24, 35, 55, 64, 81, 104, 113, 92),
    (49, 64, 78, 87, 103, 121, 120, 101),
    (72, 92, 95, 98, 112, 100, 103, 99),
)
_CHROMA_Q = (
    (17, 18, 24, 47, 99, 99, 99, 99),
    (18, 21, 26, 66, 99, 99, 99, 99),
    (24, 26, 56, 99, 99, 99, 99, 99),
    (47, 66, 99, 99, 99, 99, 99, 99),
    (99, 99, 99, 99, 99, 99, 99, 99),
    (99, 99, 99, 99, 99, 99, 99, 99),
    (99, 99, 99, 99, 99, 99, 99, 99),
    (99, 99, 99, 99, 99, 99, 99, 99),
)
_RGB_TO_YCBCR = (
    (0.299000, 0.587000, 0.114000),
    (-0.168736, -0.331264, 0.500000),
    (0.500000, -0.418688, -0.081312),
)
_YCBCR_TO_RGB = (
    (1.000000, 0.000000, 1.402000),
    (1.000000, -0.344136, -0.714136),
    (1.000000, 1.772000, 0.000000),
)


@functools.lru_cache(maxsize=8)
def _jpeg_tables(device_key: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build cached DCT basis, base JPEG quantization tables, and BT.601 color matrices."""
    device = torch.device(device_key)
    k = torch.arange(8, dtype=torch.float32, device=device).unsqueeze(1)
    n = torch.arange(8, dtype=torch.float32, device=device).unsqueeze(0)
    dct = torch.cos(math.pi * (2.0 * n + 1.0) * k / 16.0)
    dct[0] *= math.sqrt(1.0 / 8.0)
    dct[1:] *= math.sqrt(2.0 / 8.0)
    q_y = torch.tensor(_LUMA_Q, dtype=torch.float32, device=device)
    q_c = torch.tensor(_CHROMA_Q, dtype=torch.float32, device=device)
    q_base = torch.stack((q_y, q_c, q_c), dim=0)  # (3, 8, 8)
    rgb2ycbcr = torch.tensor(_RGB_TO_YCBCR, dtype=torch.float32, device=device)
    ycbcr2rgb = torch.tensor(_YCBCR_TO_RGB, dtype=torch.float32, device=device)
    return dct, q_base, rgb2ycbcr, ycbcr2rgb


def _jpeg_quantize(images: torch.Tensor, qualities: torch.Tensor) -> torch.Tensor:
    """Apply vectorized 8x8 YCbCr DCT quantization to a `(N, 3, H, W)` `[0, 1]` batch."""
    n, _, h, w = images.shape
    pad_h = (8 - h % 8) % 8
    pad_w = (8 - w % 8) % 8
    x = images * 255.0
    if pad_h or pad_w:
        x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")
    _, _, hp, wp = x.shape

    dct, q_base, rgb2ycbcr, ycbcr2rgb = _jpeg_tables(str(images.device))
    # Shift by -128 after RGB->YCbCr; Cb/Cr center at +128 so subtracting 128 centers all 3 channels.
    ycbcr = torch.einsum("cd,ndhw->nchw", rgb2ycbcr, x)
    ycbcr[:, 0] -= 128.0

    blocks = ycbcr.view(n, 3, hp // 8, 8, wp // 8, 8).permute(0, 1, 2, 4, 3, 5)
    coeff = dct @ blocks @ dct.transpose(0, 1)

    q = qualities.to(torch.float32).clamp(1.0, 100.0)
    scale = torch.where(q < 50.0, 5000.0 / q, 200.0 - 2.0 * q).view(n, 1, 1, 1)
    q_table = ((q_base.unsqueeze(0) * scale + 50.0) / 100.0).floor().clamp(1.0, 255.0)
    q_table = q_table.view(n, 3, 1, 1, 8, 8)
    quant = torch.round(coeff / q_table) * q_table

    recon = dct.transpose(0, 1) @ quant @ dct
    ycbcr_out = recon.permute(0, 1, 2, 4, 3, 5).reshape(n, 3, hp, wp)
    ycbcr_out[:, 0] += 128.0
    rgb = torch.einsum("cd,ndhw->nchw", ycbcr2rgb, ycbcr_out)
    if pad_h or pad_w:
        rgb = rgb[:, :, :h, :w]
    return (rgb / 255.0).clamp_(0.0, 1.0)


@torch.no_grad()
def degrade_and_jitter_batch(images: torch.Tensor) -> torch.Tensor:
    """Apply capture degradations (blur, downscale, noise, JPEG DCT) and color jitter on device.

    Args:
        images: A `(batch, 3, height, width)` tensor in `[0, 1]`.

    Returns:
        Degraded and color-jittered `(batch, 3, height, width)` tensor in `[0, 1]`.
    """
    b, _, h, w = images.shape
    if b == 0:
        return images
    dev = images.device
    with torch.amp.autocast(dev.type, enabled=False):
        out = images.float().clone()

        blur_idx = torch.nonzero(torch.rand(b, device=dev) < 0.3, as_tuple=False).flatten()
        if len(blur_idx):
            sigma = float(torch.empty(1, device=dev).uniform_(0.2, 1.0).item())
            ax = torch.arange(-2, 3, dtype=torch.float32, device=dev)
            k1 = torch.exp(-0.5 * (ax / sigma).square())
            k1 = k1 / k1.sum()
            sub = F.pad(out[blur_idx], (2, 2, 2, 2), mode="reflect")
            sub = F.conv2d(sub, k1.view(1, 1, 1, 5).expand(3, 1, 1, 5), groups=3)
            out[blur_idx] = F.conv2d(sub, k1.view(1, 1, 5, 1).expand(3, 1, 5, 1), groups=3)

        scale_idx = torch.nonzero(torch.rand(b, device=dev) < 0.25, as_tuple=False).flatten()
        if len(scale_idx):
            f = float(torch.empty(1, device=dev).uniform_(0.55, 0.90).item())
            sh, sw = max(8, int(h * f)), max(8, int(w * f))
            down = F.interpolate(
                out[scale_idx], size=(sh, sw), mode="bilinear", align_corners=False
            )
            out[scale_idx] = F.interpolate(down, size=(h, w), mode="bilinear", align_corners=False)

        noise_idx = torch.nonzero(torch.rand(b, device=dev) < 0.3, as_tuple=False).flatten()
        if len(noise_idx):
            std = torch.empty((len(noise_idx), 1, 1, 1), device=dev).uniform_(
                2.0 / 255.0, 8.0 / 255.0
            )
            out[noise_idx] = (out[noise_idx] + torch.randn_like(out[noise_idx]) * std).clamp(
                0.0, 1.0
            )

        jpeg_idx = torch.nonzero(torch.rand(b, device=dev) < 0.5, as_tuple=False).flatten()
        if len(jpeg_idx):
            q = torch.randint(35, 96, (len(jpeg_idx),), device=dev)
            out[jpeg_idx] = _jpeg_quantize(out[jpeg_idx], q)

        b_fac = torch.empty((b, 1, 1, 1), device=dev).uniform_(0.8, 1.2)
        c_fac = torch.empty((b, 1, 1, 1), device=dev).uniform_(0.8, 1.2)
        s_fac = torch.empty((b, 1, 1, 1), device=dev).uniform_(0.75, 1.25)

        out = (out * b_fac).clamp_(0.0, 1.0)
        luma = 0.2989 * out[:, 0:1] + 0.5870 * out[:, 1:2] + 0.1140 * out[:, 2:3]
        contrast_mean = luma.mean(dim=(-2, -1), keepdim=True)
        out = (out * c_fac + contrast_mean * (1.0 - c_fac)).clamp_(0.0, 1.0)
        luma = 0.2989 * out[:, 0:1] + 0.5870 * out[:, 1:2] + 0.1140 * out[:, 2:3]
        out = (out * s_fac + luma * (1.0 - s_fac)).clamp_(0.0, 1.0)
        return out
