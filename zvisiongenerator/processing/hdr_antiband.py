"""Anti-banding and packing for an HDR copy: smooth the bright gradients of the 8-bit picture, and write the 10-bit result.

Smooth skies are 8-bit staircases, and the HDR curve multiplies each step by its steep slope. Before the curve, bright
pixels move toward their own Gaussian blur wherever the blur is within a few codes of them, which turns a staircase into a
ramp and leaves real edges and texture alone. After it, the 10-bit result gets a TPDF dither of one step under the same
mask, so the 10-bit output has no new steps either. Shadows and midtones are never touched.

Every function is pure torch on float tensors of shape ``(B, C, H, W)`` and runs on whatever device the tensors are on.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

__all__ = ["bright_mask", "deband", "gaussian_blur", "pack_yuv420p10"]

# The mask rises from 0 to 1 over the brightest channel between these codes.
_MASK_LOW = 0.55
_MASK_HIGH = 0.70
# The blur's sigma in pixels, and how far a pixel may be from it, in codes, and still be smoothed.
_SIGMA = 24.0
_TAU = 6.0 / 255.0
# BT.2020 non-constant-luminance Y'CbCr from R'G'B'.
_YCC = ((0.2627, 0.678, 0.0593), (-0.1396300627192516, -0.3603699372807484, 0.5), (0.5, -0.459785704597857, -0.04021429540214294))


def gaussian_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Return *x* ``(B, C, H, W)`` blurred by a separable Gaussian of *sigma* pixels, with replicated edges.

    A large sigma runs at reduced resolution (average pooling, then bilinear up-sampling), which is exact enough for the
    smooth ramps it is used on.
    """
    import torch.nn.functional as functional

    factor = int(sigma // 4)
    if factor > 1:
        reduced = _blur(functional.avg_pool2d(x, factor), sigma / factor)
        return functional.interpolate(reduced, size=x.shape[-2:], mode="bilinear", align_corners=False)
    return _blur(x, sigma)


def _blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Return *x* blurred by a separable Gaussian kernel of radius ``3 * sigma`` at full resolution."""
    import torch
    import torch.nn.functional as functional

    radius = max(1, math.ceil(3 * sigma))
    offsets = torch.arange(-radius, radius + 1, dtype=x.dtype, device=x.device)
    kernel = torch.exp(-0.5 * (offsets / sigma) ** 2)
    kernel = kernel / kernel.sum()
    channels = x.shape[1]
    padded = functional.pad(x, (radius, radius, radius, radius), mode="replicate")
    rows = functional.conv2d(padded, kernel.view(1, 1, 1, -1).repeat(channels, 1, 1, 1), groups=channels)
    return functional.conv2d(rows, kernel.view(1, 1, -1, 1).repeat(channels, 1, 1, 1), groups=channels)


def bright_mask(codes: torch.Tensor) -> torch.Tensor:
    """Return the weight ``(B, 1, H, W)`` of each pixel: 0 below 0.55 on its brightest channel, 1 above 0.70, smooth between."""
    peak = codes.max(1, keepdim=True).values
    t = ((peak - _MASK_LOW) / (_MASK_HIGH - _MASK_LOW)).clamp(0, 1)
    return t * t * (3 - 2 * t)


def deband(codes: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Return *codes* ``(B, 3, H, W)`` with bright gradients smoothed.

    Each pixel moves toward its 24-pixel Gaussian blur by the weight ``1 - |code - blur| / (6 / 255)`` (0 beyond six codes
    away, so edges and texture stay), scaled by *mask* from ``bright_mask``. Where *mask* is 0 the result is *codes*.
    """
    blurred = gaussian_blur(codes, _SIGMA)
    weight = (1.0 - (codes - blurred).abs() / _TAU).clamp(0, 1)
    return codes + mask * weight * (blurred - codes)


def pack_yuv420p10(signal: torch.Tensor, mask: torch.Tensor) -> bytes:
    """Return an HLG *signal* ``(B, 3, H, W)`` as the bytes of ``B`` planar little-endian yuv420p10 frames, BT.2020 limited range.

    Y, Cb and Cr get a TPDF dither of one 10-bit step, scaled by *mask* (the chroma by the mask averaged over each 2x2
    block), so where *mask* is 0 the values are the plain rounded ones.
    """
    import torch
    import torch.nn.functional as functional

    coefficients = torch.tensor(_YCC, dtype=signal.dtype, device=signal.device)
    ycc = torch.einsum("ij,bjhw->bihw", coefficients, signal)
    y = ycc[:, 0] * 876.0 + 64.0 + _tpdf(ycc[:, 0]) * mask[:, 0]
    chroma = functional.avg_pool2d(ycc[:, 1:], 2) * 896.0 + 512.0
    chroma = chroma + _tpdf(chroma) * functional.avg_pool2d(mask, 2)
    planes = [torch.round(plane).clamp(0, 1023).to(torch.int16) for plane in (y, chroma[:, 0], chroma[:, 1])]
    frames = y.shape[0]
    flat = torch.cat([plane.reshape(frames, -1) for plane in planes], dim=1)
    return flat.cpu().numpy().astype("<u2").tobytes()


def _tpdf(like: torch.Tensor) -> torch.Tensor:
    """Return triangular-PDF noise in ``(-1, 1)`` shaped like *like*."""
    import torch

    return torch.rand_like(like) - torch.rand_like(like)
