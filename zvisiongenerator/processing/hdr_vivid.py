"""The Vivid look of an HDR copy: Natural's gain plus a boost of strong colours, with skin kept at Natural's level.

Per frame, a boost field ``f`` is computed from an edge-preserving smoothed copy of the picture: saturated pixels that
are bright enough get more light than their luminance alone gives them. A skin weight ``sk`` marks skin tones, which get
no boost. Both are closed and blurred so they have no outlines, then smoothed over the whole clip in time (the weights
follow the picture, so a cut or a moving edge resets them) at half resolution. The final gain of a pixel is
``gY * (1 + f * (1 - sk))``, where ``gY`` is Natural's own gain; the light is encoded as HLG through a soft limiter on
the brightest channel, so saturated highlights roll off instead of clipping.

Every function is pure torch and runs on whatever device the tensors are on.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from zvisiongenerator.processing.hdr_antiband import gaussian_blur
from zvisiongenerator.processing.hdr_curve import hlg_oetf, hlg_scene_light, luminance, luminance_gain, to_bt2020

if TYPE_CHECKING:
    import torch

__all__ = ["colour_field", "smooth_over_time", "vivid_signal"]

# The brightest channel of a pure primary at code 1.0 reaches this many nits, and the boost starts at this code.
_TARGET_NITS = 700.0
_BOOST_START = 0.5
# The boost fades in with saturation between these values.
_SAT_LOW = 0.15
_SAT_HIGH = 0.70
# The self-guided filter: box radius, and its edge height in codes.
_GUIDE_RADIUS = 3
_GUIDE_EPS = (8.0 / 255.0) ** 2
# The boost field is closed with a square of this side, then blurred by this many pixels.
_CLOSE = 7
_FIELD_BLUR = 2.0
# The skin weight is relaxed within about half this many pixels of strongly coloured bright pixels, with this blur.
_HOT_SIZE = 9
_HOT_BLUR = 1.5
# The temporal window: sigma and radius in frames, and the motion tolerance in codes.
_TIME_SIGMA = 6.0
_TIME_RADIUS = 12
_TIME_TAU = 10.0 / 255.0
# The soft limiter's knee on the HLG scene light.
_LIMIT_KNEE = 0.92
# The gamma compensation of the doubled mapping, as in the Natural curve.
_GAMMA_ADJ = 1.15
# The frames of the temporal pass that are filtered together.
_TIME_BLOCK = 16
# Skin hue window in degrees, chroma window in Delta E ITP units, and the saturation window; the last two are gated by brightness.
_HUE_IN, _HUE_OUT = (8.0, 18.0), (46.0, 56.0)
_CHROMA_IN, _CHROMA_OUT = (6.0, 14.0), (95.0, 130.0)
_SKIN_SAT = (0.72, 0.88)
_BRIGHT_GATE = (0.82, 0.95)
# BT.709 to BT.2020 primaries and the ITP matrices (BT.2124), as the numbers of the Dolby ICtCp definition.
_LMS = ((1688, 2146, 262), (683, 2951, 462), (99, 309, 3688))
_CT = (6610, -13613, 7003)
_CP = (17933, -17390, -543)
_PQ = (2610 / 16384, 2523 / 4096 * 128, 3424 / 4096, 2413 / 4096 * 32, 2392 / 4096 * 32)


def colour_field(cin: torch.Tensor) -> torch.Tensor:
    """Return the boost field and the skin weight of de-banded codes *cin* ``(B, 3, H, W)`` as ``(B, 2, H, W)``: ``f`` then ``sk``."""
    import torch

    return torch.cat([_boost_field(cin), _skin_field(cin)], dim=1)


def smooth_over_time(field_half: torch.Tensor, codes_half: torch.Tensor, *, device: torch.device | str | None = None) -> torch.Tensor:
    """Return the field stack of a whole clip smoothed over time.

    Each frame becomes the weighted mean of the frames within 12 on either side. A neighbour ``k`` frames away weighs
    ``exp(-k^2 / 72)`` times ``clamp(1 - d / (10 / 255), 0, 1)``, where ``d`` is the 3x3 average of the largest
    difference between any channel of the two frames' source codes; the frame itself weighs 1 and frames outside the clip
    weigh nothing. A cut or a moving edge gives ``d`` far beyond the tolerance and so no weight.

    The stacks stay where they are (system memory for a long clip). Each block of 16 frames, with the 12 frames on either
    side it reads, is moved to *device* to be filtered, and its result is written back beside *field_half*.

    Args:
        field_half: ``(T, K, h, w)`` fp16, the fields of every frame at half resolution.
        codes_half: ``(T, 3, h, w)`` uint8, the source codes at the same size.
        device: Where each block is filtered; ``None`` is the device of *field_half*.

    Returns:
        The smoothed stack, the shape, dtype and device of *field_half*.
    """
    import torch
    import torch.nn.functional as functional

    device = field_half.device if device is None else torch.device(device)
    frames = field_half.shape[0]
    out = torch.empty_like(field_half)
    for start in range(0, frames, _TIME_BLOCK):
        stop = min(start + _TIME_BLOCK, frames)
        first, end = max(0, start - _TIME_RADIUS), min(frames, stop + _TIME_RADIUS)
        field, codes = field_half[first:end].to(device), codes_half[first:end].to(device)
        block = torch.arange(start, stop, device=device)
        centre = codes[block - first].half() / 255.0
        total = field[block - first].float()
        weight_sum = torch.ones_like(total[:, :1])
        for k in range(-_TIME_RADIUS, _TIME_RADIUS + 1):
            if k == 0:
                continue
            neighbour = block + k
            inside = ((neighbour >= 0) & (neighbour < frames)).view(-1, 1, 1, 1).float()
            neighbour = neighbour.clamp(0, frames - 1) - first
            motion = functional.avg_pool2d((codes[neighbour].half() / 255.0 - centre).abs().amax(1, keepdim=True), 3, 1, 1).float()
            weight = (1.0 - motion / _TIME_TAU).clamp(0, 1) * inside * math.exp(-0.5 * (k / _TIME_SIGMA) ** 2)
            total = total + weight * field[neighbour].float()
            weight_sum = weight_sum + weight
        out[start:stop] = (total / weight_sum).to(field_half.dtype).to(out.device)
    return out


def vivid_signal(cin: torch.Tensor, field: torch.Tensor) -> torch.Tensor:
    """Return the HLG signal (BT.2020) of de-banded codes *cin* ``(B, 3, H, W)`` with the smoothed *field* ``(B, 2, H, W)`` (``f``, ``sk``) at full size."""
    lin = cin.clamp(0, 1) ** 2.4
    gain = luminance_gain(luminance(lin) * 100.0) * (1.0 + field[:, :1] * (1.0 - field[:, 1:2]))
    scene = hlg_scene_light(to_bt2020(lin * 100.0 * gain).clamp(min=0))
    return hlg_oetf(_soft_limit(scene))


def _boost_field(cin: torch.Tensor) -> torch.Tensor:
    """Return the colour boost ``f`` ``(B, 1, H, W)``: the extra gain a saturated, bright pixel gets over Natural's, from a guided-filter copy of *cin*."""
    import torch.nn.functional as functional

    smooth = _guided(cin, cin.max(1, keepdim=True).values).clamp(0, 1)
    lin = smooth**2.4
    peak_nits = lin.max(1, keepdim=True).values * 100.0
    peak, floor = smooth.max(1, keepdim=True).values, smooth.min(1, keepdim=True).values
    saturation = (peak - floor) / peak.clamp(min=1e-3)
    natural_gain = luminance_gain(luminance(lin) * 100.0)
    doubled = 200.0 * (peak_nits / 100.0).clamp(min=1e-6) ** _GAMMA_ADJ
    boost = 1.0 + (_TARGET_NITS / 200.0 - 1.0) * _smoothstep(peak, _BOOST_START, 1.0)
    colour_gain = doubled * boost / peak_nits.clamp(min=1e-6)
    f = _smoothstep(saturation, _SAT_LOW, _SAT_HIGH) * (colour_gain / natural_gain.clamp(min=1e-6) - 1.0).clamp(min=0)
    pad = _CLOSE // 2
    f = -functional.max_pool2d(-functional.max_pool2d(f, _CLOSE, 1, pad), _CLOSE, 1, pad)
    return gaussian_blur(f, _FIELD_BLUR)


def _skin_field(cin: torch.Tensor) -> torch.Tensor:
    """Return the skin weight ``sk`` ``(B, 1, H, W)``, relaxed within about 4 px of strongly coloured bright pixels that are not skin-like."""
    import torch.nn.functional as functional

    skin = _skin_weight(cin)
    peak, floor = cin.max(1, keepdim=True).values, cin.min(1, keepdim=True).values
    hot = _smoothstep((peak - floor) / peak.clamp(min=1e-3), 0.6, 0.9) * _smoothstep(peak, 0.75, 0.95) * (1.0 - skin)
    near = gaussian_blur(functional.max_pool2d(hot, _HOT_SIZE, 1, _HOT_SIZE // 2), _HOT_BLUR)
    return skin * (1.0 - near)


def _skin_weight(codes: torch.Tensor) -> torch.Tensor:
    """Return how skin-like each pixel is, ``(B, 1, H, W)`` in ``[0, 1]``: a hue window, a chroma window and a saturation window.

    Hue and chroma are read in ITP at the 203-nit reference. Only bright pixels (a flame, a neon sign, a sun) escape the
    protection by high chroma or saturation; dim saturated warm pixels keep it.
    """
    hue, chroma = _itp_hue_chroma(_srgb_to_linear(codes))
    peak, floor = codes.max(1, keepdim=True).values, codes.min(1, keepdim=True).values
    saturation = (peak - floor) / peak.clamp(min=1e-3)
    gate = _smoothstep(peak, *_BRIGHT_GATE)
    window_hue = _smoothstep(hue, *_HUE_IN) * (1 - _smoothstep(hue, *_HUE_OUT))
    window_chroma = _smoothstep(chroma, *_CHROMA_IN) * (1 - _smoothstep(chroma, *_CHROMA_OUT) * gate)
    window_saturation = 1 - _smoothstep(saturation, *_SKIN_SAT) * gate
    return window_hue * window_chroma * window_saturation


def _srgb_to_linear(codes: torch.Tensor) -> torch.Tensor:
    """Return linear light of sRGB-encoded *codes*; the skin windows were fitted with this transfer."""
    import torch

    return torch.where(codes <= 0.04045, codes / 12.92, ((codes + 0.055) / 1.055).clamp(min=0) ** 2.4)


def _itp_hue_chroma(lin709: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the ITP hue (degrees, skin is about 12 to 45) and chroma (Delta E ITP units) of linear BT.709 light shown at 203 nits."""
    import torch

    z = _itp(to_bt2020(lin709 * 203.0))
    hue = (torch.rad2deg(torch.atan2(z[:, 2], z[:, 1])) - 90.0) % 360.0
    return hue[:, None], 720.0 * torch.hypot(z[:, 1], z[:, 2])[:, None]


def _itp(nits2020: torch.Tensor) -> torch.Tensor:
    """Return I, T (half of Ct) and P of BT.2020 light in nits (BT.2124)."""
    import torch

    lms = torch.einsum("ij,bjhw->bihw", torch.tensor(_LMS, dtype=nits2020.dtype, device=nits2020.device) / 4096, nits2020)
    p = _pq_oetf(lms)
    ct = (_CT[0] * p[:, 0] + _CT[1] * p[:, 1] + _CT[2] * p[:, 2]) / 4096
    cp = (_CP[0] * p[:, 0] + _CP[1] * p[:, 1] + _CP[2] * p[:, 2]) / 4096
    return torch.stack([0.5 * p[:, 0] + 0.5 * p[:, 1], 0.5 * ct, cp], 1)


def _pq_oetf(nits: torch.Tensor) -> torch.Tensor:
    """Return the PQ signal (SMPTE ST 2084) of light in nits."""
    m1, m2, c1, c2, c3 = _PQ
    y = (nits / 10000.0).clamp(0, 1) ** m1
    return ((c1 + c2 * y) / (1 + c3 * y)) ** m2


def _smoothstep(x: torch.Tensor, low: float, high: float) -> torch.Tensor:
    """Return 0 below *low*, 1 above *high* and the cubic smoothstep between."""
    t = ((x - low) / (high - low)).clamp(0, 1)
    return t * t * (3 - 2 * t)


def _box(x: torch.Tensor) -> torch.Tensor:
    """Return the mean of each ``(2r+1)`` square around every pixel, with replicated edges."""
    import torch.nn.functional as functional

    r = _GUIDE_RADIUS
    return functional.avg_pool2d(functional.pad(x, (r, r, r, r), mode="replicate"), 2 * r + 1, 1)


def _guided(p: torch.Tensor, guide: torch.Tensor) -> torch.Tensor:
    """Return *p* ``(B, C, H, W)`` filtered by the self-guided filter of one-channel *guide*: edges taller than 8 codes stay."""
    mean_guide, mean_p = _box(guide), _box(p)
    a = (_box(guide * p) - mean_guide * mean_p) / (_box(guide * guide) - mean_guide * mean_guide + _GUIDE_EPS)
    b = mean_p - a * mean_guide
    return _box(a) * guide + _box(b)


def _soft_limit(scene: torch.Tensor) -> torch.Tensor:
    """Return *scene* with its brightest channel rolled off above the knee, the channel ratios kept."""
    import torch

    peak = scene.max(1, keepdim=True).values.clamp(min=1e-6)
    r = 1.0 - _LIMIT_KNEE
    limited = torch.where(peak <= _LIMIT_KNEE, peak, _LIMIT_KNEE + r * (1 - torch.exp(-(peak - _LIMIT_KNEE) / r)))
    return scene * (limited / peak)
