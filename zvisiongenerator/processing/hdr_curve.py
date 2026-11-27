"""The curve of an HDR copy's Natural look: SDR codes to display light in nits, and display light to an HLG signal.

The curve follows ITU-R BT.2446-1 Method B. The SDR picture is linearised with BT.1886, doubled to the 203-nit reference
white, and expanded above a knee so that SDR white reaches 1000 nits before a soft cap. The gain is applied to the three
channels alike, so the colour ratios are kept. The result is encoded with the exact BT.2100 inverse HLG EOTF at 1000 nits. The reverse direction (``hlg_eotf``,
``to_bt709`` and ``sdr_codes``) turns an HLG signal back into the SDR codes the curve would have been made from.

Every function is pure torch on float tensors of shape ``(B, 3, H, W)`` (or ``(B, 1, H, W)`` for a luminance) and runs on
whatever device the tensors are on.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

__all__ = [
    "KNEE",
    "MULT",
    "display_nits",
    "hlg_eotf",
    "hlg_oetf",
    "hlg_scene_light",
    "hlg_signal",
    "luminance",
    "luminance_gain",
    "mult_for_peak",
    "sdr_codes",
    "to_bt2020",
    "to_bt709",
    "tone_nits",
]

# The knee as an SDR signal level: the curve leaves the plain doubled mapping above it.
KNEE = 0.70
# The exponent of the gamma compensation, and the 200-nit scale it ends at (the doubled 100-nit SDR white).
_GAMMA_ADJ = 1.15
_SCALE = 200.0
# The quadratic blend around the knee spans this share of the knee's own light.
_BLEND = 0.15
# The peak of the HLG signal in nits, and the nits where the soft cap starts and its range.
_PEAK = 1000.0
_CAP_START = 800.0
_CAP_RANGE = 200.0
# The BT.2100 system gamma of a 1000-nit display.
_SYSTEM_GAMMA = 1.2
# BT.709 luminance weights, the BT.709 to BT.2020 primaries matrix and BT.2020 luminance weights.
_W709 = (0.2126, 0.7152, 0.0722)
_W2020 = (0.2627, 0.678, 0.0593)
_R709_2020 = (
    (0.6274038959346991, 0.329283038377884, 0.0433130656874172),
    (0.06909728935823205, 0.9195403950754583, 0.011362315566309178),
    (0.01639143887515023, 0.08801330787722578, 0.8955952532476243),
)
# The BT.2100 HLG OETF constants.
_HLG_A, _HLG_B, _HLG_C = 0.17883277, 0.28466892, 0.55991073


def mult_for_peak(knee: float, peak: float, gamma_adj: float = _GAMMA_ADJ, scale: float = _SCALE) -> float:
    """Return the multiplier above the knee that sends SDR white (signal 1.0) to *peak* nits before the soft cap.

    Args:
        knee: The knee as an SDR signal level.
        peak: The nits SDR white should reach.
        gamma_adj: The exponent of the gamma compensation.
        scale: The nits the doubled mapping gives SDR white.
    """
    knee_nits = scale * (knee**2.4) ** gamma_adj
    return 1.0 + (peak - scale) / (scale - knee_nits)


MULT = mult_for_peak(KNEE, _PEAK)
"""The multiplier of Natural's curve: 7.386 for the knee at 0.70 and a peak of 1000 nits."""


def luminance(lin: torch.Tensor) -> torch.Tensor:
    """Return the BT.709 luminance of linear light ``(B, 3, H, W)`` as ``(B, 1, H, W)``."""
    return (lin * _column(_W709, lin)).sum(1, keepdim=True)


def to_bt2020(rgb709: torch.Tensor) -> torch.Tensor:
    """Convert linear BT.709 light ``(B, 3, H, W)`` to linear BT.2020."""
    import torch

    return torch.einsum("ij,bjhw->bihw", _matrix(_R709_2020, rgb709), rgb709)


def tone_nits(y: torch.Tensor) -> torch.Tensor:
    """Return the HDR luminance in nits that the curve gives SDR luminance *y* (nits of a 100-nit display).

    Doubles to the 203-nit reference white with the gamma compensation, lifts everything above the knee by ``MULT``
    through a quadratic blend, and rolls the result off softly above 800 nits.
    """
    import torch

    u = _SCALE * (y / 100.0).clamp(min=0) ** _GAMMA_ADJ
    knee_nits = _SCALE * (KNEE**2.4) ** _GAMMA_ADJ
    out = u + (MULT - 1.0) * _smooth_relu(u - knee_nits, _BLEND * knee_nits)
    return torch.where(out <= _CAP_START, out, _CAP_START + _CAP_RANGE * (1 - torch.exp(-(out - _CAP_START) / _CAP_RANGE)))


def luminance_gain(y: torch.Tensor) -> torch.Tensor:
    """Return the gain the curve applies to light of SDR luminance *y* (nits of a 100-nit display)."""
    return tone_nits(y) / y.clamp(min=1e-6)


def display_nits(codes: torch.Tensor) -> torch.Tensor:
    """Return the display light in nits, BT.709 primaries, of SDR codes in ``[0, 1]`` read as BT.1886 content.

    The gain is the luminance's alone, so the ratios between the channels are those of the SDR picture.
    """
    lin = codes.clamp(0, 1) ** 2.4
    return lin * 100.0 * luminance_gain(luminance(lin) * 100.0)


def hlg_scene_light(display2020: torch.Tensor) -> torch.Tensor:
    """Return the HLG scene light of BT.2020 display light in nits: the BT.2100 inverse OOTF of a 1000-nit display."""
    yd = (display2020 * _column(_W2020, display2020)).sum(1, keepdim=True).clamp(min=1e-6)
    ys = (yd / _PEAK) ** (1.0 / _SYSTEM_GAMMA)
    return display2020 / (_PEAK * ys ** (_SYSTEM_GAMMA - 1.0))


def hlg_display_light(scene: torch.Tensor) -> torch.Tensor:
    """Return the display light in nits of HLG scene light (BT.2020): the BT.2100 OOTF of a 1000-nit display, whose gain is set by the luminance alone."""
    ys = (scene * _column(_W2020, scene)).sum(1, keepdim=True).clamp(min=1e-6)
    return scene * (_PEAK * ys ** (_SYSTEM_GAMMA - 1.0))


def hlg_inverse_oetf(signal: torch.Tensor) -> torch.Tensor:
    """Return the scene light of a BT.2100 HLG signal in ``[0, 1]``."""
    import torch

    signal = signal.clamp(0, 1)
    return torch.where(signal <= 0.5, signal * signal / 3.0, (torch.exp((signal - _HLG_C) / _HLG_A) + _HLG_B) / 12.0)


def hlg_eotf(signal: torch.Tensor) -> torch.Tensor:
    """Return the display light in nits (BT.2020 primaries) of an HLG signal: the exact BT.2100 HLG EOTF at 1000 nits, the reverse of ``hlg_signal`` up to the primaries."""
    return hlg_display_light(hlg_inverse_oetf(signal))


def to_bt709(rgb2020: torch.Tensor) -> torch.Tensor:
    """Convert linear BT.2020 light ``(B, 3, H, W)`` to linear BT.709, which may leave channels below 0 for colours outside BT.709."""
    import torch

    return torch.einsum("ij,bjhw->bihw", torch.linalg.inv(_matrix(_R709_2020, rgb2020)), rgb2020)


def sdr_codes(nits709: torch.Tensor) -> torch.Tensor:
    """Return the SDR codes in ``[0, 1]`` (BT.1886 content) whose ``display_nits`` is the light *nits709*, which has BT.709 primaries.

    The luminance goes back through the inverse of ``tone_nits`` and the three channels share its gain, as in ``display_nits``,
    so light that did not come from the curve (an HLG clip that was not made here) is mapped down the same way. Light the
    curve cannot reach (above its soft cap) and colours outside BT.709 clip to the codes' range.
    """
    nits = nits709.clamp(min=0)
    y = luminance(nits).clamp(min=1e-6)
    return (nits * (_inverse_tone_nits(y) / y) / 100.0).clamp(0, 1) ** (1.0 / 2.4)


def _inverse_tone_nits(nits: torch.Tensor) -> torch.Tensor:
    """Return the SDR luminance in nits of a 100-nit display that ``tone_nits`` lifts to *nits*, by bisection (the curve rises throughout); *nits* above the curve's reach give 100."""
    import torch

    low, high = torch.zeros_like(nits), torch.full_like(nits, 100.0)
    for _ in range(40):
        mid = (low + high) / 2.0
        below = tone_nits(mid) < nits
        low, high = torch.where(below, mid, low), torch.where(below, high, mid)
    return (low + high) / 2.0


def hlg_oetf(scene: torch.Tensor) -> torch.Tensor:
    """Return the BT.2100 HLG signal in ``[0, 1]`` of scene light."""
    import torch

    low = torch.sqrt((3.0 * scene).clamp(min=0))
    high = _HLG_A * torch.log((12.0 * scene - _HLG_B).clamp(min=1e-12)) + _HLG_C
    return torch.where(scene <= 1 / 12, low, high).clamp(0, 1)


def hlg_signal(nits709: torch.Tensor) -> torch.Tensor:
    """Return the HLG signal (BT.2020) of display light in nits with BT.709 primaries: the exact BT.2100 inverse HLG EOTF at 1000 nits."""
    return hlg_oetf(hlg_scene_light(to_bt2020(nits709).clamp(min=0)))


def _smooth_relu(d: torch.Tensor, w: float | torch.Tensor) -> torch.Tensor:
    """Return 0 up to ``-w``, *d* from ``w`` on, and the quadratic blend ``(d + w)^2 / (4 w)`` between."""
    import torch

    return torch.where(d <= -w, torch.zeros_like(d), torch.where(d >= w, d, (d + w) ** 2 / (4 * w)))


def _column(values: tuple[float, ...], like: torch.Tensor) -> torch.Tensor:
    """Return *values* as a ``(1, n, 1, 1)`` tensor of *like*'s dtype and device, to weigh the channels of a ``(B, n, H, W)`` tensor."""
    import torch

    return torch.tensor(values, dtype=like.dtype, device=like.device).view(1, -1, 1, 1)


def _matrix(rows: tuple[tuple[float, ...], ...], like: torch.Tensor) -> torch.Tensor:
    """Return *rows* as a tensor of *like*'s dtype and device."""
    import torch

    return torch.tensor(rows, dtype=like.dtype, device=like.device)
