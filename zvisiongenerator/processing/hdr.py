"""Turn SDR frames into the 10-bit HLG frames of an HDR copy, one chunk at a time, in the look the user picked.

Natural converts each chunk by itself. Vivid first computes, per chunk, the colour field at half resolution (``vivid_field``),
smooths the field of the whole clip over time (``hdr_vivid.smooth_over_time``), and then converts each chunk with its slice of
the smoothed field (``hlg_yuv``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from zvisiongenerator.processing.hdr_antiband import bright_mask, deband, pack_yuv420p10
from zvisiongenerator.processing.hdr_curve import display_nits, hlg_signal
from zvisiongenerator.processing.hdr_vivid import colour_field, vivid_signal
from zvisiongenerator.utils.provenance import HDR_LOOKS

if TYPE_CHECKING:
    import torch

__all__ = ["hlg_yuv", "vivid_field"]


def hlg_yuv(frames: torch.Tensor, look: str, *, field_half: torch.Tensor | None = None) -> bytes:
    """Return *frames* converted to the bytes of planar little-endian yuv420p10 HLG frames (BT.2020, limited range).

    Args:
        frames: ``(B, H, W, 3)`` uint8 RGB frames, on the device that runs the maths.
        look: ``natural`` or ``vivid``.
        field_half: For ``vivid``, the smoothed ``(B, 2, H // 2, W // 2)`` field of these frames from
            ``hdr_vivid.smooth_over_time``, up-sampled here; unused for ``natural``.

    Raises:
        ValueError: If *look* is unknown, or ``vivid`` comes without *field_half*.
    """
    if look not in HDR_LOOKS:
        raise ValueError(f"Unknown HDR look {look!r}; use one of {', '.join(HDR_LOOKS)}.")
    if look == "vivid" and field_half is None:
        raise ValueError("The vivid look needs the smoothed field of its frames.")
    codes = _codes(frames)
    mask = bright_mask(codes)
    cin = deband(codes, mask)
    if look == "natural":
        signal = hlg_signal(display_nits(cin))
    else:
        import torch.nn.functional as functional

        field = functional.interpolate(field_half.float(), size=cin.shape[-2:], mode="bilinear", align_corners=False)
        signal = vivid_signal(cin, field)
    return pack_yuv420p10(signal, mask)


def vivid_field(frames: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return what Vivid keeps of one chunk of *frames* ``(B, H, W, 3)`` uint8 for its pass over the whole clip.

    Returns:
        The colour field (boost, then skin weight) as ``(B, 2, H // 2, W // 2)`` fp16, and the source codes as
        ``(B, 3, H // 2, W // 2)`` uint8, both averaged over 2x2 blocks.
    """
    import torch
    import torch.nn.functional as functional

    codes = _codes(frames)
    field = colour_field(deband(codes, bright_mask(codes)))
    field_half = functional.avg_pool2d(field.half(), 2)
    codes_half = functional.avg_pool2d(frames.permute(0, 3, 1, 2).float(), 2).round().to(torch.uint8)
    return field_half, codes_half


def _codes(frames: torch.Tensor) -> torch.Tensor:
    """Return uint8 ``(B, H, W, 3)`` frames as float codes ``(B, 3, H, W)`` in ``[0, 1]``."""
    return frames.permute(0, 3, 1, 2).float() / 255.0
