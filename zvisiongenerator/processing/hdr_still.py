"""The HLG to SDR conversion of a still, written as a 3D LUT that ffmpeg's ``lut3d`` filter applies.

ffmpeg's own HLG chain (``zscale`` to linear light) applies the HLG system gamma to each channel alone, where BT.2100's
OOTF scales all three by the luminance's gain, so saturated colours come out too strong and clip. The LUT takes the HLG
signal (BT.2020 RGB) through the exact HLG EOTF at 1000 nits and ``hdr_curve.sdr_codes``, the reverse of the Natural curve,
so a still of an HDR copy lands close to the SDR picture it was made from and an HLG clip from elsewhere is mapped down the same way.
"""

from __future__ import annotations

__all__ = ["CUBE_SIZE", "hlg_to_sdr_cube"]

CUBE_SIZE = 33
"""Grid points per channel: the stills stay within a few codes of the exact conversion, and the file is under a megabyte."""


def hlg_to_sdr_cube(size: int = CUBE_SIZE) -> str:
    """Return the ``.cube`` text of the 3D LUT from HLG signal RGB (BT.2020) to SDR codes (BT.709, BT.1886).

    The LUT's input and output are full-range ``[0, 1]`` RGB. Red varies fastest in the table, as the format has it.

    Args:
        size: Grid points per channel.
    """
    import torch

    from zvisiongenerator.processing.hdr_curve import hlg_eotf, sdr_codes, to_bt709

    axis = torch.linspace(0, 1, size, dtype=torch.float64)
    blue, green, red = torch.meshgrid(axis, axis, axis, indexing="ij")
    signal = torch.stack([red, green, blue]).reshape(1, 3, size, size * size)
    rows = sdr_codes(to_bt709(hlg_eotf(signal))).reshape(3, -1).T.tolist()
    return "\n".join([f"LUT_3D_SIZE {size}", *(f"{r:.6f} {g:.6f} {b:.6f}" for r, g, b in rows)]) + "\n"
