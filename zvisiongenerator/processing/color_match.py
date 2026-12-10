"""Undo the tone change a clip's decoded frames picked up, as one lookup curve per colour channel."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

__all__ = ["apply_color_curves", "color_curves"]

_BIN_WIDTH = 16
_BINS = 256 // _BIN_WIDTH
_MIN_PIXELS = 2000
_LEVELS = np.arange(256)
_BIN_CENTRES = np.arange(_BINS) * _BIN_WIDTH + (_BIN_WIDTH - 1) / 2


def color_curves(given: Iterable[np.ndarray], decoded: Iterable[np.ndarray]) -> np.ndarray:
    """Return the curves that map the *decoded* frames' tone back to the *given* frames' tone.

    Each channel's curve holds, per input level, the level to put there. It is the identity plus the mean of
    ``given - decoded`` in 16 bins of 16 levels by decoded value; bins of 2,000 pixels or fewer are left out and the
    curve is interpolated between the rest. A channel with no bin left stays the identity.

    Args:
        given: uint8 ``(height, width, 3)`` frames with the wanted tone.
        decoded: the same frames after the change to undo, in the same order.

    Returns:
        A uint8 array of shape ``(3, 256)``.

    Raises:
        ValueError: A pair of frames differs in shape or is not RGB, or the two sequences differ in length.
    """
    counts = np.zeros((3, _BINS), dtype=np.int64)
    sums = np.zeros((3, _BINS), dtype=np.float64)
    for want, have in zip(given, decoded, strict=True):
        want, have = np.asarray(want), np.asarray(have)
        if want.shape != have.shape or want.ndim != 3 or want.shape[-1] != 3:
            raise ValueError(f"frames must be matching (height, width, 3) arrays, got {want.shape} and {have.shape}")
        for channel in range(3):
            source = have[..., channel].ravel()
            change = want[..., channel].ravel().astype(np.float32) - source
            bins = source // _BIN_WIDTH
            counts[channel] += np.bincount(bins, minlength=_BINS)
            sums[channel] += np.bincount(bins, weights=change, minlength=_BINS)
    curves = np.empty((3, 256), dtype=np.uint8)
    for channel in range(3):
        used = counts[channel] > _MIN_PIXELS
        change = np.zeros(256)
        if used.any():
            means = sums[channel][used] / counts[channel][used]
            change = np.interp(_LEVELS, _BIN_CENTRES[used], means)
        curves[channel] = np.clip(np.rint(_LEVELS + change), 0, 255)
    return curves


def apply_color_curves(frame: np.ndarray, curves: np.ndarray) -> np.ndarray:
    """Return the uint8 ``(height, width, 3)`` *frame* with each channel mapped through its row of *curves*."""
    out = np.empty_like(frame)
    for channel in range(3):
        out[..., channel] = curves[channel][frame[..., channel]]
    return out
