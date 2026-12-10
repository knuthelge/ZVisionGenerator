"""What an extend-data box holds: the last latent frames of an H3 clip and the colour curves of a match.

The bytes are a safetensors file. The frame count of the file the data belongs to sits in its metadata, so data
copied to a different clip is rejected.
"""

from __future__ import annotations

import json
import struct
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from safetensors.numpy import load as _load_tensors
from safetensors.numpy import save as _save_tensors

from zvisiongenerator.processing.color_match import apply_color_curves, color_curves
from zvisiongenerator.utils.extend_data import append_extend_data, read_extend_data
from zvisiongenerator.utils.h3_memory import H3_TAIL_LATENT_FRAMES

if TYPE_CHECKING:
    from zvisiongenerator.core.video_types import ExtendSource

__all__ = ["MATCH_FRAMES", "H3Tail", "extend_color_curves", "pack_h3_tail", "recolor_frames", "save_h3_tail", "unpack_h3_tail", "usable_h3_tail"]

# The carried frames a colour match measures: the first 17 of the window, before the cross-fade into the new frames.
MATCH_FRAMES = 17
_LATENT_CHANNELS = 24
_FULL_STRIDE = 16
_HALF_STRIDE = 32
_CURVES_SHAPE = (3, 256)
_FRAME_COUNT_KEY = "frame_count"


@dataclass(frozen=True, eq=False)
class H3Tail:
    """The last 7 latent frames of an H3 clip, and the curves of a colour match when one was made."""

    # float16 (24, 7, height / 16, width / 16)
    full: np.ndarray
    # float16 (24, 7, height / 32, width / 32), upscaled clips only
    half: np.ndarray | None = None
    # uint8 (3, 256), after a colour match
    curves: np.ndarray | None = None


def pack_h3_tail(tail: H3Tail, *, frame_count: int) -> bytes:
    """Serialise *tail* as safetensors; *frame_count* is the frame count of the file that will carry the bytes."""
    tensors = {"full": tail.full, "half": tail.half, "curves": tail.curves}
    present = {name: np.ascontiguousarray(array) for name, array in tensors.items() if array is not None}
    return _save_tensors(present, metadata={_FRAME_COUNT_KEY: str(frame_count)})


def save_h3_tail(path: Path, tail: H3Tail | None, *, frame_count: int) -> None:
    """Append *tail* to the video at *path* as its extend data; *frame_count* is the frame count of the file that keeps it. ``None`` stores nothing."""
    if tail is not None:
        append_extend_data(path, pack_h3_tail(tail, frame_count=frame_count))


def unpack_h3_tail(data: bytes, *, width: int, height: int, frame_count: int) -> H3Tail | None:
    """Return the tail in *data* when it belongs to a clip of this size and length, else ``None``."""
    try:
        if _stored_frame_count(data) != frame_count:
            return None
        tensors = _load_tensors(data)
    except Exception:  # noqa: BLE001 - any unreadable data is simply not usable
        return None
    if not tensors.keys() <= {"full", "half", "curves"}:
        return None
    full, half, curves = tensors.get("full"), tensors.get("half"), tensors.get("curves")
    if not _has_layout(full, np.float16, (_LATENT_CHANNELS, H3_TAIL_LATENT_FRAMES, height // _FULL_STRIDE, width // _FULL_STRIDE)):
        return None
    if half is not None and not _has_layout(half, np.float16, (_LATENT_CHANNELS, H3_TAIL_LATENT_FRAMES, height // _HALF_STRIDE, width // _HALF_STRIDE)):
        return None
    if curves is not None and not _has_layout(curves, np.uint8, _CURVES_SHAPE):
        return None
    return H3Tail(full=full, half=half, curves=curves)


def usable_h3_tail(source: ExtendSource, *, upscale: bool = False) -> H3Tail | None:
    """Return the tail stored in *source*'s file when it fits the clip, or ``None``.

    With *upscale*, a tail without ``half`` is not usable.
    """
    data = read_extend_data(source.path)
    if data is None:
        return None
    tail = unpack_h3_tail(data, width=source.width, height=source.height, frame_count=source.frame_count)
    if tail is None or (upscale and tail.half is None):
        return None
    return tail


def extend_color_curves(stored: H3Tail | None, given: np.ndarray, decoded: np.ndarray) -> np.ndarray | None:
    """Return the colour curves to apply to the new frames of an Extend window: the source's stored ones, or else measured.

    A source with stored latents (*stored*) has its own curves, or none, and they are used as they are. Without stored
    latents the tail was encoded, which shifts the tone, so the curves map the first ``MATCH_FRAMES`` *decoded* frames of the
    window back to the *given* frames of the source they were made from.
    """
    if stored is not None:
        return stored.curves
    return color_curves(given[:MATCH_FRAMES], decoded[:MATCH_FRAMES])


def recolor_frames(frames: Iterable[np.ndarray], curves: np.ndarray | None) -> Iterable[np.ndarray]:
    """Return *frames* mapped through *curves*, or as they are when there are none."""
    return frames if curves is None else (apply_color_curves(frame, curves) for frame in frames)


def _has_layout(array: np.ndarray | None, dtype: type, shape: tuple[int, ...]) -> bool:
    """Return whether *array* is present with exactly this dtype and shape."""
    return array is not None and array.dtype == dtype and array.shape == shape


def _stored_frame_count(data: bytes) -> int | None:
    """Read the frame count from the safetensors header of *data*, or ``None`` when it is missing."""
    (header_size,) = struct.unpack("<Q", data[:8])
    metadata = json.loads(data[8 : 8 + header_size]).get("__metadata__", {})
    text = metadata.get(_FRAME_COUNT_KEY)
    return int(text) if text is not None else None
