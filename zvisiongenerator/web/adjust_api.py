"""Validate an Adjust request from the viewer and save the adjusted picture, as a copy or over the original."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from zvisiongenerator.processing.adjust import MIX_NAMES, SETTING_MAX, SETTING_MIN, LightSettings, adjust_light
from zvisiongenerator.processing.reframe import CropBox, Reframe, reframe
from zvisiongenerator.utils.atomic_write import write_bytes_atomic, write_new_file
from zvisiongenerator.utils.derived_image import encode_png, read_working_copy
from zvisiongenerator.utils.filename import derived_stem
from zvisiongenerator.utils.provenance import with_copied_from

SAVE_COPY = "copy"
SAVE_REPLACE = "replace"
_SAVE_CHOICES = (SAVE_COPY, SAVE_REPLACE)
_ROTATIONS = (0, 90, 180, 270)
_LIGHT_FIELDS = ("exposure", "contrast", "highlights", "shadows", "saturation", "vibrance", "warmth", *(f"mix_{name}" for name in MIX_NAMES))
_CROP_FIELDS = ("x", "y", "width", "height")
_COPY_TAG = "adjusted"
NOTHING_TO_SAVE = "Nothing to save: no adjustment is set."
ONLY_PNG_REPLACED = "Only PNG files can be replaced; use Save as copy."
_REFUSAL = "can't be adjusted: "


@dataclass(frozen=True)
class AdjustRequest:
    """A validated Adjust request: which picture, how to save it, and the framing and colour to apply."""

    asset_id: str
    save: str
    frame: Reframe
    light: LightSettings


def adjust_json_request(body: object) -> AdjustRequest:
    """Validate the JSON *body* of an Adjust request.

    Raises:
        ValueError: If the body is not an object, a field is missing or out of range, or nothing differs from neutral.
    """
    if not isinstance(body, Mapping):
        raise ValueError("Request body must be a JSON object.")
    asset_id = body.get("asset_id")
    if not isinstance(asset_id, str) or not asset_id.strip():
        raise ValueError("Field 'asset_id' must be a non-empty string.")
    save = body.get("save")
    if save not in _SAVE_CHOICES:
        raise ValueError('Field \'save\' must be "copy" or "replace".')
    rotate = body.get("rotate", 0)
    if isinstance(rotate, bool) or rotate not in _ROTATIONS:
        raise ValueError("Field 'rotate' must be 0, 90, 180 or 270.")
    flip = body.get("flip", False)
    if not isinstance(flip, bool):
        raise ValueError("Field 'flip' must be true or false.")
    frame = Reframe(rotate=rotate, flip=flip, crop=_crop_field(body.get("crop")))
    light = LightSettings(**{name: _slider_field(body, name) for name in _LIGHT_FIELDS})
    if frame == Reframe() and light.is_neutral:
        raise ValueError(NOTHING_TO_SAVE)
    return AdjustRequest(asset_id=asset_id, save=save, frame=frame, light=light)


def _slider_field(body: Mapping[str, Any], name: str) -> int:
    value = body.get(name, 0)
    if isinstance(value, bool) or not isinstance(value, int) or not SETTING_MIN <= value <= SETTING_MAX:
        raise ValueError(f"Field '{name}' must be an integer from {SETTING_MIN} to {SETTING_MAX}.")
    return value


def _crop_field(value: object) -> CropBox | None:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise ValueError("Field 'crop' must be null or an object with x, y, width and height.")
    parts: dict[str, int] = {}
    for name in _CROP_FIELDS:
        part = value.get(name)
        least = 0 if name in ("x", "y") else 1
        if isinstance(part, bool) or not isinstance(part, int) or part < least:
            raise ValueError(f"Field 'crop.{name}' must be an integer of {least} or more.")
        parts[name] = part
    return CropBox(**parts)


def save_adjusted(source: Path, request: AdjustRequest) -> Path:
    """Apply *request* to the picture at *source* and save it as ``<name>_adjusted.png`` beside it, or over it.

    Copy and replace both write a PNG. A copy records where it came from in its settings; a replace keeps the
    settings as they were. The source is closed before anything is written, because Windows cannot replace an open file.

    Args:
        source: An existing image file.
        request: The validated request.

    Returns:
        The path that was written.

    Raises:
        ValueError: If the file cannot be replaced or adjusted, or the crop is outside the picture.
        FileNotFoundError: If *source* does not exist.
        OSError: If the result cannot be written.
    """
    if request.save == SAVE_REPLACE and source.suffix.lower() != ".png":
        raise ValueError(ONLY_PNG_REPLACED)
    working, prompt, config = read_working_copy(source, refusal=_REFUSAL)
    exif = working.getexif()
    framed = reframe(working, request.frame)
    adjusted = framed if request.light.is_neutral else _adjust_colour(framed, request.light)
    if request.save == SAVE_REPLACE:
        data = encode_png(adjusted, exif, prompt, config)
        write_bytes_atomic(source, data)
        return source
    config_out = None if config is None else with_copied_from(config, source)
    data = encode_png(adjusted, exif, prompt, config_out)
    stem = derived_stem(source, _COPY_TAG)
    return write_new_file(source.parent / f"{stem}.png", data, stem=stem)


def _adjust_colour(image: Image.Image, light: LightSettings) -> Image.Image:
    """Return *image* with *light* applied to its colour; alpha is carried over unchanged."""
    pixels = np.asarray(image)
    colour = adjust_light(np.ascontiguousarray(pixels[..., :3]), light)
    if image.mode == "RGBA":
        colour = np.concatenate([colour, pixels[..., 3:]], axis=2)
    return Image.fromarray(colour, image.mode)
