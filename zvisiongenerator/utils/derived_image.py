"""Read an existing picture as a working copy and write it back as a PNG, for the features that save a new picture made from one."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps
from PIL.PngImagePlugin import PngInfo

from zvisiongenerator.utils.input_images import to_srgb
from zvisiongenerator.utils.provenance import EXIF_IMAGE_DESCRIPTION, embed_png_config, image_prompt_text, read_png_config

__all__ = ["encode_png", "read_working_copy"]

# Single-channel integer and float modes carry more than 8 bits, so an 8-bit edit would quietly lose them.
_REFUSED_MODES = ("I", "F")
_REFUSED_MODE_PREFIX = "I;16"


def read_working_copy(source: Path, *, refusal: str) -> tuple[Image.Image, str | None, dict[str, Any] | None]:
    """Return the upright sRGB RGB or RGBA working copy of *source*, its prompt and its recorded settings, with the file closed.

    Args:
        source: An existing image file.
        refusal: What follows the file's name in the message of a refused file, ending in ``": "``, for example ``"can't be adjusted: "``.

    Returns:
        The working copy, the prompt saved with the image and the PNG config payload (``None`` for a file that is not a PNG).

    Raises:
        FileNotFoundError: If *source* does not exist.
        ValueError: If the file is not a readable image or its pixel format is not supported.
    """
    name = source.name
    try:
        with Image.open(source) as opened:
            if opened.mode in _REFUSED_MODES or opened.mode.startswith(_REFUSED_MODE_PREFIX):
                raise ValueError(f"{name} {refusal}its pixel format ({opened.mode}) isn't supported.")
            prompt = image_prompt_text(opened)
            config = read_png_config(source) if source.suffix.lower() == ".png" else None
            working = _normalized(to_srgb(ImageOps.exif_transpose(opened)))
            working.load()
            if working is opened:
                working = working.copy()
    except FileNotFoundError:
        raise
    except Image.UnidentifiedImageError as exc:
        raise ValueError(f"{name} {refusal}the file isn't a readable image.") from exc
    except (OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError(f"{name} {refusal}{exc}") from exc
    return working, prompt, config


def encode_png(image: Image.Image, exif: Image.Exif, prompt: str | None, config: dict[str, Any] | None) -> bytes:
    """Encode *image* as PNG bytes carrying *exif*, the prompt (text chunk and EXIF description) and the recorded settings."""
    info = PngInfo()
    if prompt is not None:
        info.add_text("Description", prompt)
        exif[EXIF_IMAGE_DESCRIPTION] = prompt
    if config is not None:
        embed_png_config(info, config)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", pnginfo=info, exif=exif.tobytes())
    return buffer.getvalue()


def _normalized(image: Image.Image) -> Image.Image:
    """Return *image* as RGBA when it has transparency and as RGB otherwise."""
    if image.mode == "La":
        image = image.convert("LA")
    return image.convert("RGBA" if image.has_transparency_data else "RGB")
