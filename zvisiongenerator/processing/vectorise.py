"""Trace a raster picture to SVG with VTracer: the kinds of art it handles, how a slider maps to a tracer setting, and how transparency is kept."""

from __future__ import annotations

import re
from dataclasses import dataclass

import vtracer
from PIL import Image

from zvisiongenerator.utils.input_images import fit_area

__all__ = [
    "COLOURS_MAX",
    "COLOURS_MIN",
    "DETAIL_MAX",
    "DETAIL_MIN",
    "MAX_TRACE_PIXELS",
    "SMOOTHNESS_MAX",
    "SMOOTHNESS_MIN",
    "VECTORISE_KINDS",
    "VectoriseResult",
    "VectoriseSettings",
    "kind_config",
    "vectorise",
]

VECTORISE_KINDS = ("illustration", "logo", "line_art", "poster")
COLOURS_MIN, COLOURS_MAX = 2, 64
DETAIL_MIN, DETAIL_MAX = 0, 10
SMOOTHNESS_MIN, SMOOTHNESS_MAX = 0, 10
# A larger picture is scaled down first: the trace takes seconds per megapixel and a bigger SVG only grows.
MAX_TRACE_PIXELS = 1024 * 1024

# VTracer's ``filter_speckle`` (the smallest patch, in px, that is kept) for each Detail step, from 0 (coarse) to 10 (fine).
_SPECKLE = (32, 24, 16, 12, 10, 8, 6, 4, 3, 2, 1)
# One Smoothness step is this many px of path simplification.
_SIMPLIFY_STEP = 0.25
_KIND_BASE: dict[str, dict[str, object]] = {
    "illustration": {},
    "logo": {"color_precision": 8, "hierarchical": "cutout", "optimize": 2},
    "line_art": {"clustering": "bw", "adaptive": True},
    "poster": {"color_precision": 8, "layer_difference": 48, "corner_threshold": 180},
}
# Alpha below this is background, the rest is subject; a soft edge then traces at its 50 % line.
_ALPHA_CUTOFF = 128
_SVG_SIZE = re.compile(r'(<svg\b[^>]*?)\swidth="[^"]*"\sheight="[^"]*"')


@dataclass(frozen=True)
class VectoriseSettings:
    """The kind of art to trace and the three sliders; checked on creation."""

    kind: str
    colours: int
    detail: int
    smoothness: int

    def __post_init__(self) -> None:
        """Raise ``ValueError`` for an unknown kind, a value that is not an integer or a value out of range."""
        if not isinstance(self.kind, str) or self.kind not in VECTORISE_KINDS:
            raise ValueError(f"kind must be one of {', '.join(VECTORISE_KINDS)}.")
        for name, low, high in (("colours", COLOURS_MIN, COLOURS_MAX), ("detail", DETAIL_MIN, DETAIL_MAX), ("smoothness", SMOOTHNESS_MIN, SMOOTHNESS_MAX)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
                raise ValueError(f"{name} must be an integer from {low} to {high}.")


@dataclass(frozen=True)
class VectoriseResult:
    """A traced picture: the SVG text and how many shapes it holds."""

    svg: str
    shapes: int


def kind_config(settings: VectoriseSettings) -> dict[str, object]:
    """Return the ``vtracer.Config`` keyword arguments for *settings*.

    Line art ignores Colours, because it traces in black and white.
    """
    config: dict[str, object] = dict(_KIND_BASE[settings.kind])
    config["filter_speckle"] = _SPECKLE[settings.detail]
    config["simplify"] = _SIMPLIFY_STEP * settings.smoothness if settings.smoothness else None
    if settings.kind != "line_art":
        config["max_colors"] = settings.colours
    return config


def vectorise(image: Image.Image, settings: VectoriseSettings) -> VectoriseResult:
    """Trace an RGB or RGBA *image* to SVG.

    The picture is scaled down to at most :data:`MAX_TRACE_PIXELS` first. Transparent areas stay empty in the SVG, and
    its ``viewBox`` is the picture's own size.

    Raises:
        RuntimeError: When the tracer fails, for example on a picture with no opaque pixel.
    """
    fitted = fit_area(image, MAX_TRACE_PIXELS)
    traceable, offset = _traceable(fitted, settings.kind)
    width, height = fitted.size
    try:
        svg = vtracer.Config(**kind_config(settings)).convert_pixels(traceable.tobytes(), *traceable.size)
    except BaseException as exc:
        # The tracer's Rust panic is a BaseException that only the pyo3 runtime names.
        if type(exc).__name__ != "PanicException":
            raise
        raise RuntimeError(f"The tracer failed: {exc}") from None
    svg = _with_viewbox(svg, width, height, offset)
    return VectoriseResult(svg=svg, shapes=svg.count("<path"))


def _traceable(image: Image.Image, kind: str) -> tuple[Image.Image, int]:
    """Return the RGBA picture to hand to the tracer and the offset of the picture inside it.

    Alpha is thresholded. Line art is composited over white, because its black-and-white trace ignores alpha. A colour
    kind gets a one-pixel transparent frame, so the tracer's row sampling always sees transparent pixels and keys out
    every transparent area, whatever the picture's edges are.
    """
    rgba = image.convert("RGBA")
    if image.mode != "RGBA":
        return rgba, 0
    alpha = rgba.getchannel("A").point(lambda value: 0 if value < _ALPHA_CUTOFF else 255)
    rgba.putalpha(alpha)
    if kind == "line_art":
        return Image.alpha_composite(Image.new("RGBA", rgba.size, (255, 255, 255, 255)), rgba), 0
    framed = Image.new("RGBA", (rgba.width + 2, rgba.height + 2), (0, 0, 0, 0))
    framed.paste(rgba, (1, 1))
    return framed, 1


def _with_viewbox(svg: str, width: int, height: int, offset: int) -> str:
    """Return *svg* sized *width* by *height* with a ``viewBox`` that starts at *offset*.

    Raises:
        RuntimeError: When the SVG has no ``<svg>`` head with a width and height.
    """
    head = f'width="{width}" height="{height}" viewBox="{offset} {offset} {width} {height}"'
    result, count = _SVG_SIZE.subn(lambda match: f"{match.group(1)} {head}", svg, count=1)
    if not count:
        raise RuntimeError("The tracer returned an SVG without a size.")
    return result
