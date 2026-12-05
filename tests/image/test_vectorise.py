"""Tests for tracing a picture to SVG: the kind and slider mapping, alpha handling and the tracer's failure."""

from __future__ import annotations

import re

import numpy as np
import pytest
import vtracer
from PIL import Image, ImageDraw

from zvisiongenerator.processing.vectorise import MAX_TRACE_PIXELS, VectoriseSettings, kind_config, vectorise

DEFAULTS = {
    "illustration": VectoriseSettings("illustration", 16, 7, 4),
    "logo": VectoriseSettings("logo", 6, 5, 6),
    "line_art": VectoriseSettings("line_art", 2, 7, 4),
    "poster": VectoriseSettings("poster", 64, 4, 4),
}
COLOUR_KINDS = ("illustration", "logo", "poster")


def _blocks(size: tuple[int, int] = (48, 32), mode: str = "RGB") -> Image.Image:
    """Return a picture of three flat colour blocks, so every kind finds shapes."""
    image = Image.new("RGB", size, (250, 250, 250))
    draw = ImageDraw.Draw(image)
    draw.rectangle((4, 4, size[0] // 2, size[1] - 5), fill=(200, 20, 30))
    draw.rectangle((size[0] // 2 + 4, 8, size[0] - 5, size[1] // 2), fill=(20, 40, 200))
    return image.convert(mode)


def _view_box(svg: str) -> str:
    match = re.search(r'viewBox="([^"]*)"', svg)
    assert match is not None
    return match.group(1)


def _soft_disc(size: int = 64, *, threshold: bool) -> Image.Image:
    """Return a red disc whose alpha falls from 255 to 0 over radius 18 to 26, optionally thresholded at 128."""
    yy, xx = np.mgrid[:size, :size]
    radius = np.hypot(xx - size / 2 + 0.5, yy - size / 2 + 0.5)
    alpha = np.clip((26 - radius) / 8, 0, 1) * 255
    alpha = np.where(alpha < 128, 0, 255) if threshold else alpha
    rgba = np.zeros((size, size, 4), dtype=np.uint8)
    rgba[..., 0] = 220
    rgba[..., 3] = alpha.astype(np.uint8)
    return Image.fromarray(rgba, "RGBA")


class TestKindConfig:
    @pytest.mark.parametrize(
        ("kind", "expected"),
        [
            pytest.param("illustration", {"max_colors": 16, "filter_speckle": 4, "simplify": 1.0}, id="illustration"),
            pytest.param("logo", {"color_precision": 8, "hierarchical": "cutout", "optimize": 2, "max_colors": 6, "filter_speckle": 8, "simplify": 1.5}, id="logo"),
            pytest.param("line_art", {"clustering": "bw", "adaptive": True, "filter_speckle": 4, "simplify": 1.0}, id="line art"),
            pytest.param("poster", {"color_precision": 8, "layer_difference": 48, "corner_threshold": 180, "max_colors": 64, "filter_speckle": 10, "simplify": 1.0}, id="poster"),
        ],
    )
    def test_each_kind_maps_its_defaults_to_tracer_settings(self, kind, expected):
        assert kind_config(DEFAULTS[kind]) == expected

    def test_zero_smoothness_turns_simplifying_off(self):
        assert kind_config(VectoriseSettings("illustration", 16, 7, 0))["simplify"] is None

    def test_detail_runs_from_coarse_to_fine(self):
        coarse = kind_config(VectoriseSettings("illustration", 16, 0, 4))["filter_speckle"]
        fine = kind_config(VectoriseSettings("illustration", 16, 10, 4))["filter_speckle"]

        assert (coarse, fine) == (32, 1)


class TestSettings:
    @pytest.mark.parametrize(
        "fields",
        [
            pytest.param(("illustration", True, 7, 4), id="bool colours"),
            pytest.param(("illustration", 16, False, 4), id="bool detail"),
            pytest.param(("illustration", 16, 7, -1), id="negative smoothness"),
            pytest.param(("illustration", 65, 7, 4), id="colours over"),
            pytest.param(("illustration", 1, 7, 4), id="colours under"),
            pytest.param(("illustration", 16, 11, 4), id="detail over"),
            pytest.param(("illustration", "5", 7, 4), id="text colours"),
            pytest.param(("illustration", 5.0, 7, 4), id="float colours"),
            pytest.param(("sketch", 16, 7, 4), id="unknown kind"),
        ],
    )
    def test_a_bad_value_is_refused(self, fields):
        with pytest.raises(ValueError):
            VectoriseSettings(*fields)


class TestVectorise:
    @pytest.mark.parametrize("kind", DEFAULTS)
    def test_an_rgb_picture_keeps_its_size_and_traces_shapes(self, kind):
        result = vectorise(_blocks(), DEFAULTS[kind])

        assert 'width="48" height="32"' in result.svg
        assert _view_box(result.svg) == "0 0 48 32"
        assert result.shapes == result.svg.count("<path") > 0

    @pytest.mark.parametrize("kind", COLOUR_KINDS)
    def test_a_colour_kind_frames_a_transparent_picture_and_views_the_original_area(self, kind):
        result = vectorise(_blocks(mode="RGBA"), DEFAULTS[kind])

        assert 'width="48" height="32"' in result.svg
        assert _view_box(result.svg) == "1 1 48 32"

    def test_line_art_of_a_transparent_picture_is_not_framed(self):
        result = vectorise(_blocks(mode="RGBA"), DEFAULTS["line_art"])

        assert _view_box(result.svg) == "0 0 48 32"

    @pytest.mark.parametrize("kind", COLOUR_KINDS)
    def test_a_hole_in_a_picture_is_not_painted(self, kind):
        pixels = np.zeros((64, 64, 4), dtype=np.uint8)
        pixels[..., :3] = (30, 160, 60)
        pixels[..., 3] = 255
        pixels[20:40, 20:40] = (255, 0, 255, 0)

        result = vectorise(Image.fromarray(pixels, "RGBA"), DEFAULTS[kind])

        assert "#FF00FF" not in result.svg.upper()
        assert result.shapes > 0

    @pytest.mark.parametrize("kind", ("illustration", "line_art"))
    def test_a_soft_edge_traces_like_the_edge_thresholded_at_half(self, kind):
        soft = vectorise(_soft_disc(threshold=False), DEFAULTS[kind])
        hard = vectorise(_soft_disc(threshold=True), DEFAULTS[kind])

        assert soft.svg == hard.svg

    def test_line_art_of_a_transparent_picture_is_traced_over_white(self):
        pixels = np.array(_blocks(mode="RGBA"))
        pixels[:6, :, 3] = 0
        pixels[6:9, :, 3] = 200
        thresholded = pixels.copy()
        thresholded[..., 3] = np.where(pixels[..., 3] < 128, 0, 255)
        over_white = Image.alpha_composite(Image.new("RGBA", (48, 32), (255, 255, 255, 255)), Image.fromarray(thresholded, "RGBA"))

        traced = vectorise(Image.fromarray(pixels, "RGBA"), DEFAULTS["line_art"])

        assert traced.svg == vectorise(over_white.convert("RGB"), DEFAULTS["line_art"]).svg

    def test_a_large_picture_is_scaled_to_a_megapixel(self):
        result = vectorise(Image.new("RGBA", (3000, 1500), (40, 90, 200, 255)), DEFAULTS["logo"])

        width, height = (int(value) for value in re.search(r'width="(\d+)" height="(\d+)"', result.svg).groups())
        assert MAX_TRACE_PIXELS * 0.99 < width * height <= MAX_TRACE_PIXELS
        assert _view_box(result.svg) == f"1 1 {width} {height}"

    def test_a_picture_with_no_opaque_pixel_is_a_tracer_failure(self):
        with pytest.raises(RuntimeError, match="The tracer failed"):
            vectorise(Image.new("RGBA", (16, 16), (0, 0, 0, 0)), DEFAULTS["illustration"])

    def test_a_tracer_panic_becomes_a_runtime_error(self, monkeypatch):
        class PanicException(BaseException):
            pass

        def panic(*_args, **_kwargs):
            raise PanicException("boom")

        monkeypatch.setattr(vtracer.Config, "convert_pixels", panic)

        with pytest.raises(RuntimeError, match="The tracer failed: boom"):
            vectorise(_blocks(), DEFAULTS["illustration"])

    def test_another_base_exception_passes_through(self, monkeypatch):
        def interrupt(*_args, **_kwargs):
            raise KeyboardInterrupt

        monkeypatch.setattr(vtracer.Config, "convert_pixels", interrupt)

        with pytest.raises(KeyboardInterrupt):
            vectorise(_blocks(), DEFAULTS["illustration"])

    def test_an_svg_without_a_size_is_a_tracer_failure(self, monkeypatch):
        monkeypatch.setattr(vtracer.Config, "convert_pixels", lambda *_args, **_kwargs: "<svg></svg>")

        with pytest.raises(RuntimeError, match="without a size"):
            vectorise(_blocks(), DEFAULTS["illustration"])
