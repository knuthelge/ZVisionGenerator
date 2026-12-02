"""Tests for reading a picture as a working copy and encoding it back as a PNG."""

from __future__ import annotations

import io

import pytest
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from tests._images import SIDEWAYS_UPRIGHT_SIZE, display_p3_profile, is_bluish, is_reddish, write_sideways_photo
from zvisiongenerator.utils.derived_image import encode_png, read_working_copy
from zvisiongenerator.utils.provenance import embed_png_config

_REFUSAL = "can't be tidied: "


def test_a_sideways_photo_comes_back_upright_with_no_config(tmp_path):
    path = tmp_path / "phone.jpg"
    write_sideways_photo(path)

    working, prompt, config = read_working_copy(path, refusal=_REFUSAL)

    assert working.size == SIDEWAYS_UPRIGHT_SIZE
    assert is_reddish(working.getpixel((10, 2))) and is_bluish(working.getpixel((10, 37)))
    assert prompt is None
    assert config is None


def test_a_png_returns_its_prompt_and_recorded_config(tmp_path):
    path = tmp_path / "a.png"
    info = PngInfo()
    info.add_text("Description", "a red lake")
    embed_png_config(info, {"model": "m"})
    Image.new("RGB", (4, 4)).save(path, pnginfo=info)

    _, prompt, config = read_working_copy(path, refusal=_REFUSAL)

    assert prompt == "a red lake"
    assert config == {"model": "m"}


def test_a_picture_with_a_colour_profile_comes_back_without_it(tmp_path):
    path = tmp_path / "p3.png"
    Image.new("RGBA", (4, 4), (60, 180, 90, 128)).save(path, icc_profile=display_p3_profile())

    working, _, _ = read_working_copy(path, refusal=_REFUSAL)

    assert "icc_profile" not in working.info
    assert working.mode == "RGBA"


def test_the_file_is_closed_and_the_mode_is_rgb_or_rgba(tmp_path):
    Image.new("L", (4, 4), 9).save(tmp_path / "grey.png")
    Image.new("LA", (4, 4), (9, 100)).save(tmp_path / "grey_alpha.png")

    assert read_working_copy(tmp_path / "grey.png", refusal=_REFUSAL)[0].mode == "RGB"
    assert read_working_copy(tmp_path / "grey_alpha.png", refusal=_REFUSAL)[0].mode == "RGBA"
    (tmp_path / "grey.png").unlink()


def test_a_missing_file_is_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_working_copy(tmp_path / "gone.png", refusal=_REFUSAL)


def test_an_unreadable_file_is_refused_with_the_given_verb(tmp_path):
    path = tmp_path / "bad.png"
    path.write_bytes(b"not an image")

    with pytest.raises(ValueError, match=r"^bad\.png can't be tidied: the file isn't a readable image\.$"):
        read_working_copy(path, refusal=_REFUSAL)


@pytest.mark.parametrize("mode", ["I", "F"])
def test_a_wide_pixel_format_is_refused_with_the_given_verb(tmp_path, mode):
    path = tmp_path / "wide.tif"
    Image.new(mode, (4, 4)).save(path)

    with pytest.raises(ValueError, match=rf"^wide\.tif can't be tidied: its pixel format \({mode}\) isn't supported\.$"):
        read_working_copy(path, refusal=_REFUSAL)


def test_encode_png_carries_prompt_and_config(tmp_path):
    image = Image.new("RGB", (4, 4), (1, 2, 3))

    data = encode_png(image, image.getexif(), "a red lake", {"model": "m"})

    path = tmp_path / "out.png"
    path.write_bytes(data)
    _, prompt, config = read_working_copy(path, refusal=_REFUSAL)
    assert prompt == "a red lake"
    assert config == {"model": "m"}
    assert Image.open(io.BytesIO(data)).getpixel((0, 0)) == (1, 2, 3)
