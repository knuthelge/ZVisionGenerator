"""Tests for gallery metadata loading from embedded config."""

from __future__ import annotations

import json
import os
import sqlite3
import time
from contextlib import closing
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

import pytest
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from tests._paths import FIXTURES
from tests.web._helpers import ffprobe_cannot_read_files, make_web_config, write_png

from zvisiongenerator.utils import app_db
from zvisiongenerator.utils.upscale import WORK_DIR_PREFIX, upscale_output_size
from zvisiongenerator.utils.provenance import build_video_upscale_payload, embed_png_config, with_copied_from
from zvisiongenerator.web import gallery
from zvisiongenerator.web.config import WebUiDefaultModels
from zvisiongenerator.web.gallery import (
    GalleryAsset,
    build_gallery_page_json,
    filter_and_sort_assets,
    _scan_output_root,
    delete_gallery_assets,
    gallery_asset_for_output_path,
    gallery_asset_to_json,
    job_output_files,
    list_gallery_assets,
    move_gallery_assets,
    normalize_asset_id,
    output_source_folder,
    resolve_media_asset,
    resolve_output_asset_path,
)
from zvisiongenerator.web.gallery_index import GALLERY_INDEX_VERSION, GalleryIndex


@pytest.fixture(autouse=True)
def _no_ffprobe(monkeypatch):
    """List video and audio files without starting ffprobe; a test that needs a probe result patches ``gallery.ffprobe_json`` itself."""
    ffprobe_cannot_read_files(monkeypatch)


def _make_png_with_config(path: Path, payload: dict, *, size: tuple[int, int] | None = None) -> None:
    """Write a PNG with an embedded zvisiongenerator.config chunk, *size* pixels large, else as large as the config says it is (64 px a side when it names no size)."""
    width, height = payload.get("width"), payload.get("height")
    size = size or ((width, height) if isinstance(width, int) and isinstance(height, int) else (64, 64))
    img = Image.new("RGB", size, color="blue")
    info = PngInfo()
    embed_png_config(info, payload)
    img.save(path, pnginfo=info)


def _video_probe_returning(config: dict | None, *, size: tuple[int, int] | None = None):
    """Return a patch that makes the gallery's one ffprobe call report *config* as the embedded payload and *size* as the video stream."""
    tags = {"zvisiongenerator.config": json.dumps(config)} if config is not None else {}
    streams = [{"codec_type": "video", "codec_name": "h264", "width": size[0], "height": size[1], "r_frame_rate": "24/1", "avg_frame_rate": "24/1"}] if size else []
    return patch("zvisiongenerator.web.gallery.ffprobe_json", return_value={"streams": streams, "format": {"tags": tags}})


def _make_plain_png(path: Path) -> None:
    """Write a small PNG with no embedded metadata."""
    img = Image.new("RGB", (32, 32), color="red")
    img.save(path)


def _find_asset(assets: list[GalleryAsset], name: str) -> GalleryAsset:
    for asset in assets:
        if asset.name == name:
            return asset
    raise AssertionError(f"Asset {name!r} not found in gallery listing")


# ---------------------------------------------------------------------------
# Embedded PNG config is the primary metadata source
# ---------------------------------------------------------------------------


def test_embedded_png_config_drives_gallery_detail(tmp_path):
    """Gallery metadata for a PNG with embedded config should reflect that config exactly."""
    config = {
        "schema": "zvisiongenerator.config.v1",
        "workflow": "txt2img",
        "prompt": "A golden sunset over rolling hills",
        "model": "zit",
        "seed": 4242,
        "steps": 10,
        "guidance": 3.5,
        "width": 1024,
        "height": 768,
        "ratio": "4:3",
        "size": "l",
        "frame_count": None,
        "image_path": None,
        "lora": None,
    }
    img_path = tmp_path / "output.png"
    _make_png_with_config(img_path, config)

    assets = list_gallery_assets(str(tmp_path))
    asset = _find_asset(assets, "output.png")

    assert asset.prompt == "A golden sunset over rolling hills"
    assert asset.model_label == "zit"
    assert asset.seed == 4242
    assert asset.steps == 10
    assert asset.guidance == 3.5
    assert asset.width == 1024
    assert asset.height == 768
    assert asset.ratio == "4:3"
    assert asset.size == "l"
    assert asset.workflow == "txt2img"
    assert asset.reference_image_path is None
    assert asset.lora is None


def test_embedded_png_config_with_img2img_reference(tmp_path):
    """Embedded img2img config should surface the reference image path."""
    config = {
        "schema": "zvisiongenerator.config.v1",
        "workflow": "img2img",
        "prompt": "Oil painting style",
        "model": "zit",
        "seed": 99,
        "steps": 8,
        "guidance": 1.5,
        "width": 512,
        "height": 512,
        "image_path": "/home/user/ref.png",
    }
    img_path = tmp_path / "styled.png"
    _make_png_with_config(img_path, config)

    assets = list_gallery_assets(str(tmp_path))
    asset = _find_asset(assets, "styled.png")

    assert asset.workflow == "img2img"
    assert asset.reference_image_path == "/home/user/ref.png"


# ---------------------------------------------------------------------------
# Missing metadata falls back to filename / PIL image info
# ---------------------------------------------------------------------------


def test_missing_metadata_falls_back_to_the_filename_and_pil_and_an_unavailable_model(tmp_path):
    """Assets with no embedded config, or a config without a model, still have display labels and media dimensions."""
    _make_plain_png(tmp_path / "mystery_image.png")
    _make_png_with_config(tmp_path / "nomodel.png", {"schema": "zvisiongenerator.config.v1", "workflow": "txt2img", "prompt": "Sunset", "seed": 1})

    assets = list_gallery_assets(str(tmp_path))
    asset = _find_asset(assets, "mystery_image.png")

    assert asset.prompt == "mystery image"
    assert asset.model_label == "Unavailable"
    assert asset.width == 32
    assert asset.height == 32
    assert asset.seed is None
    assert asset.steps is None
    assert asset.guidance is None
    assert asset.workflow is None
    assert _find_asset(assets, "nomodel.png").model_label == "Unavailable"


# ---------------------------------------------------------------------------
# Embedded video config via a mocked ffprobe
# ---------------------------------------------------------------------------


def test_embedded_mp4_config_drives_gallery_metadata(tmp_path):
    """Gallery metadata for an MP4 should use the embedded config payload when present."""
    embedded_config = {
        "schema": "zvisiongenerator.config.v1",
        "workflow": "txt2vid",
        "prompt": "Neon city flythrough",
        "model": "ltx-8",
        "seed": 321,
        "steps": 8,
        "guidance": None,
        "width": 704,
        "height": 448,
        "ratio": None,
        "size": None,
        "frame_count": 49,
        "image_path": None,
        "lora": None,
    }
    mp4_path = tmp_path / "clip.mp4"
    mp4_path.write_bytes(b"\x00" * 8)  # Minimal placeholder; ffprobe is mocked.

    with _video_probe_returning(embedded_config):
        assets = list_gallery_assets(str(tmp_path))

    asset = _find_asset(assets, "clip.mp4")

    assert asset.prompt == "Neon city flythrough"
    assert asset.model_label == "ltx-8"
    assert asset.seed == 321
    assert asset.steps == 8
    assert asset.frame_count == 49
    assert asset.width == 704
    assert asset.height == 448
    assert asset.workflow == "txt2vid"


# ---------------------------------------------------------------------------
# Scene in the gallery JSON and Reuse params
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _no_video_file_upscale(monkeypatch):
    """Pin the platform's video file upscale off: the upscale menu is tested in ``test_web_upscale``, and this keeps the
    gallery JSON the same on every machine."""
    monkeypatch.setattr("zvisiongenerator.web.gallery.video_file_upscale_method", lambda: None)


def _reuse_web_config() -> SimpleNamespace:
    return SimpleNamespace(
        image_model_options=("zit",),
        video_model_options=("ltx-8",),
        default_models=WebUiDefaultModels(image="zit", video="ltx-8"),
        seedvr2=None,
    )


def _reuse_params(payload: dict) -> dict[str, str]:
    query = urlsplit(payload["reuse_workspace_url"].removeprefix("#")).query
    return {key: values[0] for key, values in parse_qs(query, keep_blank_values=True).items()}


def _video_reuse(tmp_path, config_overrides: dict) -> tuple[dict, dict[str, str]]:
    """Return a video asset's gallery JSON and parsed Reuse query params for an embedded config with *config_overrides*."""
    config = {"schema": "zvisiongenerator.config.v1", "workflow": "txt2vid", "model": "ltx-8", "seed": 1, "steps": 8, "frame_count": 49, **config_overrides}
    (tmp_path / "clip.mp4").write_bytes(b"\x00" * 8)
    with _video_probe_returning(config):
        asset = _find_asset(list_gallery_assets(str(tmp_path)), "clip.mp4")
    payload = gallery_asset_to_json(asset, _reuse_web_config())
    return payload, _reuse_params(payload)


def test_a_video_thumbnail_is_served_from_thumbs_while_its_url_stays_the_file(tmp_path):
    payload, _ = _video_reuse(tmp_path, {})

    assert (payload["url"], payload["thumbnail_url"]) == ("/media/clip.mp4", "/thumbs/clip.mp4")


@pytest.mark.parametrize(("parts", "auto_chain"), [(None, False), (2, True), (5, True)])
def test_reuse_of_a_new_clip_turns_auto_chain_on_only_when_it_was_made_in_parts(tmp_path, monkeypatch, parts, auto_chain):
    monkeypatch.setattr("zvisiongenerator.web.gallery.supports_video_extend", lambda: True)
    overrides = {"frame_count": 481, "prompt": "A knight rides in."} | ({} if parts is None else {"parts": parts})

    _, params = _video_reuse(tmp_path, overrides)

    assert ("auto_chain" in params) is auto_chain
    assert params.get("auto_chain", "1") == "1"
    assert params["frames"] == "481"
    assert params["prompt"] == "A knight rides in."


def test_reuse_of_an_extend_made_in_parts_names_the_original_source_and_the_whole_length(tmp_path, monkeypatch):
    monkeypatch.setattr("zvisiongenerator.web.gallery.supports_video_extend", lambda: True)

    _, params = _video_reuse(tmp_path, _extend_config(Path("/clips/walk.mp4"), parts=3, extend_frames=476, frame_count=600, extend_from=2.5))

    assert params["workflow"] == "extend"
    assert (params["auto_chain"], params["source_video"], params["extend_frames"], params["extend_from"]) == ("1", "/clips/walk.mp4", "476", "2.5")


def _reuse_param_lists(payload: dict) -> dict[str, list[str]]:
    query = urlsplit(payload["reuse_workspace_url"].removeprefix("#")).query
    return parse_qs(query, keep_blank_values=True)


def test_reuse_of_a_chained_clip_brings_back_the_next_parts_by_position(tmp_path, monkeypatch):
    monkeypatch.setattr("zvisiongenerator.web.gallery.supports_video_extend", lambda: True)

    payload, params = _video_reuse(tmp_path, {"frame_count": 481, "parts": 3, "next_parts": ["one", "", "three"]})

    assert params["auto_chain"] == "1"
    lists = _reuse_param_lists(payload)
    assert lists["next_part"] == ["one", "", "three"]
    assert "enhanced_next_part" not in lists


def test_reuse_of_a_chained_extend_brings_back_the_next_parts(tmp_path, monkeypatch):
    monkeypatch.setattr("zvisiongenerator.web.gallery.supports_video_extend", lambda: True)

    payload, params = _video_reuse(tmp_path, _extend_config(Path("/clips/walk.mp4"), parts=3, extend_frames=476, frame_count=600, next_parts=["one", "two"]))

    assert params["workflow"] == "extend"
    assert _reuse_param_lists(payload)["next_part"] == ["one", "two"]


def test_reuse_of_enhanced_next_parts_puts_your_text_in_your_boxes_and_the_sent_text_in_the_enhanced_ones(tmp_path, monkeypatch):
    monkeypatch.setattr("zvisiongenerator.web.gallery.supports_video_extend", lambda: True)
    recorded = {"frame_count": 481, "parts": 3, "next_parts": ["written 2", "kept", "written 4"], "next_parts_input": ["mine 2", "kept"]}

    payload, _ = _video_reuse(tmp_path, recorded)

    lists = _reuse_param_lists(payload)
    assert lists["next_part"] == ["mine 2", "kept", ""]
    assert lists["enhanced_next_part"] == ["written 2", "", "written 4"]


def test_reuse_of_next_parts_sent_as_typed_has_no_enhanced_boxes(tmp_path, monkeypatch):
    monkeypatch.setattr("zvisiongenerator.web.gallery.supports_video_extend", lambda: True)

    payload, _ = _video_reuse(tmp_path, {"frame_count": 481, "parts": 3, "next_parts": ["one", "two"], "next_parts_input": ["one", "two"]})

    lists = _reuse_param_lists(payload)
    assert lists["next_part"] == ["one", "two"]
    assert "enhanced_next_part" not in lists


@pytest.mark.parametrize("overrides", [{}, {"parts": 3}, {"parts": 3, "next_parts": []}, {"parts": 3, "next_parts": "one"}])
def test_reuse_without_recorded_next_parts_adds_no_next_part(tmp_path, monkeypatch, overrides):
    monkeypatch.setattr("zvisiongenerator.web.gallery.supports_video_extend", lambda: True)

    payload, _ = _video_reuse(tmp_path, {"frame_count": 481, **overrides})

    assert "next_part" not in _reuse_param_lists(payload)


def test_reuse_of_a_video_made_in_parts_leaves_auto_chain_off_without_the_extend_capability(tmp_path, monkeypatch):
    monkeypatch.setattr("zvisiongenerator.web.gallery.supports_video_extend", lambda: False)

    _, params = _video_reuse(tmp_path, {"parts": 3, "frame_count": 481})

    assert "auto_chain" not in params


@pytest.mark.parametrize(("recorded", "expected"), [({"longest_part": 15.58}, "15.58"), ({"longest_part": 10.0}, "10"), ({}, "")])
def test_reuse_of_a_video_made_in_parts_always_names_the_longest_part(tmp_path, monkeypatch, recorded, expected):
    monkeypatch.setattr("zvisiongenerator.web.gallery.supports_video_extend", lambda: True)

    _, params = _video_reuse(tmp_path, {"frame_count": 481, "parts": 3, **recorded})

    assert (params["auto_chain"], params["longest_part"]) == ("1", expected)


def test_reuse_of_a_video_made_in_one_go_names_no_longest_part(tmp_path, monkeypatch):
    monkeypatch.setattr("zvisiongenerator.web.gallery.supports_video_extend", lambda: True)

    _, params = _video_reuse(tmp_path, {"frame_count": 481, "longest_part": 15.58})

    assert "longest_part" not in params


def test_reuse_of_a_chained_extend_names_the_longest_part(tmp_path, monkeypatch):
    monkeypatch.setattr("zvisiongenerator.web.gallery.supports_video_extend", lambda: True)

    _, params = _video_reuse(tmp_path, _extend_config(Path("/clips/walk.mp4"), parts=3, extend_frames=476, frame_count=600, longest_part=10.63))

    assert (params["workflow"], params["longest_part"]) == ("extend", "10.63")


@pytest.mark.parametrize(
    ("generation", "expected"),
    [
        ({"upscale": {"factor": 2, "steps": 3}}, "2"),
        ({"time": 12.5}, ""),
        ({}, ""),
    ],
)
@pytest.mark.parametrize("extra", [{}, {"parts": 3}, "extend"])
def test_reuse_of_a_generated_video_names_the_upscale_it_was_made_with(tmp_path, monkeypatch, generation, expected, extra):
    monkeypatch.setattr("zvisiongenerator.web.gallery.supports_video_extend", lambda: True)
    overrides = _extend_config(Path("/clips/walk.mp4")) if extra == "extend" else {"frame_count": 481, **extra}

    _, params = _video_reuse(tmp_path, {**overrides, "generation": generation})

    assert params["video_upscale_factor"] == expected


def test_reuse_of_a_video_upscaled_from_a_file_names_no_video_upscale(tmp_path, monkeypatch):
    source = {"schema": "zvisiongenerator.config.v1", "workflow": "txt2vid", "model": "ltx-8", "seed": 5, "steps": 8, "prompt": "A knight rides in.", "frame_count": 97, "width": 512, "height": 256}

    _, params = _upscaled_video_json(tmp_path, monkeypatch, source)

    assert "video_upscale_factor" not in params


@pytest.mark.parametrize(
    ("overrides", "params_include", "params_absent", "payload_include"),
    [
        pytest.param(
            {"prompt": "A knight rides in."},
            {"prompt": "A knight rides in."},
            {"scene", "enhanced_scene", "enhanced_prompt"},
            {"scene": None, "prompt": "A knight rides in."},
            id="prompt-only",
        ),
        pytest.param(
            {"prompt": "A knight rides in.", "scene": "A castle at dusk."},
            {"scene": "A castle at dusk.", "prompt": "A knight rides in."},
            {"enhanced_scene", "enhanced_prompt"},
            {"scene": "A castle at dusk.", "prompt": "A knight rides in."},
            id="scene-and-prompt",
        ),
        pytest.param(
            {
                "prompt": "A knight in plate armour rides across the drawbridge as the gates open.",
                "scene": "A grey stone castle at dusk, cold light, wide static shot.",
                "scene_input": "A castle at dusk.",
                "prompt_input": "A knight rides in.",
            },
            {
                "scene": "A castle at dusk.",
                "prompt": "A knight rides in.",
                "enhanced_scene": "A grey stone castle at dusk, cold light, wide static shot.",
                "enhanced_prompt": "A knight in plate armour rides across the drawbridge as the gates open.",
            },
            set(),
            {
                "scene": "A grey stone castle at dusk, cold light, wide static shot.",
                "prompt": "A knight in plate armour rides across the drawbridge as the gates open.",
            },
            id="enhanced-pair",
        ),
        pytest.param(
            {"prompt": "A knight rides in, armour clanking.", "scene": "A castle at dusk.", "prompt_input": "A knight rides in."},
            {"prompt": "A knight rides in.", "enhanced_scene": "A castle at dusk.", "enhanced_prompt": "A knight rides in, armour clanking."},
            {"scene"},
            {},
            id="enhanced-without-a-user-scene",
        ),
        pytest.param(
            {"prompt": "A knight draws his sword and raises it.", "scene": "A castle at dusk.", "scene_input": "A castle at dusk.", "prompt_input": "He draws his sword."},
            {"scene": "A castle at dusk.", "prompt": "He draws his sword.", "enhanced_prompt": "A knight draws his sword and raises it."},
            {"enhanced_scene"},
            {},
            id="action-only-enhanced",
        ),
        pytest.param(
            {"prompt": "He draws his sword.", "scene": "A grey castle at dusk.", "scene_input": "A castle at dusk.", "prompt_input": "He draws his sword."},
            {"enhanced_scene": "A grey castle at dusk."},
            {"enhanced_prompt"},
            {},
            id="part-equal-to-its-input",
        ),
        pytest.param(
            {"scene": "A castle at dusk."},
            {"scene": "A castle at dusk."},
            {"prompt"},
            {"prompt": "A castle at dusk."},
            id="scene-only-never-the-file-name",
        ),
    ],
)
def test_reuse_of_a_video_fills_the_recorded_inputs_and_the_generated_pair(tmp_path, overrides, params_include, params_absent, payload_include):
    """The user's inputs go to Your text, the generated pair to Enhanced only where it differs from its input."""
    payload, params = _video_reuse(tmp_path, overrides)

    assert {key: params[key] for key in params_include} == params_include
    assert not params_absent & set(params)
    assert {key: payload[key] for key in payload_include} == payload_include


def test_reuse_of_an_image_keeps_only_the_prompt(tmp_path, monkeypatch):
    monkeypatch.setattr("zvisiongenerator.web.gallery._asset_upscale_json", lambda *_args: None)
    _make_png_with_config(
        tmp_path / "pic.png",
        {"schema": "zvisiongenerator.config.v1", "workflow": "txt2img", "prompt": "A castle.", "model": "zit", "seed": 1, "steps": 8},
    )

    asset = _find_asset(list_gallery_assets(str(tmp_path)), "pic.png")
    params = _reuse_params(gallery_asset_to_json(asset, _reuse_web_config()))

    assert params["prompt"] == "A castle."
    assert not {"scene", "enhanced_scene", "enhanced_prompt"} & set(params)


def test_reuse_of_a_json_caption_image_fills_the_json_prompt(tmp_path, monkeypatch):
    monkeypatch.setattr("zvisiongenerator.web.gallery._asset_upscale_json", lambda *_args: None)
    caption = '{"high_level_description":"A {red} fox."}'
    _make_png_with_config(tmp_path / "pic.png", {"schema": "zvisiongenerator.config.v1", "workflow": "txt2img", "prompt": caption, "model": "ideo", "seed": 1, "steps": 20})

    params = _reuse_params(gallery_asset_to_json(_find_asset(list_gallery_assets(str(tmp_path)), "pic.png"), _reuse_web_config()))

    assert params["json_prompt"] == caption
    assert "prompt" not in params


# ---------------------------------------------------------------------------
# Extend: capability block, source and Reuse
# ---------------------------------------------------------------------------


def _extend_config(source: Path | None, **overrides) -> dict:
    return {
        "workflow": "extend",
        "scene": "A woman in a red raincoat on a rainy street.",
        "prompt": "She opens a black umbrella and walks away.",
        "source_video": str(source) if source is not None else None,
        "extend_frames": 48,
        "frame_count": 97,
        "width": 512,
        "height": 256,
        **overrides,
    }


def test_extend_info_is_present_on_videos_and_absent_on_images(tmp_path, monkeypatch):
    monkeypatch.setattr("zvisiongenerator.web.gallery.supports_video_extend", lambda: True)
    monkeypatch.setattr("zvisiongenerator.web.gallery._asset_upscale_json", lambda *_args: None)
    video, _params = _video_reuse(tmp_path, {"prompt": "A knight rides in."})
    _make_png_with_config(tmp_path / "pic.png", {"schema": "zvisiongenerator.config.v1", "workflow": "txt2img", "prompt": "A castle.", "model": "zit"})
    image = gallery_asset_to_json(_find_asset(list_gallery_assets(str(tmp_path)), "pic.png"), _reuse_web_config())

    assert video["extend"] == {"available": True, "reason": None}
    assert image["extend"] is None


def test_extend_asset_carries_source_and_new_frames(tmp_path, monkeypatch):
    monkeypatch.setattr("zvisiongenerator.web.gallery.supports_video_extend", lambda: True)
    source = tmp_path / "source.mp4"
    source.write_bytes(b"\x00")

    payload, _params = _video_reuse(tmp_path, _extend_config(source))

    assert payload["source_video"] == str(source)
    assert payload["extend_frames"] == 48
    assert payload["workflow"] == "extend"
    assert payload["frame_count"] == 97


def test_an_extension_from_a_point_reuses_it_with_its_original_source(tmp_path, monkeypatch):
    monkeypatch.setattr("zvisiongenerator.web.gallery.supports_video_extend", lambda: True)
    source = tmp_path / "source.mp4"
    source.write_bytes(b"\x00")

    _payload, params = _video_reuse(tmp_path, _extend_config(source, extend_from=2.5, frame_count=61 + 48))

    assert (params["source_video"], params["extend_from"], params["extend_frames"]) == (str(source), "2.5", "48")


def test_an_extension_from_the_end_reuses_without_a_point(tmp_path, monkeypatch):
    monkeypatch.setattr("zvisiongenerator.web.gallery.supports_video_extend", lambda: True)
    source = tmp_path / "source.mp4"
    source.write_bytes(b"\x00")

    _payload, params = _video_reuse(tmp_path, _extend_config(source))

    assert "extend_from" not in params


def test_other_videos_carry_no_source(tmp_path, monkeypatch):
    monkeypatch.setattr("zvisiongenerator.web.gallery.supports_video_extend", lambda: True)

    payload, _params = _video_reuse(tmp_path, {"prompt": "A knight rides in."})

    assert (payload["source_video"], payload["extend_frames"]) == (None, None)


@pytest.mark.parametrize(("lora", "expected"), [(None, ""), ("/loras/style.safetensors:0.8", "/loras/style.safetensors:0.8")])
def test_reuse_always_names_the_recorded_loras_even_when_there_are_none(tmp_path, lora, expected):
    """A blank ``lora`` tells the Workspace to clear the LoRAs already chosen, so the reused job matches its source."""
    _payload, params = _video_reuse(tmp_path, {"prompt": "A knight rides in.", "lora": lora})

    assert params["lora"] == expected


def test_reuse_of_an_extend_output_returns_to_extend_with_source_length_and_text(tmp_path, monkeypatch):
    monkeypatch.setattr("zvisiongenerator.web.gallery.supports_video_extend", lambda: True)
    source = tmp_path / "source.mp4"
    source.write_bytes(b"\x00")

    payload, params = _video_reuse(tmp_path, _extend_config(source, lora="/loras/style.safetensors:0.8", guidance=3.0, ratio="16:9", size="m"))

    assert params == {
        "workflow": "extend",
        "source_video": str(source),
        "extend_frames": "48",
        "scene": "A woman in a red raincoat on a rainy street.",
        "prompt": "She opens a black umbrella and walks away.",
        "model": "ltx-8",
        "lora": "/loras/style.safetensors:0.8",
        "steps": "8",
        "seed": "1",
        "video_upscale_factor": "",
    }
    assert payload["reuse_state"]["resolved_workflow"] == "extend"
    assert payload["reuse_state"]["workflow_available"] is True
    assert payload["reuse_state"]["fallback_reasons"] == []


def test_reuse_of_an_enhanced_extend_output_offers_inputs_and_the_generated_pair(tmp_path, monkeypatch):
    monkeypatch.setattr("zvisiongenerator.web.gallery.supports_video_extend", lambda: True)
    source = tmp_path / "source.mp4"
    source.write_bytes(b"\x00")
    config = _extend_config(source, prompt="She opens a black umbrella, rain drumming on it, and walks off.", prompt_input="She walks away.")

    _payload, params = _video_reuse(tmp_path, config)

    assert params["prompt"] == "She walks away."
    assert params["enhanced_prompt"] == "She opens a black umbrella, rain drumming on it, and walks off."
    assert params["enhanced_scene"] == "A woman in a red raincoat on a rainy street."
    assert params["scene"] == ""
    assert not {"frames", "width", "height", "ratio", "size", "image_path", "guidance"} & set(params)


def test_a_video_with_settings_but_no_text_shows_no_file_name_as_its_prompt(tmp_path):
    payload, params = _video_reuse(tmp_path, {})

    assert payload["prompt"] == ""
    assert not {"scene", "prompt"} & set(params)


def test_a_video_without_embedded_settings_still_shows_its_file_name(tmp_path):
    (tmp_path / "walk_in_rain.mp4").write_bytes(b"\x00" * 8)
    with _video_probe_returning(None):
        asset = _find_asset(list_gallery_assets(str(tmp_path)), "walk_in_rain.mp4")

    payload = gallery_asset_to_json(asset, _reuse_web_config())

    assert payload["prompt"] == "walk in rain"
    assert asset.has_reusable_config is False
    assert set(_reuse_params(payload)) == {"workflow"}


@pytest.mark.parametrize(
    ("case", "config"),
    [
        (
            "enhanced_source_moved",
            {"scene": "A wet street at night.", "prompt": "She waves slowly.", "scene_input": "My street.", "prompt_input": "She waves."},
        ),
        ("blank_text", {"scene": "", "prompt": ""}),
        ("extend_from", {"scene": "", "prompt": "", "extend_from": 3.208333}),
    ],
)
def test_extend_reuse_params_match_the_shared_fixture_the_frontend_loads(tmp_path, monkeypatch, case, config):
    """``frontend/src/lib/state/extendFlow.test.ts`` feeds this same file into ``loadFromUrl``; change both together."""
    monkeypatch.setattr("zvisiongenerator.web.gallery.supports_video_extend", lambda: True)
    expected = json.loads((FIXTURES / "extend_reuse_params.json").read_text(encoding="utf-8"))[case]

    payload, params = _video_reuse(tmp_path, _extend_config(Path("/clips/walk.mp4"), **config))

    assert params == expected
    if case in {"blank_text", "extend_from"}:
        assert payload["prompt"] == ""  # the file name is not shown as the prompt


def test_reuse_of_an_extend_output_whose_source_moved_stays_extend_and_flags_it(tmp_path, monkeypatch):
    monkeypatch.setattr("zvisiongenerator.web.gallery.supports_video_extend", lambda: True)

    payload, params = _video_reuse(tmp_path, _extend_config(tmp_path / "moved.mp4"))

    assert params["workflow"] == "extend"
    assert params["missing_source_video"] == "true"
    assert payload["reuse_state"]["resolved_workflow"] == "extend"
    assert payload["reuse_state"]["workflow_available"] is False
    assert payload["reuse_state"]["fallback_reasons"] == ["missing_source_video"]


def test_reuse_of_an_extend_output_without_the_capability_falls_back_to_text_to_video(tmp_path, monkeypatch):
    monkeypatch.setattr("zvisiongenerator.web.gallery.supports_video_extend", lambda: False)
    source = tmp_path / "source.mp4"
    source.write_bytes(b"\x00")

    payload, params = _video_reuse(tmp_path, _extend_config(source))

    assert params["workflow"] == "txt2vid"
    assert not {"source_video", "extend_frames", "missing_source_video"} & set(params)
    assert payload["reuse_state"]["fallback_reasons"] == ["extend_unavailable"]
    assert payload["extend"] is None


@pytest.mark.parametrize("directory", [".web_uploads", ".splice-x9y8z7", f"{WORK_DIR_PREFIX}x"])
def test_staging_and_scratch_directories_never_list_as_gallery_assets(tmp_path, directory):
    (tmp_path / "clip.mp4").write_bytes(b"\x00" * 8)
    (tmp_path / directory).mkdir()
    (tmp_path / directory / "scratch.mp4").write_bytes(b"\x00" * 8)
    (tmp_path / directory / "scratch.png").write_bytes(b"\x00" * 8)
    (tmp_path / "kept").mkdir()
    (tmp_path / "kept" / "nested.mp4").write_bytes(b"\x00" * 8)

    ids = sorted(asset.id for asset in list_gallery_assets(str(tmp_path)))

    assert ids == ["clip.mp4", "kept/nested.mp4"]
    assert gallery_asset_for_output_path(str(tmp_path), str(tmp_path / directory / "scratch.mp4")) is None
    assert resolve_output_asset_path(tmp_path, f"{directory}/scratch.mp4") is None


def test_resolve_media_asset_gives_the_canonical_id_path_and_kind_of_a_media_file(tmp_path):
    (tmp_path / "A").mkdir()
    (tmp_path / "A" / "clip.MP4").write_bytes(b"\x00")

    assert resolve_media_asset(tmp_path, "A/clip.MP4") == ("A/clip.MP4", (tmp_path / "A" / "clip.MP4").resolve(), "video")
    assert resolve_media_asset(tmp_path, "A/gone.flac") == ("A/gone.flac", (tmp_path / "A" / "gone.flac").resolve(), "audio")


@pytest.mark.parametrize("asset_id", ["", "../x.png", "/x.png", "A\\x.png", ".web_uploads/x.png", "notes.txt", "A/sidecar.json"])
def test_resolve_media_asset_refuses_an_invalid_escaping_or_non_media_id(tmp_path, asset_id):
    assert resolve_media_asset(tmp_path, asset_id) is None


def test_other_dot_directories_keep_listing_their_assets(tmp_path):
    (tmp_path / ".archive").mkdir()
    (tmp_path / ".archive" / "old.mp4").write_bytes(b"\x00" * 8)

    assert [asset.id for asset in list_gallery_assets(str(tmp_path))] == [".archive/old.mp4"]


def test_an_upscaled_video_can_be_extended_and_a_missing_file_cannot(tmp_path, monkeypatch):
    monkeypatch.setattr("zvisiongenerator.web.gallery.supports_video_extend", lambda: True)

    def extend_info(name: str, *, upscaled: bool, vanished: bool) -> dict:
        directory = tmp_path / name
        directory.mkdir()
        config = {"schema": "zvisiongenerator.config.v1", "workflow": "txt2vid", "model": "ltx-8", "prompt": "A knight rides in."}
        if upscaled:
            config["generation"] = {"upscale": {"factor": 2, "steps": 8}}
        (directory / "clip.mp4").write_bytes(b"\x00" * 8)
        with _video_probe_returning(config):
            asset = _find_asset(list_gallery_assets(str(directory)), "clip.mp4")
        if vanished:
            (directory / "clip.mp4").unlink()
        return gallery_asset_to_json(asset, _reuse_web_config())["extend"]

    assert extend_info("upscaled", upscaled=True, vanished=False) == {"available": True, "reason": None}
    vanished = extend_info("vanished", upscaled=True, vanished=True)
    assert vanished["available"] is False and vanished["reason"]


# ---------------------------------------------------------------------------
# How a prompt was enhanced: the viewer summary and Reuse
# ---------------------------------------------------------------------------

_ENHANCE = {"settings": {"style": "cinematic", "mood": "melancholic", "details": [], "length": "longer"}, "model": "org/fast@r1", "tier": "fast", "format": "text"}


def _image_reuse(tmp_path, config_overrides: dict) -> tuple[dict, dict[str, str]]:
    config = {"schema": "zvisiongenerator.config.v1", "workflow": "txt2img", "model": "zit", "seed": 1, "steps": 8, "prompt": "A red fox curls up in deep snow.", **config_overrides}
    _make_png_with_config(tmp_path / "fox.png", config)
    payload = gallery_asset_to_json(_find_asset(list_gallery_assets(str(tmp_path)), "fox.png"), _reuse_web_config())
    return payload, _reuse_params(payload)


def test_an_enhanced_image_shows_how_and_reuses_both_texts_and_the_options(tmp_path, monkeypatch):
    monkeypatch.setattr("zvisiongenerator.web.gallery._asset_upscale_json", lambda *_args: None)
    payload, params = _image_reuse(tmp_path, {"prompt_input": "a fox in snow", "enhance": _ENHANCE})
    assert payload["enhance"]["summary"] == "Fast · Cinematic, Melancholic, Longer"
    assert payload["enhance"]["prompt_input"] == "a fox in snow"
    assert (params["prompt"], params["enhanced_prompt"]) == ("a fox in snow", "A red fox curls up in deep snow.")
    assert json.loads(params["enhance"])["settings"]["style"] == "cinematic"


def test_an_idea_image_shows_the_idea_line_and_reuses_as_plain_text(tmp_path, monkeypatch):
    monkeypatch.setattr("zvisiongenerator.web.gallery._asset_upscale_json", lambda *_args: None)
    payload, params = _image_reuse(tmp_path, {"enhance": {**_ENHANCE, "task": "idea"}})
    assert payload["enhance"]["summary"] == "Fast · From an idea · Cinematic, Melancholic, Longer"
    assert payload["enhance"]["task"] == "idea" and payload["enhance"]["prompt_input"] is None
    assert params["prompt"] == "A red fox curls up in deep snow."
    assert not {"enhanced_prompt", "enhance"} & set(params)


def test_reusing_an_enhanced_image_keeps_the_custom_palette_and_its_colours(tmp_path, monkeypatch):
    monkeypatch.setattr("zvisiongenerator.web.gallery._asset_upscale_json", lambda *_args: None)
    settings = {"style": "keep", "palette": "custom", "colors": ["#1B3A4B", "#E07A5F"], "shot": "wide", "angle": "low", "details": [], "length": "same"}
    payload, params = _image_reuse(tmp_path, {"prompt_input": "a fox in snow", "enhance": {**_ENHANCE, "settings": settings}})

    assert payload["enhance"]["summary"].endswith("Custom")
    reused = json.loads(params["enhance"])["settings"]
    assert (reused["palette"], reused["colors"]) == ("custom", ["#1B3A4B", "#E07A5F"])


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({"generation": {"quantize": 8}}, "8"),
        ({}, ""),
        # A stored-quant id falls back to the default model, which the level was not recorded with.
        ({"model": "zit@q4", "generation": {"quantize": 4}}, ""),
    ],
)
def test_reuse_of_an_image_names_its_quantize_level_even_when_there_is_none(tmp_path, monkeypatch, overrides, expected):
    """A blank ``quantize`` tells the Workspace to clear the level already chosen, so the reused job matches its source."""
    monkeypatch.setattr("zvisiongenerator.web.gallery._asset_upscale_json", lambda *_args: None)
    _payload, params = _image_reuse(tmp_path, overrides)

    assert params["quantize"] == expected


def test_a_first_and_last_frame_clip_reuses_both_images_and_lists_the_last_frame(tmp_path):
    payload, params = _video_reuse(tmp_path, {"workflow": "img2vid", "image_path": "/in/start.png", "end_image_path": "/in/end.png"})

    assert params["workflow"] == "img2vid"
    assert (params["image_path"], params["end_image_path"]) == ("/in/start.png", "/in/end.png")
    assert payload["end_image_path"] == "/in/end.png"


def test_reuse_drops_the_last_frame_with_its_missing_first_frame(tmp_path):
    payload, params = _video_reuse(tmp_path, {"workflow": "img2vid", "end_image_path": "/in/end.png"})

    assert params["workflow"] == "txt2vid"
    assert "image_path" not in params and "end_image_path" not in params
    assert payload["end_image_path"] == "/in/end.png"


def test_a_clip_without_a_last_frame_reuses_none(tmp_path):
    payload, params = _video_reuse(tmp_path, {"workflow": "img2vid", "image_path": "/in/start.png"})

    assert payload["end_image_path"] is None
    assert "end_image_path" not in params


def test_a_clip_made_from_a_track_reuses_the_track_and_its_start(tmp_path):
    payload, params = _video_reuse(tmp_path, {"workflow": "img2vid", "image_path": "/in/start.png", "audio_track_path": "/in/voice.mp3", "audio_track_start": 1.6, "audio_track_end": 6.65})

    assert (params["audio_track_path"], params["audio_track_start"]) == ("/in/voice.mp3", "1.6")
    assert (payload["audio_track_path"], payload["audio_track_start"], payload["audio_track_end"]) == ("/in/voice.mp3", 1.6, 6.65)


def test_the_track_is_reused_without_checking_that_the_file_exists(tmp_path):
    _payload, params = _video_reuse(tmp_path, {"audio_track_path": str(tmp_path / "gone.mp3"), "audio_track_start": 90.0})

    assert (params["audio_track_path"], params["audio_track_start"]) == (str(tmp_path / "gone.mp3"), "90")


def test_a_track_is_reused_from_the_first_frame_clip_that_falls_back_to_text(tmp_path):
    _payload, params = _video_reuse(tmp_path, {"workflow": "img2vid", "audio_track_path": "/in/voice.mp3"})

    assert params["workflow"] == "txt2vid"
    assert (params["audio_track_path"], params["audio_track_start"]) == ("/in/voice.mp3", "0")


def test_an_extension_reuses_the_track_it_followed(tmp_path, monkeypatch):
    monkeypatch.setattr("zvisiongenerator.web.gallery.supports_video_extend", lambda: True)
    source = tmp_path / "source.mp4"
    source.write_bytes(b"\x00")

    payload, params = _video_reuse(tmp_path, _extend_config(source, audio_track_path="/in/voice.mp3", audio_track_start=5.0, audio_track_end=7.0))

    assert params["workflow"] == "extend"
    assert (params["audio_track_path"], params["audio_track_start"]) == ("/in/voice.mp3", "5")
    assert payload["audio_track_end"] == 7.0


def test_a_clip_without_a_track_reuses_none(tmp_path):
    payload, params = _video_reuse(tmp_path, {"prompt": "A knight rides in."})

    assert (payload["audio_track_path"], payload["audio_track_start"], payload["audio_track_end"]) == (None, None, None)
    assert not {"audio_track_path", "audio_track_start"} & set(params)


def test_reuse_of_a_video_leaves_quantize_to_the_model_alias(tmp_path):
    _payload, params = _video_reuse(tmp_path, {"prompt": "A knight rides in.", "generation": {"quantize": 8}})

    assert "quantize" not in params


def test_a_plain_image_has_no_enhance_record(tmp_path, monkeypatch):
    monkeypatch.setattr("zvisiongenerator.web.gallery._asset_upscale_json", lambda *_args: None)
    payload, params = _image_reuse(tmp_path, {})
    assert payload["enhance"] is None
    assert params["prompt"] == "A red fox curls up in deep snow." and "enhanced_prompt" not in params and "enhance" not in params


def test_an_enhanced_video_reuses_its_options(tmp_path):
    payload, params = _video_reuse(tmp_path, {"prompt": "A fox sprints.", "prompt_input": "a fox runs", "enhance": {**_ENHANCE, "settings": {"style": "cinematic", "camera": "orbit"}}})
    assert json.loads(params["enhance"])["settings"]["camera"] == "orbit"


# ---------------------------------------------------------------------------
# Gallery index: persisted facts, reconciliation and per-request fields
# ---------------------------------------------------------------------------

_CONFIG = {"schema": "zvisiongenerator.config.v1", "workflow": "txt2img", "prompt": "A castle.", "model": "zit", "seed": 3, "steps": 8}


def _backdate(*paths: Path) -> None:
    """Age files past the index's settle window so their facts are stored."""
    stamp = time.time() - 60
    for path in paths:
        os.utime(path, (stamp, stamp))


def _aged_png(path: Path, payload: dict | None = None) -> Path:
    """Write an aged PNG, with an embedded config when *payload* is given."""
    if payload is None:
        _make_plain_png(path)
    else:
        _make_png_with_config(path, payload)
    _backdate(path)
    return path


def _stored_rel_paths() -> list[str]:
    """Return the asset IDs the gallery index has stored, read straight from the database file."""
    path = app_db.app_db_path()
    if not path.exists():
        return []
    with closing(sqlite3.connect(path)) as conn:
        return sorted(row[0] for row in conn.execute(f"SELECT rel_path FROM gallery_assets_v{GALLERY_INDEX_VERSION}"))


def _restart_index(monkeypatch) -> None:
    """Swap in a new index on the same database file, as a server restart would."""
    monkeypatch.setattr("zvisiongenerator.web.gallery._GALLERY_INDEX", GalleryIndex(app_db.app_db_path))


def _use_unusable_index(monkeypatch, tmp_path: Path) -> None:
    """Swap in an index whose database path is a directory, so every database operation fails."""
    broken = tmp_path / "db-is-a-directory"
    broken.mkdir()
    monkeypatch.setattr("zvisiongenerator.web.gallery._GALLERY_INDEX", GalleryIndex(lambda: broken))


@pytest.fixture
def reads(monkeypatch) -> list[str]:
    """Record the name of every file whose facts are read from disk, in order."""
    real = gallery._read_asset_facts
    names: list[str] = []

    def counting(path, kind):
        names.append(path.name)
        return real(path, kind)

    monkeypatch.setattr("zvisiongenerator.web.gallery._read_asset_facts", counting)
    return names


def test_app_db_path_is_isolated_per_test(_isolated_app_db):
    assert app_db.app_db_path().parent == _isolated_app_db()
    assert _isolated_app_db() != Path.home() / ".ziv"


def test_a_changed_file_is_read_again(tmp_path, reads):
    png = _aged_png(tmp_path / "a.png", _CONFIG)
    list_gallery_assets(str(tmp_path))

    _aged_png(png, {**_CONFIG, "prompt": "A tower."})
    assets = list_gallery_assets(str(tmp_path))

    assert reads == ["a.png", "a.png"]
    assert assets[0].prompt == "A tower."


def test_a_file_deleted_outside_the_app_is_never_shown_and_its_row_is_pruned(tmp_path):
    gone = _aged_png(tmp_path / "gone.png")
    _aged_png(tmp_path / "kept.png")
    list_gallery_assets(str(tmp_path))
    assert _stored_rel_paths() == ["gone.png", "kept.png"]

    gone.unlink()

    assert [asset.id for asset in list_gallery_assets(str(tmp_path))] == ["kept.png"]
    assert _stored_rel_paths() == ["kept.png"]


def test_a_missing_root_lists_nothing_and_keeps_its_rows(tmp_path, reads):
    root = tmp_path / "out"
    root.mkdir()
    _aged_png(root / "a.png")
    _aged_png(root / "b.png")
    list_gallery_assets(str(root))
    reads.clear()

    root.rename(tmp_path / "away")
    assert list_gallery_assets(str(root)) == []
    assert _stored_rel_paths() == ["a.png", "b.png"]

    (tmp_path / "away").rename(root)
    assert sorted(asset.id for asset in list_gallery_assets(str(root))) == ["a.png", "b.png"]
    assert reads == []


def test_an_emptied_root_keeps_its_rows(tmp_path):
    first = _aged_png(tmp_path / "a.png")
    second = _aged_png(tmp_path / "b.png")
    list_gallery_assets(str(tmp_path))

    first.unlink()
    second.unlink()

    assert list_gallery_assets(str(tmp_path)) == []
    assert _stored_rel_paths() == ["a.png", "b.png"]


def test_a_walk_error_marks_the_scan_incomplete_and_prunes_nothing(tmp_path, monkeypatch):
    _aged_png(tmp_path / "a.png")
    _aged_png(tmp_path / "b.png")
    list_gallery_assets(str(tmp_path))

    def failing_walk(top, onerror=None, **_kwargs):
        onerror(PermissionError("denied"))
        yield str(top), [], ["a.png"]

    monkeypatch.setattr("zvisiongenerator.web.gallery.os.walk", failing_walk)
    files, walk_complete = _scan_output_root(tmp_path)
    assets = list_gallery_assets(str(tmp_path))

    assert walk_complete is False
    assert [file.rel_path for file in files] == ["a.png"]
    assert [asset.id for asset in assets] == ["a.png"]
    assert _stored_rel_paths() == ["a.png", "b.png"]


def test_a_file_that_vanishes_during_the_walk_is_skipped(tmp_path, monkeypatch):
    _make_plain_png(tmp_path / "real.png")

    def walk_with_ghost(top, **_kwargs):
        yield str(top), [], ["ghost.png", "real.png"]

    monkeypatch.setattr("zvisiongenerator.web.gallery.os.walk", walk_with_ghost)

    assert [asset.id for asset in list_gallery_assets(str(tmp_path))] == ["real.png"]


def test_an_upscale_source_id_follows_the_source_without_reading_again(tmp_path, reads):
    source = _aged_png(tmp_path / "src.png", _CONFIG)
    upscale_config = {**_CONFIG, "source": {"path": str(source), "width": 64, "height": 64, "workflow": "txt2img"}}
    _aged_png(tmp_path / "up.png", upscale_config)

    def source_id() -> str | None:
        return _find_asset(list_gallery_assets(str(tmp_path)), "up.png").source["id"]

    assert source_id() == "src.png"
    reads.clear()

    source.unlink()
    assert source_id() is None
    _aged_png(source, _CONFIG)
    assert source_id() == "src.png"
    assert "up.png" not in reads


def test_an_extension_flags_a_deleted_source_video_without_reading_again(tmp_path, monkeypatch, reads):
    monkeypatch.setattr("zvisiongenerator.web.gallery.supports_video_extend", lambda: True)
    source = tmp_path / "source.mp4"
    source.write_bytes(b"\x00")
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"\x00" * 8)
    _backdate(source, clip)
    config = {"schema": "zvisiongenerator.config.v1", **_extend_config(source), "model": "ltx-8"}
    with patch("zvisiongenerator.web.gallery.ffprobe_json", return_value={}), patch("zvisiongenerator.web.gallery.config_from_probe", return_value=config):
        list_gallery_assets(str(tmp_path))
    reads.clear()

    def fallback_reasons() -> list[str]:
        asset = _find_asset(list_gallery_assets(str(tmp_path)), "clip.mp4")
        return gallery_asset_to_json(asset, _reuse_web_config())["reuse_state"]["fallback_reasons"]

    assert "missing_source_video" not in fallback_reasons()
    source.unlink()
    assert "missing_source_video" in fallback_reasons()
    assert reads == []


def test_deleting_an_asset_forgets_its_row_before_any_listing(tmp_path):
    _aged_png(tmp_path / "a.png")
    _aged_png(tmp_path / "b.png")
    list_gallery_assets(str(tmp_path))

    delete_gallery_assets(str(tmp_path), ["a.png"])

    assert not (tmp_path / "a.png").exists()
    assert _stored_rel_paths() == ["b.png"]


def test_deleting_an_asset_succeeds_when_the_database_is_unusable(tmp_path, monkeypatch):
    _aged_png(tmp_path / "a.png")
    _use_unusable_index(monkeypatch, tmp_path)

    with pytest.warns(UserWarning):
        delete_gallery_assets(str(tmp_path), ["a.png"])

    assert not (tmp_path / "a.png").exists()


def test_an_unusable_database_falls_back_to_reading_the_files(tmp_path, monkeypatch):
    _aged_png(tmp_path / "a.png", _CONFIG)
    _use_unusable_index(monkeypatch, tmp_path)

    with pytest.warns(UserWarning):
        assets = list_gallery_assets(str(tmp_path))

    assert [(asset.id, asset.prompt) for asset in assets] == [("a.png", "A castle.")]


def test_indexed_assets_equal_freshly_read_ones_except_the_age_label(tmp_path, monkeypatch, reads):
    _aged_png(tmp_path / "configured.png", _CONFIG)
    _aged_png(tmp_path / "plain_512x768_steps4_seed9.png")
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"\x00" * 8)
    _backdate(clip)
    video_config = {"schema": "zvisiongenerator.config.v1", "workflow": "txt2vid", "model": "ltx-8", "scene": "Rain.", "frame_count": 49}
    with patch("zvisiongenerator.web.gallery.ffprobe_json", return_value={}), patch("zvisiongenerator.web.gallery.config_from_probe", return_value=video_config):
        cold = list_gallery_assets(str(tmp_path))
    reads.clear()
    _restart_index(monkeypatch)

    warm = list_gallery_assets(str(tmp_path))

    assert reads == []
    assert len(cold) == len(warm) == 3

    def comparable(assets: list[GalleryAsset]) -> list[dict]:
        return [{key: value for key, value in asdict(asset).items() if key != "modified_label"} for asset in assets]

    assert comparable(warm) == comparable(cold)
    assert all(asset.modified_at == (tmp_path / asset.id).stat().st_mtime for asset in warm)


def test_assets_with_equal_times_list_by_descending_id(tmp_path):
    names = ("a.png", "c.png", "b.png")
    for name in names:
        _make_plain_png(tmp_path / name)
    stamp = time.time() - 60
    for name in names:
        os.utime(tmp_path / name, ns=(int(stamp * 1e9),) * 2)

    assert [asset.id for asset in list_gallery_assets(str(tmp_path))] == ["c.png", "b.png", "a.png"]


def test_building_one_output_path_does_not_create_the_database(tmp_path):
    png = _aged_png(tmp_path / "a.png", _CONFIG)

    asset = gallery_asset_for_output_path(str(tmp_path), str(png))

    assert asset is not None
    assert asset.prompt == "A castle."
    assert not app_db.app_db_path().exists()


def test_a_hidden_rewrite_temp_is_not_listed_served_or_deletable(tmp_path):
    (tmp_path / "clip.mp4").write_bytes(b"\x00" * 8)
    temp = tmp_path / ".ziv-tmp-clip.mp4"
    temp.write_bytes(b"\x00" * 8)

    assert [asset.id for asset in list_gallery_assets(str(tmp_path))] == ["clip.mp4"]
    assert gallery_asset_for_output_path(str(tmp_path), str(temp)) is None
    assert resolve_output_asset_path(tmp_path, temp.name) is None
    assert normalize_asset_id(temp.name) is None
    delete_gallery_assets(str(tmp_path), [temp.name])
    assert temp.exists()


def test_the_walk_never_enters_or_stats_staging_directories(tmp_path, monkeypatch):
    (tmp_path / "clip.mp4").write_bytes(b"\x00" * 8)
    for directory in (".ziv-tmp-x", ".splice-x"):
        (tmp_path / directory).mkdir()
        (tmp_path / directory / "inside.mp4").write_bytes(b"\x00" * 8)
    visited: list[str] = []
    statted: list[str] = []
    real_walk = os.walk
    real_scanned_file = gallery._scanned_file

    def recording_walk(top, **kwargs):
        for dirpath, dirnames, filenames in real_walk(top, **kwargs):
            visited.append(dirpath)
            yield dirpath, dirnames, filenames

    def recording_scanned_file(root, path):
        statted.append(path.name)
        return real_scanned_file(root, path)

    monkeypatch.setattr("zvisiongenerator.web.gallery.os.walk", recording_walk)
    monkeypatch.setattr("zvisiongenerator.web.gallery._scanned_file", recording_scanned_file)

    assert [asset.id for asset in list_gallery_assets(str(tmp_path))] == ["clip.mp4"]
    assert visited == [str(tmp_path)]
    assert statted == ["clip.mp4"]


def test_a_failed_config_read_is_listed_but_not_stored(tmp_path):
    _aged_png(tmp_path / "broken.png", _CONFIG)

    with patch("zvisiongenerator.web.gallery.read_png_config", side_effect=Exception("corrupt")) as reader:
        first = list_gallery_assets(str(tmp_path))
        second = list_gallery_assets(str(tmp_path))

    assert [(asset.id, asset.prompt) for asset in first] == [("broken.png", "broken")]
    assert [asset.id for asset in second] == ["broken.png"]
    assert reader.call_count == 2
    assert _stored_rel_paths() == []


# ---------------------------------------------------------------------------
# Videos upscaled from a file: recorded settings, Reuse and Extend
# ---------------------------------------------------------------------------

_VIDEO_UPSCALE_RECORD = {"method": "seedvr2", "factor": 2, "model": "seedvr2-7b", "quantize": 8, "softness": 0.0, "seed": 42}


def _upscaled_video_json(tmp_path, monkeypatch, source_config: dict | None) -> tuple[dict, dict[str, str]]:
    monkeypatch.setattr("zvisiongenerator.web.gallery.supports_video_extend", lambda: True)
    payload = build_video_upscale_payload(
        source_config,
        source_path=str(tmp_path / "clip.mp4"),
        source_width=512,
        source_height=256,
        width=1024,
        height=512,
        frame_count=97,
        audio=True,
        upscale=_VIDEO_UPSCALE_RECORD,
        generation_time=90.0,
    )
    (tmp_path / "clip_2x.mp4").write_bytes(b"\x00" * 8)
    with _video_probe_returning(payload):
        asset = _find_asset(list_gallery_assets(str(tmp_path)), "clip_2x.mp4")
    result = gallery_asset_to_json(asset, _reuse_web_config())
    return result, _reuse_params(result)


def test_an_upscaled_app_video_reuses_the_sources_workflow_at_its_size(tmp_path, monkeypatch):
    source = {"schema": "zvisiongenerator.config.v1", "workflow": "txt2vid", "model": "ltx-8", "seed": 5, "steps": 8, "prompt": "A knight rides in.", "frame_count": 97, "width": 512, "height": 256}

    result, params = _upscaled_video_json(tmp_path, monkeypatch, source)

    assert result["has_reusable_config"] is True
    assert result["extend"] == {"available": True, "reason": None}
    assert result["details"]["generation"]["upscale"] == _VIDEO_UPSCALE_RECORD
    assert result["reuse_state"]["requested_workflow"] == "txt2vid"
    assert (params["workflow"], params["width"], params["height"], params["prompt"]) == ("txt2vid", "512", "256", "A knight rides in.")


def test_reuse_of_an_upscaled_extension_opens_extend_with_the_original_source_and_new_frames(tmp_path, monkeypatch):
    original = tmp_path / "base.mp4"
    original.write_bytes(b"\x00")
    source = {"schema": "zvisiongenerator.config.v1", "workflow": "extend", "model": "ltx-8", "source_video": str(original), "extend_frames": 48, "frame_count": 97, "prompt": "She walks away."}

    result, params = _upscaled_video_json(tmp_path, monkeypatch, source)

    assert result["reuse_state"]["resolved_workflow"] == "extend"
    assert (params["source_video"], params["extend_frames"]) == (str(original), "48")


@pytest.mark.parametrize("source_config", [None, {}])
def test_the_upscale_of_a_clip_with_no_recorded_settings_cannot_be_reused(tmp_path, monkeypatch, source_config):
    result, _params = _upscaled_video_json(tmp_path, monkeypatch, source_config)

    assert result["has_reusable_config"] is False
    assert result["extend"] == {"available": True, "reason": None}


def _reuse_query(payload: dict) -> dict[str, list[str]]:
    return parse_qs(urlsplit(payload["reuse_workspace_url"].removeprefix("#")).query, keep_blank_values=True)


def test_an_image_with_references_lists_them_and_reuses_them_as_a_repeated_param(tmp_path, monkeypatch):
    monkeypatch.setattr("zvisiongenerator.web.gallery._asset_upscale_json", lambda *_args: None)
    payload, _params = _image_reuse(tmp_path, {"reference_images": ["/in/a.png", "/in/b.png"]})

    assert payload["reference_images"] == ["/in/a.png", "/in/b.png"]
    assert _reuse_query(payload)["reference_path"] == ["/in/a.png", "/in/b.png"]
    assert payload["reuse_state"]["fallback_reasons"] == []


def test_references_are_carried_whatever_the_workflow(tmp_path, monkeypatch):
    monkeypatch.setattr("zvisiongenerator.web.gallery._asset_upscale_json", lambda *_args: None)
    payload, _params = _image_reuse(tmp_path, {"workflow": "img2img", "image_path": "/in/start.png", "reference_images": ["/in/a.png"]})

    query = _reuse_query(payload)
    assert query["image_path"] == ["/in/start.png"]
    assert query["reference_path"] == ["/in/a.png"]


@pytest.mark.parametrize(("workflow", "extra"), [("txt2vid", {}), ("img2vid", {"image_path": "/in/first.png"})])
def test_a_video_with_references_lists_them_and_reuses_them_as_a_repeated_param(tmp_path, workflow, extra):
    payload, _params = _video_reuse(tmp_path, {"workflow": workflow, "reference_images": ["/in/a.png", "/in/b.png"], **extra})

    assert payload["reference_images"] == ["/in/a.png", "/in/b.png"]
    assert _reuse_query(payload)["reference_path"] == ["/in/a.png", "/in/b.png"]


def test_a_video_without_references_names_none(tmp_path):
    payload, params = _video_reuse(tmp_path, {})

    assert payload["reference_images"] == []
    assert "reference_path" not in params


def test_an_image_without_references_names_none(tmp_path, monkeypatch):
    monkeypatch.setattr("zvisiongenerator.web.gallery._asset_upscale_json", lambda *_args: None)
    payload, params = _image_reuse(tmp_path, {})

    assert payload["reference_images"] == []
    assert "reference_path" not in params


# ---------------------------------------------------------------------------
# The cut-out flag, post-processing, upscale and image strength in Reuse
# ---------------------------------------------------------------------------

_FINISHING_KEYS = {
    "transparent",
    "sharpen_enabled",
    "sharpen_amount",
    "contrast_enabled",
    "contrast_amount",
    "saturation_enabled",
    "saturation_amount",
    "upscale",
    "upscale_denoise",
    "upscale_steps",
    "upscale_guidance",
    "upscale_sharpen",
    "image_strength",
}


def _finishing(params: dict[str, str]) -> dict[str, str]:
    return {key: value for key, value in params.items() if key in _FINISHING_KEYS}


def _reuse_without_upscale_json(tmp_path, monkeypatch, overrides: dict) -> tuple[dict, dict[str, str]]:
    monkeypatch.setattr("zvisiongenerator.web.gallery._asset_upscale_json", lambda *_args: None)
    return _image_reuse(tmp_path, overrides)


def test_transparent_reuse_carries_the_cut_out_post_processing_and_creative_upscale(tmp_path, monkeypatch):
    generation = {
        "transparent": True,
        "sharpen": 0.6,
        "contrast": 1.1,
        "upscale": {"method": "creative", "factor": 2, "denoise": 0.3, "steps": 12, "guidance": 1.5, "pre_sharpen": 0.4},
    }
    payload, params = _reuse_without_upscale_json(tmp_path, monkeypatch, {"generation": generation})

    assert payload["transparent"] is True
    assert _finishing(params) == {
        "transparent": "true",
        "sharpen_enabled": "true",
        "sharpen_amount": "0.6",
        "contrast_enabled": "true",
        "contrast_amount": "1.1",
        "saturation_enabled": "false",
        "upscale": "2",
        "upscale_denoise": "0.3",
        "upscale_steps": "12",
        "upscale_guidance": "1.5",
        "upscale_sharpen": "true",
    }


def test_reuse_of_an_asset_without_any_of_them_turns_them_off(tmp_path, monkeypatch):
    payload, params = _reuse_without_upscale_json(tmp_path, monkeypatch, {})

    assert payload["transparent"] is False
    assert _finishing(params) == {"transparent": "false", "sharpen_enabled": "false", "contrast_enabled": "false", "saturation_enabled": "false"}


def test_a_creative_upscale_without_a_pre_sharpen_reuses_with_the_sharpen_off(tmp_path, monkeypatch):
    _payload, params = _reuse_without_upscale_json(tmp_path, monkeypatch, {"generation": {"upscale": {"method": "creative", "factor": 3}}})

    assert (params["upscale"], params["upscale_sharpen"]) == ("3", "false")
    assert not {"upscale_denoise", "upscale_steps", "upscale_guidance"} & set(params)


def test_a_seedvr2_upscale_record_reuses_with_no_upscale_keys(tmp_path, monkeypatch):
    seedvr2 = {"method": "seedvr2", "factor": 2, "model": "seedvr2-7b", "quantize": 8, "softness": 0.0, "seed": 1}
    _payload, params = _reuse_without_upscale_json(tmp_path, monkeypatch, {"generation": {"upscale": seedvr2}})

    assert not {"upscale", "upscale_denoise", "upscale_steps", "upscale_guidance", "upscale_sharpen"} & set(params)


def test_an_img2img_asset_reuses_its_image_strength_and_a_txt2img_one_does_not(tmp_path, monkeypatch):
    start = tmp_path / "start.png"
    _make_png_with_config(start, {"schema": "zvisiongenerator.config.v1", "workflow": "txt2img", "model": "zit", "prompt": "start", "seed": 1})
    _payload, img2img = _reuse_without_upscale_json(tmp_path, monkeypatch, {"workflow": "img2img", "image_path": str(start), "image_strength": 0.65})
    _payload, txt2img = _reuse_without_upscale_json(tmp_path, monkeypatch, {"image_strength": 0.65})

    assert img2img["image_strength"] == "0.65"
    assert "image_strength" not in txt2img


def test_a_viewer_upscaled_asset_reuses_only_transparent_and_the_source_size(tmp_path, monkeypatch):
    monkeypatch.setattr("zvisiongenerator.web.gallery._asset_upscale_json", lambda *_args: None)
    source = tmp_path / "src.png"
    _make_png_with_config(source, {"schema": "zvisiongenerator.config.v1", "workflow": "txt2img", "model": "zit", "prompt": "fox", "seed": 1})
    overrides = {
        "workflow": "img2img",
        "image_strength": 0.65,
        "source": {"path": str(source), "width": 512, "height": 768, "workflow": "txt2img"},
        "generation": {"transparent": True, "sharpen": 0.6, "upscale": {"method": "creative", "factor": 2, "denoise": 0.3, "pre_sharpen": 0.4}},
    }
    config = {"schema": "zvisiongenerator.config.v1", "workflow": "txt2img", "model": "zit", "seed": 1, "steps": 8, "prompt": "fox", **overrides}
    _make_png_with_config(tmp_path / "up.png", config)
    payload = gallery_asset_to_json(_find_asset(list_gallery_assets(str(tmp_path)), "up.png"), _reuse_web_config())
    params = _reuse_params(payload)

    assert _finishing(params) == {"transparent": "true"}
    assert (params["width"], params["height"]) == ("512", "768")


def test_a_video_reuse_has_none_of_the_image_finishing_keys(tmp_path):
    _payload, params = _video_reuse(tmp_path, {"generation": {"transparent": True, "sharpen": 0.6}})

    assert _finishing(params) == {}


def _project_tree(root: Path) -> None:
    for relative in ("A/1.png", "A/deep/2.png", "B/3.png", "4.png", ".archive/5.png"):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        _make_plain_png(path)


def test_an_asset_names_its_project_and_a_top_level_or_dot_folder_file_has_none(tmp_path):
    _project_tree(tmp_path)
    assets = list_gallery_assets(str(tmp_path))

    projects = {asset.id: gallery_asset_to_json(asset, make_web_config())["project"] for asset in assets}

    assert projects == {"A/1.png": "A", "A/deep/2.png": "A", "B/3.png": "B", "4.png": None, ".archive/5.png": None}


def test_the_project_filter_keeps_exactly_that_projects_assets(tmp_path):
    _project_tree(tmp_path)
    assets = list_gallery_assets(str(tmp_path))

    def ids(project: str | None) -> set[str]:
        return {asset.id for asset in filter_and_sort_assets(assets, media_filter="all", sort_order="newest", project=project)}

    assert ids("A") == {"A/1.png", "A/deep/2.png"}
    assert ids("a") == set()
    assert ids("Nope") == set()
    assert len(ids(None)) == len(ids("")) == 5


def test_the_no_project_filter_keeps_the_files_that_sit_in_no_project(tmp_path):
    _project_tree(tmp_path)
    assets = list_gallery_assets(str(tmp_path))

    unsorted = filter_and_sort_assets(assets, media_filter="no_project", sort_order="newest")

    assert {asset.id for asset in unsorted} == {"4.png", ".archive/5.png"}


def test_the_no_project_filter_is_empty_inside_a_project(tmp_path):
    _project_tree(tmp_path)
    assets = list_gallery_assets(str(tmp_path))

    assert filter_and_sort_assets(assets, media_filter="no_project", sort_order="newest", project="A") == []


def test_the_project_filter_combines_with_the_media_filter_and_sort(tmp_path):
    _project_tree(tmp_path)
    (tmp_path / "A" / "clip.mp4").write_bytes(b"\x00" * 8)
    os.utime(tmp_path / "A" / "1.png", (1_000, 1_000))
    os.utime(tmp_path / "A" / "deep" / "2.png", (2_000, 2_000))
    assets = list_gallery_assets(str(tmp_path))

    images = filter_and_sort_assets(assets, media_filter="image", sort_order="oldest", project="A")

    assert [asset.id for asset in images] == ["A/1.png", "A/deep/2.png"]


def test_paging_counts_a_project_that_spans_several_pages(tmp_path):
    (tmp_path / "Big").mkdir()
    for index in range(5):
        _make_plain_png(tmp_path / "Big" / f"{index}.png")
    _make_plain_png(tmp_path / "other.png")
    assets = filter_and_sort_assets(list_gallery_assets(str(tmp_path)), media_filter="all", sort_order="newest", project="Big")

    second = build_gallery_page_json(assets, make_web_config(), page=2, page_size=2)

    assert (second["total_count"], second["total_pages"], len(second["assets"])) == (5, 3, 2)
    assert all(asset["project"] == "Big" for asset in second["assets"])


class TestOutputSourceFolder:
    @pytest.mark.parametrize(
        ("relative", "expected"),
        [("c.mp4", ""), ("B/c.mp4", "B"), ("B/deep/c.mp4", "B/deep"), (".hidden/c.mp4", ".hidden")],
    )
    def test_the_folder_of_an_asset_under_the_root(self, tmp_path, relative, expected):
        assert output_source_folder(str(tmp_path), str(tmp_path / relative)) == str(tmp_path / expected).rstrip("/")

    @pytest.mark.parametrize("relative", [".web_uploads/c.mp4", ".web_uploads/abc/c.mp4", "B/.web_uploads/c.mp4"])
    def test_a_staged_upload_is_not_an_asset(self, tmp_path, relative):
        assert output_source_folder(str(tmp_path), str(tmp_path / relative)) is None

    def test_a_source_outside_the_root_has_no_folder(self, tmp_path):
        assert output_source_folder(str(tmp_path / "out"), str(tmp_path / "elsewhere" / "c.mp4")) is None

    def test_a_link_out_of_the_root_has_no_folder(self, tmp_path):
        (tmp_path / "out").mkdir()
        (tmp_path / "elsewhere").mkdir()
        (tmp_path / "elsewhere" / "c.mp4").write_bytes(b"x")
        (tmp_path / "out" / "link.mp4").symlink_to(tmp_path / "elsewhere" / "c.mp4")

        assert output_source_folder(str(tmp_path / "out"), str(tmp_path / "out" / "link.mp4")) is None


def _png_bytes(path: Path, color: str) -> bytes:
    Image.new("RGB", (16, 16), color=color).save(path)
    return path.read_bytes()


def _move_ids(result) -> tuple[list[tuple[str, str]], list[str]]:
    return [(item.from_id, item.asset.id) for item in result.moved], [item.id for item in result.failed]


def test_a_move_renames_into_the_project_keeping_the_modified_time(tmp_path):
    _aged_png(tmp_path / "x.png", _CONFIG)
    before = (tmp_path / "x.png").stat().st_mtime_ns

    result = move_gallery_assets(str(tmp_path), ["x.png"], "B")

    assert _move_ids(result) == ([("x.png", "B/x.png")], [])
    assert not (tmp_path / "x.png").exists()
    assert (tmp_path / "B" / "x.png").stat().st_mtime_ns == before
    assert result.moved[0].asset.prompt == "A castle."
    assert result.moved[0].asset.modified_at == before / 1e9


def test_a_move_to_a_taken_name_takes_the_next_free_one_and_keeps_both_files(tmp_path):
    (tmp_path / "B").mkdir()
    theirs = _png_bytes(tmp_path / "B" / "x.png", "blue")
    ours = _png_bytes(tmp_path / "x.png", "green")

    result = move_gallery_assets(str(tmp_path), ["x.png"], "B")

    assert _move_ids(result) == ([("x.png", "B/x_2.png")], [])
    assert (tmp_path / "B" / "x.png").read_bytes() == theirs
    assert (tmp_path / "B" / "x_2.png").read_bytes() == ours


def test_a_broken_link_with_the_same_name_in_the_target_does_not_stall_the_move(tmp_path):
    (tmp_path / "B").mkdir()
    (tmp_path / "B" / "x.png").symlink_to(tmp_path / "gone.png")
    ours = _png_bytes(tmp_path / "x.png", "green")

    result = move_gallery_assets(str(tmp_path), ["x.png"], "B")

    assert _move_ids(result)[1] == []
    assert len(result.moved) == 1
    assert (tmp_path / result.moved[0].asset.id).read_bytes() == ours


def test_two_files_with_the_same_name_from_different_projects_both_land_in_the_target(tmp_path):
    for folder, color in (("A", "red"), ("C", "blue")):
        (tmp_path / folder).mkdir()
        _png_bytes(tmp_path / folder / "x.png", color)

    result = move_gallery_assets(str(tmp_path), ["A/x.png", "C/x.png"], "B")

    assert _move_ids(result) == ([("A/x.png", "B/x.png"), ("C/x.png", "B/x_2.png")], [])


def test_no_project_moves_to_the_root_and_a_sub_folder_is_flattened(tmp_path):
    (tmp_path / "A" / "sub").mkdir(parents=True)
    _make_plain_png(tmp_path / "A" / "sub" / "x.png")
    _make_plain_png(tmp_path / "A" / "y.png")

    to_b = move_gallery_assets(str(tmp_path), ["A/sub/x.png"], "B")
    to_root = move_gallery_assets(str(tmp_path), ["A/y.png"], None)

    assert _move_ids(to_b) == ([("A/sub/x.png", "B/x.png")], [])
    assert _move_ids(to_root) == ([("A/y.png", "y.png")], [])
    assert (tmp_path / "y.png").is_file() and (tmp_path / "B" / "x.png").is_file()


@pytest.mark.parametrize("project", [None, "", "  "])
def test_a_file_already_in_the_target_is_in_neither_list(tmp_path, project):
    _make_plain_png(tmp_path / "x.png")

    result = move_gallery_assets(str(tmp_path), ["x.png"], project)

    assert (result.moved, result.failed) == ((), ())
    assert [path.name for path in tmp_path.iterdir()] == ["x.png"]


def test_a_file_already_in_the_target_project_stays_even_in_a_sub_folder(tmp_path):
    (tmp_path / "A" / "sub").mkdir(parents=True)
    _make_plain_png(tmp_path / "A" / "sub" / "x.png")
    _make_plain_png(tmp_path / "A" / "x.png")

    result = move_gallery_assets(str(tmp_path), ["A/sub/x.png", "A/x.png"], "A")

    assert (result.moved, result.failed) == ((), ())
    assert sorted(path.relative_to(tmp_path).as_posix() for path in tmp_path.rglob("*.png")) == ["A/sub/x.png", "A/x.png"]


def test_the_target_folder_is_created_when_missing(tmp_path):
    _make_plain_png(tmp_path / "x.png")

    move_gallery_assets(str(tmp_path), ["x.png"], "New")

    assert (tmp_path / "New" / "x.png").is_file()


def test_each_file_is_reported_on_its_own_and_the_rest_still_move(tmp_path):
    _make_plain_png(tmp_path / "a.png")
    _make_plain_png(tmp_path / "b.png")
    (tmp_path / "notes.txt").write_text("x")

    result = move_gallery_assets(str(tmp_path), ["a.png", "missing.png", "../escape.png", "notes.txt", "b.png", "a.png"], "B")

    assert _move_ids(result) == ([("a.png", "B/a.png"), ("b.png", "B/b.png")], ["missing.png", "../escape.png", "notes.txt"])
    assert all(failure.detail for failure in result.failed)


def test_a_rename_that_fails_is_reported_and_the_rest_still_move(tmp_path, monkeypatch):
    _make_plain_png(tmp_path / "a.png")
    _make_plain_png(tmp_path / "b.png")
    real_replace = os.replace

    def replace(source, destination):
        if Path(source).name == "a.png":
            raise PermissionError(13, "Permission denied")
        real_replace(source, destination)

    monkeypatch.setattr("zvisiongenerator.web.gallery.os.replace", replace)

    result = move_gallery_assets(str(tmp_path), ["a.png", "b.png"], "B")

    assert _move_ids(result) == ([("b.png", "B/b.png")], ["a.png"])
    assert "Permission denied" in result.failed[0].detail
    assert sorted(path.name for path in (tmp_path / "B").iterdir()) == ["b.png"]
    assert (tmp_path / "a.png").is_file()


@pytest.mark.parametrize("project", ["../out", "a/b", ".hidden", "a\\b"])
def test_a_project_that_is_not_one_plain_folder_name_is_refused_before_anything_moves(tmp_path, project):
    _make_plain_png(tmp_path / "x.png")

    with pytest.raises(ValueError):
        move_gallery_assets(str(tmp_path), ["x.png"], project)

    assert [path.name for path in tmp_path.iterdir()] == ["x.png"]


def test_a_move_re_keys_the_index_row_and_a_listing_after_it_reads_no_facts(tmp_path, reads):
    _aged_png(tmp_path / "a.png", _CONFIG)
    _aged_png(tmp_path / "b.png", _CONFIG)
    list_gallery_assets(str(tmp_path))
    reads.clear()

    result = move_gallery_assets(str(tmp_path), ["a.png"], "B")
    listed = list_gallery_assets(str(tmp_path))

    assert _stored_rel_paths() == ["B/a.png", "b.png"]
    assert reads == []
    moved = result.moved[0].asset
    assert next(asset for asset in listed if asset.id == "B/a.png") == moved


def test_a_move_stores_the_stat_the_file_has_after_the_move(tmp_path):
    _aged_png(tmp_path / "a.png", _CONFIG)
    list_gallery_assets(str(tmp_path))

    move_gallery_assets(str(tmp_path), ["a.png"], "B")

    st = (tmp_path / "B" / "a.png").stat()
    with closing(sqlite3.connect(app_db.app_db_path())) as conn:
        row = conn.execute(f"SELECT mtime_ns, ctime_ns, size FROM gallery_assets_v{GALLERY_INDEX_VERSION} WHERE rel_path = 'B/a.png'").fetchone()
    assert row == (st.st_mtime_ns, st.st_ctime_ns, st.st_size)


def test_a_move_succeeds_when_the_database_is_unusable(tmp_path, monkeypatch):
    _aged_png(tmp_path / "a.png", _CONFIG)
    _use_unusable_index(monkeypatch, tmp_path)

    with pytest.warns(UserWarning):
        result = move_gallery_assets(str(tmp_path), ["a.png"], "B")

    assert _move_ids(result) == ([("a.png", "B/a.png")], [])
    assert result.moved[0].asset.prompt == "A castle."


def test_a_recorded_source_link_stays_as_written(tmp_path):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"\x00")
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"\x00" * 8)
    _backdate(source, clip)
    config = {"schema": "zvisiongenerator.config.v1", **_extend_config(source), "model": "ltx-8"}
    with patch("zvisiongenerator.web.gallery.ffprobe_json", return_value={}), patch("zvisiongenerator.web.gallery.config_from_probe", return_value=config):
        before = _find_asset(list_gallery_assets(str(tmp_path)), "clip.mp4")
        moved = move_gallery_assets(str(tmp_path), ["clip.mp4"], "B").moved[0].asset

    assert moved.id == "B/clip.mp4"
    assert moved.source_video == before.source_video == str(source)


# ---------------------------------------------------------------------------
# Stars
# ---------------------------------------------------------------------------


def _star(*asset_ids: str) -> None:
    for asset_id in asset_ids:
        gallery._ASSET_RECORDS.set_starred(asset_id, True)


def _starred_ids() -> frozenset[str]:
    return gallery._ASSET_RECORDS.starred_ids()


def _use_unreadable_stars(monkeypatch) -> None:
    def refuse(*_args, **_kwargs):
        raise gallery.AssetRecordsError("disk full")

    for name in ("starred_ids", "rename", "forget"):
        monkeypatch.setattr(gallery._ASSET_RECORDS, name, refuse)


def test_a_listing_reports_which_files_are_starred(tmp_path):
    _make_plain_png(tmp_path / "a.png")
    _make_plain_png(tmp_path / "b.png")
    (tmp_path / "clip.mp4").write_bytes(b"\x00" * 8)
    (tmp_path / "take.wav").write_bytes(b"\x00" * 8)
    _star("a.png", "clip.mp4")

    assets = list_gallery_assets(str(tmp_path))

    expected = {"a.png": True, "b.png": False, "clip.mp4": True, "take.wav": False}
    assert {asset.id: asset.starred for asset in assets} == expected
    assert {asset.id: gallery_asset_to_json(asset, make_web_config())["starred"] for asset in assets} == expected


def test_the_starred_filter_combines_with_the_media_filter_and_the_project(tmp_path):
    (tmp_path / "A").mkdir()
    _make_plain_png(tmp_path / "A" / "one.png")
    _make_plain_png(tmp_path / "A" / "two.png")
    _make_plain_png(tmp_path / "B.png")
    (tmp_path / "A" / "clip.mp4").write_bytes(b"\x00" * 8)
    _star("A/one.png", "A/clip.mp4", "B.png")
    assets = list_gallery_assets(str(tmp_path))

    def ids(**options) -> set[str]:
        return {asset.id for asset in filter_and_sort_assets(assets, media_filter=options.pop("media_filter", "all"), sort_order="newest", **options)}

    assert ids(starred=True) == {"A/one.png", "A/clip.mp4", "B.png"}
    assert ids(starred=True, media_filter="image") == {"A/one.png", "B.png"}
    assert ids(starred=True, project="A") == {"A/one.png", "A/clip.mp4"}
    assert ids(starred=True, media_filter="image", project="A") == {"A/one.png"}
    assert ids(starred=True, media_filter="no_project") == {"B.png"}
    assert ids() == {"A/one.png", "A/two.png", "A/clip.mp4", "B.png"}


def _searchable_tree(root: Path) -> None:
    """A lighthouse prompt, an enhanced file the user wrote as 'a tower', a name that says harbour, and a file with nothing to match."""
    config = {"schema": "zvisiongenerator.config.v1", "workflow": "txt2img", "model": "zit", "seed": 1, "steps": 8}
    (root / "A").mkdir()
    _make_png_with_config(root / "A" / "one.png", {**config, "prompt": "A Lighthouse at dusk"})
    _make_png_with_config(root / "A" / "two.png", {**config, "prompt": "A tall stone beacon above the sea", "prompt_input": "a tower on a cliff"})
    _make_plain_png(root / "harbour_morning.png")
    _make_plain_png(root / "other.png")
    (root / "A" / "lighthouse.mp4").write_bytes(b"\x00" * 8)


def _search_ids(assets: list[GalleryAsset], query: str, **options) -> set[str]:
    return {asset.id for asset in filter_and_sort_assets(assets, media_filter=options.pop("media_filter", "all"), sort_order="newest", query=query, **options)}


def test_a_search_matches_the_prompt_the_own_prompt_of_an_enhanced_file_and_the_file_name(tmp_path):
    _searchable_tree(tmp_path)
    assets = list_gallery_assets(str(tmp_path))

    assert _search_ids(assets, "dusk") == {"A/one.png"}
    assert _search_ids(assets, "beacon") == {"A/two.png"}
    assert _search_ids(assets, "tower on a cliff") == {"A/two.png"}
    assert _search_ids(assets, "harbour") == {"harbour_morning.png"}
    assert _search_ids(assets, "lighthouse") == {"A/one.png", "A/lighthouse.mp4"}


def test_a_search_matches_the_scene_and_the_own_scene_of_a_video(tmp_path):
    _make_plain_png(tmp_path / "plain.png")
    base = list_gallery_assets(str(tmp_path))[0]
    scene_only = replace(base, id="scene_only.mp4", name="scene_only.mp4", prompt="", scene="A lighthouse at dusk", scene_input="a tower by the sea")
    with_action = replace(base, id="with_action.mp4", name="with_action.mp4", prompt="The camera pans left.", scene="A quiet harbour")
    assets = [scene_only, with_action]

    assert _search_ids(assets, "lighthouse") == {"scene_only.mp4"}
    assert _search_ids(assets, "TOWER BY") == {"scene_only.mp4"}
    assert _search_ids(assets, "harbour") == {"with_action.mp4"}
    assert _search_ids(assets, "camera pans") == {"with_action.mp4"}


def test_a_search_matches_the_texts_of_the_later_parts_sent_and_your_own(tmp_path):
    _make_plain_png(tmp_path / "plain.png")
    base = list_gallery_assets(str(tmp_path))[0]
    chain = replace(base, id="chain.mp4", name="chain.mp4", prompt="A busker plays.", next_parts=("A crowd gathers.", ""), next_parts_input=("people stop", ""))

    assert _search_ids([chain], "crowd gathers") == {"chain.mp4"}
    assert _search_ids([chain], "people stop") == {"chain.mp4"}
    assert _search_ids([chain], "submarine") == set()


def test_a_search_matches_the_scenes_a_review_changed_in_a_video_made_in_parts(tmp_path):
    _make_plain_png(tmp_path / "plain.png")
    base = list_gallery_assets(str(tmp_path))[0]
    chain = replace(base, id="chain.mp4", name="chain.mp4", prompt="A busker plays.", scene="A square.", next_parts=("A crowd gathers.",), next_scenes=("A lighthouse at dusk.",))

    assert _search_ids([chain], "lighthouse") == {"chain.mp4"}
    assert _search_ids([chain], "submarine") == set()


def test_the_recorded_next_scenes_reach_the_asset(tmp_path):
    (tmp_path / "clip.mp4").write_bytes(b"\x00" * 8)
    config = {
        "schema": "zvisiongenerator.config.v1",
        "workflow": "txt2vid",
        "model": "ltx-8",
        "scene": "A square.",
        "frame_count": 121,
        "parts": 3,
        "next_parts": ["a", "b"],
        "next_scenes": ["A square.", "A cave."],
    }
    with _video_probe_returning(config):
        asset = _find_asset(list_gallery_assets(str(tmp_path)), "clip.mp4")

    assert asset.next_scenes == ("A square.", "A cave.")


def test_reuse_of_a_chain_whose_scene_changed_brings_back_part_ones_scene(tmp_path, monkeypatch):
    monkeypatch.setattr("zvisiongenerator.web.gallery.supports_video_extend", lambda: True)

    _, params = _video_reuse(tmp_path, {"frame_count": 481, "parts": 3, "scene": "A square.", "prompt": "A busker plays.", "next_parts": ["one", "two"], "next_scenes": ["A cave.", "A cave."]})

    assert params["scene"] == "A square."


def test_a_search_ignores_case_and_surrounding_spaces(tmp_path):
    _searchable_tree(tmp_path)
    assets = list_gallery_assets(str(tmp_path))

    assert _search_ids(assets, "  LIGHTHOUSE ") == _search_ids(assets, "lighthouse") == {"A/one.png", "A/lighthouse.mp4"}
    assert _search_ids(assets, "HARBOUR") == {"harbour_morning.png"}


def test_an_empty_or_blank_search_keeps_every_file(tmp_path):
    _searchable_tree(tmp_path)
    assets = list_gallery_assets(str(tmp_path))
    everything = {asset.id for asset in filter_and_sort_assets(assets, media_filter="all", sort_order="newest")}

    assert len(everything) == 5
    assert _search_ids(assets, "") == _search_ids(assets, "   ") == everything


def test_a_search_with_no_match_is_empty(tmp_path):
    _searchable_tree(tmp_path)

    assert _search_ids(list_gallery_assets(str(tmp_path)), "submarine") == set()


def test_a_search_combines_with_the_media_filter_the_star_and_the_project(tmp_path):
    _searchable_tree(tmp_path)
    _star("A/lighthouse.mp4", "harbour_morning.png")
    assets = list_gallery_assets(str(tmp_path))

    assert _search_ids(assets, "lighthouse", media_filter="video") == {"A/lighthouse.mp4"}
    assert _search_ids(assets, "lighthouse", media_filter="image") == {"A/one.png"}
    assert _search_ids(assets, "lighthouse", starred=True) == {"A/lighthouse.mp4"}
    assert _search_ids(assets, "harbour", starred=True) == {"harbour_morning.png"}
    assert _search_ids(assets, "harbour", project="A") == set()
    assert _search_ids(assets, "lighthouse", project="A") == {"A/one.png", "A/lighthouse.mp4"}
    assert _search_ids(assets, "harbour", media_filter="no_project") == {"harbour_morning.png"}


def test_a_move_keeps_the_star_under_the_new_id(tmp_path):
    _make_plain_png(tmp_path / "a.png")
    _make_plain_png(tmp_path / "b.png")
    _star("a.png")

    result = move_gallery_assets(str(tmp_path), ["a.png", "b.png"], "B")

    assert {moved.asset.id: moved.asset.starred for moved in result.moved} == {"B/a.png": True, "B/b.png": False}
    assert _starred_ids() == {"B/a.png"}


def test_a_move_succeeds_and_warns_when_the_stars_cannot_be_updated(tmp_path, monkeypatch):
    _make_plain_png(tmp_path / "a.png")
    _use_unreadable_stars(monkeypatch)

    with pytest.warns(UserWarning, match="stars"):
        result = move_gallery_assets(str(tmp_path), ["a.png"], "B")

    assert [moved.asset.id for moved in result.moved] == ["B/a.png"]


def test_a_listing_still_lists_every_file_unstarred_when_the_stars_cannot_be_read(tmp_path, monkeypatch):
    _make_plain_png(tmp_path / "a.png")
    _make_plain_png(tmp_path / "b.png")
    _star("a.png")
    _use_unreadable_stars(monkeypatch)

    with pytest.warns(UserWarning, match="unstarred"):
        assets = list_gallery_assets(str(tmp_path))

    assert {asset.id: asset.starred for asset in assets} == {"a.png": False, "b.png": False}


def test_an_output_path_reports_its_star(tmp_path):
    starred = _aged_png(tmp_path / "a.png", _CONFIG)
    plain = _aged_png(tmp_path / "b.png", _CONFIG)
    _star("a.png")

    assert gallery_asset_for_output_path(str(tmp_path), str(starred)).starred is True
    assert gallery_asset_for_output_path(str(tmp_path), str(plain)).starred is False


# ---------------------------------------------------------------------------
# Bulk delete
# ---------------------------------------------------------------------------


def test_a_delete_reports_each_file_on_its_own_and_the_rest_still_go(tmp_path, monkeypatch):
    for name in ("a.png", "b.png", "c.png"):
        _aged_png(tmp_path / name)
    list_gallery_assets(str(tmp_path))
    _star("a.png", "b.png")
    real_unlink = Path.unlink

    def unlink(self, *args, **kwargs):
        if self.name == "b.png":
            raise PermissionError(13, "Permission denied")
        real_unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", unlink)

    result = delete_gallery_assets(str(tmp_path), ["a.png", "b.png", "c.png"])

    assert [item.id for item in result.deleted] == ["a.png", "c.png"]
    assert [item.id for item in result.failed] == ["b.png"]
    assert sorted(path.name for path in tmp_path.glob("*.png")) == ["b.png"]
    assert _stored_rel_paths() == ["b.png"]
    assert _starred_ids() == {"b.png"}


def test_a_file_that_is_already_gone_counts_as_deleted_and_loses_its_star(tmp_path):
    _star("gone.png")

    result = delete_gallery_assets(str(tmp_path), ["gone.png"])

    assert [(item.id, item.kind, item.starred) for item in result.deleted] == [("gone.png", "image", True)]
    assert result.failed == ()
    assert _starred_ids() == frozenset()


def test_an_id_that_is_not_a_media_file_under_the_root_fails(tmp_path):
    (tmp_path / "notes.txt").write_text("x")
    (tmp_path / "folder.png").mkdir()
    outside = tmp_path.parent / f"{tmp_path.name}-outside.png"
    _make_plain_png(outside)

    result = delete_gallery_assets(str(tmp_path), ["notes.txt", "../escape.png", f"../{outside.name}", "", "folder.png"])

    assert [failure.id for failure in result.failed] == ["notes.txt", "../escape.png", f"../{outside.name}", "", "folder.png"]
    assert result.deleted == ()
    assert (tmp_path / "notes.txt").exists() and outside.exists() and (tmp_path / "folder.png").is_dir()


def test_a_repeated_id_is_deleted_once(tmp_path):
    _aged_png(tmp_path / "a.png")

    result = delete_gallery_assets(str(tmp_path), ["a.png", "a.png"])

    assert [item.id for item in result.deleted] == ["a.png"]
    assert result.failed == ()


def test_a_delete_succeeds_and_warns_when_the_stars_cannot_be_updated(tmp_path, monkeypatch):
    _aged_png(tmp_path / "a.png")
    _use_unreadable_stars(monkeypatch)

    with pytest.warns(UserWarning, match="stars"):
        result = delete_gallery_assets(str(tmp_path), ["a.png"])

    assert [item.id for item in result.deleted] == ["a.png"]
    assert not (tmp_path / "a.png").exists()


# ---------------------------------------------------------------------------
# Adjusted copies: copied_from, the file's real size, and versioned image URLs
# ---------------------------------------------------------------------------

_GENERATED = {
    "schema": "zvisiongenerator.config.v1",
    "workflow": "txt2img",
    "prompt": "A red fox curls up in deep snow.",
    "model": "zit",
    "seed": 7,
    "steps": 8,
    "guidance": 3.5,
    "width": 512,
    "height": 768,
    "ratio": "2:3",
    "size": "m",
    "generation": {"transparent": True, "sharpen": 0.6, "contrast": 1.1, "upscale": {"method": "creative", "factor": 2, "denoise": 0.3, "pre_sharpen": 0.4}},
}


def _save_copy(tmp_path: Path, original: Path, config: dict, *, size: tuple[int, int], name: str = "copy.png") -> Path:
    """Write the copy an adjust would save: *config* plus ``copied_from``, at *size* pixels."""
    path = tmp_path / name
    _make_png_with_config(path, with_copied_from(config, original), size=size)
    return path


def _asset_json(tmp_path: Path, name: str, web_config=None) -> dict:
    return gallery_asset_to_json(_find_asset(list_gallery_assets(str(tmp_path)), name), web_config or make_web_config())


@pytest.mark.parametrize(
    "config",
    [
        _GENERATED,
        {
            **_GENERATED,
            "workflow": "img2img",
            "image_path": "/in/start.png",
            "image_strength": 0.6,
            "source": {"path": "/out/original.png", "width": 512, "height": 768, "workflow": "txt2img"},
        },
    ],
    ids=["generation_with_post_processing", "upscale"],
)
def test_reuse_of_a_copy_equals_reuse_of_its_original(tmp_path, monkeypatch, config):
    original = tmp_path / "original.png"
    _make_png_with_config(original, config)
    _save_copy(tmp_path, original, config, size=(300, 500))

    real_menu = gallery._asset_upscale_json
    for upscale_menu in (lambda *_a: None, real_menu):
        monkeypatch.setattr("zvisiongenerator.web.gallery._asset_upscale_json", upscale_menu)
        assert _asset_json(tmp_path, "copy.png")["reuse_workspace_url"] == _asset_json(tmp_path, "original.png")["reuse_workspace_url"]
    assert "copied_from" not in _asset_json(tmp_path, "copy.png")["reuse_workspace_url"]


def test_a_cropped_copy_reports_its_real_size_and_no_ratio_but_reuses_the_generation_size(tmp_path):
    original = tmp_path / "original.png"
    _make_png_with_config(original, _GENERATED)
    _save_copy(tmp_path, original, _GENERATED, size=(300, 500))

    payload = _asset_json(tmp_path, "copy.png")
    params = _reuse_params(payload)

    assert (payload["width"], payload["height"], payload["ratio"]) == (300, 500, None)
    assert (params["width"], params["height"], params["ratio"]) == ("512", "768", "2:3")
    # The upscale menu starts from the file's real pixels.
    first = payload["upscale"]["factors"][0]
    assert (first["width"], first["height"]) == upscale_output_size(300, 500, first["factor"])


def test_a_colour_only_copy_keeps_its_ratio(tmp_path):
    original = tmp_path / "original.png"
    _make_png_with_config(original, _GENERATED)
    _save_copy(tmp_path, original, _GENERATED, size=(512, 768))

    payload = _asset_json(tmp_path, "copy.png")

    assert (payload["width"], payload["height"], payload["ratio"]) == (512, 768, "2:3")


def test_an_image_whose_file_size_differs_from_its_recorded_size_reports_the_files(tmp_path):
    _make_png_with_config(tmp_path / "odd.png", _GENERATED, size=(40, 30))
    asset = _find_asset(list_gallery_assets(str(tmp_path)), "odd.png")

    assert (asset.width, asset.height, asset.recorded_width, asset.recorded_height) == (40, 30, 512, 768)


def test_a_copys_source_is_its_original_with_an_id_when_the_original_is_in_the_gallery(tmp_path):
    original = tmp_path / "original.png"
    _make_png_with_config(original, _GENERATED)
    _save_copy(tmp_path, original, _GENERATED, size=(300, 500))

    source = _asset_json(tmp_path, "copy.png")["details"]["source"]

    assert source["id"] == "original.png"
    assert Path(source["path"]) == original
    assert _asset_json(tmp_path, "original.png")["details"]["source"] is None


def test_a_copys_source_has_no_id_when_the_original_is_gone(tmp_path):
    _save_copy(tmp_path, tmp_path / "gone.png", _GENERATED, size=(300, 500))

    source = _asset_json(tmp_path, "copy.png")["details"]["source"]

    assert source["id"] is None
    assert source["path"].endswith("gone.png")


def test_a_copy_of_an_upscale_shows_the_original_as_its_source_not_the_upscales_source(tmp_path):
    upscale = {**_GENERATED, "workflow": "img2img", "source": {"path": "/out/before.png", "width": 512, "height": 768, "workflow": "txt2img"}}
    original = tmp_path / "original.png"
    _make_png_with_config(original, upscale)
    _save_copy(tmp_path, original, upscale, size=(300, 500))

    assert _asset_json(tmp_path, "copy.png")["details"]["source"]["id"] == "original.png"
    assert _asset_json(tmp_path, "original.png")["details"]["source"]["path"] == "/out/before.png"


def test_an_image_lists_its_whole_recorded_settings_its_display_name_and_its_file_size(tmp_path):
    config = {**_GENERATED, "model": "zit", "first_sigma": 1.005, "tiling": {"overlap": 64}}
    path = tmp_path / "pic.png"
    _make_png_with_config(path, config)

    payload = _asset_json(tmp_path, "pic.png")

    assert payload["recorded"] == json.loads(json.dumps(config))
    assert payload["model"] == "zit"
    assert payload["model_label"] == gallery.model_display_name("zit")
    assert payload["file_bytes"] == path.stat().st_size
    assert payload["fps"] is None


def test_the_details_projection_keeps_only_what_other_features_read(tmp_path):
    _make_png_with_config(tmp_path / "pic.png", {**_GENERATED, "negative_prompt": "blurry", "scheduler": "beta"})

    details = _asset_json(tmp_path, "pic.png")["details"]

    assert set(details) == {"model_family", "generation", "source"}


def test_an_image_without_settings_lists_an_empty_recorded_object_and_no_model_label(tmp_path):
    _make_plain_png(tmp_path / "plain.png")

    payload = _asset_json(tmp_path, "plain.png")

    assert (payload["recorded"], payload["model_label"]) == ({}, None)
    assert payload["file_bytes"] == (tmp_path / "plain.png").stat().st_size


def test_a_video_lists_its_whole_recorded_settings_its_file_size_and_its_frame_rate(tmp_path):
    config = {"schema": "zvisiongenerator.config.v1", "workflow": "txt2vid", "model": "ltx-8", "prompt": "A fox.", "frame_count": 121, "parts": 3, "next_parts": ["a", "b"]}
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"\x00" * 8)

    with _video_probe_returning(config, size=(1280, 704)):
        payload = gallery_asset_to_json(_find_asset(list_gallery_assets(str(tmp_path)), "clip.mp4"), make_web_config())

    assert payload["recorded"] == config
    assert (payload["file_bytes"], payload["fps"]) == (8, 24.0)
    assert payload["model_label"] == gallery.model_display_name("ltx-8")
    assert "recorded_workflow" not in payload["details"]


def test_a_video_without_settings_lists_an_empty_recorded_object(tmp_path):
    (tmp_path / "clip.mp4").write_bytes(b"\x00" * 8)

    with _video_probe_returning(None, size=(64, 64)):
        payload = gallery_asset_to_json(_find_asset(list_gallery_assets(str(tmp_path)), "clip.mp4"), make_web_config())

    assert (payload["recorded"], payload["model_label"]) == ({}, None)


def test_image_urls_carry_the_modification_time_and_change_when_the_file_is_rewritten(tmp_path):
    path = tmp_path / "pic.png"
    _make_png_with_config(path, _GENERATED)
    _backdate(path)
    first = _asset_json(tmp_path, "pic.png")
    stamp = path.stat().st_mtime_ns

    assert first["url"] == f"/media/pic.png?v={stamp}"
    assert first["thumbnail_url"] == f"/thumbs/pic.png?v={stamp}"

    _make_png_with_config(path, _GENERATED, size=(20, 20))
    os.utime(path, ns=(stamp + 5_000_000_000, stamp + 5_000_000_000))
    second = _asset_json(tmp_path, "pic.png")

    assert second["url"] == f"/media/pic.png?v={stamp + 5_000_000_000}"
    assert second["thumbnail_url"] == f"/thumbs/pic.png?v={stamp + 5_000_000_000}"


def test_job_output_files_returns_the_slim_fields_of_existing_files_and_leaves_out_missing_ones(tmp_path):
    write_png(tmp_path / "sub" / "a b.png")

    files = job_output_files(tmp_path, ["sub/a b.png", "gone.png"])

    assert files == [
        {
            "id": "sub/a b.png",
            "media_type": "image",
            "filename": "a b.png",
            "thumbnail_url": f"/thumbs/sub/a%20b.png?v={(tmp_path / 'sub' / 'a b.png').stat().st_mtime_ns}",
        }
    ]
