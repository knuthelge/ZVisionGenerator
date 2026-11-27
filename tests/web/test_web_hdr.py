"""Tests for the Web UI's HDR copy: the /api/hdr contract, the job it describes and what the gallery offers on a copy."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from tests._factories import make_extend_source, make_probe
from tests.web._helpers import ffprobe_cannot_read_files

from zvisiongenerator import video_file_upscale_runner
from zvisiongenerator.utils.provenance import build_video_hdr_payload, build_video_upscale_payload
from zvisiongenerator.utils.seedvr2 import FP8_WEIGHTS, SeedVR2Settings, SeedVR2Setup, SeedVR2Tier
from zvisiongenerator.utils.video_extend import ExtendInspection, extend_source_problems
from zvisiongenerator.web import hdr_api
from zvisiongenerator.web import server as web_server
from zvisiongenerator.web.config import WebUiDefaultModels
from zvisiongenerator.web.gallery import EXTEND_HDR_COPY_REASON, gallery_asset_to_json, list_gallery_assets
from zvisiongenerator.web.web_runner import JobConflictError

_SOURCE_CONFIG = {
    "schema": "zvisiongenerator.config.v1",
    "workflow": "txt2vid",
    "model": "ltx-8",
    "seed": 5,
    "steps": 8,
    "prompt": "A knight rides in.",
    "frame_count": 97,
    "width": 512,
    "height": 256,
}


@pytest.fixture(autouse=True)
def _no_ffprobe(monkeypatch):
    ffprobe_cannot_read_files(monkeypatch)


# ── The request body ────────────────────────────────────────────────────────


@pytest.mark.parametrize("look", ["natural", "vivid"])
def test_a_body_with_a_look_is_accepted(look):
    assert hdr_api.hdr_json_request({"asset_id": "set/clip.mp4", "look": look}) == ("set/clip.mp4", look)


@pytest.mark.parametrize(
    "body",
    [None, [], "x", {}, {"look": "natural"}, {"asset_id": "", "look": "natural"}, {"asset_id": " ", "look": "natural"}, {"asset_id": 3, "look": "natural"}, {"asset_id": "a.mp4"}]
    + [{"asset_id": "a.mp4", "look": look} for look in (None, "", "subtle", "medium", "Natural", 1)],
)
def test_a_bad_body_is_refused(body):
    with pytest.raises(ValueError):
        hdr_api.hdr_json_request(body)


# ── The plan ────────────────────────────────────────────────────────────────


def _web_config(tmp_path):
    return SimpleNamespace(output_dir=str(tmp_path), default_models=WebUiDefaultModels(image="zit", video="ltx-8"))


def test_the_plan_saves_beside_the_source_and_describes_the_job(tmp_path):
    clip = tmp_path / "Reel" / "clip.mp4"
    source = make_extend_source(path=clip, width=768, height=448, prompt="A knight rides in.")

    request, context = hdr_api.plan_video_hdr(source, _SOURCE_CONFIG, _web_config(tmp_path), "vivid")

    assert (request.source, request.recorded_config, request.look) == (source, _SOURCE_CONFIG, "vivid")
    assert Path(request.output_dir) == clip.parent
    assert (context["workflow"], context["job_type"], context["media_type"]) == ("hdr", "HDR", "video")
    assert (context["prompt"], context["model"], context["meta"], context["runs"]) == ("A knight rides in.", "", "Vivid", 1)
    assert (context["width"], context["height"], context["notices"], context["settings"]) == (768, 448, [], {})
    assert context["inputs"] == [{"role": "source", "name": "clip.mp4", "kind": "video"}]
    assert (context["save_project"], context["output_dir"]) == ("Reel", str(tmp_path))


def test_the_plan_of_a_clip_without_a_prompt_has_an_empty_one(tmp_path):
    source = make_extend_source(path=tmp_path / "clip.mp4", prompt=None)

    _request, context = hdr_api.plan_video_hdr(source, None, _web_config(tmp_path), "natural")

    assert (context["prompt"], context["meta"], context["save_project"]) == ("", "Natural", None)


# ── The route ───────────────────────────────────────────────────────────────


@pytest.fixture
def hdr_client(monkeypatch, tmp_path):
    submitted: list[dict] = []
    web_config = _web_config(tmp_path)
    source = make_extend_source(path=tmp_path / "clip.mp4", width=768, height=448, frame_count=121, scene=None, prompt=None)
    monkeypatch.setattr(web_server, "load_web_config", lambda: web_config)
    monkeypatch.setattr(web_server, "_media_output_root", lambda: tmp_path.resolve())
    monkeypatch.setattr(web_server, "require_ffmpeg", lambda: None)
    monkeypatch.setattr(web_server, "read_video_file_source", lambda path, *, refusal: (source, _SOURCE_CONFIG))

    def _submit(**kwargs):
        submitted.append(kwargs)
        return "job-hdr"

    monkeypatch.setattr(web_server.web_runner, "submit_video_hdr_job", _submit)
    (tmp_path / "clip.mp4").write_bytes(b"\x00")
    with TestClient(web_server.app) as client:
        yield SimpleNamespace(client=client, root=tmp_path, monkeypatch=monkeypatch, submitted=submitted, source=source)


def _post(client, **body):
    return client.client.post("/api/hdr", json={"asset_id": "clip.mp4", "look": "natural", **body})


@pytest.mark.parametrize("look", ["natural", "vivid"])
def test_the_route_queues_the_job_and_answers_with_it(hdr_client, look):
    response = _post(hdr_client, look=look)

    assert response.status_code == 200
    payload = response.json()
    assert (payload["job_id"], payload["workflow"], payload["job_type"], payload["media_type"]) == ("job-hdr", "hdr", "HDR", "video")
    assert (payload["meta"], payload["supported_controls"], payload["runs"], payload["notices"]) == (look.capitalize(), ["quit"], 1, [])
    submitted = hdr_client.submitted[0]
    request = submitted["request"]
    assert (request.look, request.source, request.recorded_config) == (look, hdr_client.source, _SOURCE_CONFIG)
    assert Path(request.output_dir) == hdr_client.root
    assert submitted["context"]["inputs"] == [{"role": "source", "name": "clip.mp4", "kind": "video"}]
    assert callable(submitted["admission_check"])


def test_the_route_reads_the_source_with_its_own_refusal_wording(hdr_client):
    seen: list[str] = []

    def _read(path, *, refusal):
        seen.append(refusal)
        return hdr_client.source, None

    hdr_client.monkeypatch.setattr(web_server, "read_video_file_source", _read)

    assert _post(hdr_client).status_code == 200
    assert seen == ["can't be made HDR: "]


def _without_ffmpeg(client):
    def _missing():
        raise RuntimeError("ffmpeg is not installed.")

    client.monkeypatch.setattr(web_server, "require_ffmpeg", _missing)


def _with_the_real_reader(client):
    client.monkeypatch.setattr(web_server, "read_video_file_source", video_file_upscale_runner.read_video_file_source)


def _busy(client):
    def _raise(**_kwargs):
        raise JobConflictError("busy")

    client.monkeypatch.setattr(web_server.web_runner, "submit_video_hdr_job", _raise)


def _refused(client):
    def _raise(path, *, refusal):
        raise ValueError(f"{Path(path).name} {refusal}It is already HDR.")

    client.monkeypatch.setattr(web_server, "read_video_file_source", _raise)


def _image(client):
    (client.root / "pic.png").write_bytes(b"\x89PNG")


@pytest.mark.parametrize(
    ("body", "setup", "status"),
    [
        pytest.param({"look": "strong"}, None, 422, id="unknown look"),
        pytest.param({"look": None}, None, 422, id="no look"),
        pytest.param({"asset_id": None}, None, 422, id="no asset"),
        pytest.param({"asset_id": "pic.png"}, _image, 422, id="not a video"),
        pytest.param({"asset_id": "../clip.mp4"}, None, 422, id="outside the output folder"),
        pytest.param({}, _without_ffmpeg, 422, id="no ffmpeg"),
        pytest.param({}, _refused, 422, id="refused source"),
        pytest.param({"asset_id": "gone.mp4"}, _with_the_real_reader, 404, id="missing file"),
        pytest.param({}, _busy, 409, id="busy"),
    ],
)
def test_the_route_refusals(hdr_client, body, setup, status):
    if setup:
        setup(hdr_client)
    body = {key: value for key, value in {"asset_id": "clip.mp4", "look": "natural", **body}.items() if value is not None}

    response = hdr_client.client.post("/api/hdr", json=body)

    assert response.status_code == status
    assert hdr_client.submitted == []


def test_a_refused_source_names_the_file_and_says_it_cant_be_made_hdr(hdr_client):
    _refused(hdr_client)

    response = _post(hdr_client)

    assert response.json()["detail"].startswith("clip.mp4 can't be made HDR:")


def test_a_body_that_is_not_json_is_refused(hdr_client):
    response = hdr_client.client.post("/api/hdr", content=b"not json", headers={"content-type": "application/json"})

    assert response.status_code == 422


@pytest.mark.parametrize(
    ("overrides", "audio_ok"),
    [({"color_trc": "smpte2084"}, True), ({"color_trc": "arib-std-b67"}, True), ({"avg_frame_rate": "2400/101"}, True), ({"has_audio": True}, False)],
    ids=["pq", "hlg", "variable frame rate", "unreadable sound"],
)
def test_the_route_refuses_what_the_upscale_refuses(hdr_client, monkeypatch, overrides, audio_ok):
    probe = make_probe(**{"frame_count": 72, "color_space": "bt709", "color_primaries": "bt709", "color_trc": "bt709", **overrides})
    problems = tuple(extend_source_problems(probe, None, audio_ok=audio_ok))
    _with_the_real_reader(hdr_client)
    monkeypatch.setattr(video_file_upscale_runner, "inspect_extend_source", lambda path: ExtendInspection(probe, None, problems, None))

    response = _post(hdr_client)

    assert response.status_code == 422
    assert "can't be made HDR:" in response.json()["detail"]
    assert hdr_client.submitted == []


# ── The gallery on a copy ───────────────────────────────────────────────────


def _reuse_web_config():
    return SimpleNamespace(image_model_options=("zit",), video_model_options=("ltx-8",), default_models=WebUiDefaultModels(image="zit", video="ltx-8"), seedvr2=None)


def _video_json(tmp_path, name, config, monkeypatch):
    monkeypatch.setattr("zvisiongenerator.web.gallery.supports_video_extend", lambda: True)
    monkeypatch.setattr("zvisiongenerator.web.gallery.video_file_upscale_method", lambda: "seedvr2")
    web_config = _reuse_web_config()
    web_config.seedvr2 = _seedvr2()
    (tmp_path / name).write_bytes(b"\x00" * 8)
    tags = {"zvisiongenerator.config": json.dumps(config)}
    stream = {"codec_type": "video", "codec_name": "hevc", "width": 512, "height": 256, "r_frame_rate": "24/1", "avg_frame_rate": "24/1"}
    with patch("zvisiongenerator.web.gallery.ffprobe_json", return_value={"streams": [stream], "format": {"tags": tags}}):
        asset = next(item for item in list_gallery_assets(str(tmp_path)) if item.name == name)
    return gallery_asset_to_json(asset, web_config)


def _seedvr2():
    tier = SeedVR2Tier("seedvr2-7b", weights_gb=1.6, activation_floor_gb=5.0, activation_base_gb=0.21, activation_gb_per_mp=0.556, system_gb=22)
    settings = SeedVR2Settings(model="auto", softness=0.75, video_softness=0.0, reference_megapixels=16, tiers=(tier,))
    return SeedVR2Setup(settings=settings, tier=tier, budget_bytes=10240 * 1024 * 1024, downloaded=False, weights=FP8_WEIGHTS)


def _copy_config(source_config, tmp_path):
    return build_video_hdr_payload(source_config, source_path=str(tmp_path / "clip.mp4"), look="vivid", generation_time=3.2)


def test_an_hdr_copy_links_back_to_its_source_and_records_its_look(tmp_path, monkeypatch):
    original = _video_json(tmp_path, "clip.mp4", _SOURCE_CONFIG, monkeypatch)

    copy = _video_json(tmp_path, "clip_hdr.mp4", _copy_config(_SOURCE_CONFIG, tmp_path), monkeypatch)

    assert copy["details"]["source"]["id"] == original["id"]
    assert copy["details"]["generation"]["hdr"] == {"look": "vivid"}
    assert copy["details"]["generation"]["time"] == 3.2
    assert "hdr" not in original["details"]["generation"]


def test_a_copy_reuses_the_settings_of_its_source(tmp_path, monkeypatch):
    original = _video_json(tmp_path, "clip.mp4", _SOURCE_CONFIG, monkeypatch)

    copy = _video_json(tmp_path, "clip_hdr.mp4", _copy_config(_SOURCE_CONFIG, tmp_path), monkeypatch)

    assert copy["has_reusable_config"] is original["has_reusable_config"] is True
    assert copy["reuse_workspace_url"] == original["reuse_workspace_url"]
    assert copy["prompt"] == original["prompt"]


def test_a_copy_of_a_clip_with_no_recorded_settings_has_nothing_to_reuse_and_keeps_the_file_name_caption(tmp_path, monkeypatch):
    copy = _video_json(tmp_path, "walk_in_rain_hdr.mp4", _copy_config(None, tmp_path), monkeypatch)

    assert copy["has_reusable_config"] is False
    assert copy["prompt"] == "walk in rain hdr"
    assert copy["details"]["generation"]["hdr"] == {"look": "vivid"}
    assert copy["details"]["generation"]["time"] == 3.2
    assert copy["details"]["source"]["path"] == str(tmp_path / "clip.mp4")


def test_a_copy_of_a_clip_with_settings_but_no_text_still_shows_no_file_name(tmp_path, monkeypatch):
    source = {key: value for key, value in _SOURCE_CONFIG.items() if key != "prompt"}

    copy = _video_json(tmp_path, "clip_hdr.mp4", _copy_config(source, tmp_path), monkeypatch)

    assert copy["has_reusable_config"] is True
    assert copy["prompt"] == ""


def test_a_copy_offers_no_upscale_and_cannot_be_extended(tmp_path, monkeypatch):
    copy = _video_json(tmp_path, "clip_hdr.mp4", _copy_config(_SOURCE_CONFIG, tmp_path), monkeypatch)

    assert copy["upscale"] is None
    assert copy["extend"] == {"available": False, "reason": EXTEND_HDR_COPY_REASON}
    assert EXTEND_HDR_COPY_REASON == "HDR copies can't be extended. Extend the original."


def test_the_copy_of_an_upscaled_clip_says_it_is_an_hdr_copy_not_an_upscale(tmp_path, monkeypatch):
    upscaled = build_video_upscale_payload(
        _SOURCE_CONFIG,
        source_path=str(tmp_path / "base.mp4"),
        source_width=512,
        source_height=256,
        width=1024,
        height=512,
        frame_count=97,
        audio=True,
        upscale={"method": "seedvr2", "factor": 2, "model": "seedvr2-7b", "quantize": 8, "softness": 0.0, "seed": 42},
        generation_time=90.0,
    )

    copy = _video_json(tmp_path, "clip_2x_hdr.mp4", build_video_hdr_payload(upscaled, source_path=str(tmp_path / "clip_2x.mp4"), look="natural", generation_time=5.0), monkeypatch)

    assert copy["extend"] == {"available": False, "reason": EXTEND_HDR_COPY_REASON}
    assert copy["upscale"] is None
    assert copy["details"]["generation"]["hdr"] == {"look": "natural"}


def test_other_videos_keep_their_upscale_and_extend(tmp_path, monkeypatch):
    original = _video_json(tmp_path, "clip.mp4", _SOURCE_CONFIG, monkeypatch)

    assert original["extend"] == {"available": True, "reason": None}
    assert original["upscale"] is not None
