"""Tests for the extend-video source inspection, submission and memory-fit routes."""

from __future__ import annotations

import functools
import json
import os
from types import SimpleNamespace

from fastapi.testclient import TestClient
import pytest


from tests._audio_presets import audio_config
from tests._factories import make_probe
from tests._memory_limits import MemoryLimits
from tests._paths import FIXTURES
from tests.web._helpers import post_video, stub_video_submission, make_web_config

from zvisiongenerator.web import extend_api as extend_api_module
from zvisiongenerator.web import memory_api as memory_api_module
from zvisiongenerator.web import video_clip as video_clip_module
from zvisiongenerator.web import server as web_server
from zvisiongenerator.utils import auto_chain as auto_chain_module
from zvisiongenerator.utils import video_support as video_support_module
from zvisiongenerator.utils import video_cut as video_cut_module
from zvisiongenerator.utils import video_extend as video_extend_module
from zvisiongenerator.utils.config import load_config
from zvisiongenerator.utils.memory_verdict import MemoryWeights
from zvisiongenerator.utils.model_memory import GIB, MemoryBudget
from zvisiongenerator.web.memory_api import memory_response


_EXTEND_SCENE = "A woman in a red raincoat on a rainy street at night."


_EXTEND_PROMPT = "She opens a black umbrella and walks away."


# A clean 512x256, 24 fps, 97-frame clip with audio and BT.709 colour tags.
_clip_probe = functools.partial(make_probe, frame_count=97, duration=4.04, color_space="bt709", color_primaries="bt709", color_trc="bt709")


@pytest.fixture
def clip(monkeypatch, tmp_path):
    """Create a source clip file whose probe and embedded settings come from the returned, mutable ``spec``."""
    path = tmp_path / "clip.mp4"
    path.write_bytes(b"\x00" * 16)
    spec = SimpleNamespace(path=path, probe={}, config={"scene": _EXTEND_SCENE, "prompt": _EXTEND_PROMPT, "model": "ltx-8"}, audio_ok=True)
    extend_api_module._inspect_by_identity.cache_clear()
    spec.probed = []
    monkeypatch.setattr(video_extend_module, "probe_video", lambda path: spec.probed.append(path) or _clip_probe(**spec.probe))
    monkeypatch.setattr(video_extend_module, "read_config", lambda _path: spec.config)
    monkeypatch.setattr(video_extend_module, "audio_decodes", lambda *_args, **_kwargs: spec.audio_ok)
    for module in (web_server, extend_api_module):
        monkeypatch.setattr(module, "supports_video_extend", lambda: True)
        monkeypatch.setattr(module, "supports_video_audio", lambda: True)
    monkeypatch.setattr(web_server, "load_web_config", make_web_config)
    monkeypatch.setattr(web_server, "_media_output_root", lambda: tmp_path)
    for module in (web_server, extend_api_module):
        monkeypatch.setattr(module, "require_ffmpeg", lambda: None)
    return spec


def _inspect(body):
    with TestClient(web_server.app) as client:
        return client.post("/api/extend/source", json=body)


def test_a_clip_that_has_not_changed_is_probed_once(clip):
    first = extend_api_module._inspect_source(clip.path)
    second = extend_api_module._inspect_source(clip.path)

    assert second is first
    assert len(clip.probed) == 1


@pytest.mark.parametrize("change", ["modified", "resized"])
def test_a_clip_that_was_edited_is_probed_again(clip, change):
    extend_api_module._inspect_source(clip.path)
    stat = clip.path.stat()
    if change == "modified":
        os.utime(clip.path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    else:
        clip.path.write_bytes(b"\x00" * 99)
        os.utime(clip.path, ns=(stat.st_atime_ns, stat.st_mtime_ns))  # same time, only the size differs

    extend_api_module._inspect_source(clip.path)

    assert len(clip.probed) == 2


def test_a_missing_clip_is_not_probed(clip):
    with pytest.raises(FileNotFoundError):
        extend_api_module._inspect_source(clip.path.with_name("gone.mp4"))

    assert clip.probed == []


def test_a_source_is_probed_once_across_the_inspect_route_and_the_job_checks(clip):
    body = {"path": str(clip.path)}

    assert _inspect(body).status_code == 200
    first = extend_api_module.load_source_video(str(clip.path), key="source_video")
    second = extend_api_module.load_source_video(str(clip.path), key="context.source_video")

    assert second is first
    assert len(clip.probed) == 1


def test_a_source_that_changed_since_it_was_inspected_is_checked_again(clip):
    assert _inspect({"path": str(clip.path)}).status_code == 200
    clip.path.write_bytes(b"\x00" * 32)
    clip.probe = {"frame_count": 5}

    with pytest.raises(ValueError, match="cannot be extended"):
        extend_api_module.load_source_video(str(clip.path), key="source_video")

    assert len(clip.probed) == 2


def test_inspect_route_reports_the_facts_recorded_prompts_and_defaults_of_a_good_source(clip):
    """The response is the shape the frontend types are checked against: ``frontend/src/lib/state/extend.test.ts`` loads this same file as an ``ExtendSourceInfo``; change both together."""
    fixture = json.loads((FIXTURES / "extend_source_response.json").read_text(encoding="utf-8"))

    payload = _inspect({"path": str(clip.path)}).json()

    assert list(payload) == list(fixture)
    # Only where the temporary clip lives differs from the file.
    assert payload == {**fixture, "path": str(clip.path.resolve())}


def test_inspect_route_prefills_the_scene_a_chain_ended_on(clip):
    clip.config = {**clip.config, "parts": 3, "next_parts": ["She turns.", "She leaves."], "next_scenes": [_EXTEND_SCENE, "A harbour at dawn."]}

    payload = _inspect({"path": str(clip.path)}).json()

    assert (payload["scene"], payload["prompt"]) == ("A harbour at dawn.", "She leaves.")


def test_inspect_route_prefills_no_scene_when_the_last_one_was_blanked(clip):
    clip.config = {**clip.config, "parts": 2, "next_parts": ["She turns."], "next_scenes": [""]}

    payload = _inspect({"path": str(clip.path)}).json()

    assert payload["scene"] is None and payload["prompt"] == "She turns."


def test_inspect_route_shows_the_displayed_size_of_a_rotated_source(clip):
    clip.probe = {"coded_width": 512, "coded_height": 256, "width": 256, "height": 512, "rotation": 90}

    payload = _inspect({"path": str(clip.path)}).json()

    assert (payload["width"], payload["height"], payload["rotation"]) == (256, 512, 90)
    assert payload["problems"] == []


@pytest.mark.parametrize(
    ("probe", "config", "audio_ok", "code"),
    [
        ({"width": 500, "coded_width": 500}, None, True, "off_grid"),
        ({}, None, False, "unreadable_audio"),
    ],
)
def test_inspect_route_surfaces_a_problem_code_with_a_message(clip, probe, config, audio_ok, code):
    clip.probe = probe
    clip.audio_ok = audio_ok
    if config is not None:
        clip.config = {**clip.config, **config}

    payload = _inspect({"path": str(clip.path)}).json()

    assert [problem["code"] for problem in payload["problems"]] == [code]
    assert all(set(problem) == {"code", "message"} and problem["message"] for problem in payload["problems"])
    assert payload["width"] is not None


def test_inspect_route_flags_a_30_fps_source_for_h3_only(clip, monkeypatch):

    clip.probe = {"r_frame_rate": "30/1", "avg_frame_rate": "30/1"}
    config = make_web_config()
    config.app_config = load_config()
    monkeypatch.setattr(web_server, "load_web_config", lambda: config)
    monkeypatch.setattr(extend_api_module, "resolve_model_path", lambda model, **_: "MiniMaxAI/MiniMax-H3" if model == "h3" else "Lightricks/ltx")

    h3 = _inspect({"path": str(clip.path), "model": "h3"}).json()
    ltx = _inspect({"path": str(clip.path), "model": "ltx-8"}).json()

    assert [problem["code"] for problem in h3["problems"]] == ["frame_rate"]
    assert "24 fps" in h3["problems"][0]["message"]
    assert ltx["problems"] == []


def test_inspect_route_passes_a_24_fps_source_for_h3(clip, monkeypatch):

    config = make_web_config()
    config.app_config = load_config()
    monkeypatch.setattr(web_server, "load_web_config", lambda: config)
    monkeypatch.setattr(extend_api_module, "resolve_model_path", lambda model, **_: "MiniMaxAI/MiniMax-H3")

    assert _inspect({"path": str(clip.path), "model": "h3"}).json()["problems"] == []


def test_inspect_route_reports_a_file_that_is_not_a_video_without_facts(clip, monkeypatch):
    def _no_video(_path):
        raise ValueError(video_extend_module.NO_VIDEO_STREAM)

    monkeypatch.setattr(video_extend_module, "probe_video", _no_video)

    payload = _inspect({"path": str(clip.path)}).json()

    assert [problem["code"] for problem in payload["problems"]] == ["no_video_stream"]
    assert all(payload[key] is None for key in ("width", "height", "rotation", "fps", "frame_count", "duration_seconds", "has_audio", "extend_frames", "window_frames"))


def test_inspect_route_flags_a_single_prompt_source_as_legacy(clip):
    clip.config = {"prompt": 'A woman stands in the rain and says "Hello".', "model": "ltx-8"}

    payload = _inspect({"path": str(clip.path)}).json()

    assert (payload["scene"], payload["prompt"], payload["legacy"]) == (None, 'A woman stands in the rain and says "Hello".', True)


def test_inspect_route_handles_a_source_without_embedded_settings(clip):
    clip.config = None

    payload = _inspect({"path": str(clip.path)}).json()

    assert (payload["scene"], payload["prompt"], payload["legacy"], payload["model"], payload["lora"]) == (None, None, False, None, None)
    assert payload["problems"] == []
    assert payload["extend_frames"] == 48


def test_inspect_route_reports_the_track_the_source_followed_and_where_its_sound_ended(clip):
    clip.config = {**clip.config, "audio_track_path": "/in/voice.mp3", "audio_track_start": 1.6, "audio_track_end": 5.6}

    payload = _inspect({"path": str(clip.path)}).json()

    assert (payload["audio_track_path"], payload["audio_track_end"]) == ("/in/voice.mp3", 5.6)


def test_inspect_route_reports_no_track_for_a_source_with_generated_sound(clip):
    with_settings = _inspect({"path": str(clip.path)}).json()
    clip.config = None
    without_settings = _inspect({"path": str(clip.path)}).json()

    assert [(payload["audio_track_path"], payload["audio_track_end"]) for payload in (with_settings, without_settings)] == [(None, None), (None, None)]


def test_inspect_route_reports_the_references_the_source_was_made_with_in_order(clip):
    clip.config = {**clip.config, "reference_images": ["/in/a.png", "/in/b.png"]}

    assert _inspect({"path": str(clip.path)}).json()["reference_images"] == ["/in/a.png", "/in/b.png"]


@pytest.mark.parametrize("config", [{"scene": _EXTEND_SCENE, "prompt": _EXTEND_PROMPT, "model": "ltx-8"}, None])
def test_inspect_route_reports_no_references_for_a_source_without_them(clip, config):
    clip.config = config

    assert _inspect({"path": str(clip.path)}).json()["reference_images"] == []


def _enhance_body(clip, **context) -> dict:
    return {"mode": "video", "scene": _EXTEND_SCENE, "prompt": "She walks.", "settings": {"style": "cinematic"}, "context": {"source_video": str(clip.path), "extend_frames": 48, **context}}


def test_the_extend_enhance_context_carries_the_reference_count(clip):
    with_references = web_server._validate_enhance_body(_enhance_body(clip, references=2))["context"]
    without = web_server._validate_enhance_body(_enhance_body(clip))["context"]

    assert (with_references.references, without.references) == (2, 0)


def test_inspect_route_resolves_the_recorded_model_against_the_video_models(clip):
    clip.config = {**clip.config, "model": "some-removed-model", "lora": "/loras/style.safetensors:0.8"}

    payload = _inspect({"path": str(clip.path)}).json()

    assert payload["model"] is None
    assert payload["lora"] == "/loras/style.safetensors:0.8"


def test_inspect_route_reports_no_loras_as_blank_for_a_source_with_settings(clip):
    """Blank, not null: the source recorded its LoRAs and had none, so extending it clears the chosen ones."""
    clip.config = {"prompt": "A walk.", "model": "ltx-8"}

    assert _inspect({"path": str(clip.path)}).json()["lora"] == ""


@pytest.mark.parametrize(("requested", "expected"), [(50, 48), (1, 8)])
def test_inspect_route_snaps_the_length_to_whole_latent_frames(clip, requested, expected):
    payload = _inspect({"path": str(clip.path), "extend_frames": requested}).json()

    assert (payload["extend_frames"], payload["window_frames"]) == (expected, 25 + expected)


def test_inspect_route_gives_h3_a_window_of_its_22_frame_tail(clip, monkeypatch):

    config = make_web_config()
    config.app_config = load_config()
    monkeypatch.setattr(web_server, "load_web_config", lambda: config)
    monkeypatch.setattr(extend_api_module, "resolve_model_path", lambda model, **_: "MiniMaxAI/MiniMax-H3")
    monkeypatch.setattr(web_server.sys, "platform", "linux")

    payload = _inspect({"path": str(clip.path), "extend_frames": 34, "model": "h3"}).json()

    assert (payload["extend_frames"], payload["window_frames"]) == (34, 22 + 34)


def test_inspect_route_defaults_to_two_seconds_at_the_source_frame_rate(clip):
    clip.probe = {"r_frame_rate": "30000/1001", "avg_frame_rate": "30000/1001"}

    assert _inspect({"path": str(clip.path)}).json()["extend_frames"] == 56


def test_inspect_route_returns_404_for_a_missing_file(clip, tmp_path):
    response = _inspect({"path": str(tmp_path / "gone.mp4")})

    assert response.status_code == 404
    assert set(response.json()) == {"detail"}


def _no_ffmpeg() -> None:
    raise RuntimeError("ffmpeg is missing")


def test_inspect_route_without_ffmpeg_is_a_422_not_a_missing_file(clip, monkeypatch):
    monkeypatch.setattr(extend_api_module, "require_ffmpeg", _no_ffmpeg)

    response = _inspect({"path": str(clip.path)})

    assert response.status_code == 422
    assert clip.probed == []


def test_extend_submission_without_ffmpeg_is_refused_before_the_source_is_read(monkeypatch, tmp_path, clip):
    submitted = _stub_extend_submission(monkeypatch, tmp_path, clip)
    monkeypatch.setattr(extend_api_module, "require_ffmpeg", _no_ffmpeg)

    response = _post_extend({"source_video": str(clip.path), "prompt": "She walks away."})

    assert response.status_code == 422
    assert clip.probed == []
    assert submitted == []


@pytest.mark.parametrize(
    "body",
    [
        [1, 2],
        {},
        {"path": "https://example.com/clip.mp4"},
        {"path": "clip.txt"},
        {"path": "clip.mp4", "extend_frames": 0},
        {"path": "clip.mp4", "model": 5},
        b"not json",
    ],
)
def test_inspect_route_rejects_invalid_bodies(clip, body):
    if isinstance(body, dict) and body.get("path") == "clip.mp4":
        body = {**body, "path": str(clip.path)}

    with TestClient(web_server.app) as client:
        if isinstance(body, bytes):
            response = client.post("/api/extend/source", content=body, headers={"content-type": "application/json"})
        else:
            response = client.post("/api/extend/source", json=body)

    assert response.status_code == 422
    assert set(response.json()) == {"detail"}


def test_inspect_route_accepts_every_source_container(clip, tmp_path):
    for suffix in (".mov", ".m4v", ".mkv", ".webm", ".MP4"):
        path = tmp_path / f"clip{suffix}"
        path.write_bytes(b"\x00")
        assert _inspect({"path": str(path)}).status_code == 200


def test_workspace_contract_carries_extend_only_with_the_capability(monkeypatch):
    monkeypatch.setattr(web_server, "supports_video_extend", lambda: True)
    with_extend = web_server._build_workflow_contract(audio_config())
    monkeypatch.setattr(web_server, "supports_video_extend", lambda: False)
    without_extend = web_server._build_workflow_contract(audio_config())

    assert "extend" in with_extend["values"] and "extend" in with_extend["definitions"]
    assert "extend" not in without_extend["values"] and "extend" not in without_extend["definitions"]


def _post_extend(data: dict[str, object]):
    return post_video({"workflow": "extend", **data})


def _stub_extend_submission(monkeypatch, tmp_path, clip) -> list[dict[str, object]]:
    submitted = stub_video_submission(monkeypatch, tmp_path)
    monkeypatch.setattr(web_server, "resolve_video_clip", lambda *_args, **_kwargs: pytest.fail("an extension must not be aligned"))
    return submitted


def test_extend_submission_sets_the_args_the_workflow_reads(monkeypatch, tmp_path, clip):
    submitted = _stub_extend_submission(monkeypatch, tmp_path, clip)

    response = _post_extend({"source_video": str(clip.path), "extend_frames": "48", "prompt": "She walks away.", "audio": "on"})

    assert response.status_code == 200
    (job,) = submitted
    args = job["args"]
    source = args.extend_source
    assert (source.path, source.width, source.height, source.fps, source.frame_count) == (clip.path.resolve(), 512, 256, 24.0, 97)
    assert (args.extend_frames, args.width, args.height, args.fps, args.num_frames) == (48, 512, 256, 24.0, 73)
    assert (args.image_path, args.upscale, args.upscale_steps, args.frames) == (None, None, None, None)
    assert (args.no_audio, args.audio) == (False, True)
    assert (args.scene, args.prompt) == (_EXTEND_SCENE, "She walks away.")
    assert args.steps == 8
    request = job["request"]
    assert (request.width, request.height, request.num_frames, request.image_path, request.upscale) == (512, 256, 73, None, None)
    assert job["prompts_data"] == {"web": [("She walks away.", None)]}
    assert job["context"]["workflow"] == "extend"
    assert job["context"]["job_type"] == "Extend video"
    assert job["context"]["meta"] == "512x256 · +48 frames · 8 steps"
    assert job["context"]["settings"]["source_video"] == str(clip.path)
    # The card names the clip and previews the frame the next one continues from.
    assert job["context"]["inputs"] == [{"role": "source", "name": "clip.mp4", "kind": "video"}]
    assert response.json()["workflow"] == "extend"


def test_extend_submission_turns_audio_off_when_unchecked_or_unsupported(monkeypatch, tmp_path, clip):
    submitted = _stub_extend_submission(monkeypatch, tmp_path, clip)

    _post_extend({"source_video": str(clip.path), "audio": "off"})
    monkeypatch.setattr(web_server, "supports_video_audio", lambda: False)
    _post_extend({"source_video": str(clip.path), "audio": "on"})

    assert [job["args"].no_audio for job in submitted] == [True, True]


def test_extend_submission_reads_the_length_as_frames_or_seconds_at_the_source_frame_rate(monkeypatch, tmp_path, clip):
    submitted = _stub_extend_submission(monkeypatch, tmp_path, clip)
    base = {"source_video": str(clip.path)}

    _post_extend({**base, "extend_frames": "16"})
    _post_extend({**base, "extend_seconds": "1"})
    _post_extend({**base, "extend_seconds": "2.5", "extend_frames": "8"})
    _post_extend(base)

    assert [job["args"].extend_frames for job in submitted] == [16, 24, 8, 48]
    assert [job["args"].num_frames for job in submitted] == [41, 49, 33, 73]


@pytest.mark.parametrize(
    "data",
    [
        {"extend_frames": "12"},
        {"extend_frames": "0"},
        {"extend_seconds": "0"},
        {"extend_seconds": "-1"},
    ],
)
def test_extend_submission_rejects_an_invalid_length(monkeypatch, tmp_path, clip, data):
    submitted = _stub_extend_submission(monkeypatch, tmp_path, clip)

    response = _post_extend({"source_video": str(clip.path), **data})

    assert response.status_code == 422
    assert "extend_" in response.json()["detail"]
    assert submitted == []


def test_extend_submission_defaults_the_scene_to_the_sources_and_keeps_an_explicit_one(monkeypatch, tmp_path, clip):
    submitted = _stub_extend_submission(monkeypatch, tmp_path, clip)
    base = {"source_video": str(clip.path), "prompt": "She walks away."}

    _post_extend(base)
    _post_extend({**base, "scene": "A night street."})
    _post_extend({**base, "scene": "  "})

    assert [job["args"].scene for job in submitted] == [_EXTEND_SCENE, "A night street.", None]


def test_extend_submission_of_a_legacy_source_has_no_default_scene(monkeypatch, tmp_path, clip):
    clip.config = {"prompt": "A woman stands in the rain.", "model": "ltx-8"}
    submitted = _stub_extend_submission(monkeypatch, tmp_path, clip)

    response = _post_extend({"source_video": str(clip.path), "prompt": "A woman stands in the rain."})

    assert response.status_code == 200
    assert submitted[0]["args"].scene is None
    assert submitted[0]["args"].extend_source.legacy is True


def test_extend_submission_allows_an_empty_continuation(monkeypatch, tmp_path, clip):
    submitted = _stub_extend_submission(monkeypatch, tmp_path, clip)

    nothing = _post_extend({"source_video": str(clip.path)})
    blank = _post_extend({"source_video": str(clip.path), "prompt": "  ", "scene": ""})

    assert nothing.status_code == blank.status_code == 200
    assert [job["prompts_data"] for job in submitted] == [{"web": [("", None)]}, {"web": [("", None)]}]
    assert [job["context"]["prompt"] for job in submitted] == [_EXTEND_SCENE, ""]


def test_extend_submission_ignores_size_and_reference_fields(monkeypatch, tmp_path, clip):
    submitted = _stub_extend_submission(monkeypatch, tmp_path, clip)
    ignored = {"ratio": "bogus", "size": "bogus", "width": "640", "height": "352", "frames": "121", "image_path": "/missing.png"}

    response = _post_extend({"source_video": str(clip.path), "prompt": "She walks away.", **ignored})

    assert response.status_code == 200
    args = submitted[0]["args"]
    assert (args.ratio, args.size, args.image_path, args.upscale) == (None, None, None, None)
    assert (args.width, args.height, args.num_frames) == (512, 256, 73)


def test_an_upscaled_extension_keeps_its_upscale_and_review(monkeypatch, tmp_path, clip):
    submitted = _stub_extend_submission(monkeypatch, tmp_path, clip)

    response = _post_extend({"source_video": str(clip.path), "prompt": "She walks away.", "upscale": "2", "review": "on"})

    assert response.status_code == 200
    (job,) = submitted
    args = job["args"]
    assert (args.upscale, args.upscale_steps, args.review) == (2, 8, True)
    assert (args.width, args.height) == (512, 256)
    assert job["request"].upscale == 2 and job["request"].upscale_steps == 8


def test_an_upscaled_extension_without_review_does_not_pause(monkeypatch, tmp_path, clip):
    submitted = _stub_extend_submission(monkeypatch, tmp_path, clip)

    assert _post_extend({"source_video": str(clip.path), "upscale": "2"}).status_code == 200

    assert submitted[0]["args"].review is False


def test_a_review_without_upscale_is_kept_on_an_extension(monkeypatch, tmp_path, clip):
    submitted = _stub_extend_submission(monkeypatch, tmp_path, clip)

    assert _post_extend({"source_video": str(clip.path), "review": "on"}).status_code == 200

    args = submitted[0]["args"]
    assert (args.upscale, args.review) == (None, True)


def test_an_upscaled_extension_of_an_off_grid_source_is_refused_and_not_queued(monkeypatch, tmp_path, clip):
    submitted = _stub_extend_submission(monkeypatch, tmp_path, clip)
    clip.probe = {"width": 864, "coded_width": 864, "height": 480, "coded_height": 480}

    refused = _post_extend({"source_video": str(clip.path), "upscale": "2"})
    plain = _post_extend({"source_video": str(clip.path)})

    assert refused.status_code == 422
    assert "clip.mp4 cannot be extended: The video is 864x480; with Upscale its width and height must be multiples of 64." in refused.json()["detail"]
    assert plain.status_code == 200
    assert [job["args"].upscale for job in submitted] == [None]


def test_a_family_that_cannot_upscale_refuses_an_upscaled_extension(monkeypatch, tmp_path, clip):
    submitted = _stub_extend_submission(monkeypatch, tmp_path, clip)
    monkeypatch.setattr(web_server, "unsupported_video_request", lambda *_args, upscale=False, **_kwargs: "No upscale here." if upscale else None)

    refused = _post_extend({"source_video": str(clip.path), "upscale": "2"})

    assert refused.status_code == 422 and "No upscale here." in refused.json()["detail"]
    assert submitted == []


def test_extend_submission_checks_the_source_again(monkeypatch, tmp_path, clip):
    submitted = _stub_extend_submission(monkeypatch, tmp_path, clip)
    base = {"source_video": str(clip.path), "prompt": "She walks away."}

    clip.probe = {"field_order": "tt"}
    clip.path.write_bytes(b"\x00" * 32)  # an edited file has another size or time, so the earlier inspection is not reused
    changed = _post_extend(base)
    clip.probe = {}
    clip.path.unlink()
    moved = _post_extend(base)

    assert changed.status_code == 422 and "cannot be extended" in changed.json()["detail"]
    assert moved.status_code == 422 and "not found" in moved.json()["detail"]
    assert submitted == []


@pytest.mark.parametrize("source", [None, "https://example.com/clip.mp4", "clip.png"])
def test_extend_submission_requires_a_video_source_path(monkeypatch, tmp_path, clip, source):
    submitted = _stub_extend_submission(monkeypatch, tmp_path, clip)
    data = {"prompt": "She walks away."} if source is None else {"prompt": "She walks away.", "source_video": source}

    response = _post_extend(data)

    assert response.status_code == 422
    assert "source_video" in response.json()["detail"]
    assert submitted == []


def test_extend_submission_refuses_a_link_to_a_file_that_is_not_a_video(monkeypatch, tmp_path, clip):
    submitted = _stub_extend_submission(monkeypatch, tmp_path, clip)
    target = tmp_path / "notes.txt"
    target.write_text("not a video")
    link = tmp_path / "looks-like-a-video.mp4"
    link.symlink_to(target)

    response = _post_extend({"source_video": str(link), "prompt": "She walks away."})

    assert response.status_code == 422
    assert "must be a video file" in response.json()["detail"]
    assert submitted == []


def test_extend_submission_is_refused_without_the_capability(monkeypatch, tmp_path, clip):
    submitted = _stub_extend_submission(monkeypatch, tmp_path, clip)
    monkeypatch.setattr(web_server, "supports_video_extend", lambda: False)

    response = _post_extend({"source_video": str(clip.path), "prompt": "She walks away."})

    assert response.status_code == 422
    assert set(response.json()) == {"detail"}
    assert submitted == []


def test_extend_submission_with_a_prompt_file_threads_entry_scenes(monkeypatch, tmp_path, clip):
    submitted = _stub_extend_submission(monkeypatch, tmp_path, clip)
    path = tmp_path / "prompts.yaml"
    path.write_text("next:\n  - scene: A night street.\n    prompt: she leaves\n  - prompt: he arrives\n", encoding="utf-8")

    response = _post_extend({"source_video": str(clip.path), "prompt_source": "file", "prompts_file": str(path), "prompt_option_id": ["next:0", "next:1"]})

    assert response.status_code == 200
    (job,) = submitted
    assert job["scene_by_set"] == {"next": ["A night street.", None]}
    assert job["args"].scene == _EXTEND_SCENE
    assert job["prompts_data"] == {"next": [("she leaves", None), ("he arrives", None)]}


def test_extend_submission_with_a_prompt_file_keeps_no_op_entries_for_the_enhancer(monkeypatch, tmp_path, clip):
    submitted = _stub_extend_submission(monkeypatch, tmp_path, clip)
    path = tmp_path / "prompts.yaml"
    path.write_text("next:\n  - prompt: she leaves\n    enhance:\n      style: keep\n", encoding="utf-8")

    response = _post_extend({"source_video": str(clip.path), "prompt_source": "file", "prompts_file": str(path), "prompt_option_id": ["next:0"]})

    assert response.status_code == 200
    assert submitted[0]["enhance_by_set"] is not None
    assert submitted[0]["enhance_by_set"]["next"][0] is not None


def test_inspect_route_resolves_the_path_it_reports(clip, tmp_path):
    (tmp_path / "sub").mkdir()
    payload = _inspect({"path": str(tmp_path / "sub" / ".." / "clip.mp4")}).json()

    assert payload["path"] == str(clip.path.resolve())


@pytest.fixture
def root_clips(monkeypatch, tmp_path, clip):
    """Serve a root at ``tmp_path/out`` and return a function that submits an extension of a clip at a root-relative or absolute path."""
    root = tmp_path / "out"
    web_config = make_web_config()
    web_config.output_dir = str(root)
    submitted = _stub_extend_submission(monkeypatch, tmp_path, clip)
    monkeypatch.setattr(web_server, "load_web_config", lambda: web_config)

    def extend(source, **fields) -> str:
        path = source if os.path.isabs(source) else root / source
        if not os.path.isabs(source):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(clip.path.read_bytes())
        response = _post_extend({"source_video": str(path), **fields})
        assert response.status_code == 200, response.text
        job = submitted[-1]
        assert job["context"]["output_dir"] == str(root)
        extend.save_project = job["context"]["save_project"]
        return job["args"].output

    extend.root = root
    extend.save_project = None
    return extend


def test_an_extension_of_an_asset_in_a_project_saves_beside_it_whatever_the_pick(root_clips):
    assert root_clips("B/c.mp4", project="A") == str(root_clips.root / "B")


def test_an_extension_of_an_asset_in_the_root_saves_in_the_root(root_clips):
    assert root_clips("c.mp4", project="A") == str(root_clips.root)


def test_the_job_names_the_folder_an_extension_really_saves_into(root_clips, clip):
    root_clips("B/c.mp4", project="A")
    beside_source = root_clips.save_project
    root_clips("c.mp4", project="A")
    at_root = root_clips.save_project
    root_clips(str(clip.path), project="A")
    picked = root_clips.save_project

    assert (beside_source, at_root, picked) == ("B", None, "A")


def test_an_extension_of_a_clip_outside_the_root_saves_in_the_picked_project(root_clips, clip):
    assert root_clips(str(clip.path), project="A") == str(root_clips.root / "A")


def test_an_extension_of_a_clip_outside_the_root_without_a_project_saves_in_the_root(root_clips, clip):
    assert root_clips(str(clip.path)) == str(root_clips.root)


def test_an_extension_of_a_staged_upload_saves_in_the_picked_project(root_clips):
    assert root_clips(".web_uploads/c.mp4", project="A") == str(root_clips.root / "A")


def test_an_extension_with_a_bad_project_is_refused_even_beside_its_source(root_clips, clip):
    (root_clips.root / "B").mkdir(parents=True)
    (root_clips.root / "B" / "c.mp4").write_bytes(clip.path.read_bytes())

    response = _post_extend({"source_video": str(root_clips.root / "B" / "c.mp4"), "project": "../x"})

    assert response.status_code == 422


def test_inspect_route_names_the_folder_of_a_source_in_the_output_folder(clip, tmp_path, monkeypatch):
    web_config = make_web_config()
    web_config.output_dir = str(tmp_path)
    monkeypatch.setattr(web_server, "load_web_config", lambda: web_config)
    nested = tmp_path / "B"
    nested.mkdir()
    (nested / "c.mp4").write_bytes(b"\x00" * 16)

    inside = _inspect({"path": str(nested / "c.mp4")}).json()
    at_root = _inspect({"path": str(clip.path)}).json()

    assert inside["output_folder"] == str(nested)
    assert at_root["output_folder"] == str(tmp_path)


def test_inspect_route_has_no_output_folder_for_a_source_outside_the_output_folder(clip, tmp_path, monkeypatch):
    web_config = make_web_config()
    web_config.output_dir = str(tmp_path / "elsewhere")
    monkeypatch.setattr(web_server, "load_web_config", lambda: web_config)

    assert _inspect({"path": str(clip.path)}).json()["output_folder"] is None


# ── Extend from a point ──────────────────────────────────────────────────────


def _forbid_cutting(monkeypatch) -> None:
    """Fail on any ffmpeg cut: a submit, and the plan, only check the point; the job makes the cut when it runs."""
    monkeypatch.setattr(video_cut_module, "cut_extend_source", lambda *_args, **_kwargs: pytest.fail("the cut must be made when the job runs, not when it is parsed"))


def test_extend_submission_with_a_point_sets_the_cut_and_keeps_the_original_source(monkeypatch, tmp_path, clip):
    submitted = _stub_extend_submission(monkeypatch, tmp_path, clip)
    _forbid_cutting(monkeypatch)

    response = _post_extend({"source_video": str(clip.path), "extend_from": "2.01", "prompt": "She walks away."})

    assert response.status_code == 200
    (job,) = submitted
    args = job["args"]
    assert (args.extend_cut.keep_frames, args.extend_cut.seconds, args.extend_cut.original) == (49, 2.0, clip.path.resolve())
    assert args.extend_source.path == clip.path.resolve() and args.extend_source.frame_count == 97
    assert list(tmp_path.glob("**/.ziv-tmp-cut-*")) == []
    assert job["context"]["settings"]["extend_from"] == "2.01"


@pytest.mark.parametrize("extend_from", [None, "", "4.0", "500"])
def test_extend_submission_without_a_point_or_at_the_end_cuts_nothing(monkeypatch, tmp_path, clip, extend_from):
    submitted = _stub_extend_submission(monkeypatch, tmp_path, clip)
    data = {"source_video": str(clip.path), "prompt": "She walks away."}

    _post_extend(data if extend_from is None else {**data, "extend_from": extend_from})

    assert submitted[0]["args"].extend_cut is None


def test_extend_submission_ignores_a_point_for_a_workflow_that_is_not_extend(monkeypatch, tmp_path, clip):
    submitted = stub_video_submission(monkeypatch, tmp_path)

    post_video({"workflow": "txt2vid", "prompt": "A fox.", "extend_from": "2"})

    assert submitted[0]["args"].extend_cut is None


def test_extend_submission_refuses_a_point_that_keeps_under_25_frames(monkeypatch, tmp_path, clip):
    submitted = _stub_extend_submission(monkeypatch, tmp_path, clip)

    response = _post_extend({"source_video": str(clip.path), "extend_from": "0.5", "prompt": "She walks away."})

    assert response.status_code == 422
    assert "at least 25 frames" in response.json()["detail"]
    assert submitted == []


@pytest.mark.parametrize("extend_from", ["-1", "nan", "soon"])
def test_extend_submission_refuses_a_point_that_is_not_a_time(monkeypatch, tmp_path, clip, extend_from):
    submitted = _stub_extend_submission(monkeypatch, tmp_path, clip)

    response = _post_extend({"source_video": str(clip.path), "extend_from": extend_from, "prompt": "She walks away."})

    assert response.status_code == 422
    assert "extend_from" in response.json()["detail"] or "point" in response.json()["detail"]
    assert submitted == []


def test_the_plan_route_checks_the_point_and_makes_no_cut(monkeypatch, tmp_path, clip):
    _stub_extend_submission(monkeypatch, tmp_path, clip)
    _forbid_cutting(monkeypatch)
    monkeypatch.setattr(web_server, "job_download_parts", lambda *_args, **_kwargs: ())
    form = {"mode": "video", "model": "ltx-8", "workflow": "extend", "source_video": str(clip.path), "prompt": "She walks away."}

    with TestClient(web_server.app) as client:
        fine = client.post("/api/generate/plan", data={**form, "extend_from": "2"})
        too_early = client.post("/api/generate/plan", data={**form, "extend_from": "0.5"})

    assert fine.status_code == 200
    assert too_early.status_code == 422 and "at least 25 frames" in too_early.json()["detail"]
    assert list(tmp_path.glob("**/.ziv-tmp-cut-*")) == []


# ---------------------------------------------------------------------------
# Auto chain: the server judges the job and makes the plan
# ---------------------------------------------------------------------------


def _post_new(data: dict[str, object]):
    return post_video({"frames": "481", "prompt": "a dog", **data})


def _limit_memory(monkeypatch, *, new: int | dict[bool, int], extend: int | dict[bool, int], budget: MemoryBudget | None = None) -> MemoryLimits:
    """Give the machine a memory budget and the memory engine the limits of the frames a New clip and an Extend window fit."""
    monkeypatch.setattr(web_server, "memory_budget", lambda: budget or MemoryBudget(16 * GIB))
    monkeypatch.setattr(auto_chain_module, "video_weights", lambda *_args, **_kwargs: MemoryWeights())
    return MemoryLimits(new=new, extend=extend).install(monkeypatch)


@pytest.fixture
def new_clip(monkeypatch, tmp_path):
    """Stub a New submission whose model can extend; returns the list of submitted jobs."""
    submitted = stub_video_submission(monkeypatch, tmp_path)
    monkeypatch.setattr(web_server, "supports_video_extend", lambda: True)
    # The default stub ignores the asked length; a chain needs the real one.
    monkeypatch.setattr(video_clip_module, "resolve_video_defaults", lambda _family, _config, overrides: {"steps": 8, "width": 704, "height": 448, "num_frames": overrides.get("num_frames", 49)})
    return submitted


def test_a_too_large_new_clip_is_made_in_the_servers_plan(new_clip, monkeypatch):
    _limit_memory(monkeypatch, new=161, extend=121)

    response = _post_new({"auto_chain": "true"})

    assert response.status_code == 200
    (job,) = new_clip
    args = job["args"]
    assert [part.frames for part in args.video_parts] == [177, 104, 104, 96]
    assert (args.num_frames, job["request"].num_frames) == (177, 177)
    assert job["context"]["meta"].endswith("481 frames · 8 steps · 4 parts")
    assert job["context"]["settings"]["auto_chain"] == "true"
    assert not {"parts", "first_frames"} & set(job["context"]["settings"])


def test_a_new_clip_that_fits_but_is_longer_than_the_longest_part_is_made_in_parts(new_clip, monkeypatch):
    _limit_memory(monkeypatch, new=1000, extend=1000)

    response = _post_new({"auto_chain": "true", "longest_part": "10"})

    assert response.status_code == 200
    (job,) = new_clip
    args = job["args"]
    assert [part.frames for part in args.video_parts] == [241, 240]
    assert (args.num_frames, job["request"].num_frames) == (241, 241)
    assert job["context"]["meta"].endswith("481 frames · 8 steps · 2 parts")
    assert args.longest_part == 10


@pytest.mark.parametrize("fields", [{"auto_chain": "true", "longest_part": "30"}, {"auto_chain": "true"}, {"longest_part": "10"}], ids=["within-cap", "no-cap", "auto-chain-off"])
def test_a_new_clip_that_fits_stays_one_clip_unless_auto_chain_and_a_shorter_cap_are_set(new_clip, monkeypatch, fields):
    _limit_memory(monkeypatch, new=1000, extend=1000)

    assert _post_new(fields).status_code == 200

    (job,) = new_clip
    assert not hasattr(job["args"], "video_parts") and job["args"].num_frames == 481


@pytest.mark.parametrize("value", ["0", "-5", "nan", "inf", "soon"])
def test_a_longest_part_that_is_not_a_positive_number_is_refused(new_clip, monkeypatch, value):
    _limit_memory(monkeypatch, new=1000, extend=1000)

    response = _post_new({"auto_chain": "true", "longest_part": value})

    assert response.status_code == 422
    assert "longest part" in response.json()["detail"].lower() or "longest_part" in response.json()["detail"]
    assert new_clip == []


def test_the_next_parts_of_the_form_are_cleaned_and_keep_their_positions(new_clip, monkeypatch):
    _limit_memory(monkeypatch, new=161, extend=121)

    assert _post_new({"auto_chain": "true", "next_part": [" She waves. ", "", "He nods.", "  ", ""]}).status_code == 200

    (job,) = new_clip
    assert job["args"].next_parts == ("She waves.", "", "He nods.")


def test_the_own_text_of_the_next_parts_is_read_from_next_part_input(new_clip, monkeypatch):
    _limit_memory(monkeypatch, new=161, extend=121)

    assert _post_new({"auto_chain": "true", "next_part": ["She waves.", "He nods."], "next_part_input": [" mine ", ""]}).status_code == 200

    (job,) = new_clip
    assert (job["args"].next_parts, job["args"].next_parts_input) == (("She waves.", "He nods."), ("mine",))


def test_a_form_without_next_parts_has_none(new_clip, monkeypatch):
    _limit_memory(monkeypatch, new=161, extend=121)

    assert _post_new({"auto_chain": "true"}).status_code == 200

    (job,) = new_clip
    assert (job["args"].next_parts, job["args"].next_parts_input) == ((), ())


def test_next_parts_on_a_clip_made_in_one_go_are_accepted_and_unused(new_clip, monkeypatch):
    _limit_memory(monkeypatch, new=1000, extend=1000)

    assert _post_new({"auto_chain": "true", "next_part": ["She waves."]}).status_code == 200

    (job,) = new_clip
    assert not getattr(job["args"], "video_parts", None)


def test_a_prompt_file_job_that_is_too_large_is_made_in_parts_without_the_enhancer(new_clip, monkeypatch, tmp_path):
    _limit_memory(monkeypatch, new=161, extend=121)
    path = tmp_path / "prompts.yaml"
    path.write_text("shots:\n  - prompt: first\n  - prompt: second\n", encoding="utf-8")

    response = _post_new({"auto_chain": "true", "prompt_source": "file", "prompts_file": str(path), "prompt_option_id": ["shots:0", "shots:1"]})

    assert response.status_code == 200
    (job,) = new_clip
    assert len(job["args"].video_parts) > 1
    assert job["args"].next_parts == ()
    assert job["args"].enhance is None
    assert "parts" in job["context"]["meta"]


def test_later_parts_with_a_prompt_file_are_refused(new_clip, monkeypatch, tmp_path):
    _limit_memory(monkeypatch, new=161, extend=121)
    path = tmp_path / "prompts.yaml"
    path.write_text("shots:\n  - prompt: first\n", encoding="utf-8")

    response = _post_new({"auto_chain": "true", "prompt_source": "file", "prompts_file": str(path), "prompt_option_id": ["shots:0"], "next_part": ["", "She waves."]})

    assert response.status_code == 400
    assert response.json()["detail"]
    assert new_clip == []
    # Empty boxes are not later parts.
    assert _post_new({"auto_chain": "true", "prompt_source": "file", "prompts_file": str(path), "prompt_option_id": ["shots:0"], "next_part": ["", " "]}).status_code == 200


def test_the_plan_is_the_servers_whatever_parts_the_form_carries(new_clip, monkeypatch):
    _limit_memory(monkeypatch, new=161, extend=121)

    assert _post_new({"auto_chain": "true", "parts": "2", "first_frames": "25"}).status_code == 200

    (job,) = new_clip
    assert [part.frames for part in job["args"].video_parts] == [177, 104, 104, 96]


@pytest.mark.parametrize("platform", ["darwin", "linux", "win32"])
def test_a_too_large_h3_clip_is_made_in_the_servers_plan_on_every_platform(new_clip, monkeypatch, platform):
    import zvisiongenerator.backends as backends_module

    monkeypatch.setattr(backends_module.sys, "platform", platform)  # H3 carries the same 22 frames into an extend everywhere
    monkeypatch.setattr(
        video_clip_module,
        "detect_video_model",
        lambda _model: SimpleNamespace(family="h3", supports_i2v=True, resolution_alignment=64, frame_alignment=17, default_fps=24),
    )
    _limit_memory(monkeypatch, new=158, extend=124)

    response = _post_new({"auto_chain": "true"})

    assert response.status_code == 200
    (job,) = new_clip
    args = job["args"]
    assert len(args.video_parts) == 5 and args.video_parts[0].frames == 158
    assert (args.num_frames, job["request"].num_frames) == (158, 158)
    assert sum(part.frames for part in args.video_parts) == 481
    assert job["context"]["meta"].endswith("481 frames · 8 steps · 5 parts")


@pytest.mark.parametrize("fields", [{"auto_chain": "false"}, {}])
def test_a_too_large_new_clip_without_auto_chain_runs_as_asked(new_clip, monkeypatch, fields):
    limits = _limit_memory(monkeypatch, new=161, extend=121)

    assert _post_new(fields).status_code == 200

    (job,) = new_clip
    assert not hasattr(job["args"], "video_parts") and job["args"].num_frames == 481
    assert limits.calls == []


@pytest.mark.parametrize("new", [481, 500])
def test_a_new_clip_that_is_not_too_large_is_one_clip(new_clip, monkeypatch, new):
    _limit_memory(monkeypatch, new=new, extend=121)

    assert _post_new({"auto_chain": "true"}).status_code == 200

    (job,) = new_clip
    assert not hasattr(job["args"], "video_parts") and job["args"].num_frames == 481
    assert job["context"]["meta"].endswith("481 frames · 8 steps")


def test_without_a_memory_budget_a_new_clip_is_one_clip(new_clip, monkeypatch):
    _limit_memory(monkeypatch, new=161, extend=121)
    monkeypatch.setattr(web_server, "memory_budget", lambda: None)

    assert _post_new({"auto_chain": "true"}).status_code == 200

    (job,) = new_clip
    assert not hasattr(job["args"], "video_parts") and job["args"].num_frames == 481


def test_a_too_large_clip_with_low_memory_off_is_made_in_parts_at_that_level_even_if_low_memory_would_fit(new_clip, monkeypatch):
    _limit_memory(monkeypatch, new={True: 481, False: 161}, extend=121)

    assert _post_new({"auto_chain": "true", "low_memory": "false"}).status_code == 200

    (job,) = new_clip
    args = job["args"]
    assert args.low_memory is False
    assert len(args.video_parts) == 4


def test_a_clip_with_low_memory_already_on_that_is_too_large_is_made_in_parts(new_clip, monkeypatch):
    _limit_memory(monkeypatch, new={True: 161, False: 481}, extend=121)

    assert _post_new({"auto_chain": "true", "low_memory": "true"}).status_code == 200

    (job,) = new_clip
    assert job["args"].low_memory is True
    assert len(job["args"].video_parts) == 4


def test_a_too_large_new_clip_with_an_upscale_is_made_in_parts_and_stays_upscaled(new_clip, monkeypatch):
    _limit_memory(monkeypatch, new=161, extend=121)

    assert _post_new({"auto_chain": "true", "upscale": "2"}).status_code == 200

    (job,) = new_clip
    assert len(job["args"].video_parts) == 4
    assert job["args"].upscale == 2


def test_a_too_large_new_clip_with_a_last_frame_is_one_clip(new_clip, monkeypatch, tmp_path):
    for name in ("first.png", "last.png"):
        (tmp_path / name).write_bytes(b"\x89PNG")
    _limit_memory(monkeypatch, new=161, extend=121)

    response = _post_new({"auto_chain": "true", "image_path": str(tmp_path / "first.png"), "end_image_path": str(tmp_path / "last.png")})

    assert response.status_code == 200
    (job,) = new_clip
    assert not hasattr(job["args"], "video_parts") and job["args"].num_frames == 481


def test_a_too_large_new_clip_whose_shortest_part_does_not_fit_is_one_clip(new_clip, monkeypatch):
    _limit_memory(monkeypatch, new=17, extend=17)

    assert _post_new({"auto_chain": "true"}).status_code == 200

    (job,) = new_clip
    assert not hasattr(job["args"], "video_parts") and job["args"].num_frames == 481


def test_a_too_large_extension_is_split_into_the_fewest_extends_that_fit(monkeypatch, tmp_path, clip):
    submitted = _stub_extend_submission(monkeypatch, tmp_path, clip)
    _limit_memory(monkeypatch, new=1000, extend=41)

    response = _post_extend({"source_video": str(clip.path), "extend_frames": "48", "auto_chain": "true"})

    assert response.status_code == 200
    (job,) = submitted
    args = job["args"]
    assert [part.frames for part in args.video_parts] == [16, 16, 16]
    assert (args.extend_frames, args.num_frames, job["request"].num_frames) == (48, 41, 41)
    assert job["context"]["meta"] == "512x256 · +48 frames · 8 steps · 3 parts"


def test_an_extension_that_fits_is_one_extend(monkeypatch, tmp_path, clip):
    submitted = _stub_extend_submission(monkeypatch, tmp_path, clip)
    _limit_memory(monkeypatch, new=1000, extend=1000)

    _post_extend({"source_video": str(clip.path), "extend_frames": "48", "auto_chain": "true"})

    (job,) = submitted
    assert not hasattr(job["args"], "video_parts") and job["args"].num_frames == 73
    assert job["context"]["meta"] == "512x256 · +48 frames · 8 steps"


def test_an_extension_whose_shortest_part_does_not_fit_is_one_extend(monkeypatch, tmp_path, clip):
    submitted = _stub_extend_submission(monkeypatch, tmp_path, clip)
    _limit_memory(monkeypatch, new=1000, extend=17)

    _post_extend({"source_video": str(clip.path), "extend_frames": "48", "auto_chain": "true"})

    (job,) = submitted
    assert not hasattr(job["args"], "video_parts") and job["args"].num_frames == 73


# ---------------------------------------------------------------------------
# The server's plan is the plan the Workspace's memory tag shows
# ---------------------------------------------------------------------------


def _memory_answer(monkeypatch, payload: dict[str, object]) -> dict[str, object]:
    """Return ``/api/memory``'s answer for *payload*, with the same engine, weights and machine as the submission."""
    monkeypatch.setattr(memory_api_module, "video_weights", lambda *_args, **_kwargs: MemoryWeights())
    monkeypatch.setattr(memory_api_module, "model_downloaded", lambda *_args, **_kwargs: True)
    monkeypatch.setattr(video_support_module, "video_capabilities", lambda *_args, **_kwargs: SimpleNamespace(extend=True))
    return memory_response({"media": "video", "model": "ltx-8", **payload}, make_web_config(), budget=MemoryBudget(16 * GIB), downloading_loras={})


def _memory_row_chain(monkeypatch, payload: dict[str, object]) -> dict[str, object]:
    """Return the ``chain`` of the current row of ``/api/memory``'s answer for *payload*."""
    answer = _memory_answer(monkeypatch, payload)
    row = next(row for row in answer["rows"] if row["key"] == answer["current"])
    assert row["status"] == "too_large"
    return row["chain"]


@pytest.mark.parametrize(("new", "extend"), [(161, 121), (241, 97), (81, 81)])
def test_a_too_large_new_clip_is_made_in_the_parts_the_memory_tag_shows(new_clip, monkeypatch, new, extend):
    _limit_memory(monkeypatch, new=new, extend=extend)
    shown = _memory_row_chain(monkeypatch, {"kind": "clip", "frames": 481, "low_memory": True})

    assert _post_new({"auto_chain": "true", "low_memory": "true"}).status_code == 200

    (job,) = new_clip
    parts = job["args"].video_parts
    assert (len(parts), parts[0].frames) == (shown["parts"], shown["part_frames"])


@pytest.mark.parametrize("extend", [41, 57])
def test_a_too_large_extension_is_made_in_the_parts_the_memory_tag_shows(monkeypatch, tmp_path, clip, extend):
    submitted = _stub_extend_submission(monkeypatch, tmp_path, clip)
    _limit_memory(monkeypatch, new=1000, extend=extend)
    monkeypatch.setattr(extend_api_module, "load_source_video", lambda path, key: SimpleNamespace(width=512, height=256, fps=24.0))
    shown = _memory_row_chain(monkeypatch, {"kind": "extension", "source": str(clip.path), "extend_frames": 48, "low_memory": True})

    assert _post_extend({"source_video": str(clip.path), "extend_frames": "48", "auto_chain": "true", "low_memory": "true"}).status_code == 200

    (job,) = submitted
    parts = job["args"].video_parts
    assert (len(parts), parts[0].frames) == (shown["parts"], shown["part_frames"])


def test_a_too_large_clip_with_low_memory_off_is_made_in_the_parts_the_memory_tag_shows_at_that_level(new_clip, monkeypatch):
    _limit_memory(monkeypatch, new={True: 241, False: 161}, extend=121)
    shown = _memory_row_chain(monkeypatch, {"kind": "clip", "frames": 481, "low_memory": False})

    assert _post_new({"auto_chain": "true", "low_memory": "false"}).status_code == 200

    (job,) = new_clip
    parts = job["args"].video_parts
    assert job["args"].low_memory is False
    assert (len(parts), parts[0].frames) == (shown["parts"], shown["part_frames"])


def test_a_clip_that_has_parts_only_with_low_memory_on_says_so_in_the_memory_tag_and_runs_as_one_clip(new_clip, monkeypatch):
    _limit_memory(monkeypatch, new={True: 161, False: 17}, extend=121)
    answer = _memory_answer(monkeypatch, {"kind": "clip", "frames": 481, "low_memory": False})
    rows = {row["key"]: row for row in answer["rows"]}

    assert _post_new({"auto_chain": "true", "low_memory": "false"}).status_code == 200

    (job,) = new_clip
    assert (rows["off"]["status"], rows["on"]["status"]) == ("too_large", "too_large")
    assert rows["off"]["chain"] is None and answer["parts_reason"] == "low_memory"
    assert job["args"].low_memory is False and not hasattr(job["args"], "video_parts")
