"""Tests for video workflow stage functions."""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
import warnings
import wave
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock, create_autospec, patch

import numpy as np
import pytest

from tests._factories import make_extend_source, make_probe, mp4_box, stub_mp4
from tests.video._helpers import make_video_request

from zvisiongenerator.backends.cuda.video.backend import DiffusersVideoBackend
from zvisiongenerator.backends.cuda.video.h3.backend import H3VideoBackend
from zvisiongenerator.backends.mac.video import LtxVideoBackend
from zvisiongenerator.core.types import StageOutcome
from zvisiongenerator.core.video_types import AudioTrack, ExtendSegment, ExtendSource, ExtendSpec, VideoGenerationRequest, VideoWorkingArtifacts
from zvisiongenerator.utils.audio_track import TRACK_UNREADABLE
from zvisiongenerator.utils.extend_data import append_extend_data
from zvisiongenerator.utils.prompt_compose import CONTINUE_NATURALLY
from zvisiongenerator.utils.video_extend import AUDIO_SAMPLE_RATE
from zvisiongenerator.workflows.video_stages import (
    audio_track_stage,
    enhance_prompt_stage,
    extend_audio_track_stage,
    extend_video_stage,
    generate_filename_stage,
    image_to_video_stage,
    join_clips_stage,
    log_video_stage,
    resolve_prompt_stage,
    strip_audio_stage,
    text_to_video_stage,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _source(tmp_path: Path | None = None, **overrides) -> ExtendSource:
    """Build a checked extend source: a 24 fps clip with sound that was recorded with a scene."""
    return make_extend_source(**{"path": (tmp_path or Path("/videos")) / "clip.mp4", "prompt": 'She says "I told you." Then she sighs.', **overrides})


def _extend_req(source: ExtendSource | None = None, frames: int = 48, **overrides) -> VideoGenerationRequest:
    """Build the request of an extension: ``num_frames`` is the generation window (25 + the new frames)."""
    defaults: dict = dict(prompt="", width=512, height=256, num_frames=25 + frames, extend=ExtendSpec(source or _source(), frames))
    defaults.update(overrides)
    return make_video_request(**defaults)


_LONG_SCENE = "A woman walks down a rain-soaked street at night, neon signs reflecting in the puddles around her feet. "
_SENT = f"{_LONG_SCENE}She turns to the camera."


def _printed_prompt(capsys) -> str:
    """Return the text after ``Prompt:`` on the line a stage printed."""
    (line,) = [line for line in capsys.readouterr().out.splitlines() if "Prompt:" in line]
    return line.split("Prompt:", 1)[1].strip()


def _mp4_with_data(path: Path, data: bytes | None) -> Path:
    """Write a stand-in MP4 (an ``ftyp`` box and a ``free`` box), with *data* in a data box at its end when given."""
    path.write_bytes(stub_mp4(mp4_box(b"free")))
    if data is not None:
        append_extend_data(path, data)
    return path


# ---------------------------------------------------------------------------
# resolve_prompt_stage
# ---------------------------------------------------------------------------


class TestResolvePromptStage:
    """Verify random-choice block expansion in video prompts."""

    def test_plain_prompt_passthrough(self):
        req = make_video_request(prompt="a simple prompt")
        arts = VideoWorkingArtifacts()
        outcome = resolve_prompt_stage(req, arts)
        assert outcome is StageOutcome.success
        assert arts.resolved_prompt == "a simple prompt"

    def test_choice_block_resolves(self):
        req = make_video_request(prompt="{red|green|blue} sky")
        arts = VideoWorkingArtifacts()
        outcome = resolve_prompt_stage(req, arts)
        assert outcome is StageOutcome.success
        assert arts.resolved_prompt in ("red sky", "green sky", "blue sky")

    def test_nested_choice_blocks(self):
        req = make_video_request(prompt="{a|{b|c}}")
        arts = VideoWorkingArtifacts()
        outcome = resolve_prompt_stage(req, arts)
        assert outcome is StageOutcome.success
        assert arts.resolved_prompt in ("a", "b", "c")

    def test_whitespace_stripped(self):
        req = make_video_request(prompt="  hello world  ")
        arts = VideoWorkingArtifacts()
        resolve_prompt_stage(req, arts)
        assert arts.resolved_prompt == "hello world"

    def test_blank_scene_sends_the_prompt_byte_identical(self):
        for scene in (None, "", "   "):
            req = make_video_request(prompt="a sunset", resolved_prompt="a sunset", scene=scene, resolved_scene=None if scene is None else scene)
            arts = VideoWorkingArtifacts()
            resolve_prompt_stage(req, arts)
            assert arts.resolved_prompt == "a sunset"
            assert "scene" not in arts.metadata

    def test_scene_comes_before_the_prompt(self):
        req = make_video_request(prompt="a knight rides in", resolved_prompt="a knight rides in", scene="A castle.", resolved_scene="A castle.")
        arts = VideoWorkingArtifacts()
        resolve_prompt_stage(req, arts)
        assert arts.resolved_prompt == "A castle. a knight rides in"
        assert arts.metadata["scene"] == "A castle."

    def test_a_later_part_sends_the_scene_and_its_own_text_and_records_the_text_as_sent(self):
        req = _extend_req(prompt="She walks.", resolved_prompt="She stops.", scene="A street.", resolved_scene="A street.")
        arts = VideoWorkingArtifacts()
        resolve_prompt_stage(req, arts)
        assert arts.resolved_prompt == "A street. She stops."
        assert arts.metadata["prompt_sent"] == "She stops."

    def test_a_later_part_with_no_text_sends_the_scene_alone(self):
        req = _extend_req(prompt="She walks.", resolved_prompt="", scene="A street.", resolved_scene="A street.")
        arts = VideoWorkingArtifacts()
        resolve_prompt_stage(req, arts)
        assert arts.resolved_prompt == "A street."

    def test_scene_only_run_sends_the_scene(self):
        req = make_video_request(prompt="", resolved_prompt="", scene="A castle at dusk.", resolved_scene="A castle at dusk.")
        arts = VideoWorkingArtifacts()
        resolve_prompt_stage(req, arts)
        assert arts.resolved_prompt == "A castle at dusk."

    def test_choices_expand_in_each_part_without_a_plan(self):
        req = make_video_request(prompt="a {fox|fox} runs", scene="A {snowy|snowy} field.")
        arts = VideoWorkingArtifacts()
        resolve_prompt_stage(req, arts)
        assert arts.resolved_prompt == "A snowy field. a fox runs"
        assert arts.metadata["scene"] == "A snowy field."

    def test_planned_resolved_scene_wins_over_the_template(self):
        req = make_video_request(prompt="p", resolved_prompt="p", scene="{a|b}", resolved_scene="b")
        arts = VideoWorkingArtifacts()
        resolve_prompt_stage(req, arts)
        assert arts.resolved_prompt == "b p" and arts.metadata["scene"] == "b"


class TestResolvePromptStageExtend:
    """Verify the action an extension sends: the scene first, and a legacy prompt's old dialogue stripped only while unchanged."""

    _OLD = 'A woman stands in the rain. She says "I told you." Then she sighs.'

    def _resolve(self, source: ExtendSource, prompt: str, **overrides) -> VideoWorkingArtifacts:
        arts = VideoWorkingArtifacts()
        assert resolve_prompt_stage(_extend_req(source, prompt=prompt, **overrides), arts) is StageOutcome.success
        return arts

    def test_scene_bearing_source_sends_scene_then_action_and_never_strips(self):
        arts = self._resolve(_source(), 'She whispers "go now."', scene="A street at night.")
        assert arts.resolved_prompt == 'A street at night. She whispers "go now."'
        assert arts.metadata["prompt_sent"] == 'She whispers "go now."'

    def test_empty_prompt_sends_the_scene_only(self):
        arts = self._resolve(_source(), "", scene="A street at night.")
        assert arts.resolved_prompt == "A street at night."
        assert arts.metadata["prompt_sent"] == ""

    def test_scene_bearing_source_with_its_own_prompt_is_not_stripped(self):
        arts = self._resolve(_source(prompt=self._OLD), self._OLD)
        assert arts.resolved_prompt == self._OLD

    def test_legacy_source_with_the_unchanged_prompt_loses_its_quoted_sentences(self):
        arts = self._resolve(_source(scene=None, prompt=self._OLD), self._OLD)
        assert arts.resolved_prompt == "A woman stands in the rain. Then she sighs."
        assert arts.metadata["prompt_sent"] == "A woman stands in the rain. Then she sighs."

    def test_legacy_prompt_differing_only_in_whitespace_still_counts_as_unchanged(self):
        arts = self._resolve(_source(scene=None, prompt=self._OLD), "  " + self._OLD.replace(". ", ".\n"))
        assert '"' not in arts.resolved_prompt

    def test_legacy_source_with_an_edited_prompt_is_sent_as_written(self):
        edited = 'She says "run."'
        arts = self._resolve(_source(scene=None, prompt=self._OLD), edited)
        assert arts.resolved_prompt == edited

    def test_legacy_comparison_uses_the_template_before_choice_expansion(self):
        template = 'She says "{hi|hi}." Then {she|she} sighs.'
        arts = self._resolve(_source(scene=None, prompt=template), template)
        assert arts.resolved_prompt == "Then she sighs."

    def test_legacy_source_with_a_scene_typed_in_still_strips_an_unchanged_prompt(self):
        arts = self._resolve(_source(scene=None, prompt=self._OLD), self._OLD, scene="A street at night.")
        assert arts.resolved_prompt == "A street at night. A woman stands in the rain. Then she sighs."

    def test_other_workflows_do_not_record_a_prompt_sent(self):
        arts = VideoWorkingArtifacts()
        resolve_prompt_stage(make_video_request(prompt="a sunset"), arts)
        assert "prompt_sent" not in arts.metadata


# ---------------------------------------------------------------------------
# enhance_prompt_stage
# ---------------------------------------------------------------------------


class TestEnhancePromptStage:
    """Verify the planned scene and action rewrite is applied without leaking the scene into the action."""

    def test_not_enhanced_is_a_no_op(self):
        seen: list[str] = []
        arts = VideoWorkingArtifacts(resolved_prompt="A castle. a knight")
        assert enhance_prompt_stage(make_video_request(on_prompt_enhanced=seen.append), arts) is StageOutcome.success
        assert arts.resolved_prompt == "A castle. a knight" and "enhanced_prompt" not in arts.metadata and seen == []

    def test_pair_is_composed_into_resolved_prompt_only(self):
        seen: list[str] = []
        req = make_video_request(enhanced_prompt="A knight rides in.", enhanced_scene="A castle at dusk.", on_prompt_enhanced=seen.append)
        arts = VideoWorkingArtifacts(resolved_prompt="A castle. a knight")
        enhance_prompt_stage(req, arts)
        assert arts.resolved_prompt == "A castle at dusk. A knight rides in."
        assert arts.metadata["enhanced_prompt"] == "A knight rides in."
        assert arts.metadata["enhanced_scene"] == "A castle at dusk."
        assert seen == ["A castle at dusk. A knight rides in."]

    @pytest.mark.parametrize(("metadata", "composed"), [({"scene": "A castle at dusk."}, "A castle at dusk. A knight rides in."), ({}, "A knight rides in.")], ids=["with a scene", "without a scene"])
    def test_an_action_only_rewrite_composes_the_resolved_scene_and_records_no_enhanced_scene(self, metadata, composed):
        seen: list[str] = []
        req = make_video_request(enhanced_prompt="A knight rides in.", on_prompt_enhanced=seen.append)
        arts = VideoWorkingArtifacts(resolved_prompt="A castle. a knight", metadata=dict(metadata))
        enhance_prompt_stage(req, arts)
        assert arts.resolved_prompt == composed
        assert arts.metadata == {**metadata, "enhanced_prompt": "A knight rides in."}
        assert seen == [composed]


# ---------------------------------------------------------------------------
# generate_filename_stage
# ---------------------------------------------------------------------------


class TestGenerateFilenameStage:
    """Verify the set-name + timestamp filename and its collision counter."""

    def test_set_name_and_timestamp(self, tmp_path):
        req = make_video_request(filename_base="sunset", output_dir=str(tmp_path), output_format="mp4")
        arts = VideoWorkingArtifacts()
        outcome = generate_filename_stage(req, arts)
        assert outcome is StageOutcome.success
        assert re.fullmatch(r"sunset_\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}\.mp4", arts.filename)

    def test_settings_are_not_in_the_name(self, tmp_path):
        req = make_video_request(filename_base="sunset", model_name="dgrauet/ltx-2.3-mlx-q4", seed=42, output_dir=str(tmp_path))
        arts = VideoWorkingArtifacts()
        generate_filename_stage(req, arts)
        assert "ltx" not in arts.filename
        assert "seed" not in arts.filename

    def test_a_fixed_filename_is_kept_even_when_the_file_exists(self, tmp_path):
        (tmp_path / ".ziv-tmp-chain.mp4").write_bytes(b"stale")
        req = make_video_request(filename=".ziv-tmp-chain.mp4", filename_base="sunset", output_dir=str(tmp_path))
        arts = VideoWorkingArtifacts()

        outcome = generate_filename_stage(req, arts)

        assert outcome is StageOutcome.success
        assert arts.filename == ".ziv-tmp-chain.mp4"

    def test_taken_name_gets_counter(self, tmp_path):
        req = make_video_request(filename_base="sunset", output_dir=str(tmp_path), output_format="mp4")
        with patch("zvisiongenerator.utils.filename.generate_filename", return_value="sunset_2026-10-04_14-03-22"):
            (tmp_path / "sunset_2026-10-04_14-03-22.mp4").write_bytes(b"")
            arts = VideoWorkingArtifacts()
            generate_filename_stage(req, arts)
        assert arts.filename == "sunset_2026-10-04_14-03-22_2.mp4"


# ---------------------------------------------------------------------------
# text_to_video_stage
# ---------------------------------------------------------------------------


class TestTextToVideoStage:
    """Verify text_to_video_stage delegates to backend correctly."""

    def test_success_sets_artifacts(self):
        backend = MagicMock()
        backend.text_to_video.return_value = Path("/tmp/out.mp4")
        req = make_video_request(backend=backend, prompt="test", output_dir="/tmp", output_format="mp4", seed=42, width=704, height=480, num_frames=49, steps=30)
        arts = VideoWorkingArtifacts()
        arts.filename = "test.mp4"
        arts.resolved_prompt = "test"

        outcome = text_to_video_stage(req, arts)
        assert outcome is StageOutcome.success
        assert arts.video_path == Path("/tmp/out.mp4")
        assert arts.generation_time > 0
        backend.text_to_video.assert_called_once()

    def test_backend_returns_none_fails(self):
        backend = MagicMock()
        backend.text_to_video.return_value = None
        req = make_video_request(backend=backend)
        arts = VideoWorkingArtifacts()
        arts.filename = "test.mp4"
        arts.resolved_prompt = "test"

        outcome = text_to_video_stage(req, arts)
        assert outcome is StageOutcome.failed
        assert arts.video_path is None
        assert arts.failure_message

    def test_uses_resolved_prompt(self):
        backend = MagicMock()
        backend.text_to_video.return_value = Path("/tmp/x.mp4")
        req = make_video_request(backend=backend, prompt="original")
        arts = VideoWorkingArtifacts()
        arts.filename = "f.mp4"
        arts.resolved_prompt = "resolved version"

        text_to_video_stage(req, arts)
        call_kwargs = backend.text_to_video.call_args
        assert call_kwargs.kwargs.get("prompt") == "resolved version" or call_kwargs[1].get("prompt") == "resolved version"

    def test_the_console_shows_the_action_under_a_long_scene_and_the_backend_gets_both(self, capsys):
        backend = MagicMock()
        backend.text_to_video.return_value = Path("/tmp/x.mp4")
        req = make_video_request(backend=backend, prompt="She turns to the camera.", resolved_scene=_LONG_SCENE, resolved_prompt="She turns to the camera.")
        arts = VideoWorkingArtifacts(resolved_prompt=_SENT)
        arts.filename = "f.mp4"

        text_to_video_stage(req, arts)

        assert _printed_prompt(capsys) == "She turns to the camera."
        assert backend.text_to_video.call_args.kwargs["prompt"] == _SENT

    @pytest.mark.parametrize("track", [AudioTrack("/audio/voice.wav", 1.6)])
    def test_passes_the_audio_track_of_the_request(self, track):
        backend = MagicMock()
        backend.text_to_video.return_value = Path("/tmp/x.mp4")
        arts = VideoWorkingArtifacts(resolved_prompt="p")
        arts.filename = "f.mp4"

        text_to_video_stage(make_video_request(backend=backend, audio_track=track), arts)

        assert backend.text_to_video.call_args.kwargs["audio_track"] is track


class TestReferenceKwargs:
    """Verify the reference images reach the backend only when the request has any."""

    def test_text_to_video_passes_them_only_when_set(self):
        backend = MagicMock()
        backend.text_to_video.return_value = Path("/tmp/x.mp4")
        arts = VideoWorkingArtifacts(resolved_prompt="p")
        arts.filename = "f.mp4"

        text_to_video_stage(make_video_request(backend=backend, reference_paths=("/a.png",)), arts)
        text_to_video_stage(make_video_request(backend=backend), arts)

        with_references, without = backend.text_to_video.call_args_list
        assert with_references.kwargs["references"] == ("/a.png",)
        assert "references" not in without.kwargs

    def test_image_to_video_passes_them_only_when_set(self):
        backend = MagicMock()
        backend.image_to_video.return_value = Path("/tmp/i2v.mp4")
        arts = VideoWorkingArtifacts(resolved_prompt="p")
        arts.filename = "f.mp4"

        image_to_video_stage(make_video_request(backend=backend, image_path="/tmp/first.png", reference_paths=("/a.png", "/b.png")), arts)
        image_to_video_stage(make_video_request(backend=backend, image_path="/tmp/first.png"), arts)

        with_references, without = backend.image_to_video.call_args_list
        assert with_references.kwargs["references"] == ("/a.png", "/b.png")
        assert "references" not in without.kwargs

    @pytest.mark.parametrize("references", [("/a.png",), ()])
    def test_extend_passes_them_only_when_set(self, tmp_path, references):
        backend = MagicMock()
        backend.extend_video.return_value = ExtendSegment(tmp_path / "seg.mp4", tmp_path / "seg.wav")
        req = _extend_req(_source(tmp_path), backend=backend, output_dir=str(tmp_path), reference_paths=references)

        extend_video_stage(req, VideoWorkingArtifacts(resolved_prompt="p"))
        shutil.rmtree(backend.extend_video.call_args.kwargs["segment_dir"], ignore_errors=True)

        kwargs = backend.extend_video.call_args.kwargs
        assert ("references" in kwargs) is bool(references)
        assert kwargs.get("references", ()) == references


# ---------------------------------------------------------------------------
# image_to_video_stage
# ---------------------------------------------------------------------------


class TestImageToVideoStage:
    """Verify image_to_video_stage delegates to backend correctly."""

    def test_success_sets_artifacts(self):
        backend = MagicMock()
        backend.image_to_video.return_value = Path("/tmp/i2v.mp4")
        req = make_video_request(backend=backend, image_path="/tmp/input.png", output_dir="/tmp", output_format="mp4")
        arts = VideoWorkingArtifacts()
        arts.filename = "i2v.mp4"
        arts.resolved_prompt = "describe this"

        outcome = image_to_video_stage(req, arts)
        assert outcome is StageOutcome.success
        assert arts.video_path == Path("/tmp/i2v.mp4")
        backend.image_to_video.assert_called_once()

    def test_the_console_shows_the_action_under_a_long_scene_and_the_backend_gets_both(self, capsys):
        backend = MagicMock()
        backend.image_to_video.return_value = Path("/tmp/i2v.mp4")
        req = make_video_request(backend=backend, image_path="/tmp/first.png", prompt="She turns to the camera.", resolved_scene=_LONG_SCENE, resolved_prompt="She turns to the camera.")
        arts = VideoWorkingArtifacts(resolved_prompt=_SENT)
        arts.filename = "i2v.mp4"

        image_to_video_stage(req, arts)

        assert _printed_prompt(capsys) == "She turns to the camera."
        assert backend.image_to_video.call_args.kwargs["prompt"] == _SENT

    def test_the_end_image_reaches_the_backend_only_when_set(self):
        backend = MagicMock()
        backend.image_to_video.return_value = Path("/tmp/i2v.mp4")
        arts = VideoWorkingArtifacts()
        arts.filename = "i2v.mp4"

        image_to_video_stage(make_video_request(backend=backend, image_path="/tmp/first.png", end_image_path="/tmp/last.png"), arts)
        image_to_video_stage(make_video_request(backend=backend, image_path="/tmp/first.png"), arts)

        with_end, without_end = backend.image_to_video.call_args_list
        assert with_end.kwargs["end_image"] == "/tmp/last.png"
        assert "end_image" not in without_end.kwargs

    @pytest.mark.parametrize("track", [AudioTrack("/audio/voice.wav", 1.6)])
    def test_passes_the_audio_track_of_the_request(self, track):
        backend = MagicMock()
        backend.image_to_video.return_value = Path("/tmp/i2v.mp4")
        arts = VideoWorkingArtifacts()
        arts.filename = "i2v.mp4"

        image_to_video_stage(make_video_request(backend=backend, image_path="/tmp/first.png", audio_track=track), arts)

        assert backend.image_to_video.call_args.kwargs["audio_track"] is track

    def test_backend_returns_none_fails(self):
        backend = MagicMock()
        backend.image_to_video.return_value = None
        req = make_video_request(backend=backend, image_path="/tmp/input.png")
        arts = VideoWorkingArtifacts()
        arts.filename = "i2v.mp4"

        outcome = image_to_video_stage(req, arts)
        assert outcome is StageOutcome.failed
        assert arts.failure_message


class TestDataBoxOfAGeneratedClip:
    """Each generation stage keeps the data box of the MP4 its backend wrote, and none when the backend made nothing."""

    @staticmethod
    def _run(stage: str, tmp_path: Path, monkeypatch, *, data: bytes | None, fails: bool = False):
        """Run *stage* over a backend that wrote an MP4 holding *data* (or made nothing, with *fails*); return its outcome and artifacts."""
        scratch = tmp_path / "system-temp"
        scratch.mkdir()
        monkeypatch.setattr(tempfile, "tempdir", str(scratch))  # an extension makes its segment directory there
        backend = MagicMock()
        arts = VideoWorkingArtifacts(filename="out.mp4", resolved_prompt="p")
        if stage == "extend":
            segment = ExtendSegment(tmp_path / "seg.mp4", tmp_path / "seg.wav")
            backend.extend_video.return_value = None if fails else segment
            if not fails:
                _mp4_with_data(segment.video_path, data)
            return extend_video_stage(_extend_req(_source(tmp_path), backend=backend, output_dir=str(tmp_path), seed=7, steps=6), arts), arts
        made = None if fails else _mp4_with_data(tmp_path / "out.mp4", data)
        if stage == "t2v":
            backend.text_to_video.return_value = made
            return text_to_video_stage(make_video_request(backend=backend, output_dir=str(tmp_path)), arts), arts
        backend.image_to_video.return_value = made
        return image_to_video_stage(make_video_request(backend=backend, image_path="/tmp/ref.png", output_dir=str(tmp_path)), arts), arts

    @pytest.mark.parametrize("stage", ["t2v", "i2v", "extend"])
    @pytest.mark.parametrize("data", [b"tail-bytes", None])
    def test_keeps_the_data_box_of_the_file_the_backend_wrote(self, tmp_path, monkeypatch, stage, data):
        outcome, arts = self._run(stage, tmp_path, monkeypatch, data=data)

        assert outcome is StageOutcome.success
        assert arts.extend_data == data

    @pytest.mark.parametrize("stage", ["t2v", "i2v", "extend"])
    def test_a_failed_generation_keeps_no_data(self, tmp_path, monkeypatch, stage):
        outcome, arts = self._run(stage, tmp_path, monkeypatch, data=None, fails=True)

        assert outcome is StageOutcome.failed
        assert arts.extend_data is None


# ---------------------------------------------------------------------------
# log_video_stage
# ---------------------------------------------------------------------------


class TestLogVideoStage:
    """Verify log_video_stage embeds config metadata and logs correctly."""

    def test_returns_success_without_mutating_artifacts(self):
        req = make_video_request()
        arts = VideoWorkingArtifacts()
        arts.video_path = Path("/tmp/out.mp4")
        arts.generation_time = 12.5

        with patch("zvisiongenerator.workflows.video_stages.embed_mp4_config"):
            outcome = log_video_stage(req, arts)

        assert outcome is StageOutcome.success
        assert arts.video_path == Path("/tmp/out.mp4")
        assert arts.generation_time == 12.5

    def test_calls_embed_mp4_config_with_video_path(self, tmp_path):
        video_path = tmp_path / "out.mp4"
        video_path.write_bytes(b"fake-video")
        req = make_video_request(
            prompt="a moving scene",
            model_name="ltx-8",
            model_family="ltx",
            width=704,
            height=448,
            num_frames=49,
            seed=77,
            steps=8,
            image_path="/tmp/ref.png",
        )
        arts = VideoWorkingArtifacts(video_path=video_path, generation_time=12.5, filename="out.mp4")

        with patch("zvisiongenerator.workflows.video_stages.embed_mp4_config") as mock_embed:
            outcome = log_video_stage(req, arts)

        assert outcome is StageOutcome.success
        mock_embed.assert_called_once()
        call_path, call_payload = mock_embed.call_args[0]
        assert call_path == video_path
        assert call_payload["prompt"] == "a moving scene"
        assert call_payload["model"] == "ltx-8"
        assert call_payload["seed"] == 77
        assert call_payload["frame_count"] == 49
        assert call_payload["workflow"] == "img2vid"

    def test_embeds_the_requests_record_instead_of_building_one(self, tmp_path):
        video_path = tmp_path / "out.mp4"
        video_path.write_bytes(b"fake-video")
        record = MagicMock(return_value={"schema": "s", "frame_count": 193, "parts": 2})
        req = make_video_request(prompt="not recorded", record=record)
        arts = VideoWorkingArtifacts(video_path=video_path, generation_time=12.5, filename="out.mp4")

        with patch("zvisiongenerator.workflows.video_stages.embed_mp4_config") as mock_embed:
            outcome = log_video_stage(req, arts)

        assert outcome is StageOutcome.success
        record.assert_called_once_with(arts)
        mock_embed.assert_called_once_with(video_path, {"schema": "s", "frame_count": 193, "parts": 2}, extend_data=None)

    def test_a_failed_embed_of_a_record_warns_and_succeeds(self, tmp_path):
        video_path = tmp_path / "out.mp4"
        video_path.write_bytes(b"fake-video")
        req = make_video_request(record=lambda artifacts: {"parts": 2})

        with patch("zvisiongenerator.workflows.video_stages.embed_mp4_config", side_effect=subprocess.CalledProcessError(1, "ffmpeg", stderr=b"mux error")):
            with pytest.warns(UserWarning, match="metadata embed failed"):
                outcome = log_video_stage(req, VideoWorkingArtifacts(video_path=video_path))

        assert outcome is StageOutcome.success

    def test_passes_the_data_the_stage_holds_to_the_embed(self, tmp_path):
        video_path = tmp_path / "out.mp4"
        video_path.write_bytes(b"fake-video")
        arts = VideoWorkingArtifacts(video_path=video_path, extend_data=b"tail-bytes")

        with patch("zvisiongenerator.workflows.video_stages.embed_mp4_config") as mock_embed:
            log_video_stage(make_video_request(), arts)

        assert mock_embed.call_args.kwargs == {"extend_data": b"tail-bytes"}

    def test_without_a_record_the_payload_is_built_from_the_request(self, tmp_path):
        video_path = tmp_path / "out.mp4"
        video_path.write_bytes(b"fake-video")
        req = make_video_request(prompt="a scene", num_frames=49)

        with patch("zvisiongenerator.workflows.video_stages.embed_mp4_config") as mock_embed:
            log_video_stage(req, VideoWorkingArtifacts(video_path=video_path))

        assert mock_embed.call_args[0][1]["frame_count"] == 49

    def test_warns_and_succeeds_on_ffmpeg_embed_failure(self):
        req = make_video_request(prompt="test", model_name="ltx")
        arts = VideoWorkingArtifacts(video_path=Path("/tmp/out.mp4"), generation_time=5.0)

        with patch("zvisiongenerator.workflows.video_stages.embed_mp4_config") as mock_embed:
            mock_embed.side_effect = subprocess.CalledProcessError(1, "ffmpeg", stderr=b"mux error")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                outcome = log_video_stage(req, arts)

        assert outcome is StageOutcome.success

    def test_none_path_still_succeeds(self):
        req = make_video_request()
        arts = VideoWorkingArtifacts()
        arts.video_path = None
        arts.generation_time = 0.0

        outcome = log_video_stage(req, arts)

        assert outcome is StageOutcome.success
        assert arts.video_path is None
        assert arts.generation_time == 0.0


# ---------------------------------------------------------------------------
# extend_video_stage
# ---------------------------------------------------------------------------


class TestExtendVideoStage:
    """Verify the extension is generated through backend.extend_video() and its segment directory is cleaned up on failure."""

    def _run(self, tmp_path, *, source=None, result="segment", backend=None, **overrides):
        source = source or _source(tmp_path)
        backend = backend if backend is not None else MagicMock()
        segment = ExtendSegment(tmp_path / "seg.mp4", tmp_path / "seg.wav")
        if result == "segment":
            backend.extend_video.return_value = segment
        elif result is None:
            backend.extend_video.return_value = None
        req = _extend_req(source, backend=backend, output_dir=str(tmp_path), seed=7, steps=6, **overrides)
        arts = VideoWorkingArtifacts(resolved_prompt="A street at night. She walks away.")
        return req, arts, segment

    @pytest.fixture(autouse=True)
    def _scratch(self, tmp_path, monkeypatch):
        """Point the system temp directory at a folder of its own, so the segment directory can be found and counted."""
        scratch = tmp_path / "system-temp"
        scratch.mkdir()
        monkeypatch.setattr(tempfile, "tempdir", str(scratch))
        return scratch

    def _leftovers(self, tmp_path):
        return sorted(p.name for p in (tmp_path / "system-temp").iterdir())

    def test_passes_the_request_to_the_backend(self, tmp_path):
        callback = MagicMock()
        req, arts, segment = self._run(tmp_path, step_callback=callback)
        assert extend_video_stage(req, arts) is StageOutcome.success
        kwargs = req.backend.extend_video.call_args.kwargs
        assert kwargs["model"] is req.model
        assert kwargs["source"] is req.extend.source
        assert kwargs["prompt"] == "A street at night. She walks away."
        assert kwargs["extend_frames"] == 48
        assert (kwargs["seed"], kwargs["steps"]) == (7, 6)
        assert kwargs["step_callback"] is callback
        assert kwargs["audio_output"] is True
        segment_dir = Path(kwargs["segment_dir"])
        assert segment_dir.parent == tmp_path / "system-temp" and segment_dir.name.startswith("ziv-extend-")
        assert [p.name for p in tmp_path.iterdir() if p.name.startswith(".")] == []
        assert arts.metadata["extend_segment"] is segment
        assert arts.metadata["extend_segment_dir"] == str(segment_dir)
        assert segment_dir.is_dir()

    @pytest.mark.parametrize("track", [AudioTrack("/audio/voice.wav", 1.6)])
    def test_passes_the_audio_track_of_the_request(self, tmp_path, track):
        req, arts, _segment = self._run(tmp_path, audio_track=track)
        assert extend_video_stage(req, arts) is StageOutcome.success
        assert req.backend.extend_video.call_args.kwargs["audio_track"] is track

    def test_the_console_shows_the_action_under_a_long_scene_and_the_backend_gets_both(self, tmp_path, capsys):
        req, arts, _ = self._run(tmp_path, resolved_scene=_LONG_SCENE, resolved_prompt="She turns to the camera.")
        arts.resolved_prompt = _SENT

        extend_video_stage(req, arts)

        assert _printed_prompt(capsys) == "She turns to the camera."
        assert req.backend.extend_video.call_args.kwargs["prompt"] == _SENT

    def test_generation_time_covers_the_backend_call(self, tmp_path):
        req, arts, _ = self._run(tmp_path)
        with patch("zvisiongenerator.workflows.video_stages.time.monotonic", side_effect=[100.0, 112.5]):
            extend_video_stage(req, arts)
        assert arts.generation_time == 12.5

    def test_a_plain_request_sends_neither_upscale_keyword(self, tmp_path):
        req, arts, _ = self._run(tmp_path, upscale=None, review=lambda path: None)
        extend_video_stage(req, arts)
        assert not {"stage1_steps", "review"} & set(req.backend.extend_video.call_args.kwargs)

    def test_an_upscaled_request_sends_the_stage_one_steps_and_a_review_that_waits(self, tmp_path):
        review = MagicMock()
        req, arts, _ = self._run(tmp_path, upscale=2, upscale_steps=4, review=review)
        extend_video_stage(req, arts)
        kwargs = req.backend.extend_video.call_args.kwargs
        assert kwargs["stage1_steps"] == 4
        kwargs["review"](Path("/tmp/small.mp4"))
        review.assert_called_once_with(Path("/tmp/small.mp4"))

    def test_an_upscaled_request_without_a_review_sends_no_review(self, tmp_path):
        req, arts, _ = self._run(tmp_path, upscale=2, upscale_steps=4, review=None)
        extend_video_stage(req, arts)
        kwargs = req.backend.extend_video.call_args.kwargs
        assert kwargs["stage1_steps"] == 4 and "review" not in kwargs

    def test_generation_time_leaves_out_the_time_the_review_blocked(self, tmp_path, monkeypatch):
        now = [100.0]
        monkeypatch.setattr("zvisiongenerator.workflows.video_stages.time.monotonic", lambda: now[0])
        req, arts, segment = self._run(tmp_path, upscale=2, upscale_steps=4, review=lambda path: now.__setitem__(0, now[0] + 90.0))

        def extend_video(**kwargs):
            now[0] += 5.0
            kwargs["review"](Path("/tmp/small.mp4"))
            now[0] += 7.0
            return segment

        req.backend.extend_video.side_effect = extend_video
        extend_video_stage(req, arts)
        assert arts.generation_time == pytest.approx(12.0)
        assert arts.review_wait == pytest.approx(90.0)

    @pytest.mark.parametrize(("has_audio", "no_audio", "expected"), [(True, True, False), (False, False, False)])
    def test_audio_is_requested_only_for_a_source_with_sound_and_no_no_audio(self, tmp_path, has_audio, no_audio, expected):
        req, arts, _ = self._run(tmp_path, source=_source(tmp_path, has_audio=has_audio), no_audio=no_audio)
        extend_video_stage(req, arts)
        assert req.backend.extend_video.call_args.kwargs["audio_output"] is expected

    def test_no_segment_fails_and_removes_the_directory(self, tmp_path):
        req, arts, _ = self._run(tmp_path, result=None)
        assert extend_video_stage(req, arts) is StageOutcome.failed
        assert arts.failure_message
        assert self._leftovers(tmp_path) == []
        assert "extend_segment" not in arts.metadata and "extend_segment_dir" not in arts.metadata

    def test_backend_error_removes_the_directory_and_propagates(self, tmp_path):
        req, arts, _ = self._run(tmp_path)
        req.backend.extend_video.side_effect = ValueError("boom")
        with pytest.raises(ValueError, match="boom"):
            extend_video_stage(req, arts)
        assert self._leftovers(tmp_path) == []

    def test_cancellation_removes_the_directory(self, tmp_path):
        req, arts, _ = self._run(tmp_path)
        req.backend.extend_video.side_effect = KeyboardInterrupt
        with pytest.raises(KeyboardInterrupt):
            extend_video_stage(req, arts)
        assert self._leftovers(tmp_path) == []

    def test_backend_without_extend_video_is_a_runtime_error(self, tmp_path):
        req, arts, _ = self._run(tmp_path, backend=MagicMock(spec=["text_to_video", "image_to_video"]), result="none")
        with pytest.raises(RuntimeError, match="cannot extend"):
            extend_video_stage(req, arts)
        assert self._leftovers(tmp_path) == []

    def test_requires_an_extend_spec(self):
        with pytest.raises(ValueError, match="extend"):
            extend_video_stage(make_video_request(), VideoWorkingArtifacts())

    def test_falls_back_to_the_request_prompt_without_a_resolved_one(self, tmp_path):
        req, _, _ = self._run(tmp_path)
        req = replace(req, prompt="walk away")
        extend_video_stage(req, VideoWorkingArtifacts())
        assert req.backend.extend_video.call_args.kwargs["prompt"] == "walk away"


# ---------------------------------------------------------------------------
# join_clips_stage
# ---------------------------------------------------------------------------


class TestJoinClipsStage:
    """Verify the segment is spliced onto the source into the output file and the segment directory is always removed."""

    def _arts(self, tmp_path):
        segment_dir = tmp_path / "ziv-extend-abc"
        segment_dir.mkdir()
        segment = ExtendSegment(segment_dir / "seg.mp4", segment_dir / "seg.wav")
        arts = VideoWorkingArtifacts(filename="out.mp4", metadata={"extend_segment": segment, "extend_segment_dir": str(segment_dir)})
        return arts, segment, segment_dir

    def test_splices_into_the_output_file_and_removes_the_directory(self, tmp_path):
        source = _source(tmp_path)
        req = _extend_req(source, output_dir=str(tmp_path))
        arts, segment, segment_dir = self._arts(tmp_path)
        with patch("zvisiongenerator.workflows.video_stages.splice_clips", return_value=tmp_path / "out.mp4") as splice:
            assert join_clips_stage(req, arts) is StageOutcome.success
        splice.assert_called_once_with(source, segment, tmp_path / "out.mp4", extend_frames=48, include_audio=True)
        assert arts.video_path == tmp_path / "out.mp4"
        assert not segment_dir.exists()
        assert "extend_segment" not in arts.metadata

    def test_a_chain_part_joins_into_the_hidden_staging_file_beside_the_chains_file(self, tmp_path):
        from zvisiongenerator.utils.ffmpeg import STAGING_FILE_PREFIX, staging_path

        chain_file = tmp_path / "clip.mp4"
        chain_file.write_bytes(b"\x00" * 8)
        staging = staging_path(chain_file)
        source = _source(tmp_path)
        req = _extend_req(source, output_dir=str(tmp_path), filename=staging.name)
        arts, segment, _ = self._arts(tmp_path)

        assert generate_filename_stage(req, arts) is StageOutcome.success
        with patch("zvisiongenerator.workflows.video_stages.splice_clips", return_value=staging) as splice:
            assert join_clips_stage(req, arts) is StageOutcome.success

        splice.assert_called_once_with(source, segment, staging, extend_frames=48, include_audio=True)
        assert arts.filename.startswith(STAGING_FILE_PREFIX) and arts.video_path == staging and staging.parent == chain_file.parent

    @pytest.mark.parametrize(("has_audio", "no_audio", "expected"), [(True, True, False), (False, False, False)])
    def test_include_audio_needs_source_sound_and_no_no_audio(self, tmp_path, has_audio, no_audio, expected):
        req = _extend_req(_source(tmp_path, has_audio=has_audio), no_audio=no_audio, output_dir=str(tmp_path))
        arts, _, _ = self._arts(tmp_path)
        with patch("zvisiongenerator.workflows.video_stages.splice_clips") as splice:
            join_clips_stage(req, arts)
        assert splice.call_args.kwargs["include_audio"] is expected

    @pytest.mark.parametrize("error", [RuntimeError("ffmpeg could not join the clips"), subprocess.CalledProcessError(1, "ffprobe", stderr=b"bad file")])
    def test_failed_splice_warns_fails_and_removes_the_directory(self, tmp_path, error):
        req = _extend_req(output_dir=str(tmp_path))
        arts, _, segment_dir = self._arts(tmp_path)
        with patch("zvisiongenerator.workflows.video_stages.splice_clips", side_effect=error):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                outcome = join_clips_stage(req, arts)
        assert outcome is StageOutcome.failed
        assert any("Joining the clips failed" in str(w.message) for w in caught)
        assert arts.failure_message
        assert "\n" not in arts.failure_message
        assert arts.video_path is None
        assert not segment_dir.exists()

    def test_join_failure_message_carries_the_ffmpeg_detail(self, tmp_path):
        req = _extend_req(output_dir=str(tmp_path))
        arts, _, _ = self._arts(tmp_path)
        error = subprocess.CalledProcessError(1, "ffmpeg", stderr=b"bad file\nsecond line")
        with patch("zvisiongenerator.workflows.video_stages.splice_clips", side_effect=error):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                join_clips_stage(req, arts)
        assert "bad file second line" in arts.failure_message

    def test_join_failure_message_keeps_the_final_ffmpeg_error_after_a_long_banner(self, tmp_path):
        req = _extend_req(output_dir=str(tmp_path))
        arts, _, _ = self._arts(tmp_path)
        stderr = ("ffmpeg version 7.1 Copyright\n  configuration: " + "--enable-foo " * 100 + "\n" + "frame noise\n" * 100 + "Error: moov atom not found\n").encode()
        error = subprocess.CalledProcessError(1, "ffmpeg", stderr=stderr)
        with patch("zvisiongenerator.workflows.video_stages.splice_clips", side_effect=error):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                join_clips_stage(req, arts)
        assert "Error: moov atom not found" in arts.failure_message
        assert "\n" not in arts.failure_message
        assert len(arts.failure_message) <= 500

    def test_unexpected_error_still_removes_the_directory(self, tmp_path):
        req = _extend_req(output_dir=str(tmp_path))
        arts, _, segment_dir = self._arts(tmp_path)
        with patch("zvisiongenerator.workflows.video_stages.splice_clips", side_effect=OSError("disk full")):
            with pytest.raises(OSError):
                join_clips_stage(req, arts)
        assert not segment_dir.exists()

    def test_without_a_segment_it_is_a_value_error(self, tmp_path):
        with pytest.raises(ValueError, match="segment"):
            join_clips_stage(_extend_req(output_dir=str(tmp_path)), VideoWorkingArtifacts(filename="out.mp4"))


# ---------------------------------------------------------------------------
# strip_audio_stage
# ---------------------------------------------------------------------------


class TestStripAudioStage:
    @patch("zvisiongenerator.workflows.video_stages.strip_audio")
    def test_no_audio_false_does_not_call_ffmpeg(self, mock_strip):
        arts = VideoWorkingArtifacts(video_path=Path("/tmp/video.mp4"))

        outcome = strip_audio_stage(make_video_request(no_audio=False), arts)

        assert outcome is StageOutcome.success
        mock_strip.assert_not_called()

    @patch("zvisiongenerator.workflows.video_stages.strip_audio")
    def test_no_audio_true_strips_the_video(self, mock_strip):
        arts = VideoWorkingArtifacts(video_path=Path("/tmp/video.mp4"))

        outcome = strip_audio_stage(make_video_request(no_audio=True), arts)

        assert outcome is StageOutcome.success
        mock_strip.assert_called_once_with(Path("/tmp/video.mp4"))

    @patch("zvisiongenerator.workflows.video_stages.strip_audio")
    def test_no_audio_true_but_no_video_path(self, mock_strip):
        outcome = strip_audio_stage(make_video_request(no_audio=True), VideoWorkingArtifacts(video_path=None))

        assert outcome is StageOutcome.success
        mock_strip.assert_not_called()


class TestStripAudioStageFailure:
    def test_ffmpeg_failure_fails_with_the_stderr_as_one_line(self, tmp_path):
        req = make_video_request(no_audio=True)
        arts = VideoWorkingArtifacts(video_path=tmp_path / "clip.mp4")
        error = subprocess.CalledProcessError(1, "ffmpeg", stderr=b"no such stream\nexit 1")
        with patch("zvisiongenerator.workflows.video_stages.strip_audio", side_effect=error):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                outcome = strip_audio_stage(req, arts)
        assert outcome is StageOutcome.failed
        assert "no such stream exit 1" in arts.failure_message


# ---------------------------------------------------------------------------
# The text a model is sent when a part has none
# ---------------------------------------------------------------------------


def _send_through_each_stage(backend_class, tmp_path: Path, resolved: str, prompt: str = "") -> list[str]:
    """Run the three generation stages with *resolved* as the composed text and return the prompt each backend method received."""
    backend = create_autospec(backend_class, instance=True)
    backend.text_to_video.return_value = backend.image_to_video.return_value = tmp_path / "clip.mp4"
    backend.extend_video.return_value = None
    source = _source(tmp_path)
    shared = dict(backend=backend, prompt=prompt, output_dir=str(tmp_path))
    for stage, request in (
        (text_to_video_stage, make_video_request(**shared)),
        (image_to_video_stage, make_video_request(image_path="first.png", **shared)),
        (extend_video_stage, _extend_req(source, **shared)),
    ):
        arts = VideoWorkingArtifacts(resolved_prompt=resolved)
        arts.filename = "clip.mp4"
        stage(request, arts)
        assert arts.resolved_prompt == resolved and request.prompt == prompt
    return [call.kwargs["prompt"] for call in (backend.text_to_video.call_args, backend.image_to_video.call_args, backend.extend_video.call_args)]


class TestBlankTextReachesEveryModel:
    @pytest.mark.parametrize(
        ("backend_class", "resolved", "prompt", "sent"),
        [
            pytest.param(DiffusersVideoBackend, "", "", CONTINUE_NATURALLY, id="ltx-cuda-empty"),
            pytest.param(LtxVideoBackend, "  \n ", "  \n ", CONTINUE_NATURALLY, id="ltx-mac-spaces"),
            pytest.param(H3VideoBackend, " She waves. ", "She waves.", " She waves. ", id="h3-cuda-text-unchanged"),
        ],
    )
    def test_ltx_sends_the_fixed_sentence_for_a_blank_prompt_h3_sends_its_text_as_is_and_the_stored_text_is_kept(self, backend_class, tmp_path, resolved, prompt, sent):
        assert _send_through_each_stage(backend_class, tmp_path, resolved, prompt=prompt) == [sent] * 3


# ---------------------------------------------------------------------------
# The audio track on a generated clip and in an extension
# ---------------------------------------------------------------------------


def _wav_audio(path: Path) -> np.ndarray:
    """Read a 16-bit WAV as ``(channels, samples)`` floats in -1..1."""
    with wave.open(str(path), "rb") as reader:
        return np.frombuffer(reader.readframes(reader.getnframes()), dtype=np.int16).reshape(-1, reader.getnchannels()).T.astype(np.float32) / 32767


class TestAudioTrackStage:
    """Verify the track replaces the generated clip's sound, from Start at and as long as the clip."""

    def _run(self, tmp_path, track, *, probe=None, read=None, mux=None):
        video = tmp_path / "clip.mp4"
        video.write_bytes(b"silent clip")
        request = make_video_request(audio_track=track, output_dir=str(tmp_path))
        arts = VideoWorkingArtifacts(video_path=video)
        calls: dict = {}

        def fake_read(read_from, rate, seconds):
            calls["read"] = (read_from, rate, seconds)
            return np.full((2, round(seconds * rate)), 0.25, dtype=np.float32)

        def fake_mux(video_path, wav, output):
            calls["mux"] = (Path(video_path), _wav_audio(wav), Path(output))
            Path(output).write_bytes(b"clip with sound")

        with (
            patch("zvisiongenerator.workflows.video_stages.probe_video", return_value=probe or make_probe(frame_count=48)),
            patch("zvisiongenerator.workflows.video_stages.read_track", side_effect=read or fake_read),
            patch("zvisiongenerator.workflows.video_stages.mux_audio", side_effect=mux or fake_mux),
        ):
            outcome = audio_track_stage(request, arts)
        return outcome, arts, video, calls

    def test_the_audio_is_as_long_as_the_clip_and_starts_at_start_at(self, tmp_path):
        track = AudioTrack("t.wav", 1.0)

        outcome, _, video, calls = self._run(tmp_path, track)

        assert outcome is StageOutcome.success
        assert calls["read"] == (track, AUDIO_SAMPLE_RATE, 2.0)  # 48 frames at 24 fps
        assert calls["mux"][1].shape == (2, 2 * AUDIO_SAMPLE_RATE)
        assert video.read_bytes() == b"clip with sound"

    def test_the_video_is_muxed_from_the_clip_and_nothing_is_left_beside_it(self, tmp_path):
        _, _, video, calls = self._run(tmp_path, AudioTrack("t.wav", 0.0))

        assert calls["mux"][0] == video
        assert [p.name for p in tmp_path.iterdir()] == ["clip.mp4"]

    def test_an_unreadable_track_fails_with_the_message_and_leaves_the_clip_alone(self, tmp_path):
        outcome, arts, video, _ = self._run(tmp_path, AudioTrack("notes.txt", 0.0), read=MagicMock(side_effect=ValueError(TRACK_UNREADABLE)))

        assert outcome is StageOutcome.failed
        assert arts.failure_message == TRACK_UNREADABLE
        assert video.read_bytes() == b"silent clip"
        assert [p.name for p in tmp_path.iterdir()] == ["clip.mp4"]

    def test_a_failing_mux_fails_with_ffmpegs_message_and_leaves_the_clip_alone(self, tmp_path):
        with pytest.warns(UserWarning, match="Adding the audio track failed"):
            outcome, arts, video, _ = self._run(tmp_path, AudioTrack("t.wav", 0.0), mux=MagicMock(side_effect=RuntimeError("ffmpeg could not add the audio to the video: boom")))

        assert outcome is StageOutcome.failed
        assert "boom" in arts.failure_message
        assert video.read_bytes() == b"silent clip"
        assert [p.name for p in tmp_path.iterdir()] == ["clip.mp4"]

    def test_a_clip_whose_length_cannot_be_read_fails(self, tmp_path):
        with pytest.warns(UserWarning, match="length could not be read"):
            outcome, arts, _, calls = self._run(tmp_path, AudioTrack("t.wav", 0.0), probe=make_probe(frame_count=None))

        assert outcome is StageOutcome.failed
        assert "length could not be read" in arts.failure_message
        assert "read" not in calls

    def test_without_a_track_or_a_video_it_does_nothing(self, tmp_path):
        assert audio_track_stage(make_video_request(), VideoWorkingArtifacts(video_path=tmp_path / "gone.mp4")) is StageOutcome.success
        assert audio_track_stage(make_video_request(audio_track=AudioTrack("t.wav", 0.0)), VideoWorkingArtifacts()) is StageOutcome.success


class TestExtendTrackStages:
    """Verify an extension with a track writes its own segment WAV and the backend is asked for none."""

    def test_the_backend_writes_no_audio_and_the_join_includes_the_tracks_sound(self, tmp_path):
        req = _extend_req(_source(tmp_path, has_audio=False), audio_track=AudioTrack("song.mp3", 0.0), output_dir=str(tmp_path))
        arts = VideoWorkingArtifacts(filename="out.mp4", metadata={"extend_segment": ExtendSegment(tmp_path / "seg.mp4"), "extend_segment_dir": str(tmp_path)})
        backend = req.backend
        backend.extend_video.return_value = ExtendSegment(tmp_path / "seg.mp4")

        extend_video_stage(req, VideoWorkingArtifacts())
        with patch("zvisiongenerator.workflows.video_stages.splice_clips") as splice:
            join_clips_stage(req, arts)

        assert backend.extend_video.call_args.kwargs["audio_output"] is False
        assert splice.call_args.kwargs["include_audio"] is True

    def test_a_track_beats_no_audio_in_the_join(self, tmp_path):
        req = _extend_req(_source(tmp_path), audio_track=AudioTrack("song.mp3", 0.0), no_audio=True, output_dir=str(tmp_path))
        arts = VideoWorkingArtifacts(filename="out.mp4", metadata={"extend_segment": ExtendSegment(tmp_path / "seg.mp4"), "extend_segment_dir": str(tmp_path)})

        with patch("zvisiongenerator.workflows.video_stages.splice_clips") as splice:
            join_clips_stage(req, arts)

        assert splice.call_args.kwargs["include_audio"] is True

    def test_without_a_track_the_sound_stage_does_nothing(self, tmp_path):
        arts = VideoWorkingArtifacts()

        assert extend_audio_track_stage(_extend_req(output_dir=str(tmp_path)), arts) is StageOutcome.success
        assert arts.metadata == {}

    def test_writes_the_segment_wav_from_the_window_and_hands_it_to_the_join(self, tmp_path):
        segment_dir = tmp_path / "ziv-extend-abc"
        segment_dir.mkdir()
        segment = ExtendSegment(segment_dir / "segment.mp4")
        arts = VideoWorkingArtifacts(metadata={"extend_segment": segment, "extend_segment_dir": str(segment_dir)})
        source = _source(tmp_path, has_audio=False)
        track = AudioTrack("song.mp3", 1.0)
        req = _extend_req(source, 16, audio_track=track, output_dir=str(tmp_path))
        audio = np.stack([np.linspace(-0.5, 0.5, 12000 + 32000), np.zeros(12000 + 32000)]).astype(np.float32)

        with patch("zvisiongenerator.workflows.video_stages.extension_audio", return_value=(audio, 12000)) as cut:
            assert extend_audio_track_stage(req, arts) is StageOutcome.success

        assert cut.call_args.args == (source, track)
        assert cut.call_args.kwargs == {"carry_frames": 25, "extend_frames": 16}  # the window holds 25 carried frames before the new 16
        joined = arts.metadata["extend_segment"]
        assert joined.video_path == segment.video_path
        assert joined.audio_path == segment_dir / "segment.wav"
        assert joined.lead_samples == 12000
        assert arts.metadata["extend_segment_dir"] == str(segment_dir)
        assert np.allclose(_wav_audio(joined.audio_path), audio, atol=1e-4)

    def test_an_unreadable_track_fails_with_the_message_and_keeps_the_segment(self, tmp_path):
        segment = ExtendSegment(tmp_path / "segment.mp4")
        arts = VideoWorkingArtifacts(metadata={"extend_segment": segment, "extend_segment_dir": str(tmp_path)})
        req = _extend_req(_source(tmp_path), 16, audio_track=AudioTrack("notes.txt", 0.0), output_dir=str(tmp_path))

        with patch("zvisiongenerator.workflows.video_stages.extension_audio", side_effect=ValueError(TRACK_UNREADABLE)):
            outcome = extend_audio_track_stage(req, arts)

        assert outcome is StageOutcome.failed
        assert arts.failure_message == TRACK_UNREADABLE
        assert arts.metadata["extend_segment"] is segment
        assert not (tmp_path / "segment.wav").exists()

    def test_the_join_gets_the_segment_with_the_wav_the_stage_wrote(self, tmp_path):
        segment_dir = tmp_path / "ziv-extend-abc"
        segment_dir.mkdir()
        arts = VideoWorkingArtifacts(filename="joined.mp4", metadata={"extend_segment": ExtendSegment(segment_dir / "segment.mp4"), "extend_segment_dir": str(segment_dir)})
        req = _extend_req(_source(tmp_path, has_audio=False), 16, audio_track=AudioTrack("song.mp3", 1.0), output_dir=str(tmp_path))
        seen: dict = {}

        def splice(source, segment, output, *, extend_frames, include_audio):
            seen.update(segment=segment, wav=_wav_audio(segment.audio_path), output=output, extend_frames=extend_frames, include_audio=include_audio)
            return output

        with (
            patch("zvisiongenerator.workflows.video_stages.extension_audio", return_value=(np.full((2, 4800), 0.5, dtype=np.float32), 1200)),
            patch("zvisiongenerator.workflows.video_stages.splice_clips", side_effect=splice),
        ):
            assert extend_audio_track_stage(req, arts) is StageOutcome.success
            assert join_clips_stage(req, arts) is StageOutcome.success

        assert seen["segment"].lead_samples == 1200
        assert seen["wav"].shape == (2, 4800)
        assert (seen["output"], seen["extend_frames"], seen["include_audio"]) == (tmp_path / "joined.mp4", 16, True)
        assert not segment_dir.exists()
