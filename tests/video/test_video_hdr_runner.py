"""Tests for making an HDR copy of a video file: the event flow, both looks, cancelling and cleanup.

ffmpeg, the frame reader and the maths are replaced; nothing here decodes or encodes video.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from tests._factories import make_extend_source, make_probe

from zvisiongenerator import video_file_upscale_runner as shell
from zvisiongenerator import video_hdr_runner as runner
from zvisiongenerator.core.types import StageOutcome
from zvisiongenerator.core.video_types import VideoHdrRequest
from zvisiongenerator.processing import hdr, hdr_vivid
from zvisiongenerator.utils.interactive import SkipSignal
from zvisiongenerator.utils.upscale import WORK_DIR_PREFIX
from zvisiongenerator.video_hdr_runner import run_video_hdr

_FINISHED = "finished.mp4"
_RECORDED_CONFIG = {
    "schema": "zvisiongenerator.config.v1",
    "workflow": "txt2vid",
    "prompt": "A knight rides in.",
    "model": "ltx-8",
    "seed": 7,
    "steps": 8,
    "frame_count": 7,
    "generation": {"time": 12.0},
}
_HEIGHT, _WIDTH = 2, 4


@pytest.fixture
def fakes(monkeypatch):
    """Replace ffmpeg, the frame reader, the encoder's writer and the maths; record what each saw."""
    state = SimpleNamespace(ffmpeg=[], decodes=[], encodes=[], batches=[], fields=[], smoothed=[], quit_after_batch=None, skip=None, encoder_error=None, reader_closed=0, source_frames=7)

    def run_ffmpeg(command, message="ffmpeg failed"):
        state.ffmpeg.append(command)
        Path(command[-1]).write_bytes(b"media")

    def stream_frames(path, **kwargs):
        state.decodes.append((path, kwargs))
        try:
            for i in range(state.source_frames):
                yield np.full((_HEIGHT, _WIDTH, 3), i, dtype=np.uint8)
        finally:
            state.reader_closed += 1

    def write_raw_frames(chunks, command, *, description):
        state.encodes.append((command, description))
        for chunk in chunks:
            state.batches.append(chunk)
        if state.encoder_error:
            raise RuntimeError(state.encoder_error)
        Path(command[-1]).write_bytes(b"video")

    def hlg_yuv(frames, look, *, field_half=None):
        state.fields.append(None if field_half is None else tuple(field_half.shape))
        if state.quit_after_batch is not None and len(state.fields) >= state.quit_after_batch:
            state.skip.queue_action("quit")
        return bytes(frames.shape[0])

    def vivid_field(frames):
        count = frames.shape[0]
        return torch.zeros(count, 2, 1, 2).half(), torch.zeros(count, 3, 1, 2, dtype=torch.uint8)

    monkeypatch.setattr(shell, "run_ffmpeg", run_ffmpeg)
    monkeypatch.setattr(runner, "stream_frames", stream_frames)
    monkeypatch.setattr(runner, "write_raw_frames", write_raw_frames)
    monkeypatch.setattr(hdr, "hlg_yuv", hlg_yuv)
    monkeypatch.setattr(hdr, "vivid_field", vivid_field)

    def smooth_over_time(field, codes, *, device):
        state.smoothed.append((field.shape[0], codes.shape[0], field.device.type, device))
        return field

    monkeypatch.setattr(hdr_vivid, "smooth_over_time", smooth_over_time)
    return state


def _request(tmp_path, *, look="natural", frame_count=7, has_audio=True, recorded_config=_RECORDED_CONFIG, **source_overrides) -> VideoHdrRequest:
    source = make_extend_source(
        path=tmp_path / "clip.mp4",
        width=_WIDTH,
        height=_HEIGHT,
        fps_text="24/1",
        frame_count=frame_count,
        has_audio=has_audio,
        video_start=0.021333,
        probe=make_probe(has_audio=has_audio, audio_codec="aac" if has_audio else None),
        **source_overrides,
    )
    return VideoHdrRequest(source=source, recorded_config=recorded_config, output_dir=str(tmp_path), look=look)


def _run(tmp_path, fakes, *, skip=None, request=None, **request_args):
    events: list[dict[str, Any]] = []
    fakes.skip = skip
    outcome = run_video_hdr(request or _request(tmp_path, **request_args), device="cpu", progress_callback=events.append, skip_signal=skip)
    return outcome, events


def _types(events):
    return [event["type"] for event in events]


def _embedded(fakes) -> dict[str, Any]:
    command = next(command for command in fakes.ffmpeg if command[-1].endswith(_FINISHED))
    key = "zvisiongenerator.config="
    return json.loads(next(part for part in command if part.startswith(key))[len(key) :])


def _leftovers(tmp_path) -> list[str]:
    return sorted(path.name for path in tmp_path.iterdir() if path.name != "clip.mp4")


class TestSuccess:
    def test_the_events_run_in_order_and_the_copy_sits_beside_the_source(self, tmp_path, fakes):
        outcome, events = _run(tmp_path, fakes)

        assert outcome is StageOutcome.success
        assert [t for t in _types(events) if t != "step_progress"] == [
            "batch_started",
            "prompt_started",
            "generation_started",
            "workflow_started",
            "workflow_stage_started",
            "workflow_stage_completed",
            "workflow_finished",
            "generation_finished",
            "batch_completed",
        ]
        assert all(event["mode"] == "video" for event in events)
        started = next(event for event in events if event["type"] == "workflow_started")
        assert (started["stage_names"], started["total_stages"]) == (["hdr"], 1)
        finished = next(event for event in events if event["type"] == "generation_finished")
        assert finished["status"] == "success"
        assert Path(finished["output_path"]) == tmp_path / "clip_hdr.mp4"
        assert finished["filename"] == "clip_hdr.mp4"
        assert _leftovers(tmp_path) == ["clip_hdr.mp4"]

    def test_the_encoder_gets_the_displayed_size_and_the_frame_rate_of_the_source(self, tmp_path, fakes):
        _run(tmp_path, fakes)

        ((command, description),) = fakes.encodes
        assert command[command.index("-s") + 1] == f"{_WIDTH}x{_HEIGHT}"
        assert command[command.index("-r") + 1] == "24/1"
        assert "hvc1" in command
        assert description == "the HDR video"
        assert command[-1].endswith("video.mp4")

    def test_natural_reads_the_clip_once_and_reports_one_unit_per_frame_without_a_time_left(self, tmp_path, fakes):
        _outcome, events = _run(tmp_path, fakes)

        steps = [event for event in events if event["type"] == "step_progress"]
        assert len(fakes.decodes) == 1
        assert [(event["current_step"], event["total_steps"]) for event in steps][0] == (0, 7)
        assert steps[-1]["current_step"] == 7
        assert {event["phase"] for event in steps} == {"video_hdr"}
        assert all(event.get("eta_secs") is None for event in steps)
        assert all(event["workflow_stage_name"] == "hdr" for event in steps)
        assert fakes.fields == [None]

    def test_vivid_reads_the_clip_twice_and_counts_both_passes(self, tmp_path, fakes):
        _outcome, events = _run(tmp_path, fakes, look="vivid")

        steps = [event for event in events if event["type"] == "step_progress"]
        assert len(fakes.decodes) == 2
        assert steps[0]["total_steps"] == 14
        assert steps[-1]["current_step"] == 14
        assert [step["current_step"] for step in steps] == sorted(step["current_step"] for step in steps)
        assert fakes.fields == [(7, 2, 1, 2)]
        assert fakes.reader_closed == 2

    def test_vivid_hands_the_whole_clip_to_the_smoothing_with_the_device_that_filters_it(self, tmp_path, fakes):
        _run(tmp_path, fakes, look="vivid")

        assert fakes.smoothed == [(7, 7, "cpu", "cpu")]

    def test_vivid_keeps_every_frame_when_the_clip_holds_more_than_its_probe_said(self, tmp_path, fakes):
        _outcome, _events = _run(tmp_path, fakes, look="vivid", frame_count=3)

        assert fakes.smoothed == [(7, 7, "cpu", "cpu")]
        assert fakes.fields == [(7, 2, 1, 2)]

    def test_a_decode_hands_every_clip_to_ffmpegs_own_matrix_rule(self, tmp_path, fakes):
        _run(tmp_path, fakes, color_space=None)

        ((_path, kwargs),) = fakes.decodes
        assert kwargs == {"width": _WIDTH, "height": _HEIGHT}

    def test_the_frames_are_converted_in_chunks_of_about_twelve_720p_frames(self, tmp_path, fakes, monkeypatch):
        monkeypatch.setattr(runner, "_CHUNK_PIXELS", 3 * _WIDTH * _HEIGHT)
        fakes.source_frames = 7
        seen: list[int] = []
        original = hdr.hlg_yuv

        def record(frames, look, *, field_half=None):
            seen.append(frames.shape[0])
            return original(frames, look, field_half=field_half)

        monkeypatch.setattr(hdr, "hlg_yuv", record)

        _run(tmp_path, fakes)

        assert seen == [3, 3, 1]
        assert len(fakes.batches) == 3

    def test_the_copy_embeds_the_sources_settings_the_look_and_the_file_it_was_made_from(self, tmp_path, fakes):
        _run(tmp_path, fakes, look="vivid")

        embedded = _embedded(fakes)
        assert embedded["prompt"] == "A knight rides in."
        assert embedded["generation"]["hdr"] == {"look": "vivid"}
        assert embedded["generation"]["time"] is not None
        assert embedded["copied_from"].endswith("clip.mp4")

    def test_the_finishing_step_carries_the_sound(self, tmp_path, fakes):
        _run(tmp_path, fakes)

        assert any(command[-1].endswith("audio.m4a") for command in fakes.ffmpeg)

    def test_a_clip_without_sound_has_none_in_the_copy(self, tmp_path, fakes):
        _run(tmp_path, fakes, has_audio=False)

        assert not any(command[-1].endswith("audio.m4a") for command in fakes.ffmpeg)

    def test_a_repeat_gets_a_numbered_name(self, tmp_path, fakes):
        (tmp_path / "clip_hdr.mp4").write_bytes(b"first")

        _outcome, events = _run(tmp_path, fakes)

        finished = next(event for event in events if event["type"] == "generation_finished")
        assert finished["filename"] == "clip_hdr_2.mp4"
        assert (tmp_path / "clip_hdr.mp4").read_bytes() == b"first"


class TestCancelAndFailure:
    def test_a_quit_before_the_start_does_no_work(self, tmp_path, fakes):
        skip = SkipSignal()
        skip.queue_action("quit")

        outcome, events = _run(tmp_path, fakes, skip=skip)

        assert outcome is StageOutcome.skipped
        assert _types(events)[-1] == "batch_cancelled"
        assert fakes.decodes == []
        assert _leftovers(tmp_path) == []

    @pytest.mark.parametrize("look", ["natural", "vivid"])
    def test_a_quit_between_chunks_leaves_no_file_and_no_work_folder(self, tmp_path, fakes, monkeypatch, look):
        monkeypatch.setattr(runner, "_CHUNK_PIXELS", 2 * _WIDTH * _HEIGHT)
        fakes.quit_after_batch = 2
        skip = SkipSignal()

        outcome, events = _run(tmp_path, fakes, skip=skip, look=look)

        assert outcome is StageOutcome.skipped
        assert _types(events)[-2:] == ["generation_finished", "batch_cancelled"]
        finished = next(event for event in events if event["type"] == "generation_finished")
        assert (finished["status"], finished.get("output_path")) == ("skipped", None)
        assert _leftovers(tmp_path) == []
        assert fakes.reader_closed >= 1

    def test_an_encoder_failure_fails_the_batch_with_ffmpegs_reason_and_leaves_nothing(self, tmp_path, fakes):
        fakes.encoder_error = "ffmpeg could not encode the HDR video: libx265 is missing"

        outcome, events = _run(tmp_path, fakes)

        assert outcome is StageOutcome.failed
        failed = events[-1]
        assert failed["type"] == "batch_failed"
        assert "libx265 is missing" in failed["message"]
        assert _leftovers(tmp_path) == []
        assert not any(name.startswith(WORK_DIR_PREFIX) for name in _leftovers(tmp_path))

    def test_a_failure_without_a_message_says_the_conversion_failed(self, tmp_path, fakes):
        fakes.encoder_error = " "

        _outcome, events = _run(tmp_path, fakes)

        failed = next(event for event in events if event["type"] == "generation_finished")
        assert failed["status"] == "failed"
        assert failed["message"]
