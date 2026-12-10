"""Tests for the H3 Extend check script: its verdicts, its report and, with MLX, its macOS decode, on tiny arrays."""

from __future__ import annotations

import io
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import h3_extend_check as check
from zvisiongenerator.utils.h3_tail import H3Tail

SOURCE = SimpleNamespace(path=Path("clip.mp4"), width=16, height=16)


def _moving_frames(count: int = 22) -> np.ndarray:
    """Return frames whose picture changes every frame, so a shift of the frames can be seen."""
    return np.stack([np.full((16, 16, 3), 10 * index, dtype=np.uint8) for index in range(count)])


def _run(monkeypatch, capsys, *, tail: H3Tail | None, file_frames: np.ndarray, decoded: np.ndarray) -> tuple[int, str]:
    monkeypatch.setattr(check, "load_extend_source", lambda clip: SOURCE)
    monkeypatch.setattr(check, "usable_h3_tail", lambda source, upscale=False: tail)
    monkeypatch.setattr(check, "decode_alone", lambda latents: decoded)
    monkeypatch.setattr(check, "stream_frames", lambda path, width, height: iter(file_frames))
    code = check.check_data("clip.mp4")
    return code, capsys.readouterr().out


def _tail(curves: np.ndarray | None = None) -> H3Tail:
    return H3Tail(full=np.zeros((24, 7, 1, 1), np.float16), curves=curves)


class TestWhichFix:
    def test_no_data_measures_a_colour_match(self):
        assert "colour match" in check.which_fix(None)

    def test_data_with_and_without_a_curve_differ(self):
        with_curve = check.which_fix(_tail(np.zeros((3, 256), np.uint8)))
        assert "saved colour curve" in with_curve
        assert "no colour curve" in check.which_fix(_tail())


class TestPasses:
    def test_zero_offset_lowest_and_colour_close_passes(self):
        assert check.passes([0.1, -0.2, 0.0], {-4: 9.0, -1: 5.0, 0: 1.0, 1: 5.0, 4: 9.0})

    def test_the_encode_bias_of_the_clip_itself_passes(self):
        assert check.passes([0.39, -0.4, 0.0], {-4: 9.0, -1: 5.0, 0: 1.0, 1: 5.0, 4: 9.0})

    def test_colour_off_by_more_than_the_limit_fails(self):
        assert not check.passes([0.1, -1.2, 0.0], {-4: 9.0, -1: 5.0, 0: 1.0, 1: 5.0, 4: 9.0})

    def test_a_neighbouring_offset_as_low_as_zero_fails(self):
        assert not check.passes([0.0, 0.0, 0.0], {-4: 9.0, -1: 1.0, 0: 1.0, 1: 5.0, 4: 9.0})


class TestCompare:
    def test_identical_frames_have_no_signed_difference_and_zero_offset_lowest(self):
        frames = _moving_frames()
        signed, absolute = check.compare(frames, frames)
        assert signed == [0.0, 0.0, 0.0]
        assert absolute[0] == 0.0 and all(absolute[k] > 0 for k in (-4, -1, 1, 4))

    def test_signed_difference_is_file_minus_decoded_per_channel(self):
        frames = _moving_frames()
        signed, _ = check.compare(frames + 2, frames)
        assert signed == [2.0, 2.0, 2.0]


class TestCheckData:
    def test_a_clip_without_data_takes_the_colour_match_and_is_not_an_error(self, monkeypatch, capsys):
        code, out = _run(monkeypatch, capsys, tail=None, file_frames=_moving_frames(), decoded=_moving_frames())
        assert code == 0
        assert any(line.startswith("NO DATA:") and "colour match" in line for line in out.splitlines())
        assert "PASS" not in out and "FAIL" not in out

    def test_data_that_matches_the_picture_passes(self, monkeypatch, capsys):
        code, out = _run(monkeypatch, capsys, tail=_tail(), file_frames=_moving_frames(), decoded=_moving_frames())
        assert code == 0
        assert out.count("PASS") == 1 and "almost no movement" not in out

    def test_data_shifted_by_a_frame_fails(self, monkeypatch, capsys):
        code, out = _run(monkeypatch, capsys, tail=_tail(), file_frames=_moving_frames(), decoded=np.roll(_moving_frames(), 1, axis=0))
        assert code == 1
        assert "FAIL" in out and "almost no movement" in out

    def test_the_saved_colour_curve_is_applied_to_the_decoded_frames_before_comparing(self, monkeypatch, capsys):
        file_frames = _moving_frames()
        decoded = file_frames + 6  # the decode is brighter than the file by what the curve takes away
        curves = np.stack([np.clip(np.arange(256) - 6, 0, 255).astype(np.uint8)] * 3)
        code, out = _run(monkeypatch, capsys, tail=_tail(curves), file_frames=file_frames, decoded=decoded)
        assert code == 0 and "PASS" in out
        code, out = _run(monkeypatch, capsys, tail=_tail(), file_frames=file_frames, decoded=decoded)
        assert code == 1 and "FAIL" in out

    def test_the_fix_is_reported_for_an_extend_with_and_without_upscale(self, monkeypatch, capsys):
        _, out = _run(monkeypatch, capsys, tail=None, file_frames=_moving_frames(), decoded=_moving_frames())
        assert "without Upscale" in out and "with Upscale" in out

    def test_a_clip_name_the_console_cannot_show_does_not_stop_the_report(self, monkeypatch):
        console = io.TextIOWrapper(io.BytesIO(), encoding="cp1252", errors="strict")
        monkeypatch.setattr(sys, "stdout", console)
        monkeypatch.setattr(check, "load_extend_source", lambda clip: (_ for _ in ()).throw(ValueError("not an H3 clip")))
        assert check.main(["data", "\u30af\u30ea\u30c3\u30d7.mp4"]) == 2

    def test_a_clip_that_cannot_be_extended_is_reported(self, monkeypatch, capsys):
        def refuse(clip):
            raise ValueError("not an H3 clip")

        monkeypatch.setattr(check, "load_extend_source", refuse)
        assert check.check_data("clip.mp4") == 2
        assert "not an H3 clip" in capsys.readouterr().out


def test_the_macos_decode_denormalises_the_latents_and_returns_8_bit_frames(monkeypatch):
    pytest.importorskip("mlx.core")
    from minimax_h3_mlx import load
    from minimax_h3_mlx.video_vae import VideoVAE, VideoVAEConfig

    config = VideoVAEConfig(
        block_out_channels=(8,) * 6,
        norm_num_groups=4,
        decoder_num_layers=1,
        decoder_num_attention_heads=2,
        decoder_attention_head_dim=8,
        latents_mean=(1.0,) * 24,
        latents_std=(2.0,) * 24,
    )
    vae, seen = VideoVAE(config), {}

    def decode(latents):
        seen["latents"] = np.array(latents)
        return VideoVAE.decode(vae, latents)

    monkeypatch.setattr(vae, "decode", decode, raising=False)
    monkeypatch.setattr(check, "_ON_MAC", True)
    monkeypatch.setattr(check, "_vae_dir", lambda: Path("video_vae"))
    monkeypatch.setattr(load, "read_video_vae_config", lambda folder: config)
    monkeypatch.setattr(load, "load_video_vae", lambda folder: vae)
    frames = check.decode_alone(np.full((24, 7, 2, 2), 3, np.float16))
    assert seen["latents"].shape == (1, 24, 7, 2, 2) and np.all(seen["latents"] == 7.0)
    assert frames.shape == (22, 32, 32, 3) and frames.dtype == np.uint8
