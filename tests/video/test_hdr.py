"""Tests for converting chunks of frames into HLG bytes, on tiny CPU tensors; the glue between the curve, the look and the packing."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from zvisiongenerator.processing.hdr import hlg_yuv, vivid_field
from zvisiongenerator.processing.hdr_antiband import pack_yuv420p10
from zvisiongenerator.processing.hdr_curve import display_nits, hlg_signal
from zvisiongenerator.processing.hdr_vivid import smooth_over_time

_HEIGHT, _WIDTH = 32, 48


def _frames(count: int = 2, *, level: int | None = None) -> torch.Tensor:
    if level is not None:
        return torch.full((count, _HEIGHT, _WIDTH, 3), level, dtype=torch.uint8)
    return torch.randint(0, 256, (count, _HEIGHT, _WIDTH, 3), dtype=torch.uint8, generator=torch.Generator().manual_seed(5))


def _frame_bytes() -> int:
    return (_HEIGHT * _WIDTH + 2 * (_HEIGHT // 2) * (_WIDTH // 2)) * 2


def test_natural_gives_whole_planar_10_bit_frames():
    assert len(hlg_yuv(_frames(3), "natural")) == 3 * _frame_bytes()


def test_natural_leaves_shadows_and_midtones_bit_identical_to_the_plain_curve():
    frames = _frames(2, level=120)
    codes = frames.permute(0, 3, 1, 2).float() / 255.0
    plain = pack_yuv420p10(hlg_signal(display_nits(codes)), torch.zeros(2, 1, _HEIGHT, _WIDTH))

    assert hlg_yuv(frames, "natural") == plain


def test_natural_dithers_bright_frames_by_at_most_one_step():
    frames = _frames(1, level=240)
    codes = frames.permute(0, 3, 1, 2).float() / 255.0
    plain = np.frombuffer(pack_yuv420p10(hlg_signal(display_nits(codes)), torch.zeros(1, 1, _HEIGHT, _WIDTH)), "<u2").astype(np.int32)

    converted = np.frombuffer(hlg_yuv(frames, "natural"), "<u2").astype(np.int32)

    difference = np.abs(converted - plain)
    assert 0 < int(difference.max()) <= 2


def test_vivid_field_keeps_half_resolution_fp16_fields_and_8_bit_codes():
    field, codes = vivid_field(_frames(3))

    assert (tuple(field.shape), field.dtype) == ((3, 2, _HEIGHT // 2, _WIDTH // 2), torch.float16)
    assert (tuple(codes.shape), codes.dtype) == ((3, 3, _HEIGHT // 2, _WIDTH // 2), torch.uint8)


def test_the_codes_vivid_keeps_are_the_two_by_two_averages_of_the_frames():
    frames = _frames(1)

    _field, codes = vivid_field(frames)

    expected = frames.permute(0, 3, 1, 2).float().unflatten(2, (_HEIGHT // 2, 2)).unflatten(4, (_WIDTH // 2, 2)).mean((3, 5)).round()
    assert codes.float() == pytest.approx(expected.numpy(), abs=0)


def test_vivid_converts_with_the_smoothed_field_of_its_frames():
    frames = _frames(2)
    field, codes = vivid_field(frames)

    data = hlg_yuv(frames, "vivid", field_half=smooth_over_time(field, codes))

    assert len(data) == 2 * _frame_bytes()


def test_vivid_with_a_zero_field_is_naturals_picture_within_a_step():
    frames = _frames(1, level=200)
    field = torch.zeros(1, 2, _HEIGHT // 2, _WIDTH // 2).half()

    vivid = np.frombuffer(hlg_yuv(frames, "vivid", field_half=field), "<u2").astype(np.int32)
    natural = np.frombuffer(hlg_yuv(frames, "natural"), "<u2").astype(np.int32)

    assert int(np.abs(vivid - natural).max()) <= 3


def test_vivid_needs_the_field_of_its_frames():
    with pytest.raises(ValueError, match="field"):
        hlg_yuv(_frames(1), "vivid")


def test_an_unknown_look_is_refused():
    with pytest.raises(ValueError, match="strong"):
        hlg_yuv(_frames(1), "strong")
