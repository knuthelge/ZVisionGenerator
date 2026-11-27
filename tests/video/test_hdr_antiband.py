"""Tests for the HDR anti-banding and the 10-bit packing; CPU tensors only."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from zvisiongenerator.processing.hdr_antiband import bright_mask, deband, gaussian_blur, pack_yuv420p10


def _staircase(low: int, steps: int, step_width: int = 8, rows: int = 64) -> torch.Tensor:
    """Return a grey ramp of 8-bit codes ``low .. low + steps - 1``, each *step_width* pixels wide, as ``(1, 3, rows, steps * step_width)``."""
    codes = (torch.arange(low, low + steps).repeat_interleave(step_width).float() / 255.0).view(1, 1, 1, -1)
    return codes.expand(1, 3, rows, -1).contiguous()


def _frame(width: int, height: int) -> torch.Tensor:
    return torch.rand(1, 3, height, width, generator=torch.Generator().manual_seed(3))


def test_the_mask_is_off_below_the_knee_on_above_it_and_smooth_between():
    codes = torch.tensor([0.0, 0.54, 0.625, 0.70, 1.0]).view(1, 1, 5, 1).expand(1, 3, 5, 1)

    mask = bright_mask(codes)[0, 0, :, 0]

    assert mask.tolist() == pytest.approx([0.0, 0.0, 0.5, 1.0, 1.0], abs=1e-6)


def test_the_mask_follows_the_brightest_channel():
    codes = torch.tensor([0.2, 0.9, 0.1]).view(1, 3, 1, 1)

    assert float(bright_mask(codes)) == 1.0


def test_pixels_whose_brightest_channel_is_under_the_knee_come_back_unchanged():
    codes = _frame(64, 48) * 0.54

    out = deband(codes, bright_mask(codes))

    assert torch.equal(out, codes)


def test_a_bright_staircase_becomes_a_smoother_ramp():
    codes = _staircase(205, 24)

    out = deband(codes, bright_mask(codes))

    row_before, row_after = codes[0, 0, 0], out[0, 0, 0]
    assert float((row_after[1:] - row_after[:-1]).abs().max()) < float((row_before[1:] - row_before[:-1]).abs().max())
    assert float((out - codes).abs().max()) <= 6.0 / 255.0


def test_an_edge_taller_than_six_codes_stays_where_it_is():
    codes = torch.cat([torch.full((1, 3, 64, 40), 0.75), torch.full((1, 3, 64, 40), 0.95)], dim=3)

    out = deband(codes, bright_mask(codes))

    assert torch.equal(out[..., 39:41], codes[..., 39:41])


def test_the_blur_keeps_a_flat_picture_flat():
    flat = torch.full((1, 3, 40, 60), 0.4)

    assert gaussian_blur(flat, 24.0) == pytest.approx(flat.numpy(), abs=1e-5)
    assert gaussian_blur(flat, 2.0) == pytest.approx(flat.numpy(), abs=1e-5)


def _planes(data: bytes, width: int, height: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values = np.frombuffer(data, dtype="<u2").astype(np.int32)
    luma = width * height
    chroma = luma // 4
    return values[:luma], values[luma : luma + chroma], values[luma + chroma :]


def test_packing_without_dither_gives_the_plain_limited_range_values():
    signal = torch.full((2, 3, 4, 6), 0.5)
    mask = torch.zeros(2, 1, 4, 6)

    data = pack_yuv420p10(signal, mask)

    assert len(data) == 2 * (4 * 6 + 2 * 2 * 3) * 2
    first = data[: len(data) // 2]
    y, cb, cr = _planes(first, 6, 4)
    assert set(y.tolist()) == {round(0.5 * 876 + 64)}
    assert set(cb.tolist()) == set(cr.tolist()) == {512}
    assert data[: len(data) // 2] == data[len(data) // 2 :]


def test_dither_moves_a_value_by_at_most_one_step_and_only_under_the_mask():
    signal = torch.full((1, 3, 32, 32), 0.5)

    plain = pack_yuv420p10(signal, torch.zeros(1, 1, 32, 32))
    dithered = pack_yuv420p10(signal, torch.ones(1, 1, 32, 32))

    assert dithered != plain
    difference = np.abs(np.frombuffer(dithered, "<u2").astype(np.int32) - np.frombuffer(plain, "<u2").astype(np.int32))
    assert int(difference.max()) <= 1
    half = torch.zeros(1, 1, 32, 32)
    half[..., :16] = 1.0
    partial = np.abs(np.frombuffer(pack_yuv420p10(signal, half), "<u2").astype(np.int32) - np.frombuffer(plain, "<u2").astype(np.int32))
    y_difference = partial[: 32 * 32].reshape(32, 32)
    assert int(y_difference[:, 16:].max()) == 0
    assert int(y_difference[:, :16].max()) == 1
