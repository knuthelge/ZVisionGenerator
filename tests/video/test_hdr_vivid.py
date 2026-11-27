"""Tests for the Vivid HDR look on tiny CPU tensors: the colour field, the skin weight, the time smoothing and the signal."""

from __future__ import annotations

import pytest
import torch

from zvisiongenerator.processing.hdr_curve import display_nits, hlg_signal
from zvisiongenerator.processing.hdr_vivid import colour_field, smooth_over_time, vivid_signal

_SIZE = 40


def _patch(rgb: tuple[float, float, float]) -> torch.Tensor:
    """Return a ``(1, 3, 40, 40)`` picture of one colour."""
    return torch.tensor(rgb).view(1, 3, 1, 1).expand(1, 3, _SIZE, _SIZE).contiguous()


def _centre(x: torch.Tensor) -> list[float]:
    return x[0, :, _SIZE // 2, _SIZE // 2].tolist()


@pytest.mark.parametrize("grey", [0.25, 0.5, 0.75, 0.9, 1.0])
def test_a_grey_picture_gets_naturals_signal_within_the_soft_limiter(grey):
    codes = _patch((grey, grey, grey))

    field = colour_field(codes)

    assert float(field[:, 0].abs().max()) == 0.0
    assert vivid_signal(codes, field) == pytest.approx(hlg_signal(display_nits(codes)).numpy(), abs=1e-3)


def test_a_saturated_bright_colour_that_is_not_skin_gets_more_light_than_natural():
    codes = _patch((0.1, 0.9, 0.2))

    field = colour_field(codes)

    boost, skin = _centre(field)[:2]
    assert boost > 0.0
    assert skin == 0.0
    assert max(_centre(vivid_signal(codes, field))) > max(_centre(hlg_signal(display_nits(codes))))


def test_skin_keeps_naturals_gain():
    codes = _patch((0.85, 0.6, 0.5))

    field = colour_field(codes)

    assert _centre(field)[1] > 0.95
    assert _centre(vivid_signal(codes, field)) == pytest.approx(_centre(hlg_signal(display_nits(codes))), abs=0.005)


def test_a_full_skin_weight_gives_naturals_signal_whatever_the_boost():
    codes = _patch((0.95, 0.3, 0.1))
    boosted = torch.cat([torch.full((1, 1, _SIZE, _SIZE), 3.0), torch.ones(1, 1, _SIZE, _SIZE)], dim=1)

    assert vivid_signal(codes, boosted) == pytest.approx(hlg_signal(display_nits(codes)).numpy(), abs=1e-3)


def test_the_boost_keeps_the_order_of_the_channels():
    codes = _patch((0.95, 0.3, 0.1))

    red, green, blue = _centre(vivid_signal(codes, colour_field(codes)))

    assert red > green > blue


def test_the_field_has_a_boost_and_a_skin_weight_per_pixel():
    field = colour_field(torch.rand(2, 3, _SIZE, _SIZE))

    assert tuple(field.shape) == (2, 2, _SIZE, _SIZE)
    assert float(field[:, 1].min()) >= 0.0
    assert float(field[:, 1].max()) <= 1.0


def _stack(values: list[float], *, codes: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
    """Return a field stack (one value per frame, two channels) and the source codes (one grey level per frame), both ``6 x 6`` pixels."""
    field = torch.stack([torch.full((2, 6, 6), value) for value in values]).half()
    source = torch.stack([torch.full((3, 6, 6), level) for level in codes]).to(torch.uint8)
    return field, source


def test_a_static_clip_keeps_its_field():
    field, source = _stack([1.5] * 30, codes=[100] * 30)

    assert torch.equal(smooth_over_time(field, source), field)


def test_a_cut_gets_no_weight_from_the_other_side():
    field, source = _stack([1.0] * 15 + [3.0] * 15, codes=[40] * 15 + [200] * 15)

    smoothed = smooth_over_time(field, source)

    assert smoothed[:, 0, 0, 0].tolist() == [1.0] * 15 + [3.0] * 15


def test_a_flicker_of_the_field_over_a_static_picture_is_averaged_out():
    field, source = _stack([1.0, 2.0] * 15, codes=[100] * 30)

    smoothed = smooth_over_time(field, source)

    middle = smoothed[10:20, 0, 0, 0].float()
    assert float(middle.max() - middle.min()) < 0.2
    assert float(middle.mean()) == pytest.approx(1.5, abs=0.1)


def test_frames_outside_the_clip_weigh_nothing():
    field, source = _stack([2.0], codes=[100])

    assert torch.equal(smooth_over_time(field, source), field)
    assert smooth_over_time(field, source).dtype == torch.float16


def test_every_channel_shares_one_set_of_weights():
    field = torch.stack([torch.stack([torch.full((6, 6), 1.0 + i % 2), torch.full((6, 6), 0.5 + 0.5 * (i % 2))]) for i in range(20)]).half()
    source = torch.full((20, 3, 6, 6), 100, dtype=torch.uint8)

    smoothed = smooth_over_time(field, source)

    assert smoothed[:, 1].float() == pytest.approx(((smoothed[:, 0].float() - 1.0) * 0.5 + 0.5).numpy(), abs=2e-3)


def test_a_frame_is_smoothed_by_the_twelve_frames_on_either_side_whatever_block_it_falls_in():
    generator = torch.Generator().manual_seed(3)
    field = torch.rand(52, 2, 6, 6, generator=generator).half()
    source = (100 + torch.randint(0, 6, (52, 3, 6, 6), generator=generator)).to(torch.uint8)

    smoothed = smooth_over_time(field, source, device="cpu")

    for frame in (12, 15, 16, 17, 31, 32, 39):
        window = slice(frame - 12, frame + 13)
        assert torch.equal(smooth_over_time(field[window], source[window])[12], smoothed[frame])
