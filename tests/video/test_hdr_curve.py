"""Tests for the Natural HDR curve: the nits it gives grey, the colour ratios it keeps and the HLG signal it encodes; CPU tensors only."""

from __future__ import annotations

import pytest
import torch

from zvisiongenerator.processing.hdr_curve import MULT, display_nits, hlg_eotf, hlg_oetf, hlg_scene_light, hlg_signal, mult_for_peak, sdr_codes, to_bt709, to_bt2020

_CODES = (0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95, 1.0)
# The reference curve's nits for each code (BT.2446-1 Method B style, knee 0.70, peak 1000).
_NITS = (4, 11, 22, 38, 61, 191, 466, 805, 926)


def _grey(code: float) -> torch.Tensor:
    return torch.full((1, 3, 2, 2), code)


@pytest.mark.parametrize(("code", "nits"), list(zip(_CODES, _NITS, strict=True)))
def test_grey_gets_the_nits_of_the_subtle_curve(code, nits):
    out = display_nits(_grey(code))

    assert out[0, :, 0, 0].tolist() == pytest.approx([nits] * 3, abs=1.0)


def test_the_multiplier_sends_sdr_white_to_a_thousand_nits_before_the_soft_cap():
    assert mult_for_peak(0.70, 1000.0) == pytest.approx(7.39, abs=0.01)
    assert MULT == mult_for_peak(0.70, 1000.0)


def test_the_gain_keeps_the_ratios_between_the_channels():
    codes = torch.tensor([0.9, 0.6, 0.3]).view(1, 3, 1, 1).expand(1, 3, 3, 3)

    out = display_nits(codes)

    light = codes**2.4
    ratios = out / out[:, :1]
    assert ratios == pytest.approx((light / light[:, :1]).numpy(), abs=1e-5)


def test_203_nits_of_grey_is_hlg_signal_three_quarters():
    signal = hlg_signal(torch.full((1, 3, 1, 1), 203.0))

    assert signal[0, :, 0, 0].tolist() == pytest.approx([0.75] * 3, abs=0.002)


def test_the_signal_rises_with_the_light_and_stays_in_range():
    nits = torch.linspace(0.0, 1500.0, 40).view(1, 1, 40, 1).expand(1, 3, 40, 1)

    signal = hlg_signal(nits)

    assert float(signal.min()) >= 0.0
    assert float(signal.max()) <= 1.0
    assert bool((signal[0, 0, 1:, 0] >= signal[0, 0, :-1, 0]).all())


def test_the_hlg_eotf_reverses_the_signal_the_curve_encodes():
    nits = torch.tensor([[[[5.0]], [[120.0]], [[640.0]]]])

    back = hlg_eotf(hlg_signal(nits))

    assert back.shape == (1, 3, 1, 1)
    assert back == pytest.approx(to_bt2020(nits).numpy(), rel=2e-3)


def test_the_hlg_eotf_scales_the_three_channels_by_one_luminance_gain():
    signal = torch.tensor([0.55, 0.2, 0.13]).view(1, 3, 1, 1)

    lit = hlg_eotf(signal)

    scene = hlg_scene_light(lit)
    assert (lit / lit[:, :1])[0, :, 0, 0].tolist() == pytest.approx((scene / scene[:, :1])[0, :, 0, 0].tolist(), rel=1e-4)
    assert hlg_oetf(scene) == pytest.approx(signal.numpy(), abs=1e-4)


def test_bt709_light_survives_a_trip_through_bt2020():
    rgb = torch.tensor([0.8, 0.3, 0.1]).view(1, 3, 1, 1)

    assert to_bt709(to_bt2020(rgb)) == pytest.approx(rgb.numpy(), abs=1e-5)


def test_sdr_codes_reverse_the_nits_the_curve_gives_them():
    codes = torch.rand(1, 3, 20, 20, generator=torch.Generator().manual_seed(1))

    assert sdr_codes(display_nits(codes)) == pytest.approx(codes.numpy(), abs=2e-3)


def test_sdr_codes_clip_light_beyond_the_curve_and_below_black():
    out = sdr_codes(torch.tensor([[[[5000.0]], [[5000.0]], [[5000.0]]]]))
    dark = sdr_codes(torch.tensor([[[[-3.0]], [[0.0]], [[0.0]]]]))

    assert out[0, :, 0, 0].tolist() == pytest.approx([1.0] * 3)
    assert float(dark.min()) == 0.0
