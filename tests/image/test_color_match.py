from __future__ import annotations

import numpy as np
import pytest

from zvisiongenerator.processing.color_match import apply_color_curves, color_curves

IDENTITY = np.tile(np.arange(256), (3, 1))


def _frames(count: int, size: int = 64, *, seed: int = 0) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    return [rng.integers(20, 236, (size, size, 3), dtype=np.uint8) for _ in range(count)]


def _shifted(frames: list[np.ndarray], *, scale: float = 1.0, offsets=(10, -6, 3)) -> list[np.ndarray]:
    return [np.clip(np.rint(f * scale + np.array(offsets)), 0, 255).astype(np.uint8) for f in frames]


def _worst_error(curves: np.ndarray, decoded: list[np.ndarray], given: list[np.ndarray]) -> int:
    return max(int(np.abs(apply_color_curves(have, curves).astype(int) - want).max()) for have, want in zip(decoded, given, strict=True))


def test_curves_have_the_documented_shape_and_dtype():
    decoded = _frames(20)

    curves = color_curves(_shifted(decoded), decoded)

    assert curves.shape == (3, 256) and curves.dtype == np.uint8


def test_undoes_a_constant_tone_shift_per_channel():
    decoded = _frames(20)
    given = _shifted(decoded)

    assert _worst_error(color_curves(given, decoded), decoded, given) <= 1


def test_undoes_a_gain_and_offset():
    decoded = _frames(20, seed=1)
    given = _shifted(decoded, scale=0.95, offsets=(8, 4, -5))

    assert _worst_error(color_curves(given, decoded), decoded, given) <= 1


def test_identical_frames_give_the_identity():
    frames = _frames(20)

    assert np.array_equal(color_curves(frames, frames), IDENTITY)


def test_takes_iterables():
    decoded = _frames(20)
    given = _shifted(decoded)

    from_generators = color_curves((f for f in given), (f for f in decoded))

    assert np.array_equal(from_generators, color_curves(given, decoded))


def test_levels_with_too_few_pixels_do_not_count():
    decoded = _frames(20)
    # An extra small frame whose few pixels would pull the curve far off if they counted.
    given = _shifted(decoded) + [np.full((8, 8, 3), 255, np.uint8)]
    decoded = decoded + [np.full((8, 8, 3), 100, np.uint8)]

    curves = color_curves(given, decoded)

    assert abs(int(curves[0, 100]) - 110) <= 1


def test_too_few_pixels_leave_the_identity():
    frame = np.full((8, 8, 3), 100, np.uint8)

    assert np.array_equal(color_curves([frame + 20], [frame]), IDENTITY)


def test_apply_maps_each_channel_through_its_own_row():
    curves = np.stack([np.arange(256), 255 - np.arange(256), np.zeros(256)]).astype(np.uint8)
    frame = np.full((2, 2, 3), 10, np.uint8)

    result = apply_color_curves(frame, curves)

    assert result.dtype == np.uint8
    assert (result[..., 0] == 10).all() and (result[..., 1] == 245).all() and (result[..., 2] == 0).all()
    assert (frame == 10).all()


def test_the_result_does_not_depend_on_the_clip_length():
    frame = _frames(1)[0]

    def stream(count: int):
        for _ in range(count):
            yield frame

    assert np.array_equal(color_curves(stream(5), stream(5)), color_curves(stream(500), stream(500)))


def _split_frame(small: int) -> tuple[np.ndarray, np.ndarray]:
    """Return decoded and given frames with *small* pixels at level 5 (shifted by 60) and the rest at 130 (shifted by 20)."""
    decoded = np.full((100, 100, 3), 130, np.uint8)
    decoded.reshape(-1, 3)[:small] = 5
    given = np.where(decoded == 5, 65, 150).astype(np.uint8)
    return decoded, given


@pytest.mark.parametrize(("small", "level_5"), [(2000, 25), (2001, 65)], ids=["2000-left-out", "2001-counted"])
def test_a_bin_counts_only_above_2000_pixels(small, level_5):
    decoded, given = _split_frame(small)

    curves = color_curves([given], [decoded])

    assert curves[0, 5] == level_5


@pytest.mark.parametrize(
    ("given", "decoded"),
    [
        ([np.zeros((4, 4, 3), np.uint8)] * 2, [np.zeros((4, 4, 3), np.uint8)]),
        ([np.zeros((4, 4, 3), np.uint8)], [np.zeros((4, 5, 3), np.uint8)]),
        ([np.zeros((4, 4), np.uint8)], [np.zeros((4, 4), np.uint8)]),
    ],
    ids=["different-lengths", "different-shapes", "not-rgb"],
)
def test_mismatched_frames_raise(given, decoded):
    with pytest.raises(ValueError, match="frames|zip"):
        color_curves(given, decoded)
