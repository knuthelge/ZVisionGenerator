from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tests._factories import make_extend_source, mp4_box, stub_mp4
from zvisiongenerator.utils.extend_data import append_extend_data
from zvisiongenerator.utils import h3_tail
from zvisiongenerator.utils.h3_tail import MATCH_FRAMES, H3Tail, extend_color_curves, pack_h3_tail, recolor_frames, unpack_h3_tail, usable_h3_tail

WIDTH, HEIGHT, FRAMES = 512, 256, 49


def _tail(*, half: bool = False, curves: bool = False) -> H3Tail:
    rng = np.random.default_rng(7)
    return H3Tail(
        full=rng.standard_normal((24, 7, HEIGHT // 16, WIDTH // 16)).astype(np.float16),
        half=rng.standard_normal((24, 7, HEIGHT // 32, WIDTH // 32)).astype(np.float16) if half else None,
        curves=rng.integers(0, 256, (3, 256), dtype=np.uint8) if curves else None,
    )


def _unpack(data: bytes, **overrides) -> H3Tail | None:
    values = dict(width=WIDTH, height=HEIGHT, frame_count=FRAMES) | overrides
    return unpack_h3_tail(data, **values)


def _clip(tmp_path: Path, tail: H3Tail | None, *, frame_count: int = FRAMES) -> Path:
    """Write a minimal MP4 that carries *tail* (when given) for a clip of *frame_count* frames."""
    path = tmp_path / "clip.mp4"
    path.write_bytes(stub_mp4(mp4_box(b"mdat", b"d" * 10)))
    if tail is not None:
        append_extend_data(path, pack_h3_tail(tail, frame_count=frame_count))
    return path


@pytest.mark.parametrize("half", [False, True])
@pytest.mark.parametrize("curves", [False, True])
def test_round_trips_exactly(half, curves):
    tail = _tail(half=half, curves=curves)

    result = _unpack(pack_h3_tail(tail, frame_count=FRAMES))

    assert result is not None
    assert np.array_equal(result.full, tail.full) and result.full.dtype == np.float16
    assert (result.half is None) == (not half)
    assert (result.curves is None) == (not curves)
    if half:
        assert np.array_equal(result.half, tail.half) and result.half.dtype == np.float16
    if curves:
        assert np.array_equal(result.curves, tail.curves) and result.curves.dtype == np.uint8


@pytest.mark.parametrize(
    "overrides",
    [dict(frame_count=FRAMES + 1), dict(width=WIDTH + 32), dict(height=HEIGHT + 32)],
    ids=["frame_count", "width", "height"],
)
def test_a_mismatch_gives_none(overrides):
    data = pack_h3_tail(_tail(half=True, curves=True), frame_count=FRAMES)

    assert _unpack(data, **overrides) is None


def test_a_half_of_the_wrong_size_gives_none():
    wrong = H3Tail(full=_tail().full, half=np.zeros((24, 7, HEIGHT // 16, WIDTH // 16), np.float16))

    assert _unpack(pack_h3_tail(wrong, frame_count=FRAMES)) is None


def test_curves_of_the_wrong_shape_give_none():
    wrong = H3Tail(full=_tail().full, curves=np.zeros((3, 128), np.uint8))

    assert _unpack(pack_h3_tail(wrong, frame_count=FRAMES)) is None


def test_a_full_of_the_wrong_dtype_gives_none():
    wrong = H3Tail(full=_tail().full.astype(np.float32))

    assert _unpack(pack_h3_tail(wrong, frame_count=FRAMES)) is None


@pytest.mark.parametrize("bytes_", [b"", b"short", b"\xff" * 64, b"\x02\0\0\0\0\0\0\0{}"], ids=["empty", "short", "noise", "no-metadata"])
def test_unreadable_bytes_give_none(bytes_):
    assert _unpack(bytes_) is None


def test_cut_bytes_give_none():
    data = pack_h3_tail(_tail(), frame_count=FRAMES)

    assert _unpack(data[: len(data) // 2]) is None


def test_the_size_does_not_grow_with_the_clip_length():
    tail = _tail(half=True, curves=True)

    assert len(pack_h3_tail(tail, frame_count=100)) == len(pack_h3_tail(tail, frame_count=999))


def test_usable_tail_reads_the_box_of_the_source(tmp_path):
    tail = _tail(half=True)
    source = make_extend_source(path=_clip(tmp_path, tail), width=WIDTH, height=HEIGHT, frame_count=FRAMES)

    result = usable_h3_tail(source)

    assert result is not None and np.array_equal(result.full, tail.full)


def test_usable_tail_is_none_when_the_file_has_no_box(tmp_path):
    source = make_extend_source(path=_clip(tmp_path, None), width=WIDTH, height=HEIGHT, frame_count=FRAMES)

    assert usable_h3_tail(source) is None


def test_usable_tail_is_none_for_another_frame_count(tmp_path):
    source = make_extend_source(path=_clip(tmp_path, _tail()), width=WIDTH, height=HEIGHT, frame_count=FRAMES - 1)

    assert usable_h3_tail(source) is None


def test_upscale_needs_the_half(tmp_path):
    source = make_extend_source(path=_clip(tmp_path, _tail()), width=WIDTH, height=HEIGHT, frame_count=FRAMES)

    assert usable_h3_tail(source, upscale=False) is not None
    assert usable_h3_tail(source, upscale=True) is None


def test_upscale_accepts_a_tail_with_the_half(tmp_path):
    source = make_extend_source(path=_clip(tmp_path, _tail(half=True)), width=WIDTH, height=HEIGHT, frame_count=FRAMES)

    assert usable_h3_tail(source, upscale=True) is not None


class TestExtendColorCurves:
    CURVES = np.tile(np.arange(255, -1, -1, dtype=np.uint8), (3, 1))  # inverts every level

    def test_a_source_with_stored_latents_uses_its_own_curves_and_measures_nothing(self, monkeypatch):
        monkeypatch.setattr(h3_tail, "color_curves", lambda *_: pytest.fail("measured"))

        assert extend_color_curves(H3Tail(full=_tail().full, curves=self.CURVES), np.zeros((1, 2, 2, 3), np.uint8), np.zeros((1, 2, 2, 3), np.uint8)) is self.CURVES

    def test_stored_latents_without_curves_mean_no_curves_and_no_measuring(self, monkeypatch):
        monkeypatch.setattr(h3_tail, "color_curves", lambda *_: pytest.fail("measured"))

        assert extend_color_curves(_tail(), np.zeros((1, 2, 2, 3), np.uint8), np.zeros((1, 2, 2, 3), np.uint8)) is None

    def test_without_stored_latents_the_first_match_frames_are_measured(self, monkeypatch):
        seen: list[tuple[int, int]] = []

        def measure(given, decoded):
            seen.append((len(given), len(decoded)))
            return self.CURVES

        monkeypatch.setattr(h3_tail, "color_curves", measure)
        given, decoded = np.zeros((22, 2, 2, 3), np.uint8), np.zeros((40, 2, 2, 3), np.uint8)

        assert extend_color_curves(None, given, decoded) is self.CURVES
        assert seen == [(MATCH_FRAMES, MATCH_FRAMES)]


class TestRecolorFrames:
    def test_no_curves_returns_the_frames_themselves(self):
        frames = [np.full((2, 2, 3), 9, np.uint8)]

        assert recolor_frames(frames, None) is frames

    def test_curves_map_every_frame_through_them(self):
        curves = np.tile(np.arange(255, -1, -1, dtype=np.uint8), (3, 1))
        frames = [np.full((2, 2, 3), 10, np.uint8), np.full((2, 2, 3), 200, np.uint8)]

        out = list(recolor_frames(frames, curves))

        assert [int(frame[0, 0, 0]) for frame in out] == [245, 55]
        assert all(frame.shape == (2, 2, 3) and frame.dtype == np.uint8 for frame in out)
