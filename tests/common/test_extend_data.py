from __future__ import annotations

import struct
from pathlib import Path

import pytest

from tests._factories import mp4_box, stub_mp4

from zvisiongenerator.utils.extend_data import _EXTEND_DATA_BOX, append_extend_data, read_extend_data


def _large_box(kind: bytes, payload: bytes) -> bytes:
    return struct.pack(">I4sQ", 1, kind, 16 + len(payload)) + payload


def _mp4(tmp_path: Path, *boxes: bytes) -> Path:
    path = tmp_path / "clip.mp4"
    path.write_bytes(stub_mp4(*boxes))
    return path


def test_round_trips_the_bytes(tmp_path):
    path = _mp4(tmp_path, mp4_box(b"moov", b"m" * 40), mp4_box(b"mdat", b"d" * 500))
    data = bytes(range(256)) * 20

    append_extend_data(path, data)

    assert read_extend_data(path) == data


def test_leaves_the_bytes_before_the_box_unchanged(tmp_path):
    path = _mp4(tmp_path, mp4_box(b"moov", b"m" * 40), mp4_box(b"mdat", b"d" * 500))
    before = path.read_bytes()

    append_extend_data(path, b"payload")

    after = path.read_bytes()
    assert after.startswith(before)
    assert after[len(before) + 4 : len(before) + 8] == b"uuid"
    assert after[len(before) + 8 : len(before) + 24] == _EXTEND_DATA_BOX.bytes


def test_the_last_box_is_the_one_read(tmp_path):
    path = _mp4(tmp_path, mp4_box(b"mdat", b"d" * 10))
    append_extend_data(path, b"first")
    append_extend_data(path, b"second")

    assert read_extend_data(path) == b"second"


def test_walks_past_64_bit_boxes(tmp_path):
    path = _mp4(tmp_path, mp4_box(b"moov", b"m" * 8), _large_box(b"mdat", b"d" * 300))

    append_extend_data(path, b"after a large box")

    assert read_extend_data(path) == b"after a large box"


@pytest.mark.parametrize(
    "content",
    [
        stub_mp4(mp4_box(b"moov", b"m" * 8), struct.pack(">I4s", 0, b"mdat") + b"d" * 100),
        stub_mp4(mp4_box(b"uuid", b"x" * 16 + b"other"), mp4_box(b"mdat", b"d" * 10)),
        stub_mp4(mp4_box(b"mdat", b"d" * 10)),
        None,
        b"this is not a video, but it is long enough to hold a header",
        b"",
        stub_mp4(mp4_box(b"mdat", b"d" * 10)) + struct.pack(">I4s", 8 + 16 + 100, b"uuid") + _EXTEND_DATA_BOX.bytes + b"x" * 90,
        stub_mp4(struct.pack(">I4s", 1, b"mdat") + b"\0\0"),
    ],
    ids=["size-zero-box", "other-uuid-boxes", "without-the-box", "missing-file", "not-an-mp4", "empty-file", "box-longer-than-the-file", "cut-through-the-header-of-a-large-box"],
)
def test_a_file_without_a_readable_data_box_gives_none(tmp_path, content):
    path = tmp_path / "clip.mp4"
    if content is not None:
        path.write_bytes(content)

    assert read_extend_data(path) is None


def test_append_to_a_missing_file_raises_without_creating_it(tmp_path):
    with pytest.raises(FileNotFoundError):
        append_extend_data(tmp_path / "missing.mp4", b"x")

    assert not (tmp_path / "missing.mp4").exists()
