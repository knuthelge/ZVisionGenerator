from __future__ import annotations

import struct
from pathlib import Path

import pytest

from zvisiongenerator.utils.extend_data import _EXTEND_DATA_BOX, append_extend_data, read_extend_data


def _box(kind: bytes, payload: bytes) -> bytes:
    return struct.pack(">I4s", 8 + len(payload), kind) + payload


def _large_box(kind: bytes, payload: bytes) -> bytes:
    return struct.pack(">I4sQ", 1, kind, 16 + len(payload)) + payload


def _mp4(tmp_path: Path, *boxes: bytes) -> Path:
    path = tmp_path / "clip.mp4"
    path.write_bytes(_box(b"ftyp", b"isom\0\0\2\0isom") + b"".join(boxes))
    return path


def test_round_trips_the_bytes(tmp_path):
    path = _mp4(tmp_path, _box(b"moov", b"m" * 40), _box(b"mdat", b"d" * 500))
    data = bytes(range(256)) * 20

    append_extend_data(path, data)

    assert read_extend_data(path) == data


def test_round_trips_empty_data(tmp_path):
    path = _mp4(tmp_path, _box(b"mdat", b"d" * 10))

    append_extend_data(path, b"")

    assert read_extend_data(path) == b""


def test_leaves_the_bytes_before_the_box_unchanged(tmp_path):
    path = _mp4(tmp_path, _box(b"moov", b"m" * 40), _box(b"mdat", b"d" * 500))
    before = path.read_bytes()

    append_extend_data(path, b"payload")

    after = path.read_bytes()
    assert after.startswith(before)
    assert after[len(before) + 4 : len(before) + 8] == b"uuid"
    assert after[len(before) + 8 : len(before) + 24] == _EXTEND_DATA_BOX.bytes


def test_the_last_box_is_the_one_read(tmp_path):
    path = _mp4(tmp_path, _box(b"mdat", b"d" * 10))
    append_extend_data(path, b"first")
    append_extend_data(path, b"second")

    assert read_extend_data(path) == b"second"


def test_walks_past_64_bit_boxes(tmp_path):
    path = _mp4(tmp_path, _box(b"moov", b"m" * 8), _large_box(b"mdat", b"d" * 300))

    append_extend_data(path, b"after a large box")

    assert read_extend_data(path) == b"after a large box"


def test_reads_a_64_bit_box_holding_the_data(tmp_path):
    path = _mp4(tmp_path, _large_box(b"uuid", _EXTEND_DATA_BOX.bytes + b"large"))

    assert read_extend_data(path) == b"large"


def test_a_size_zero_box_ends_the_walk(tmp_path):
    path = _mp4(tmp_path, _box(b"moov", b"m" * 8), struct.pack(">I4s", 0, b"mdat") + b"d" * 100)

    assert read_extend_data(path) is None


def test_other_uuid_boxes_are_ignored(tmp_path):
    path = _mp4(tmp_path, _box(b"uuid", b"x" * 16 + b"other"), _box(b"mdat", b"d" * 10))

    assert read_extend_data(path) is None


def test_a_file_without_the_box_gives_none(tmp_path):
    assert read_extend_data(_mp4(tmp_path, _box(b"mdat", b"d" * 10))) is None


def test_a_missing_file_gives_none(tmp_path):
    assert read_extend_data(tmp_path / "missing.mp4") is None


def test_a_file_that_is_not_an_mp4_gives_none(tmp_path):
    path = tmp_path / "text.mp4"
    path.write_bytes(b"this is not a video, but it is long enough to hold a header")

    assert read_extend_data(path) is None


def test_an_empty_file_gives_none(tmp_path):
    path = tmp_path / "empty.mp4"
    path.write_bytes(b"")

    assert read_extend_data(path) is None


def test_a_box_longer_than_the_file_gives_none(tmp_path):
    path = _mp4(tmp_path, _box(b"mdat", b"d" * 10))
    append_extend_data(path, b"x" * 100)
    path.write_bytes(path.read_bytes()[:-10])

    assert read_extend_data(path) is None


def test_a_cut_through_the_header_of_a_large_box_gives_none(tmp_path):
    path = _mp4(tmp_path, struct.pack(">I4s", 1, b"mdat") + b"\0\0")

    assert read_extend_data(path) is None


def test_append_to_a_missing_file_raises_without_creating_it(tmp_path):
    with pytest.raises(FileNotFoundError):
        append_extend_data(tmp_path / "missing.mp4", b"x")

    assert not (tmp_path / "missing.mp4").exists()
