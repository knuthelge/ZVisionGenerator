"""Store opaque bytes in a ``uuid`` box at the end of an MP4 file and read them back.

The box is a 4-byte big-endian size, ``uuid``, the 16-byte :data:`EXTEND_DATA_BOX` id, then the data. It is always the
last box in the file: a box placed before ``mdat`` breaks decoding in some players. The module does not look at what
the data holds.
"""

from __future__ import annotations

import struct
import uuid
from pathlib import Path
from typing import BinaryIO

__all__ = ["EXTEND_DATA_BOX", "append_extend_data", "read_extend_data"]

EXTEND_DATA_BOX = uuid.UUID("8ace9b43-b146-5bf8-8f61-157e1eb5d595")

_HEADER = struct.Struct(">I4s")
_LARGE_SIZE = struct.Struct(">Q")
_UUID_BYTES = 16
_MAX_BOX = 0xFFFFFFFF


def append_extend_data(path: str | Path, data: bytes) -> None:
    """Append *data* to the MP4 at *path* as the file's last box.

    Raises:
        FileNotFoundError: *path* does not exist.
        ValueError: *data* is too large for a 32-bit box size.
    """
    size = _HEADER.size + _UUID_BYTES + len(data)
    if size > _MAX_BOX:
        raise ValueError(f"extend data of {len(data)} bytes does not fit in one box")
    with open(path, "r+b") as handle:
        handle.seek(0, 2)
        handle.write(_HEADER.pack(size, b"uuid") + EXTEND_DATA_BOX.bytes + data)


def read_extend_data(path: str | Path) -> bytes | None:
    """Return the bytes of the last extend-data box in the MP4 at *path*.

    ``None`` covers a missing file, a file that is not an MP4, a file without the box and any box cut short.
    """
    try:
        with open(path, "rb") as handle:
            return _find_data(handle)
    except OSError:
        return None


def _find_data(handle: BinaryIO) -> bytes | None:
    """Walk the top-level boxes of *handle* by seeking and return the data of the last extend-data box."""
    end = handle.seek(0, 2)
    offset = 0
    found: bytes | None = None
    while offset + _HEADER.size <= end:
        handle.seek(offset)
        size, kind = _HEADER.unpack(handle.read(_HEADER.size))
        if offset == 0 and kind != b"ftyp":
            return None
        header_size = _HEADER.size
        if size == 0:
            break
        if size == 1:
            large = handle.read(_LARGE_SIZE.size)
            if len(large) != _LARGE_SIZE.size:
                return None
            (size,) = _LARGE_SIZE.unpack(large)
            header_size += _LARGE_SIZE.size
        if size < header_size or offset + size > end:
            return None
        if kind == b"uuid" and size >= header_size + _UUID_BYTES and handle.read(_UUID_BYTES) == EXTEND_DATA_BOX.bytes:
            found = handle.read(size - header_size - _UUID_BYTES)
        offset += size
    return found
