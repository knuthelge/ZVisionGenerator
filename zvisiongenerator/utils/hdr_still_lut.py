"""The 3D LUT file that turns the stills of an HLG clip into SDR, written once per process to a private temporary folder."""

from __future__ import annotations

import functools
import re
import tempfile
from pathlib import Path

from zvisiongenerator.utils.atomic_write import write_bytes_atomic

__all__ = ["hlg_sdr_lut_filter_path"]

_FILE_NAME = "hlg-to-sdr.cube"


@functools.cache
def _folder() -> tempfile.TemporaryDirectory[str]:
    """Return the temporary folder of this process, which is removed when the process exits."""
    return tempfile.TemporaryDirectory(prefix="ziv-hlg-lut-")


@functools.cache
def _cube_text() -> str:
    """Return the LUT's text, built on first use because it needs torch."""
    from zvisiongenerator.processing.hdr_still import hlg_to_sdr_cube

    return hlg_to_sdr_cube()


def hlg_sdr_lut_filter_path() -> str:
    """Return the path of the HLG to SDR LUT file, escaped for use as an ffmpeg filter option inside a ``-vf`` string.

    The file is written on first use and again if the system cleaned the temporary folder meanwhile. Backslashes, quotes, colons
    and the characters of a filtergraph are escaped, so a Windows path such as ``C:\\Users\\O'Brien\\...`` survives both levels of ffmpeg's parsing.
    """
    folder = Path(_folder().name)
    path = folder / _FILE_NAME
    if not path.is_file():
        folder.mkdir(parents=True, exist_ok=True)
        write_bytes_atomic(path, _cube_text().encode("ascii"))
    return _escape(_escape(path.as_posix(), "\\':"), "\\',;[]")


def _escape(text: str, special: str) -> str:
    """Return *text* with a backslash before each character of *special*."""
    return re.sub(f"([{re.escape(special)}])", r"\\\1", text)
