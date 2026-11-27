"""Tests for the HLG to SDR LUT of a still and the file that carries it to ffmpeg; CPU tensors only, ffmpeg is never run."""

from __future__ import annotations

import pytest
import torch

from zvisiongenerator.processing.hdr_curve import display_nits, hlg_signal
from zvisiongenerator.processing.hdr_still import hlg_to_sdr_cube
from zvisiongenerator.utils import hdr_still_lut


def _table(text: str) -> tuple[int, list[list[float]]]:
    header, *rows = text.splitlines()
    return int(header.split()[1]), [[float(x) for x in row.split()] for row in rows]


def test_the_cube_has_one_row_per_grid_point_with_red_varying_fastest():
    size, rows = _table(hlg_to_sdr_cube(5))

    assert size == 5
    assert len(rows) == 125
    assert rows[0] == [0.0, 0.0, 0.0]
    red_steps = [row[0] for row in rows[:5]]
    assert red_steps == sorted(red_steps)
    assert rows[5][1] > rows[5][0]  # the sixth row is the first step in green


def test_hlg_white_lands_just_short_of_sdr_white():
    _size, rows = _table(hlg_to_sdr_cube(5))

    assert min(rows[-1]) > 0.97


def test_a_grey_of_a_copy_comes_back_as_the_grey_it_was_made_from():
    size = 33
    _size, rows = _table(hlg_to_sdr_cube(size))

    for code in (0.25, 0.5, 0.9):
        level = float(hlg_signal(display_nits(torch.full((1, 3, 1, 1), code)))[0, 0, 0, 0])
        index = round(level * (size - 1))
        diagonal = rows[index * (size * size + size + 1)]
        assert diagonal == pytest.approx([code] * 3, abs=0.04)


class _Folder:
    """Stand in for ``tempfile.TemporaryDirectory``: a folder that is not removed."""

    def __init__(self, path):
        self.name = str(path)


@pytest.fixture
def lut_folder(monkeypatch, tmp_path):
    """Write the LUT into ``tmp_path / "lut folder"`` with a short fake text instead of building it."""
    folder = tmp_path / "O'Brien, A [x];y"
    folder.mkdir()
    hdr_still_lut._folder.cache_clear()
    monkeypatch.setattr(hdr_still_lut.tempfile, "TemporaryDirectory", lambda prefix: _Folder(folder))
    monkeypatch.setattr(hdr_still_lut, "_cube_text", lambda: "LUT_3D_SIZE 2\n")
    yield folder
    hdr_still_lut._folder.cache_clear()


def test_the_lut_file_is_written_on_first_use_and_again_when_the_system_removes_it(lut_folder):
    first = hdr_still_lut.hlg_sdr_lut_filter_path()
    written = lut_folder / "hlg-to-sdr.cube"
    assert written.read_text() == "LUT_3D_SIZE 2\n"

    written.unlink()

    assert hdr_still_lut.hlg_sdr_lut_filter_path() == first
    assert written.is_file()


def test_the_path_is_escaped_for_both_levels_of_the_filter_parser(lut_folder):
    escaped = hdr_still_lut.hlg_sdr_lut_filter_path()

    # The quote is escaped for the option level, then its backslash and the quote again for the graph level; the graph's own separators once.
    assert r"O\\\'Brien\, A \[x\]\;y" in escaped
    assert escaped.endswith("/hlg-to-sdr.cube")
