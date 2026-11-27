"""Tests for the ffmpeg command that encodes an HDR copy's frames."""

from __future__ import annotations

from pathlib import Path

from zvisiongenerator.utils.hdr_encode import build_hlg_encode_command


def test_the_command_encodes_raw_10_bit_frames_as_hlg_bt2020_hevc():
    command = build_hlg_encode_command(1280, 704, "30000/1001", Path("/out/video.mp4"))

    assert command == [
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "yuv420p10le", "-s", "1280x704", "-r", "30000/1001",
        "-colorspace", "bt2020nc", "-color_primaries", "bt2020", "-color_trc", "arib-std-b67", "-color_range", "tv", "-i", "-",
        "-c:v", "libx265", "-preset", "ultrafast", "-crf", "14", "-pix_fmt", "yuv420p10le", "-tag:v", "hvc1",
        "-color_primaries", "bt2020", "-color_trc", "arib-std-b67", "-colorspace", "bt2020nc", "-color_range", "tv",
        "-x265-params", "colorprim=bt2020:transfer=arib-std-b67:colormatrix=bt2020nc:range=limited:repeat-headers=1:info=0",
        "-an",
        str(Path("/out/video.mp4")),
    ]  # fmt: skip
