"""The ffmpeg command that encodes the raw 10-bit frames of an HDR copy as HLG BT.2020 HEVC."""

from __future__ import annotations

from pathlib import Path

__all__ = ["build_hlg_encode_command"]

# The x265 colour tags repeat the stream's, so the bitstream itself says HLG BT.2020 limited range; repeat-headers keeps them in every keyframe.
_X265_PARAMS = "colorprim=bt2020:transfer=arib-std-b67:colormatrix=bt2020nc:range=limited:repeat-headers=1:info=0"


# The raw frames on stdin carry no tags of their own. Without these, ffmpeg reads them as BT.601 and converts them to the output's BT.2020 matrix, which shifts every colour.
_INPUT_TAGS = ("-colorspace", "bt2020nc", "-color_primaries", "bt2020", "-color_trc", "arib-std-b67", "-color_range", "tv")


def build_hlg_encode_command(width: int, height: int, fps_text: str, output: str | Path) -> list[str]:
    """Return the ffmpeg command that encodes raw ``yuv420p10le`` frames on stdin as 10-bit HEVC with the HLG BT.2020 tags, without sound.

    The stream is Main 10 with the ``hvc1`` tag (what Safari and iOS need to play it), libx265 at ``ultrafast`` and CRF 14,
    tagged BT.2020 primaries, ``arib-std-b67`` transfer, ``bt2020nc`` matrix and limited range. The input is tagged the same, so the
    packed values pass through unchanged instead of being converted from BT.601 to BT.2020.

    Args:
        width: The frames' width.
        height: The frames' height.
        fps_text: The frame rate as ffprobe writes it (e.g. ``30000/1001``).
        output: The video-only file to write.
    """
    return [
        *("ffmpeg", "-y", "-v", "error"),
        *("-f", "rawvideo", "-pix_fmt", "yuv420p10le", "-s", f"{width}x{height}", "-r", fps_text, *_INPUT_TAGS, "-i", "-"),
        *("-c:v", "libx265", "-preset", "ultrafast", "-crf", "14", "-pix_fmt", "yuv420p10le", "-tag:v", "hvc1"),
        *("-color_primaries", "bt2020", "-color_trc", "arib-std-b67", "-colorspace", "bt2020nc", "-color_range", "tv"),
        *("-x265-params", _X265_PARAMS),
        "-an",
        str(output),
    ]
