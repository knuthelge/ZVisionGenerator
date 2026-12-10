"""The ``<Video 1>`` block of an Extend with references: what the text encoder is shown of the carried tail.

On Windows and Linux diffusers' Qwen3-VL video processor, which runs on torch and torchvision, turns the tail into patches.
:func:`preprocess` does the same in numpy, for frames that are already on the 32-pixel grid (every H3 canvas is), so the Mac
path does not use the torch video processor.
Which frames are shown, how their blocks are labelled and the token sequence come from diffusers' own
``MiniMaxH3Ref2VATextEncoderStep``, so the Mac and CUDA present the same tokens.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from zvisiongenerator.utils.h3_memory import H3_FPS

if TYPE_CHECKING:
    import numpy as np

__all__ = ["VideoBlock", "continuation_tokens", "preprocess", "video_block"]

# The release's video processor (``FL2VA/processor/video_preprocessor_config.json``): 16-pixel patches, 2x2 merged, two frames to a
# temporal patch, pixels scaled to [-1, 1]. A clip larger than ``_MAX_PIXELS`` would be resized by it.
_PATCH = 16
_MERGE = 2
_TEMPORAL = 2
_MEAN = 0.5
_STD = 0.5
_MAX_PIXELS = 25_165_824
_SAMPLE_FPS = 2.0  # the rate the conditioner reads a reference video at


@dataclass(frozen=True, eq=False)
class VideoBlock:
    """The carried tail as the vision tower and the presentation take it.

    Attributes:
        pixels: ``pixel_values_videos``, float32 ``(t * h * w, 3 * 2 * 16 * 16)`` for the video grid ``(t, h, w)``.
        grid: ``video_grid_thw``, int64 ``(1, 3)``: merged frame pairs, then the patch rows and columns of a frame.
        timestamps: The label of each merged pair's vision block, in seconds.
    """

    pixels: np.ndarray
    grid: np.ndarray
    timestamps: tuple[float, ...]

    @property
    def tokens_per_block(self) -> int:
        """The vision tokens of one merged pair: its patches after the 2x2 merge."""
        return int(self.grid[0, 1]) * int(self.grid[0, 2]) // _MERGE**2


def video_block(frames: np.ndarray, *, fps: float = float(H3_FPS)) -> VideoBlock:
    """Return the block the text encoder is shown for the carried *frames* ``(n, height, width, 3)`` uint8 at *fps*.

    The frames are sampled at 2 fps and labelled by diffusers' ``_sample_video_condition_frames``, then preprocessed.

    Raises:
        ValueError: If the tail is too short to give two sampled frames, or :func:`preprocess` refuses its size.
    """
    from diffusers.modular_pipelines.minimax_h3.encoders import MiniMaxH3Ref2VATextEncoderStep

    sampled, timestamps = MiniMaxH3Ref2VATextEncoderStep._sample_video_condition_frames(frames, fps, _SAMPLE_FPS, _TEMPORAL)
    pixels, grid = preprocess(sampled)
    return VideoBlock(pixels, grid, tuple(timestamps))


def preprocess(frames: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(pixel_values_videos, video_grid_thw)`` for the sampled *frames* (uint8 ``(height, width, 3)``).

    The last frame is repeated up to a multiple of the temporal patch, as the processor does. The frames are not resized.

    Raises:
        ValueError: If a side is not a multiple of 32, or the video is large enough for the processor to resize it.
    """
    import numpy as np

    frames = list(frames)
    while len(frames) % _TEMPORAL:
        frames.append(frames[-1])
    t, (h, w, c) = len(frames), frames[0].shape
    if h % (_PATCH * _MERGE) or w % (_PATCH * _MERGE):
        raise ValueError(f"The video block needs frames whose sides are multiples of {_PATCH * _MERGE}, got {w}x{h}.")
    if t * h * w > _MAX_PIXELS:
        raise ValueError(f"The video processor would resize {t} frames of {w}x{h}; this port does not.")
    video = np.stack(frames).astype(np.float32) / 255.0
    video = (video - _MEAN) / _STD
    video = video.transpose(0, 3, 1, 2)  # (T, C, H, W)
    gt, gh, gw = t // _TEMPORAL, h // _PATCH, w // _PATCH
    x = video.reshape(gt, _TEMPORAL, c, gh // _MERGE, _MERGE, _PATCH, gw // _MERGE, _MERGE, _PATCH)
    x = x.transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)
    return np.ascontiguousarray(x.reshape(gt * gh * gw, c * _TEMPORAL * _PATCH * _PATCH)), np.array([[gt, gh, gw]], dtype=np.int64)


def continuation_tokens(tokenizer: object, prompt: str, *, image_grids: np.ndarray, video: VideoBlock, has_sound: bool, text_tag: int, video_tag: int) -> tuple[list[int], list[int]]:
    """Return the token ids and modality tags of an Extend's presentation: the pictures, ``<Audio 1>`` with sound, ``<Video 1>``, then *prompt*.

    This is diffusers' ``_build_presentation`` on one picture reference per row of *image_grids* and one video reference.

    Args:
        tokenizer: The conditioner's tokenizer.
        prompt: The text prompt, task tag included.
        image_grids: ``image_grid_thw`` of the reference pictures, ``(n, 3)``; ``n`` may be 0.
        video: The carried tail.
        has_sound: Whether sound is held under the window, which adds the ``<Audio 1>`` label.
        text_tag: The modality tag of a text row.
        video_tag: The modality tag of a vision block's rows.
    """
    import numpy as np
    from diffusers.modular_pipelines.minimax_h3 import MiniMaxH3ImageReference, MiniMaxH3VideoReference
    from diffusers.modular_pipelines.minimax_h3.encoders import MiniMaxH3Ref2VATextEncoderStep

    # The presentation reads only the kinds and whether the video has a soundtrack, never the pixels or the samples.
    references = [*(MiniMaxH3ImageReference(image=None) for _ in image_grids), MiniMaxH3VideoReference(frames=None, fps=float(H3_FPS), audio=np.empty(0) if has_sound else None)]
    image_counts = [int(np.prod(grid)) // _MERGE**2 for grid in image_grids]
    return MiniMaxH3Ref2VATextEncoderStep._build_presentation(tokenizer, prompt, references, image_counts, [video.tokens_per_block], [list(video.timestamps)], text_tag=text_tag, video_tag=video_tag)
