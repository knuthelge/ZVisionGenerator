"""Decode MiniMax H3 video latents on macOS chunk by chunk, each finished chunk turned into 8-bit frames at once.

The vendored ``VideoVAE.decode`` decodes every chunk, keeps them all (their tile outputs stay lazy and resident until the end),
joins them, and the pipeline then runs the picture arithmetic on the whole clip in float32 with three whole-clip copies alive.
The functions here run the same chunking (a copy of the VAE's ``decode`` loop, using its ``_decode_clip`` and ``_blend``) but
evaluate each cross-faded chunk, convert it to uint8 a few frames at a time into one preallocated array, keep the overlap
the next chunk is blended with as its own small array, and release memory before the next chunk is decoded, so MLX memory
stays flat however long the clip is. The latent denormalisation, the ImageNet revert and the clamp follow the pipeline's
``_decode_video``; the frames come out bit for bit the same.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import mlx.core as mx
    import numpy as np

__all__ = ["decode_chunked", "decode_video_rows", "iter_decoded_chunks", "to_uint8"]

_UINT8_SLICE_FRAMES = 4


def decode_video_rows(
    vae: Any,
    video_config: Any,
    patch_size: tuple[int, int, int],
    rows: mx.array,
    num_latent_frames: int,
    latent_height: int,
    latent_width: int,
    *,
    release: Callable[[], None],
) -> np.ndarray:
    """Return the RGB uint8 frames ``(frames, height, width, 3)`` of a clip's normalised video rows, decoded chunk by chunk.

    Args:
        vae: The fork's ``VideoVAE``.
        video_config: The VAE's config, whose ``latent_channels``, ``latents_mean`` and ``latents_std`` undo the normalisation.
        patch_size: The transformer's ``(time, height, width)`` patch.
        rows: The packed video rows ``(latent frames * rows per frame, channels * patch)``.
        num_latent_frames: Latent frames in the clip.
        latent_height: Latent height.
        latent_width: Latent width.
        release: Called between chunks to return freed memory to the system.
    """
    import mlx.core as mx
    import numpy as np
    from minimax_h3_mlx.packing import unpatchify_video_tokens

    latents = unpatchify_video_tokens(rows, num_latent_frames, latent_height, latent_width, video_config.latent_channels, patch_size)
    mean = mx.array(np.array(video_config.latents_mean, np.float32)).reshape(1, -1, 1, 1, 1)
    std = mx.array(np.array(video_config.latents_std, np.float32)).reshape(1, -1, 1, 1, 1)
    latents = latents * std + mean
    return decode_chunked(vae, latents.astype(mx.float32), release=release)


def decode_chunked(vae: Any, latents: mx.array, *, release: Callable[[], None]) -> np.ndarray:
    """Decode *latents* chunk by chunk into one uint8 array, the padding frames trimmed.

    Args:
        vae: The fork's ``VideoVAE``.
        latents: Denormalised float32 latents ``(1, channels, frames, height, width)``.
        release: Called between chunks to return freed memory to the system.

    Returns:
        The frames ``(frames, height, width, 3)``; ``17 * n + 5`` frames for ``5 * n + 2`` latent frames.

    Raises:
        ValueError: If there are too few latent frames for one chunk.
    """
    import mlx.core as mx
    import numpy as np

    z = latents.transpose(0, 2, 3, 4, 1)  # -> (B, D, H, W, C)
    latent_frames = int(z.shape[1])
    num_chunks, pad_tokens = _chunk_plan(vae, latent_frames)
    if pad_tokens > 0:
        z = mx.concatenate([z, mx.broadcast_to(z[:, -1:], (z.shape[0], pad_tokens, *z.shape[2:]))], axis=1)
    mx.eval(z)

    frames_per_part = vae.tokens_chunk_size * vae.config.temporal_compression_ratio - vae.frame_pre_padding
    capacity = (num_chunks + int(vae.config.token_drop > 0)) * frames_per_part  # an upper bound; the trailing pages stay untouched
    out: np.ndarray | None = None
    written = 0
    for chunk in iter_decoded_chunks(vae, z, num_chunks, release=release):
        if out is None:
            out = np.empty((capacity, *chunk.shape[2:4], 3), dtype=np.uint8)
        written += to_uint8(chunk, out[written:])
        del chunk  # the loop variable would keep this chunk alive while the next one is decoded
    assert out is not None  # num_chunks >= 1
    return out[: written - _trailing_pad_frames(vae, latent_frames, pad_tokens)]


def iter_decoded_chunks(vae: Any, z: mx.array, num_chunks: int, *, release: Callable[[], None]) -> Iterator[mx.array]:
    """Yield the finished (cross-faded) pixel chunks of ``VideoVAE.decode`` one at a time, evaluated, in order, without joining them.

    The chunks include the frames ``decode`` cuts again at the end when it pads a partial last chunk; :func:`decode_chunked`
    drops them. The overlap kept for the next chunk's cross-fade is a copy, so the clip it came from is freed once the
    consumer lets go of the yielded chunk.

    Args:
        vae: The fork's ``VideoVAE``.
        z: Denormalised, padded latents ``(1, frames, height, width, channels)`` (channels last), evaluated.
        num_chunks: How many chunks the latents hold (:func:`_chunk_plan`).
        release: Called before each chunk is decoded, to return what the previous one freed to the system.
    """
    import mlx.core as mx

    tokens_chunk_size = vae.tokens_chunk_size
    token_drop = vae.config.token_drop
    chunk_num_frames = tokens_chunk_size * vae.config.temporal_compression_ratio
    overlap = None
    for index in range(num_chunks):
        release()
        start = index * tokens_chunk_size
        clip = vae._decode_clip(z[:, start : start + tokens_chunk_size + vae.token_overlap])
        parts = [clip[:, part * chunk_num_frames : (part + 1) * chunk_num_frames][:, vae.frame_pre_padding :] for part in range(int(token_drop > 0) + 1)]
        chunk = parts[0]
        next_overlap = _own_copy(parts[1]) if len(parts) > 1 else None
        del clip, parts
        if overlap is not None:
            chunk = vae._blend(overlap, chunk, vae.frame_overlap, axis=1)
        overlap = next_overlap
        mx.eval(chunk)
        yield chunk
        del chunk  # the consumer has had its turn: free the chunk before the next clip is decoded
    if overlap is not None:
        yield overlap


def to_uint8(chunk: mx.array, out: np.ndarray, slice_frames: int = _UINT8_SLICE_FRAMES) -> int:
    """Write decoder output *chunk* ``(1, frames, height, width, 3)`` into the start of *out* as uint8 frames and return how many.

    Each frame goes through the pipeline's arithmetic in float32 (ImageNet revert, clamp to [0, 1], scale, round by adding 0.5
    and truncating), *slice_frames* frames at a time, so only one slice of float32 exists at once instead of three copies of
    the whole clip. Every element sees the same operations in the same order whatever the slice size.

    Args:
        chunk: Decoder output, evaluated; left unchanged.
        out: Destination ``(frames >= chunk frames, height, width, 3)`` uint8.
        slice_frames: Frames converted per step.
    """
    import numpy as np
    from minimax_h3_mlx.packing import PIXEL_MEAN, PIXEL_STD

    pixel_mean = np.array(PIXEL_MEAN, np.float32)
    pixel_std = np.array(PIXEL_STD, np.float32)
    frames = int(chunk.shape[1])
    for start in range(0, frames, slice_frames):
        pixels = np.array(chunk[:, start : start + slice_frames])
        pixels = pixels * pixel_std + pixel_mean
        pixels = np.clip(pixels, 0.0, 1.0)
        out[start : start + pixels.shape[1]] = (pixels[0] * 255.0 + 0.5).astype(np.uint8)
    return frames


def _own_copy(array: mx.array) -> mx.array:
    """Return an evaluated copy of the float32 *array* that owns its buffer; a slice of a clip would keep the whole clip resident."""
    import mlx.core as mx
    import numpy as np

    copy = mx.array(np.array(array))
    mx.eval(copy)
    return copy


def _chunk_plan(vae: Any, latent_frames: int) -> tuple[int, int]:
    """Return how many chunks *latent_frames* make and how many latent frames pad the last one to a whole chunk.

    Raises:
        ValueError: If there are too few latent frames for one chunk.
    """
    token_drop = vae.config.token_drop
    num_tokens = latent_frames + token_drop
    pad_tokens = (-num_tokens) % vae.tokens_chunk_size
    num_chunks = (num_tokens + pad_tokens) // vae.tokens_chunk_size - int(token_drop > 0)
    if num_chunks < 1:
        minimum = 2 * vae.tokens_chunk_size - token_drop
        raise ValueError(f"Too few latent frames to decode: got {latent_frames}, need at least {minimum} (chunk {vae.tokens_chunk_size} latent frames, token_drop {token_drop}).")
    return num_chunks, pad_tokens


def _trailing_pad_frames(vae: Any, latent_frames: int, pad_tokens: int) -> int:
    """Return how many trailing pixel frames ``decode`` cuts again after padding *latent_frames* with *pad_tokens* repeats."""
    ratio_t = vae.config.temporal_compression_ratio
    intra_tail = vae.config.clip_length % ratio_t
    return sum(intra_tail if intra_tail and (latent_frames + k) % vae.tokens_chunk_size == 0 else ratio_t for k in range(pad_tokens))
