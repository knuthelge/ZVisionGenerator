"""Row and frame arithmetic of the MiniMax H3 transformer sequence, and the memory and time estimates built on it.

H3 sees one packed sequence of text rows, audio rows and video rows. The counts follow from the clip size alone, so the
geometry of a canvas, the sampler and the estimates all share these pure functions. They mirror diffusers'
``video_latent_num_frames`` and ``audio_latent_num_frames`` (checked by a contract test against the pinned release).
The estimates give an H3 clip's unified memory on MLX, its GPU and system memory on CUDA, and its expected generation time.
"""

from __future__ import annotations

from collections.abc import Sequence

from zvisiongenerator.utils.h3_ref2va import h3_reference_size
from zvisiongenerator.utils.memory_grade import CUDA_GPU_RATIOS, FITS, grade
from zvisiongenerator.utils.memory_offsets import CUDA_OFFSET_BYTES
from zvisiongenerator.utils.model_memory import GIB, CudaMemoryEstimate

__all__ = [
    "H3_AUDIO_CHANNELS",
    "H3_AUDIO_LATENTS_PER_SECOND",
    "H3_FPS",
    "H3_FRAMES_PER_CHUNK",
    "H3_LATENTS_PER_CHUNK",
    "H3_PATCH",
    "H3_REFINE_FORWARDS",
    "H3_REFINE_OVERLAP_LATENT_FRAMES",
    "H3_REFINE_SCHEDULE",
    "H3_REFINE_WINDOW_LATENT_FRAMES",
    "H3_ROW_PIXELS",
    "H3_SPATIAL_RATIO",
    "H3_TAIL_AUDIO_LATENTS",
    "H3_TAIL_FRAMES",
    "H3_TAIL_LATENT_FRAMES",
    "H3_TEXT_TOKENS",
    "H3_VISION_MERGE",
    "H3_VISION_PATCH",
    "estimate_h3_cuda_clip_memory",
    "estimate_h3_mlx_clip_memory",
    "estimate_h3_mlx_seconds",
    "h3_audio_latents",
    "h3_cuda_system_bytes",
    "h3_expected_seconds",
    "h3_frames_of_latent_frames",
    "h3_latent_frames",
    "h3_nominal_references",
    "h3_reference_block_rows",
    "h3_refine_windows",
    "h3_sequence_rows",
    "h3_upscale_keeps_transformer",
    "h3_video_rows",
]

H3_FRAMES_PER_CHUNK = 17  # a clip is 17 * n + 5 frames
H3_LATENTS_PER_CHUNK = 5  # each further 17 frames add 5 latent frames; the leading 5 frames give 2
H3_FPS = 24
H3_AUDIO_LATENTS_PER_SECOND = 40
H3_SPATIAL_RATIO = 16  # pixels per latent cell
H3_PATCH = 2  # latent cells per row, along each spatial axis
H3_ROW_PIXELS = H3_SPATIAL_RATIO * H3_PATCH  # 32 pixels per row, along each spatial axis
H3_AUDIO_CHANNELS = 2  # the mono audio VAE codes each of the two channels on its own
H3_TEXT_TOKENS = 100  # approximation of the prompt length in rows
# Qwen3-VL's image processor (the H3 processor's ``preprocessor_config.json``) cuts an image into 16-pixel patches and merges 2x2 of
# them into one token, after resizing both sides to a multiple of 16 * 2.
H3_VISION_PATCH = 16
H3_VISION_MERGE = 2
_REFERENCE_FRAMING_TOKENS = 8  # a reference's text rows besides its image tokens: the 6-token "<Picture i>: " label and the vision start and end
# An Extend with references shows the encoder its tail as one video block: the tail's 22 frames at 24 fps are read at 2 fps (two frames),
# which merge into one block of one token per 32x32 pixels of the canvas, framed by the 6-token "<Video 1>: " label, a 6-token
# "<0.2 seconds>" stamp and the vision start and end.
_TAIL_FRAMING_TOKENS = 14
H3_TAIL_FRAMES = 22  # an extension carries 17 * 1 + 5 frames of its source, the smallest valid clip
# The upscale refines the enlarged latents with the last forwards of the 8-step schedule, in overlapping windows of latent frames.
# They are code constants, not config: there is no user control, and they are tied to the stored copy's fold tables.
H3_REFINE_SCHEDULE = 8  # the schedule the refine runs the tail of, whatever the stage-1 step count
H3_REFINE_FORWARDS = 2  # forwards of that schedule's tail
H3_REFINE_WINDOW_LATENT_FRAMES = 22  # 73 frames
H3_REFINE_OVERLAP_LATENT_FRAMES = 7

# macOS (MLX) estimates: the peaks are the process's peak footprint, and the times are the fork's own measurements.
_MLX_IMAGE_MODES = ("i2v", "extend")
# The denoise phase is a line over the sequence rows through two text-to-video clips (768x448 at 22 frames, 2,526 rows; 512x320 at 124 frames, 6,434 rows). measured: h3-s, h3-5s; longer sequences are extrapolated, not measured.
_MLX_PEAK_ROWS = 6_434  # 512x320 at 124 frames: text, audio and video rows
_MLX_PEAK_BYTES = int(12.03 * GIB)  # peak of a text-to-video run at those rows
_MLX_BYTES_PER_ROW = int(186.5 * 1024)  # growth of the denoise peak per sequence row
# The conditioning phase (reference encode, vision tower, prompt encode) is set by the 4-bit text encoder. measured with 2 references: h3-5s-refs. The image modes (i2v, extend) run the same phase: not measured there.
_MLX_LOAD_PHASE_BYTES = int(15.34 * GIB)
_MLX_REFERENCE_ROWS = 12_946  # 768x448 at 124 frames: text, audio and video rows, the clip the time estimate is anchored to
_MLX_FIXED_SECONDS = 240  # load, text encode, decode and mux
_MLX_REFERENCE_SECONDS = 23 * 60  # the fork's time at the reference clip and 8 forwards
_MLX_REFERENCE_FORWARDS = 8
_MLX_LINEAR_SHARE = 0.675  # share of a forward at the reference rows that grows linearly with rows (the rest is attention)
_MLX_FORWARD_SECONDS = (_MLX_REFERENCE_SECONDS - _MLX_FIXED_SECONDS) / _MLX_REFERENCE_FORWARDS
_MLX_LINEAR_SECONDS_PER_ROW = _MLX_LINEAR_SHARE * _MLX_FORWARD_SECONDS / _MLX_REFERENCE_ROWS
_MLX_QUADRATIC_SECONDS_PER_ROW2 = (1 - _MLX_LINEAR_SHARE) * _MLX_FORWARD_SECONDS / _MLX_REFERENCE_ROWS**2

# Windows and Linux (CUDA) estimates. The GPU figures are allocated peaks (the memory the tensors held), before the CUDA offset the verdict adds; the transformer's growth with the rows is measured with the feed-forward chunked
# (the preset's ``ffn_chunk_tokens``), see below.
_CUDA_MODES = ("t2v", "i2v", "extend")
_CUDA_REFERENCE_ROWS = 15_499  # 864x480 at 124 frames
# The text encoder runs in two phases that never overlap. The decoder layers (4-bit, in system memory) stream through the GPU one at a time over
# the whole sequence, with the token embeddings kept in system memory; the vision tower is on the GPU only while it encodes the pictures, before the
# layers run, and leaves it with its output. The GPU figure of a prompt with no pictures is the layers' phase alone.
_CUDA_TEXT_ENCODER_BYTES = int(0.62 * GIB)  # the layers' phase of a short prompt; measured 0.61
# With pictures the peak is the tower's phase: a fixed part (the tower's bfloat16 weights, about 1.1 GiB, and what the encoder keeps on the GPU) plus a term per token of
# the pictures it reads. The line runs through three measured peaks (880 tokens 1.66 GiB, 3,728 tokens 2.24, 5,592 tokens 2.62) and reads 0.01 to 0.02 GiB above each. The
# layers' phase with the same pictures stayed under these peaks at every measured size (up to 5,624 rows), so the estimate takes the tower's. The tokens are those of the picture
# blocks: a keyframe's merged 2x2 patches, each reference's and its framing, and an Extend's tail block. The tower reads an Extend's tail after the references and its peak is the
# references', so summing the two reads 0.19 GiB above the measured Extend.
# measured on a 10 GB card with the encoder alone in a fresh process at a 1280x704 canvas: text only (25 rows), a keyframe (903 rows), two references (3,759), three (5,624) and two
# references with a tail (4,678). Whole jobs at 864x480, 1280x704 and 1920x1088 read 1.88 GiB (2 references) and 2.26 (3 references) over the encode stage, 0.36 GiB under the encoder alone
# at the same tokens. not measured with one reference, more than three, or a keyframe at another canvas (the same per-token term).
_CUDA_VISION_BYTES = int(1.50 * GIB)
_CUDA_VISION_BYTES_PER_TOKEN = 212 * 1024
# The streamed transformer's peak (the figure the CUDA offset the verdict adds is on top of) is one line over the sequence rows, with the feed-forward chunked: 2.12 GiB at the reference rows and 89.2 KiB per further row.
# The text front end (the context embedder and the token refiner, about 1.4 GiB of bfloat16) runs once before the forwards and is let go of, and the forward lets go of the video and audio embeddings once they are packed and attends on quantized,
# in-place rotated queries, keys and values, so none of those is on the GPU beside the blocks' activations. The attention phase of the blocks sets the allocated peak, and the lean forward (the fp32 patch projections and heads in token chunks)
# leaves it where it was, so the allocated points of the older runs still hold. The line is the least-squares line through the six transformer-stage allocated peaks of 19,272 to 52,872 rows (the stage-1 denoise of a 2-reference clip, the refine of
# upscaled clips at 19,704 rows with and without a tail or references, and at 24,050 and 52,872 rows with two references, up to the full-size window of 1920x1088), measured on a 10 GB card, each size in a fresh process on the app's own backend,
# with the intercept (1.96 GiB, free) raised so that it also covers the process's peak on the card at the two clips measured with the lean forward, the forward alone in a fresh process: (rows, allocated GiB, reserved, the process's peak with its CUDA context)
# 40,514 rows (1280x704, 124 frames, two references) 4.10 to 4.11, 4.35, 4.62; and 81,308 rows (the first pass of a 1920x1088 upscale at 481 frames, 960x544, two references) 7.44 to 7.47, 7.75 to 7.83, 8.02 to 8.10. With the Linux offset (0.40 GiB)
# the line reads 4.65 and 8.12 GiB there, 0.03 and 0.02 over the process's peak: the reserved memory runs 0.25 to 0.36 GiB over the allocated peak, a gap that grows with the rows, and the intercept carries it as a constant. The line reads 0.03 to
# 0.25 GiB over the allocated points. The reserved and process peaks of the older runs (up to 1.7 GiB over the allocated peak at 52,872 rows) are those of the forward before the lean one, whose heads fragmented the allocator, so they are not points.
# Not measured beyond 81,308 rows. Clips below 19,000 rows read up to 0.6 GiB above the line (5,184 to 9,530 rows measured), which the video decode's floor covers: the line stays below the decode's 4.7 GiB up to about 46,000 rows.
_CUDA_DIT_REFERENCE_BYTES = int(2.12 * GIB)
_CUDA_DIT_BYTES_PER_ROW = int(89.2 * 1024)  # growth of the figure per further row, with the feed-forward chunked
# A user LoRA adds to the transformer phase this many GPU bytes per byte of its file, the difference of the hold-probe brackets of h3-5s-1280-lora and h3-5s-1280. measured with one LoRA, at one size; the bracket's width allows 0 to 0.7.
# The LoRA does not lift a small clip's peak above the decode: h3-5s-864-lora peaks where h3-5s-864 does.
_CUDA_DIT_LORA_BYTES_PER_BYTE = 0.27
# The video VAE decode, weights and working set: the video VAE's weights, a term per output pixel and a small term per pixel and frame beyond _CUDA_REFERENCE_FRAMES (the latents and their copies grow with the pixel-frames). The line passes above the allocated peaks of the decode alone (the VAE's load
# and the chunked decode, with the final uint8 conversion in slices and the overlap copied), the highest of each allocated peak and the card's peak less the Linux offset, and reads 0.03 to 0.04 GiB above them. measured on a 10 GB card, each
# size in a fresh process: 864x480 4.88 GiB allocated (5.20 on the card), 1280x704 5.22 (5.53) and 1920x1088 6.02 (6.33) at 124 frames, and 6.16 (6.47) at 379 frames. The pixel-frame term is the 0.14 GiB between 124 and 379 frames at 1920x1088 (one size, so its
# dependence on the size is assumed, not measured).
_CUDA_DECODE_BASE_BYTES = int(4.63 * GIB)
_CUDA_DECODE_BYTES_PER_PIXEL = 6.85e-7 * GIB
_CUDA_DECODE_BYTES_PER_PIXEL_FRAME = 2.65e-10 * GIB  # per pixel and frame beyond _CUDA_REFERENCE_FRAMES
# The app process's system memory (anonymous plus shared pages, the highest the two summed to in one sample) of a plain clip, less the decoded frames. The text encoder's anonymous memory and the pinned transformer blocks peak at different
# moments, so the sum of their separate peaks overstates it. measured at one size: h3-5s.
_CUDA_SYSTEM_BASE_BYTES = int(15.54 * GIB)
# A user LoRA's system memory: 2.9 times the file, because the run-time merge reads the factors and holds a float copy. measured with one LoRA: h3-5s-864-lora, h3-5s-1280-lora.
_CUDA_SYSTEM_LORA_BYTES_PER_BYTE = 2.9
# The vision tower's CPU side while references are encoded. measured with references: h3-5s-refs; not measured with a keyframe (the same term).
_CUDA_VISION_SYSTEM_BYTES = int(0.71 * GIB)
# The time outside the forwards: a base (loading, text encoding, preparing the transformer, muxing and the decode's size-independent part), a term per pixel and frame, and a term per frame. measured: h3int8-5s-864, -10s-864, -14s-864, -5s-1280, -8s-1280 (pinned in tests/video/test_h3_memory.py).
# measured cold (every file H3 reads evicted from the page cache, none resident): h3int8-cold, 864x480, 5 s, 8 steps, took 191 s against the estimate's 201 s; warm runs took 189 and 199 s.
_CUDA_BASE_SECONDS = 63.8
_CUDA_DECODE_SECONDS_PER_PIXEL_FRAME = 2.49e-7
_CUDA_FRAME_SECONDS_PER_REFERENCE_FRAMES = 9.8  # per _CUDA_REFERENCE_FRAMES frames: the part of the time after the forwards that grows with the frames alone
_CUDA_REFERENCE_FRAMES = 124
# One forward on INT8 attention is a line plus a parabola over the sequence rows. measured: the five clips above and both passes of h3int8-5s-1920-upscale (14,985 to 50,160 rows).
_CUDA_FORWARD_SECONDS = 14.37  # one transformer forward at the reference rows
_CUDA_LINEAR_SHARE = 0.853  # share of that forward that grows linearly with rows (the rest is attention)
_CUDA_C1 = _CUDA_LINEAR_SHARE * _CUDA_FORWARD_SECONDS / _CUDA_REFERENCE_ROWS  # seconds per row
_CUDA_C2 = (1 - _CUDA_LINEAR_SHARE) * _CUDA_FORWARD_SECONDS / _CUDA_REFERENCE_ROWS**2  # seconds per row squared
_CUDA_IMAGE_ENCODE_SECONDS = 30  # the video VAE encoder (and the vision tower) of a keyframe or an extension tail
_CUDA_LORA_FORWARD_FACTOR = 1.08  # a user LoRA is merged at run time
# The latent upscale: the network runs unchunked, so its GPU peak is linear in the full-size latent volume ``cells = (width / 16) * (height / 16) * latent_frames``: the upscaler's fp16 weights (0.64 GiB) and a term per cell. measured with the
# network alone on a 1920x1088 target (stage-1 latents of 22, 37, 72, 112 and 142 latent frames, 179,520 to 1,158,720 cells): 1.70, 2.40, 4.04, 5.91 and 7.32 GiB allocated, 2.02, 2.76, 4.46, 6.41 and 7.88 on the card. The line passes above the
# highest of each allocated peak and the card's peak less the Linux offset (1.70, 2.40, 4.06, 6.01, 7.48) by 0.03 to 0.10 GiB. At 177 latent frames (600 frames) the card ran out of memory and spilled over, so that run is not a point; the line
# reads 9.25 GiB there, above its card peak less the offset (8.73). A later stage-only re-measurement of the same code (it superseded earlier 1600x896 numbers) added 1920x1088 at 532 and 549 frames, 8.02 and 8.26 GiB allocated, 8.62 and 8.85 on the card
# (the line reads 8.28 and 8.53), and 1600x896 at 124, 243, 379 and 481 frames: 1.85, 2.98, 4.27 and 5.23 allocated, 2.19, 3.37, 4.69 and 5.71 on the card (the line reads 1.89, 3.06, 4.39 and 5.39). No other width and height is measured.
_CUDA_UPSAMPLER_BASE_BYTES = int(0.66 * GIB)
_CUDA_UPSAMPLER_BYTES_PER_CELL = 5.95e-6 * GIB
_CUDA_LATENT_UPSCALE_SECONDS = 10  # the network: 6.7 to 10.9 s measured for 37 to 72 latent frames
_CUDA_REFINE_LOAD_SECONDS = 62  # the second load of the stored transformer copy for the refine: 35 to 62 s measured
# An upscale without review keeps the transformer loaded from stage 1 to the refine (one load, not two), so it stays on the GPU while the waveform is decoded, the latents are enlarged and the keyframes are encoded. What stays is the part outside
# the streamed blocks plus the quantization state and fold tables of the blocks, rounded up. measured: 0.49 GiB without references and 0.60 GiB with two, in the allocated memory after the stage-1 denoise of an upscale that keeps the transformer.
_CUDA_RESIDENT_TRANSFORMER_BYTES = int(0.61 * GIB)
_CUDA_AUDIO_DECODE_BYTES = GIB  # the audio VAE's 0.58 GiB of weights and a few seconds of audio
_CUDA_ENCODE_BASE_BYTES = int(1.5 * GIB)  # the keyframe encode: the video VAE's encoder (0.67 GiB in float32) and slack
_CUDA_ENCODE_BYTES_PER_PIXEL = 2 * 9.48e-7 * GIB  # one frame in float32 against the decoder's chunks in bfloat16 (twice the decode's former per-pixel term; the encode is not measured)


def h3_latent_frames(num_frames: int) -> int:
    """Return the latent frame count of a *num_frames* clip.

    Raises:
        ValueError: If *num_frames* is not of the form ``17 * n + 5``.
    """
    if num_frames < H3_LATENTS_PER_CHUNK or num_frames % H3_FRAMES_PER_CHUNK != H3_LATENTS_PER_CHUNK:
        raise ValueError(f"num_frames must be of the form {H3_FRAMES_PER_CHUNK} * n + {H3_LATENTS_PER_CHUNK}, got {num_frames}.")
    return (num_frames - H3_LATENTS_PER_CHUNK) // H3_FRAMES_PER_CHUNK * H3_LATENTS_PER_CHUNK + 2


def h3_frames_of_latent_frames(latent_frames: int) -> int:
    """Return the frame count of a clip with *latent_frames* latent frames: the inverse of :func:`h3_latent_frames`.

    Raises:
        ValueError: If *latent_frames* is not of the form ``5 * n + 2``.
    """
    if latent_frames < 2 or (latent_frames - 2) % H3_LATENTS_PER_CHUNK:
        raise ValueError(f"latent_frames must be of the form {H3_LATENTS_PER_CHUNK} * n + 2, got {latent_frames}.")
    return (latent_frames - 2) // H3_LATENTS_PER_CHUNK * H3_FRAMES_PER_CHUNK + H3_LATENTS_PER_CHUNK


def h3_refine_windows(latent_frames: int) -> tuple[tuple[int, int], ...]:
    """Return the ``(start, end)`` latent-frame windows the upscale refines, which overlap by 7 frames and are never shorter than 22.

    A clip of 22 latent frames (73 frames) or fewer is one window. A longer one gets windows of 22 latent frames
    starting every 15, and a last window pulled back to end at the last latent frame when the steps stop short of it,
    so every window is 22 long and the last may overlap its neighbour by more than 7. The plan depends on the clip
    length alone, so a seed gives the same clip on every card.
    """
    if latent_frames <= H3_REFINE_WINDOW_LATENT_FRAMES:
        return ((0, latent_frames),)
    step = H3_REFINE_WINDOW_LATENT_FRAMES - H3_REFINE_OVERLAP_LATENT_FRAMES
    starts = list(range(0, latent_frames - H3_REFINE_WINDOW_LATENT_FRAMES + 1, step))
    if starts[-1] + H3_REFINE_WINDOW_LATENT_FRAMES < latent_frames:
        starts.append(latent_frames - H3_REFINE_WINDOW_LATENT_FRAMES)
    return tuple((start, start + H3_REFINE_WINDOW_LATENT_FRAMES) for start in starts)


def h3_audio_latents(num_frames: int) -> int:
    """Return the number of audio latents that cover a *num_frames* clip."""
    return round(num_frames / H3_FPS * H3_AUDIO_LATENTS_PER_SECOND)


H3_TAIL_LATENT_FRAMES = h3_latent_frames(H3_TAIL_FRAMES)  # 7: the latent frames an extension's carried tail holds
H3_TAIL_AUDIO_LATENTS = h3_audio_latents(H3_TAIL_FRAMES)  # 37 per channel


def _cell_rows(width: int, height: int) -> int:
    """Return the rows of one latent frame of a ``width x height`` canvas.

    Raises:
        ValueError: If the canvas is not a positive multiple of 32 on both sides.
    """
    if width < 1 or height < 1 or width % H3_ROW_PIXELS or height % H3_ROW_PIXELS:
        raise ValueError(f"Canvas {width}x{height} must be a positive multiple of {H3_ROW_PIXELS}.")
    return (width // H3_ROW_PIXELS) * (height // H3_ROW_PIXELS)


def h3_video_rows(width: int, height: int, num_frames: int) -> int:
    """Return the video rows of a ``width x height x num_frames`` clip.

    Raises:
        ValueError: If the canvas is not a multiple of 32 or *num_frames* is not ``17 * n + 5``.
    """
    return h3_latent_frames(num_frames) * _cell_rows(width, height)


def h3_reference_block_rows(width: int, height: int) -> int:
    """Return the sequence rows one reference of ``width x height`` pixels adds, as prepared (see :func:`~zvisiongenerator.utils.h3_ref2va.h3_reference_size`).

    Its latent is one frame at 1/16 of the size, packed like the clip's own video rows: one row per 32x32 pixels. Its
    picture also enters the text block, as one token per merged 2x2 of the processor's 16-pixel patches (a prepared
    reference already has sides of a multiple of the processor's 32, so it keeps its size), plus its label and the vision
    start and end tokens.

    Raises:
        ValueError: If a side is not a positive multiple of 32.
    """
    latent_rows = _cell_rows(width, height)
    factor = H3_VISION_PATCH * H3_VISION_MERGE
    return latent_rows + (width // factor) * (height // factor) + _REFERENCE_FRAMING_TOKENS


def h3_nominal_references(count: int, width: int, height: int) -> tuple[tuple[int, int], ...]:
    """Return the prepared sizes of *count* references that share the aspect ratio of a ``width x height`` canvas.

    A caller that knows only how many references a job holds, not their pictures, estimates with these.

    Raises:
        ValueError: If *count* is negative, or the canvas is not positive and there is a reference.
    """
    if count < 0:
        raise ValueError(f"references must not be negative, got {count}.")
    if count and (width < 1 or height < 1):
        raise ValueError(f"Canvas {width}x{height} must be positive.")
    return (h3_reference_size(width, height),) * count if count else ()


def h3_sequence_rows(
    width: int,
    height: int,
    num_frames: int,
    *,
    keyframes: int = 0,
    tail_frames: int = 0,
    references: Sequence[tuple[int, int]] = (),
    tail_canvas: tuple[int, int] | None = None,
) -> int:
    """Return the length of the packed sequence: text, audio and video rows, plus the rows of conditioning keyframes and references.

    Each keyframe adds one latent frame of rows. An extend tail adds none to the video: its frames and audio are the first frames
    of the *num_frames* window, so *tail_frames* is only checked, not counted, except that a tail beside *references* is also shown
    to the text encoder, as one vision block of the size *tail_canvas* (the canvas by default). Each of the *references*, given as its
    prepared ``(width, height)``, adds its latent rows and its tokens of the text block (:func:`h3_reference_block_rows`).

    Raises:
        ValueError: If the canvas or frame count is invalid, *keyframes* is negative, a reference side is not a multiple of 32,
            or *tail_frames* is neither 0 nor a valid clip length within *num_frames*.
    """
    if keyframes < 0:
        raise ValueError(f"keyframes must not be negative, got {keyframes}.")
    if tail_frames:
        h3_latent_frames(tail_frames)
        if tail_frames > num_frames:
            raise ValueError(f"tail_frames ({tail_frames}) must not exceed num_frames ({num_frames}).")
    audio_rows = h3_audio_latents(num_frames) * H3_AUDIO_CHANNELS
    keyframe_rows = keyframes * _cell_rows(width, height)
    reference_rows = sum(h3_reference_block_rows(*size) for size in references)
    tail_rows = _cell_rows(*(tail_canvas or (width, height))) + _TAIL_FRAMING_TOKENS if tail_frames and references else 0
    return H3_TEXT_TOKENS + audio_rows + h3_video_rows(width, height, num_frames) + keyframe_rows + reference_rows + tail_rows


def _mlx_rows(width: int, height: int, frames: int, mode: str, references: Sequence[tuple[int, int]] = ()) -> int:
    """Return the sequence rows of a macOS clip; an image-to-video clip carries one keyframe, an extend its 22-frame tail (rows of its own only beside references, as on CUDA), and each reference its block.

    Raises:
        ValueError: If *mode* is unknown, or the canvas or frame count is invalid.
    """
    if mode != "t2v" and mode not in _MLX_IMAGE_MODES:
        raise ValueError(f"mode must be one of t2v, {', '.join(_MLX_IMAGE_MODES)}, got {mode!r}.")
    return h3_sequence_rows(width, height, frames, keyframes=1 if mode == "i2v" else 0, tail_frames=H3_TAIL_FRAMES if mode == "extend" else 0, references=references)


def estimate_h3_mlx_clip_memory(width: int, height: int, frames: int, *, mode: str = "t2v", references: Sequence[tuple[int, int]] = ()) -> int:
    """Estimate the peak unified memory, in bytes, of an H3 clip on macOS.

    The denoise phase peaks at 12.03 GiB for a clip of 6,434 rows (512x320, 124 frames) and grows by 186.5 KiB per row.
    Text-to-video streams the text encoder, so that is its peak. The image modes, and any clip with *references* (the
    prepared ``(width, height)`` of each; their rows count, see :func:`h3_sequence_rows`), run in stages, each holding one
    component: the conditioning phase (keyframe encode, vision tower and prompt encode) peaks at 15.34 GiB, and the
    denoise phase also holds the keyframe and reference rows. The peak is the larger of the two.

    Raises:
        ValueError: If *mode* is unknown, or the canvas or frame count is invalid.
    """
    rows = _mlx_rows(width, height, frames, mode, references)
    denoise = _MLX_PEAK_BYTES + _MLX_BYTES_PER_ROW * (rows - _MLX_PEAK_ROWS)
    return int(max(denoise, _MLX_LOAD_PHASE_BYTES) if mode in _MLX_IMAGE_MODES or references else denoise)


def estimate_h3_mlx_seconds(width: int, height: int, frames: int, *, forwards: int, mode: str = "t2v", references: Sequence[tuple[int, int]] = ()) -> int:
    """Estimate the generation time, in seconds, of an H3 clip on macOS (calibrated to the fork's own timing, not measured by the bench).

    A fixed 240 s plus, per forward, a term linear and a term quadratic in the sequence rows, calibrated to the
    fork's 23 minutes for 768x448 at 124 frames and 8 forwards, at the rows of the clip including its *references*. It excludes the one-time weight preparation.

    Raises:
        ValueError: If *forwards* is below 1, *mode* is unknown, or the canvas or frame count is invalid.
    """
    if forwards < 1:
        raise ValueError(f"forwards must be at least 1, got {forwards}.")
    rows = _mlx_rows(width, height, frames, mode, references)
    return round(_MLX_FIXED_SECONDS + forwards * (_MLX_LINEAR_SECONDS_PER_ROW * rows + _MLX_QUADRATIC_SECONDS_PER_ROW2 * rows**2))


def _cuda_rows(width: int, height: int, frames: int, mode: str, references: Sequence[tuple[int, int]] = (), *, tail_canvas: tuple[int, int] | None = None) -> int:
    """Return the sequence rows of a CUDA clip; only an image-to-video clip carries a keyframe (an extension's tail adds no rows, but with references it enters the text block at the size *tail_canvas*), and each reference its block.

    Raises:
        ValueError: If *mode* is unknown, or the canvas or frame count is invalid.
    """
    if mode not in _CUDA_MODES:
        raise ValueError(f"mode must be one of {', '.join(_CUDA_MODES)}, got {mode!r}.")
    return h3_sequence_rows(width, height, frames, keyframes=1 if mode == "i2v" else 0, tail_frames=H3_TAIL_FRAMES if mode == "extend" else 0, references=references, tail_canvas=tail_canvas)


def _cuda_vision_tokens(width: int, height: int, mode: str, references: Sequence[tuple[int, int]]) -> int:
    """Return the tokens the text encoder's vision tower reads: an image-to-video clip's keyframe at the ``width x height`` canvas, each reference's merged patches and framing, and an Extend's tail block at the canvas."""
    factor = H3_VISION_PATCH * H3_VISION_MERGE
    tokens = _cell_rows(width, height) if mode == "i2v" else 0
    tokens += sum((ref_width // factor) * (ref_height // factor) + _REFERENCE_FRAMING_TOKENS for ref_width, ref_height in references)
    if mode == "extend" and references:
        tokens += _cell_rows(width, height) + _TAIL_FRAMING_TOKENS
    return tokens


def _cuda_text_encoder_bytes(width: int, height: int, mode: str, references: Sequence[tuple[int, int]]) -> float:
    """Return the GPU peak of the text encoder at the ``width x height`` canvas stage 1 works at: with pictures the vision tower's phase (its fixed part and the tokens of the pictures), else the decoder layers' phase."""
    if not _cuda_vision(mode, references):
        return _CUDA_TEXT_ENCODER_BYTES
    return _CUDA_VISION_BYTES + _CUDA_VISION_BYTES_PER_TOKEN * _cuda_vision_tokens(width, height, mode, references)


def _cuda_vision(mode: str, references: Sequence[tuple[int, int]]) -> bool:
    """Return whether the text encoder runs with its vision tower: an image-to-video clip has a keyframe, and any clip with references shows them."""
    return mode == "i2v" or bool(references)


def _stage_one_size(width: int, height: int, *, upscale: bool) -> tuple[int, int]:
    """Return the canvas the transformer and the decode work at: half the target size when it is upscaled."""
    return (width // 2, height // 2) if upscale else (width, height)


def h3_cuda_system_bytes(*, loras_bytes: int = 0, frame_bytes: int = 0, vision: bool = False) -> int:
    """Return the peak system memory of an H3 clip on CUDA: the base, the vision tower (keyframes or references), the user LoRAs and the decoded frames.

    Args:
        loras_bytes: Total size of the user LoRA files.
        frame_bytes: The decoded frames of the clip.
        vision: Whether keyframes or references are encoded, which keeps the text encoder's vision tower resident.
    """
    return int(_CUDA_SYSTEM_BASE_BYTES + (_CUDA_VISION_SYSTEM_BYTES if vision else 0) + _CUDA_SYSTEM_LORA_BYTES_PER_BYTE * loras_bytes + frame_bytes)


def _cuda_decode_bytes(width: int, height: int, frames: int) -> float:
    """Return the GPU peak of the video VAE decode of a ``width x height x frames`` clip: the base, a term per pixel and a term per pixel and frame beyond the reference clip's."""
    return _CUDA_DECODE_BASE_BYTES + _CUDA_DECODE_BYTES_PER_PIXEL * width * height + _CUDA_DECODE_BYTES_PER_PIXEL_FRAME * width * height * max(0, frames - _CUDA_REFERENCE_FRAMES)


def _cuda_upsampler_bytes(width: int, height: int, frames: int) -> float:
    """Return the GPU peak of the latent upscaler on a ``width x height x frames`` output: linear in the full-size latent volume."""
    cells = (width // H3_SPATIAL_RATIO) * (height // H3_SPATIAL_RATIO) * h3_latent_frames(frames)
    return _CUDA_UPSAMPLER_BASE_BYTES + _CUDA_UPSAMPLER_BYTES_PER_CELL * cells


def _cuda_refine_rows(width: int, height: int, frames: int, mode: str, references: Sequence[tuple[int, int]]) -> int:
    """Return the sequence rows of the largest refine window of an upscaled *frames*-frame clip at ``width x height``.

    The refine reuses the text embeddings of stage 1, which saw an extension's tail halved, so its tail block stays at half size.
    """
    window_frames, _windows = _refine_windows_of(frames)
    return _cuda_rows(width, height, window_frames, mode, references, tail_canvas=_stage_one_size(width, height, upscale=True))


def _refine_windows_of(frames: int) -> tuple[int, int]:
    """Return ``(window frames, windows)`` of the refine of a *frames*-frame clip: the pixel frames of its largest window and how many windows there are.

    Raises:
        ValueError: If *frames* is not ``17 * n + 5``.
    """
    windows = h3_refine_windows(h3_latent_frames(frames))
    return h3_frames_of_latent_frames(max(end - start for start, end in windows)), len(windows)


def estimate_h3_cuda_clip_memory(
    width: int,
    height: int,
    frames: int,
    *,
    mode: str = "t2v",
    loras_bytes: int = 0,
    upscale: bool = False,
    keep_transformer: bool = False,
    references: Sequence[tuple[int, int]] = (),
) -> CudaMemoryEstimate:
    """Estimate the peak GPU and system memory of an H3 clip on a CUDA machine, before the CUDA offset the verdict adds.

    The stages never overlap, so the GPU peak is the largest of the text encoder (its vision tower's phase when it reads a
    keyframe or references), the streamed transformer at the sequence's rows (user LoRAs add 0.27 times their size), the video
    decode at the output size, and, when upscaling, the latent upscaler and the transformer again for the refine. An upscaled clip (an
    ``"extend"`` window too) renders stage 1 at half size; the refine works in windows of at most
    73 frames at the full size, so its rows are those of the largest window. An extension's carried tail is shown to the text
    encoder at half size, and the refine reuses those embeddings, so its tail block is half-size in both passes. References keep their own size and are held
    in every pass, so their rows (:func:`h3_reference_block_rows`) are in each, and they load the vision tower in any mode. The latent upscaler grows linearly with
    the full-size latent volume. The full-size keyframe encode of an image mode stays below the decode, so it is not a
    stage of its own. System memory is the base, the vision tower, the LoRAs (2.9 times their size) and the decoded output frames.

    With *keep_transformer* the upscale keeps the transformer loaded from stage 1 to the refine, so the audio decode, the
    latent upscaler and the keyframe encode (an image-to-video clip) run beside its resident part, and each of their peaks
    adds it.

    Args:
        width: Output width in pixels (the enlarged size when *upscale*).
        height: Output height in pixels.
        frames: Output frame count (an extension's window, with its carried tail).
        mode: ``"t2v"``, ``"i2v"`` or ``"extend"``.
        loras_bytes: Total size of the user LoRA files.
        upscale: Whether the clip is enlarged 2x with the latent upscaler.
        keep_transformer: Whether the upscale keeps the transformer loaded between its two passes (no review; see
            :func:`h3_upscale_keeps_transformer`). Ignored without *upscale*.
        references: The prepared ``(width, height)`` of each reference image.

    Raises:
        ValueError: If *mode* is unknown, or the canvas, frame count or a reference size is invalid.
    """
    work_width, work_height = _stage_one_size(width, height, upscale=upscale)
    rows = _cuda_rows(work_width, work_height, frames, mode, references)
    lora = _CUDA_DIT_LORA_BYTES_PER_BYTE * loras_bytes
    vision = _cuda_vision(mode, references)
    text_encoder = _cuda_text_encoder_bytes(work_width, work_height, mode, references)
    transformer = _CUDA_DIT_REFERENCE_BYTES + _CUDA_DIT_BYTES_PER_ROW * (rows - _CUDA_REFERENCE_ROWS) + lora
    decode = _cuda_decode_bytes(width, height, frames)
    stages = [text_encoder, transformer, decode]
    if upscale:
        stages.append(_cuda_upsampler_bytes(width, height, frames))
        refine_rows = _cuda_refine_rows(width, height, frames, mode, references)
        stages.append(_CUDA_DIT_REFERENCE_BYTES + _CUDA_DIT_BYTES_PER_ROW * (refine_rows - _CUDA_REFERENCE_ROWS) + lora)
        if keep_transformer:
            resident = _CUDA_RESIDENT_TRANSFORMER_BYTES  # user LoRAs sit in the streamed blocks (CPU) and are merged into the token refiner, which runs before the forwards and is not resident
            stages.append(_CUDA_AUDIO_DECODE_BYTES + resident)
            stages.append(_cuda_upsampler_bytes(width, height, frames) + resident)
            if mode == "i2v":
                stages.append(_CUDA_ENCODE_BASE_BYTES + _CUDA_ENCODE_BYTES_PER_PIXEL * width * height + resident)
    return CudaMemoryEstimate(
        gpu_bytes=int(max(stages)),
        system_bytes=h3_cuda_system_bytes(loras_bytes=loras_bytes, frame_bytes=frames * width * height * 3, vision=vision),
    )


def _cuda_forward_seconds(rows: int) -> float:
    """Return the seconds of one transformer forward over *rows* rows: a linear and a quadratic (attention) term."""
    return _CUDA_C1 * rows + _CUDA_C2 * rows**2


def h3_expected_seconds(
    width: int,
    height: int,
    frames: int,
    *,
    forwards: int,
    mode: str = "t2v",
    loras: bool = False,
    upscale: bool = False,
    platform: str = "cuda",
    keep_transformer: bool = False,
    references: Sequence[tuple[int, int]] = (),
) -> int:
    """Estimate the generation time, in seconds, of an H3 clip; it excludes the one-time weight preparation.

    On CUDA: a fixed base of about a minute, the decode and export at the output size, one linear-plus-quadratic
    term per forward (8% more with a user LoRA) and 30 s to encode a keyframe or an extension tail. When upscaling, the
    *forwards* run at half size, and the latent upscale, the transformer's second load and the refine's forwards (two per
    window, at the rows of the largest window) are added, with a second keyframe encode at the full size for an image mode.
    An upscale that keeps the transformer loaded between its passes (*keep_transformer*) has no second load. The rows of the
    *references* are in every forward, and a text-to-video clip with references also pays the encode once (they are encoded in stage 1 only).
    On ``"mlx"`` it is :func:`estimate_h3_mlx_seconds`.

    Args:
        width: Output width in pixels (the enlarged size when *upscale*).
        height: Output height in pixels.
        frames: Output frame count (an extension's window).
        forwards: Transformer forwards of the run (of stage 1 when upscaling).
        mode: ``"t2v"``, ``"i2v"`` or ``"extend"``.
        loras: Whether a user LoRA is applied.
        upscale: Whether the clip is enlarged 2x with the latent upscaler (CUDA only).
        platform: ``"cuda"`` or ``"mlx"``.
        keep_transformer: Whether the upscale loads the transformer once for both passes (see :func:`h3_upscale_keeps_transformer`).
        references: The prepared ``(width, height)`` of each reference image.

    Raises:
        ValueError: If *forwards* is below 1, *platform* or *mode* is unknown, or the canvas, frame count or a reference size is invalid.
    """
    if forwards < 1:
        raise ValueError(f"forwards must be at least 1, got {forwards}.")
    if platform == "mlx":
        return estimate_h3_mlx_seconds(width, height, frames, forwards=forwards, mode=mode, references=references)
    if platform != "cuda":
        raise ValueError(f"platform must be cuda or mlx, got {platform!r}.")
    work_width, work_height = _stage_one_size(width, height, upscale=upscale)
    rows = _cuda_rows(work_width, work_height, frames, mode, references)
    lora_factor = _CUDA_LORA_FORWARD_FACTOR if loras else 1
    seconds = _CUDA_BASE_SECONDS + _CUDA_DECODE_SECONDS_PER_PIXEL_FRAME * width * height * frames + _CUDA_FRAME_SECONDS_PER_REFERENCE_FRAMES * frames / _CUDA_REFERENCE_FRAMES
    seconds += forwards * _cuda_forward_seconds(rows) * lora_factor
    if mode != "t2v":
        seconds += _CUDA_IMAGE_ENCODE_SECONDS * (2 if upscale else 1)  # an upscale encodes the images again at the full size
    elif references:
        seconds += _CUDA_IMAGE_ENCODE_SECONDS  # the references are encoded once, in stage 1
    if upscale:
        _window_frames, windows = _refine_windows_of(frames)
        refine_forwards = H3_REFINE_FORWARDS * windows
        seconds += (
            _CUDA_LATENT_UPSCALE_SECONDS
            + (0 if keep_transformer else _CUDA_REFINE_LOAD_SECONDS)
            + refine_forwards * _cuda_forward_seconds(_cuda_refine_rows(width, height, frames, mode, references)) * lora_factor
        )
    return round(seconds)


def h3_upscale_keeps_transformer(width: int, height: int, frames: int, gpu_bytes: int, *, mode: str = "t2v", loras_bytes: int = 0, references: Sequence[tuple[int, int]] = ()) -> bool:
    """Return whether an upscale without review can keep the transformer loaded between its two passes on a card of *gpu_bytes*.

    The single load skips the second load of the stored copy, but the transformer's resident part then sits beside the audio
    decode, the latent upscaler and the keyframe encode. It is used where the estimate of that flow, with the CUDA offset, stays on
    the ``fits`` line of :func:`~zvisiongenerator.utils.memory_grade.grade`; a clip that would not fit loads
    twice. The backend and the estimates both ask this, so they agree.

    Args:
        width: Output width in pixels (the enlarged size).
        height: Output height in pixels.
        frames: Output frame count.
        gpu_bytes: The card's memory.
        mode: ``"t2v"``, ``"i2v"`` or ``"extend"`` (an Extend's window, with the full-size tail encoded before the transformer loads).
        loras_bytes: Total size of the user LoRA files.
        references: The prepared ``(width, height)`` of each reference image.

    Raises:
        ValueError: If *mode* is unknown, or the canvas, frame count or a reference size is invalid.
    """
    estimate = estimate_h3_cuda_clip_memory(width, height, frames, mode=mode, loras_bytes=loras_bytes, upscale=True, keep_transformer=True, references=references)
    # Only the GPU decides here. System memory does not differ between the flows: the kept transformer loads where the first
    # load did (after the encoders have let go), and the stages it stays through hold less than the denoise, which the base
    # system figure already covers.
    return grade(estimate.gpu_bytes + CUDA_OFFSET_BYTES, gpu_bytes, CUDA_GPU_RATIOS) == FITS
