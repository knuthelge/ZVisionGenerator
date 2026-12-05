"""macOS video backends — LTX (ltx-pipelines-mlx)."""

from __future__ import annotations

import contextlib
import functools
import importlib
import os
import tempfile
import weakref
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from zvisiongenerator.backends.mac.download_plan import MLX_LM_ALLOW_PATTERNS
from zvisiongenerator.backends.mac.memory import memory_size_bytes, mlx_cache_limit
from zvisiongenerator.core.video_types import ExtendSegment
from zvisiongenerator.utils.audio_track import read_track, window_waveform
from zvisiongenerator.utils.hf_snapshot import pack_for_reference, snapshot_with
from zvisiongenerator.utils.model_files import find_local_model_dir, ltx_mlx_bundled_text_encoder
from zvisiongenerator.utils.paths import parse_huggingface_repo_reference
from zvisiongenerator.utils.input_images import upright_image_copies
from zvisiongenerator.utils.video_extend import CARRY_FRAMES, EXTEND_FRAME_STEP, audio_lead_samples, carry_latent_frames, cut_window_audio, window_audio_cut, window_frames
from zvisiongenerator.utils.lora_files import readable_lora_files
from zvisiongenerator.utils.video_model_detect import VideoModelInfo, detect_video_model
from zvisiongenerator.utils.video_splice import build_segment_command, color_filter, write_pcm16_wav
from zvisiongenerator.utils.upscale import VIDEO_UPSCALE_FACTOR
from zvisiongenerator.utils.video_tail import read_source_tail, stream_frames
from zvisiongenerator.utils.video_upscale import ltx_upscale_problem, upscale_progress_units

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

    import numpy as np

    from zvisiongenerator.core.video_types import AudioTrack, ExtendSource
    from zvisiongenerator.downloads.target import HubFiles

# Pixels per latent cell of the video VAE encoder.
_LATENT_PIXELS = 32
# Channel count of the LTX video and audio token streams.
_LATENT_CHANNELS = 128
# Macs reporting at most this much unified memory stream the transformer blocks under ``--low-memory``.
# A Mac sold as "24 GB" reports exactly 24 GiB (25769803776 bytes), so the comparison is inclusive.
# Larger Macs do not stream: streaming lowers the memory held while denoising but not the peak, which is set
# while the text encoder loads, and it slows LoRA runs.
_LOW_RAM_THRESHOLD_BYTES = 24 * 1024**3
# Environment variable the vendored pipeline reads, while it loads the transformer, to pick the compute dtype.
_COMPUTE_DTYPE_ENV = "LTX2_COMPUTE_DTYPE"
# The pipeline computes in float32 unless told otherwise. float16 is faster per step on Apple Silicon with
# near-identical output, so a generation uses it unless the user has set the variable themselves.
_DEFAULT_COMPUTE_DTYPE = "float16"
# Environment variable the vendored pipeline reads, when it is constructed, to fuse LoRAs into the weights or attach them.
_LORA_MODE_ENV = "LTX2_LORA_MODE"
# The family LoRAs are loaded for, as the LoRA key normaliser names it.
_LORA_FAMILY = "ltx"
# Fusing re-quantizes the q4/q8 weights, which loses most of a small LoRA's update; run-time adapters keep it at about
# the same speed. A pipeline is built with unfused LoRAs unless the user has set the variable themselves.
_DEFAULT_LORA_MODE = "unfused"
# Sample rate the audio VAE encoder reads.
_AUDIO_ENCODER_RATE = 16000
# The two-stage upscale renders its first stage at half size, so a clip it works on has sides that are a multiple of this.
_TWO_STAGE_GRID = 64
# A file upscale encodes the clip in tiles of this many pixels and frames, with this much overlap. The encoder's own tiles
# (768 px, 80 frames) make the encode the largest step of an upscale; these keep it below the decode, at no visible cost.
_UPSCALE_ENCODE_TILE_PIXELS = 512
_UPSCALE_ENCODE_TILE_FRAMES = 48
_UPSCALE_ENCODE_OVERLAP_PIXELS = 64
_UPSCALE_ENCODE_OVERLAP_FRAMES = 16


def _use_low_ram_streaming(low_memory: bool, memory_bytes: int | None, threshold_bytes: int = _LOW_RAM_THRESHOLD_BYTES) -> bool:
    """Return whether the transformer should be streamed from disk.

    Args:
        low_memory: Whether the low-memory mode is requested.
        memory_bytes: Total unified memory in bytes, or ``None`` when unknown.
        threshold_bytes: Largest memory size, inclusive, that still streams.

    Returns:
        True only when ``low_memory`` is set and ``memory_bytes`` is known and within the threshold.
    """
    return low_memory and memory_bytes is not None and memory_bytes <= threshold_bytes


@dataclass(frozen=True)
class _LtxModel:
    """Handle returned by ``load_model``: a pipeline plus the settings generation needs.

    Attributes:
        pipeline: ``BasePipeline`` (one-stage) or ``A2VidDistilledPipeline`` (two-stage upscale; it is the distilled pipeline
            and generates its own sound unless a track is given).
        frame_rate: Frames per second used for positions, audio length and the muxed output.
        upscale: Whether ``pipeline`` is the two-stage upscale pipeline.
        low_ram_streaming: Whether the pipeline streams the transformer blocks, which also needs
            the MLX buffer cache disabled for the duration of each generation.
        ltx25: Whether the loaded pack is an LTX-2.5 pack (it bundles its own Gemma 4 text encoder).
    """

    pipeline: Any
    frame_rate: float
    upscale: bool
    low_ram_streaming: bool
    ltx25: bool = False


def _snapshot_download(repo_id: str, revision: str, allow_patterns: list[str] | None = None) -> str:
    """Download the *revision* snapshot of *repo_id* (only *allow_patterns* when given) and return its local folder."""
    from huggingface_hub import snapshot_download

    return snapshot_download(repo_id, revision=revision, allow_patterns=allow_patterns)


def _resolve_model_dir(
    model_path: str,
    *,
    packs: Mapping[str, HubFiles],
    find_local_dir: Callable[[str], Path | None] | None = None,
    download: Callable[..., str] | None = None,
    allow_patterns: Sequence[str] | None = None,
) -> str:
    """Resolve a model reference to the local folder the vendored pipeline loads.

    The vendored pipeline downloads by repo id and cannot take a revision or a file list, so a pinned reference is
    resolved here. A reference to a pinned MLX pack of *packs* (its repo id in any letter case, with or without its
    pinned revision) is exactly its listed files at its revision: a cached snapshot that holds them all, otherwise a
    download of just those files. Any other pinned reference is the complete cached snapshot when there is one,
    otherwise a download of that revision (only *allow_patterns* of it when given).

    Args:
        model_path: Local path or HuggingFace repo id, optionally ``@revision``.
        packs: The pinned MLX packs, each with the files the app loads.
        find_local_dir: Cache lookup returning the complete snapshot folder or ``None``; defaults to ``find_local_model_dir``.
        download: Called as ``download(repo_id=..., revision=...[, allow_patterns=...])`` to fetch the snapshot; defaults to the Hub download.
        allow_patterns: The patterns a download of a reference that is no pack is limited to; the whole revision when ``None``.

    Returns:
        The snapshot folder for a pinned reference or a pack. An unpinned reference to no pack, or a local path, comes back unchanged.

    Raises:
        FileNotFoundError: If a pinned pack's folder lacks a listed file after the download.
    """
    if Path(model_path).expanduser().is_dir():
        return model_path
    download = _snapshot_download if download is None else download
    pack = pack_for_reference(packs, model_path)
    if pack is not None:
        folder = snapshot_with(pack, download)
        missing = [name for name in pack.files if not (folder / name).is_file()]
        if missing:
            raise FileNotFoundError(f"{pack.repo_id}@{pack.revision} has no {', '.join(missing)}; the pinned file list in the model metadata does not match that revision.")
        return str(folder)
    reference = parse_huggingface_repo_reference(model_path)
    if reference is None or reference.revision is None:
        return model_path
    find_local_dir = find_local_model_dir if find_local_dir is None else find_local_dir
    local = find_local_dir(model_path)
    if local is not None:
        return str(local)
    patterns = {} if allow_patterns is None else {"allow_patterns": list(allow_patterns)}
    return str(download(repo_id=reference.repo_id, revision=reference.revision, **patterns))


def _text_encoder_options(model_dir: str, text_encoder: str | None) -> dict[str, str]:
    """Return the pipeline's ``gemma_model_id`` argument: the local folder of the configured Gemma 3 reference *text_encoder*, fetched with the files ``mlx_lm`` loads.

    Empty (the pipeline's own default applies) when no reference is configured, *model_dir* is not a local folder yet
    (the pipeline downloads it, and decides then what text encoder it needs) or the folder bundles its own text encoder.
    """
    folder = Path(model_dir)
    if text_encoder is None or not folder.is_dir() or ltx_mlx_bundled_text_encoder(folder) is not None:
        return {}
    return {"gemma_model_id": _resolve_model_dir(text_encoder, packs={}, allow_patterns=MLX_LM_ALLOW_PATTERNS)}


class _TwoStageProgress:
    """Adapt upstream's per-stage ``on_step`` hook to cumulative upscale progress events.

    An LTX pipeline's duck-typed ``stepwise`` slot is called once per denoising stage
    through ``bind(...)``, which must return that loop's ``on_step`` callable. This adapter
    occupies the slot; it relies on an internal hook pinned to the vendored release.
    It never touches the decoder block, so the VAE decoder is not kept resident.
    """

    def __init__(self, callback: Callable[[dict[str, Any]], None], *, stage2_total: int) -> None:
        self._callback = callback
        self._stage2_total = stage2_total
        self._stage1_total = 0

    def bind(self, *, stage: int | None = None, **_: Any) -> Callable[[int, int, Any, float], None]:
        """Return the ``on_step`` callable for one denoising stage.

        Args:
            stage: 1 or ``None`` for the half-resolution stage, 2 for the refinement stage.
            **_: Latent geometry and decoder arguments supplied by the pipeline; unused.

        Returns:
            Callable invoked as ``on_step(step_idx, total, video_x0, sigma)`` with a 0-based index.
        """
        if stage == 2:

            def on_stage_2(step_idx: int, _total: int, _x0: Any, _sigma: float) -> None:
                self._callback(
                    {
                        "phase": "video_upscale_stage_2",
                        "current_step": self._stage1_total + step_idx + 1,
                        "total_steps": self._stage1_total + self._stage2_total,
                    }
                )

            return on_stage_2

        def on_stage_1(step_idx: int, total: int, _x0: Any, _sigma: float) -> None:
            self._stage1_total = total
            self._callback(
                {
                    "phase": "video_upscale_stage_1",
                    "current_step": step_idx + 1,
                    "total_steps": total + self._stage2_total,
                }
            )

        return on_stage_1


@dataclass(frozen=True)
class _Carry:
    """The source's tail, encoded and patchified, pinned at the start of the extension window.

    Attributes:
        video_tokens: Patchified video latent of the carried frames, ``(1, latent_frames * H * W, 128)``.
        video_tokens_half: The same frames encoded at half the size, pinned in the first stage of a two-stage extension,
            or ``None`` when the carry is for a one-stage extension.
        audio_tokens: Patchified audio latent of the carried frames, ``(1, audio_token_count, 128)``, or ``None``
            when the source is silent.
        latent_frames: Latent frames the video tokens fill.
        audio_token_count: Audio tokens the carried frames span at the source's frame rate.
    """

    video_tokens: Any
    audio_tokens: Any | None
    latent_frames: int
    audio_token_count: int
    video_tokens_half: Any | None = None


@dataclass(frozen=True)
class _SegmentTarget:
    """Where the extension window's decode goes and how it is cut.

    Attributes:
        video_path: The segment's video file.
        width: Frame width of the segment (the source's displayed width).
        height: Frame height of the segment (the source's displayed height).
        audio_path: The segment's WAV file, or ``None`` when no audio is wanted.
        extend_frames: New frames that are written.
        fps_text: The source's frame rate as ffprobe writes it, passed to the encoder unchanged.
        color_space: The source's colour space tag.
        color_primaries: The source's colour primaries tag.
        color_trc: The source's transfer characteristics tag.
    """

    video_path: Path
    width: int
    height: int
    audio_path: Path | None
    extend_frames: int
    fps_text: str
    color_space: str | None = None
    color_primaries: str | None = None
    color_trc: str | None = None


def _one_stage_progress(callback: Callable[[dict[str, Any]], None] | None) -> Callable[[int, int, Any, float], None] | None:
    """Return a denoise-loop ``on_step`` that emits 1-based ``video_generate`` progress, or ``None``."""
    if callback is None:
        return None

    def on_step(step_idx: int, total: int, _x0: Any, _sigma: float) -> None:
        callback({"phase": "video_generate", "current_step": step_idx + 1, "total_steps": total})

    return on_step


def _image_anchors(image_path: str, end_image_path: str | None) -> list[tuple[str, int]]:
    """Return the ``(path, pixel frame)`` of each image the clip is pinned to: the first frame, and the last (``-1``) when set."""
    return [(image_path, 0)] if end_image_path is None else [(image_path, 0), (end_image_path, -1)]


def _conditioning_inputs(image_path: str, end_image_path: str | None) -> list:
    """Return the vendored ``ImageConditioningInput`` of each image the clip is pinned to, at full strength."""
    from ltx_pipelines_mlx.utils.args import ImageConditioningInput

    return [ImageConditioningInput.at(path, frame, 1.0) for path, frame in _image_anchors(image_path, end_image_path)]


def _conditioning_latent(cond: Any) -> Any:
    """Return the latent a video conditioning holds: a first-frame one replaces latent frame 0, a keyframe one is appended."""
    return cond.keyframe_latent if hasattr(cond, "keyframe_latent") else cond.clean_latent


def _image_conditionings(pipe: Any, image_path: str, latent_shape: tuple[int, int, int], fps: float, *, num_frames: int, end_image_path: str | None = None) -> list:
    """Encode the first-frame image, and the last-frame image when given, into video conditionings, materialized before the encoder is freed."""
    import mlx.core as mx
    from ltx_pipelines_mlx.utils._orchestration import combined_image_conditionings
    from ltx_pipelines_mlx.utils.args import resolve_frame_indices

    _, H, W = latent_shape
    images = pipe.image_conditioner.resolve_crf(resolve_frame_indices(_conditioning_inputs(image_path, end_image_path), num_frames))

    def _encode(encoder: Any) -> list:
        conds = combined_image_conditionings(
            images,
            enc_h=H * _LATENT_PIXELS,
            enc_w=W * _LATENT_PIXELS,
            spatial_dims=latent_shape,
            video_encoder=encoder,
            frame_rate=fps,
        )
        # MLX graph evaluation: materialize the conditionings before the encoder is freed.
        mx.eval(*(_conditioning_latent(cond) for cond in conds))
        return conds

    return pipe.image_conditioner(_encode, free_after=pipe.low_memory)


def _encode_carry(pipe: Any, source: ExtendSource, frames: Any, *, fps: float, carry_audio: bool = True, half: bool = False) -> _Carry:
    """Encode a clip's tail frames, and the sound under them when the clip has any and *carry_audio* is set, into pinnable tokens.

    The video goes through the VAE encoder; the audio is read from the file at the tail's own position and goes
    through the audio encoder, then is fitted to the tail's token count before it is patchified.

    Args:
        pipe: The loaded LTX pipeline.
        source: The clip the tail comes from; its size, frame rate and audio decide the encoding.
        frames: The tail as uint8 RGB frames of shape ``(count, height, width, 3)``.
        fps: Frame rate of the clip, used for the audio token count and the audio position.
        carry_audio: Whether to encode the tail's sound; off when an audio track holds the whole window's sound instead.
        half: Whether to also encode the tail at half the size, for the first stage of a two-stage extension. Both sizes go
            through one load of the encoder.

    Returns:
        The encoded carry; ``audio_tokens`` is ``None`` for a silent source or without *carry_audio*, and
        ``video_tokens_half`` is ``None`` without *half*.

    Raises:
        RuntimeError: If the source has audio that cannot be read.
    """
    import mlx.core as mx
    from ltx_core_mlx.utils.memory import aggressive_cleanup
    from ltx_pipelines_mlx.extend_distilled import carry_audio_tokens
    from ltx_pipelines_mlx.retake import encode_video_tensor
    from ltx_pipelines_mlx.utils.media_io import video_preprocess

    low_memory = pipe.low_memory
    count = len(frames)

    sizes = [(source.height, source.width)]
    if half:
        sizes.append((source.height // 2, source.width // 2))
    video_tensors = [video_preprocess(list(frames), height, width) for height, width in sizes]

    def _encode_video(encoder: Any) -> list[Any]:
        latents = []
        for video_tensor in video_tensors:
            latent = encode_video_tensor(encoder, video_tensor)
            mx.eval(latent)
            latents.append(latent)
        return latents

    video_latents = pipe.image_conditioner(_encode_video, free_after=low_memory)
    video_tokens, *half_tokens = (pipe.video_patchifier.patchify(latent)[0] for latent in video_latents)
    mx.eval(video_tokens, *half_tokens)
    if low_memory:
        aggressive_cleanup()

    audio_token_count = carry_audio_tokens(fps, count)
    audio_tokens = _encode_carry_audio(pipe, source, count, fps, audio_token_count) if carry_audio and source.has_audio else None
    return _Carry(
        video_tokens=video_tokens,
        audio_tokens=audio_tokens,
        latent_frames=carry_latent_frames(),
        audio_token_count=audio_token_count,
        video_tokens_half=half_tokens[0] if half_tokens else None,
    )


def _encode_carry_audio(pipe: Any, source: ExtendSource, count: int, fps: float, token_count: int) -> Any:
    """Return the patchified audio latent of a clip's last ``count`` frames, shape ``(1, token_count, 128)``.

    Raises:
        RuntimeError: If the audio cannot be read from the file.
    """
    from ltx_core_mlx.utils.audio import load_audio

    start_time = source.video_start + (source.frame_count - count) / fps
    audio = load_audio(source.path, target_sample_rate=_AUDIO_ENCODER_RATE, start_time=start_time, max_duration=count / fps)
    if audio is None:
        raise RuntimeError(f"Could not read the audio of {source.path} to continue it.")
    return _encode_audio_tokens(pipe, audio.waveform, audio.sample_rate, token_count)


def _encode_track_audio(pipe: Any, waveform: np.ndarray, token_count: int) -> Any:
    """Return the patchified audio latent of an audio track's *waveform*, shape ``(1, token_count, 128)``.

    Args:
        pipe: The loaded LTX pipeline.
        waveform: Stereo float32 audio of shape ``(2, samples)`` at the audio encoder's rate.
        token_count: The clip's audio token count; the latent is padded with zeros or trimmed to it.
    """
    import mlx.core as mx

    return _encode_audio_tokens(pipe, mx.array(waveform)[None], _AUDIO_ENCODER_RATE, token_count)


def _encode_audio_tokens(pipe: Any, waveform: Any, sample_rate: int, token_count: int) -> Any:
    """Encode a waveform ``(1, channels, samples)`` with the audio VAE and return its tokens fitted to ``(1, token_count, 128)``."""
    import mlx.core as mx
    from ltx_core_mlx.model.audio_vae import encode_audio
    from ltx_core_mlx.utils.memory import aggressive_cleanup
    from ltx_pipelines_mlx.extend_distilled import fit_audio_latent

    def _encode_audio(encoder: Any, processor: Any) -> Any:
        latent = encode_audio(waveform, sample_rate, encoder, processor)
        mx.eval(latent)
        return latent

    latent = pipe.audio_conditioner(_encode_audio, free_after=pipe.low_memory)
    # Fit on the (1, 8, T, 16) latent: patchifying first would fold the time axis into the channels.
    tokens = pipe.audio_patchifier.patchify(fit_audio_latent(latent, token_count))[0]
    mx.eval(tokens)
    if pipe.low_memory:
        aggressive_cleanup()
    return tokens


def _track_audio_state(tokens: Any, positions: Any, seed: int) -> Any:
    """Return the audio state that holds an audio track's *tokens* clean and frozen, as the audio-to-video pipeline does."""
    from ltx_pipelines_mlx.utils.helpers import create_noised_state

    return create_noised_state(
        base_shape=tokens.shape,
        conditionings=[],
        spatial_dims=(tokens.shape[1], 1, 1),  # unused for audio
        positions=positions,
        seed=seed,
        initial_latent=tokens,
        frozen=True,
    )


def _carry_conditioning(tokens: Any, frame_indices: list[int]) -> Any:
    """Return a conditioning that pins ``tokens`` at the given frames of a state with full strength."""
    from ltx_core_mlx.conditioning.types import VideoConditionByLatentIndex

    return VideoConditionByLatentIndex(frame_indices=frame_indices, clean_latent=tokens, strength=1.0)


@contextlib.contextmanager
def _pinned_carry(pipe: Any, carry: _Carry) -> Iterator[None]:
    """Pin an extension's carried tail in both stages of ``generate_two_stage`` while the block runs.

    The vendored two-stage pipeline builds each stage's states through hooks, so instance attributes shadow them for the
    block: stage 1 pins the half-size tail, stage 2 appends the full-size tail to its ``extra_conditionings``, and, when the
    carry holds sound, both stages' audio states pin it (stage 2 re-noises stage 1's audio at ``sigma`` and pins it again).
    Without carried sound the audio hooks stay the pipeline's own, which hold a track frozen when one is set and generate
    the sound otherwise. The shadows are removed afterwards, also when the generation raises.

    Args:
        pipe: The audio-to-video distilled pipeline.
        carry: The tail, encoded at both sizes (``video_tokens_half`` is set).
    """
    from ltx_pipelines_mlx.utils.helpers import create_noised_state

    frames = list(range(carry.latent_frames))
    stage2 = pipe._stage2  # noqa: SLF001

    def _stage1_video_conditionings(_spatial_dims: tuple[int, int, int]) -> list:
        return [_carry_conditioning(carry.video_tokens_half, frames)]

    def _stage2_with_tail(*args: Any, extra_conditionings: list, **kwargs: Any) -> Any:
        return stage2(*args, extra_conditionings=[*extra_conditionings, _carry_conditioning(carry.video_tokens, frames)], **kwargs)

    shadows: dict[str, Callable[..., Any]] = {"_stage1_video_conditionings": _stage1_video_conditionings, "_stage2": _stage2_with_tail}
    if carry.audio_tokens is not None:
        pin = _carry_conditioning(carry.audio_tokens, list(range(carry.audio_token_count)))

        def _stage1_audio_state(audio_shape: tuple[int, int, int], audio_positions: Any, _spatial_dims: Any, seed: int) -> Any:
            return create_noised_state(
                base_shape=audio_shape,
                conditionings=[pin],
                spatial_dims=(audio_shape[1], 1, 1),
                positions=audio_positions,
                seed=seed,
                sigma=1.0,
                initial_latent=None,
                legacy_scalar_blend=True,
            )

        def _stage2_audio_state(audio_tokens: Any, audio_positions: Any, _spatial_dims: Any, seed: int, sigma: float) -> Any:
            return create_noised_state(
                base_shape=audio_tokens.shape,
                conditionings=[pin],
                spatial_dims=(audio_tokens.shape[1], 1, 1),
                positions=audio_positions,
                seed=seed,
                sigma=sigma,
                initial_latent=audio_tokens,
            )

        shadows |= {"_stage1_audio_state": _stage1_audio_state, "_stage2_audio_state": _stage2_audio_state}

    for name, hook in shadows.items():
        setattr(pipe, name, hook)
    try:
        yield
    finally:
        for name in shadows:
            delattr(pipe, name)


def _drop_leading_frames(chunks: Iterable[Any], count: int) -> Iterator[Any]:
    """Yield decoded chunks ``(B, 3, T, H, W)`` without their first ``count`` frames on the time axis.

    Chunks may be any size, so the cut can fall inside a chunk, on a boundary or span several chunks.
    """
    remaining = count
    for chunk in chunks:
        frames = chunk.shape[2]
        if remaining >= frames:
            remaining -= frames
            continue
        yield chunk[:, :, remaining:] if remaining else chunk
        remaining = 0


def _free_dit(pipe: Any) -> None:
    """Release the transformer and mark the pipeline unloaded so the next ``load()`` reloads it.

    Mirrors what upstream's decode wrapper does under ``low_memory``: the latents are materialized and the DiT would
    otherwise sit beside the video decoder at its peak.
    """
    from ltx_core_mlx.utils.memory import aggressive_cleanup

    pipe.dit = None
    pipe._loaded = False  # noqa: SLF001
    aggressive_cleanup()


def _count_frames(chunks: Iterable[Any], counter: list[int], interrupt: Callable[[], None] | None = None) -> Iterator[Any]:
    """Yield decoded chunks ``(B, 3, T, H, W)`` unchanged, adding their frames to ``counter[0]`` and calling *interrupt* after each."""
    for chunk in chunks:
        counter[0] += chunk.shape[2]
        yield chunk
        if interrupt is not None:
            interrupt()


def _stream_decode(pipe: Any, video_latent: Any, command: list[str], *, fps: float, drop_frames: int = 0, interrupt: Callable[[], None] | None = None) -> int:
    """Decode *video_latent* in tiles and stream it to the ffmpeg *command*, without its first *drop_frames* frames.

    Under ``low_memory`` the transformer is released first, so it does not sit beside the decoder at its peak.
    *interrupt* is called between decoded chunks; raising from it stops the decode and closes ffmpeg.

    Returns:
        The frames written.
    """
    from ltx_core_mlx.model.video_vae.video_vae import _compute_decode_tiling, _ffmpeg_sink, decode_cache_limit, stream_chunks_to_ffmpeg

    if pipe.low_memory and pipe.dit is not None:
        _free_dit(pipe)

    decoder = pipe.video_decoder_block.load()
    written = [0]
    with decode_cache_limit():
        chunks = decoder.tiled_decode(video_latent, _compute_decode_tiling(tuple(video_latent.shape), frame_rate=fps))
        with _ffmpeg_sink(command) as proc:
            stream_chunks_to_ffmpeg(_count_frames(_drop_leading_frames(chunks, drop_frames), written, interrupt), proc)
    return written[0]


def _decode_window_segment(pipe: Any, video_latent: Any, audio_latent: Any, target: _SegmentTarget, *, fps: float) -> None:
    """Decode an extension window and write only its new part: the video to ffmpeg, the sound to a WAV file.

    The window starts with the carried frames, which are decoded but not written. Decoding is tiled as the
    decoder's memory budget requires, and the cut works for any tiling. The WAV starts a little before the new
    part (the carried frames' sound), so that the splice can fill a source track that ends short of its video.
    """
    import mlx.core as mx
    import numpy as np

    command = build_segment_command(
        target.width,
        target.height,
        target.fps_text,
        target.video_path,
        color_space=target.color_space,
        color_primaries=target.color_primaries,
        color_trc=target.color_trc,
    )
    _stream_decode(pipe, video_latent, command, fps=fps, drop_frames=CARRY_FRAMES)

    if target.audio_path is None:
        return
    waveform = pipe.audio_decoder_block(audio_latent)
    mx.eval(waveform)
    samples = np.asarray(waveform[0].astype(mx.float32))
    skip, keep = window_audio_cut(target.extend_frames, fps)
    lead = audio_lead_samples(fps)
    write_pcm16_wav(cut_window_audio(samples, skip, keep, lead), target.audio_path)


def _release_decoders(pipe: Any) -> None:
    """Free the decoders under ``low_memory``, so the next job on this pipeline does not stack the DiT on top of them."""
    if not pipe.low_memory:
        return
    from ltx_core_mlx.utils.memory import aggressive_cleanup

    pipe.vae_decoder = None
    pipe.audio_decoder = None
    pipe.vocoder = None
    aggressive_cleanup()


def _generate_one_stage(
    model: _LtxModel,
    prompt: str,
    width: int,
    height: int,
    num_frames: int,
    seed: int,
    steps: int,
    output_path: str,
    image_path: str | None,
    step_callback: Callable[[dict[str, Any]], None] | None,
    *,
    frame_rate: float | None = None,
    carry: _Carry | None = None,
    segment: _SegmentTarget | None = None,
    end_image_path: str | None = None,
    track_waveform: np.ndarray | None = None,
) -> None:
    """Run the distilled sampler at full resolution and write the clip to *output_path*.

    Mirrors stage 1 of upstream's distilled pipeline, without the half-resolution step. An LTX-2.5 pack uses its own
    sigma table; text-to-video and image-to-video then run the ancestral (SDE) sampler with the noise seed offset
    upstream uses, and an extension (``carry``) stays on the deterministic sampler. LTX-2.3 is deterministic throughout.

    Args:
        model: Handle returned by ``load_model``.
        prompt: Text prompt.
        width: Width in pixels.
        height: Height in pixels.
        num_frames: Frames to generate; for an extension, the whole window (carried frames plus new ones).
        seed: Random seed; the audio state uses ``seed + 1``.
        steps: Distilled denoising steps.
        output_path: Where the clip is written (unused when ``segment`` is given).
        image_path: First-frame image, or ``None``.
        step_callback: Receives ``video_generate`` progress events.
        frame_rate: Frame rate for positions, audio length and decode; defaults to the handle's.
        carry: Encoded tail of a clip to pin at the start of the window; replaces the image conditioning.
        segment: When given, decode the window into this target (dropping the carried frames) instead of writing
            a muxed clip to ``output_path``.
        end_image_path: Last-frame image (needs ``image_path``): appended as a keyframe on the clip's last frame.
        track_waveform: The clip's whole sound as stereo float32 ``(2, samples)`` at the audio encoder's rate. It is encoded
            before the transformer loads and held frozen, so the picture follows it and the model makes no sound of its own.

    Raises:
        ValueError: If *track_waveform* is given together with a carry that holds sound.
    """
    from ltx_core_mlx.components.patchifiers import compute_video_latent_shape, snap_output_dimensions
    from ltx_core_mlx.model.transformer.model import X0Model
    from ltx_core_mlx.utils.memory import aggressive_cleanup
    from ltx_core_mlx.utils.positions import compute_audio_positions, compute_audio_token_count, compute_video_positions
    from ltx_pipelines_mlx.scheduler import DISTILLED_SIGMAS, LTX_2_5_DISTILLED_SIGMAS, shorten_schedule
    from ltx_pipelines_mlx.utils.helpers import create_noised_state
    from ltx_pipelines_mlx.utils.samplers import denoise_loop

    if track_waveform is not None and carry is not None and carry.audio_tokens is not None:
        raise ValueError("A clip holds either carried sound or a track, not both.")
    pipe = model.pipeline
    fps = frame_rate or model.frame_rate
    low_memory = pipe.low_memory

    height, width = snap_output_dimensions(height, width, two_stage=False)
    video_embeds, audio_embeds = pipe.prompt_encoder(prompt, free_after=low_memory)

    F, H, W = compute_video_latent_shape(num_frames, height, width)
    audio_tokens = compute_audio_token_count(num_frames, frame_rate=fps)
    video_positions = compute_video_positions(F, H, W, frame_rate=fps)
    audio_positions = compute_audio_positions(audio_tokens)

    conditionings: list = []
    if carry is not None:
        conditionings = [_carry_conditioning(carry.video_tokens, list(range(carry.latent_frames)))]
    elif image_path is not None:
        conditionings = _image_conditionings(pipe, image_path, (F, H, W), fps, num_frames=num_frames, end_image_path=end_image_path)

    track_tokens = _encode_track_audio(pipe, track_waveform, audio_tokens) if track_waveform is not None else None

    pipe.load()

    video_state = create_noised_state(
        base_shape=(1, F * H * W, _LATENT_CHANNELS),
        conditionings=conditionings,
        spatial_dims=(F, H, W),
        positions=video_positions,
        seed=seed,
        sigma=1.0,
        initial_latent=None,
        legacy_scalar_blend=True,
    )
    pinned_audio = carry is not None and carry.audio_tokens is not None
    if track_tokens is not None:
        audio_state = _track_audio_state(track_tokens, audio_positions, seed + 1)
    else:
        audio_state = create_noised_state(
            base_shape=(1, audio_tokens, _LATENT_CHANNELS),
            conditionings=[_carry_conditioning(carry.audio_tokens, list(range(carry.audio_token_count)))] if pinned_audio else [],
            spatial_dims=(audio_tokens, 1, 1) if pinned_audio else (F, H, W),
            positions=audio_positions,
            seed=seed + 1,
            sigma=1.0,
            initial_latent=None,
            legacy_scalar_blend=True,
        )

    # Metal watchdog guard: materialize the noised states before the first denoise step.
    pipe._pre_denoise_flush(video_state, audio_state)  # noqa: SLF001
    if low_memory:
        aggressive_cleanup()

    sigmas = shorten_schedule(LTX_2_5_DISTILLED_SIGMAS if model.ltx25 else DISTILLED_SIGMAS, steps, keep="start")
    if model.ltx25 and carry is None:
        from ltx_core_mlx.components.diffusion_steps import EulerAncestralDiffusionStep
        from ltx_pipelines_mlx.distilled import ANCESTRAL_ETA, ANCESTRAL_NOISE_SEED_OFFSET, ANCESTRAL_S_NOISE
        from ltx_pipelines_mlx.utils.samplers import euler_ancestral_denoising_loop

        output = euler_ancestral_denoising_loop(
            sigmas=sigmas,
            video_state=video_state,
            audio_state=audio_state,
            stepper=EulerAncestralDiffusionStep(eta=ANCESTRAL_ETA, s_noise=ANCESTRAL_S_NOISE),
            transformer=X0Model(pipe.dit),
            video_text_embeds=video_embeds,
            audio_text_embeds=audio_embeds,
            noise_seed=seed + ANCESTRAL_NOISE_SEED_OFFSET,
            on_step=_one_stage_progress(step_callback),
        )
    else:
        output = denoise_loop(
            model=X0Model(pipe.dit),
            video_state=video_state,
            audio_state=audio_state,
            video_text_embeds=video_embeds,
            audio_text_embeds=audio_embeds,
            sigmas=sigmas,
            on_step=_one_stage_progress(step_callback),
        )
    if low_memory:
        aggressive_cleanup()

    video_latent = pipe.video_patchifier.unpatchify(output.video_latent[:, : F * H * W, :], (F, H, W))
    audio_latent = pipe.audio_patchifier.unpatchify(output.audio_latent)
    if segment is None:
        pipe._decode_and_save_video(video_latent, audio_latent, output_path, frame_rate=fps, seed=seed)  # noqa: SLF001
    else:
        _decode_window_segment(pipe, video_latent, audio_latent, segment, fps=fps)

    _release_decoders(pipe)


def _preview_small_render(pipe: Any, stage1: Any, review: Callable[[Path], None], *, frame_rate: float, seed: int) -> None:
    """Decode the half-size result of stage 1 to a temporary video file and hand its path to *review*.

    The file lives in a temporary directory outside the output folder and is deleted when *review* returns or raises.
    Stage 2 must see the pipeline as stage 1 left it, so the DiT slot is put back after the decode (under ``low_memory``
    the decode empties it, which would turn off stage-2 sparse attention and break tiling), and under ``low_memory``
    the decoders are freed again as ``generate_and_save`` expects to find them.

    Args:
        pipe: The ``DistilledPipeline`` that has just run stage 1.
        stage1: Its ``Stage1Result``.
        review: Receives the path of the decoded video.
        frame_rate: Frames per second of the clip.
        seed: Seed of the generation, for the decoder.
    """
    from ltx_core_mlx.utils.memory import aggressive_cleanup

    video_half = pipe.video_patchifier.unpatchify(stage1.video_tokens, stage1.latent_dims)
    audio_half = pipe.audio_patchifier.unpatchify(stage1.audio_tokens)
    with tempfile.TemporaryDirectory(prefix="ziv-review-") as directory:
        path = Path(directory) / "small-render.mp4"
        dit, loaded = pipe.dit, pipe._loaded  # noqa: SLF001
        try:
            pipe._load_decoders()  # noqa: SLF001
            pipe._decode_and_save_video(video_half, audio_half, str(path), frame_rate=frame_rate, seed=seed)  # noqa: SLF001
        finally:
            pipe.dit, pipe._loaded = dit, loaded  # noqa: SLF001
            if pipe.low_memory:
                pipe.vae_decoder = None
                pipe.audio_decoder = None
                pipe.vocoder = None
                aggressive_cleanup()
        review(path)


def _release_after_aborted_generation(pipe: Any) -> None:
    """Free what a finished generation frees, for a generation that stops early (Next, Quit, review decline or failure).

    Under ``low_memory`` the vendored code frees these after the last stage; a generation that ends earlier would leave
    the DiT resident and load the text encoder next to it, because ``load()`` returns early while ``_loaded`` is true.
    The exception in flight still references the DiT, so the cache is cleared at the start of the next generation
    (``_generation_scope``). Without ``low_memory`` nothing is freed.
    """
    if not pipe.low_memory:
        return
    from ltx_core_mlx.utils.memory import aggressive_cleanup

    pipe.dit = None
    pipe.prompt_encoder.free()
    pipe.image_conditioner.free()
    pipe.upsampler = None
    pipe.vae_decoder = None
    pipe.audio_decoder = None
    pipe.vocoder = None
    pipe._loaded = False  # noqa: SLF001
    aggressive_cleanup()


@contextlib.contextmanager
def _review_after_stage1(pipe: Any, review: Callable[[Path], None], *, frame_rate: float, seed: int) -> Iterator[None]:
    """Let *review* see the half-size result of stage 1 while ``generate_and_save`` runs.

    ``generate_two_stage`` calls ``self._stage1(...)``, so an instance attribute shadows the method for the duration
    of the block. The wrapper returns the stage-1 result unchanged, so the generation goes on exactly as without it.
    The attribute is removed afterwards, also when *review* or the generation raises. A review that raises (a discard
    or a quit) ends the generation, and ``_generation_scope`` then releases the model.
    """
    stage1_method = pipe._stage1  # noqa: SLF001

    def _stage1_then_review(*args: Any, **kwargs: Any) -> Any:
        result = stage1_method(*args, **kwargs)
        _preview_small_render(pipe, result[0], review, frame_rate=frame_rate, seed=seed)
        return result

    pipe._stage1 = _stage1_then_review  # noqa: SLF001
    try:
        yield
    finally:
        del pipe._stage1  # noqa: SLF001


def _generate_two_stage(
    model: _LtxModel,
    prompt: str,
    width: int,
    height: int,
    num_frames: int,
    seed: int,
    stage1_steps: int,
    output_path: str,
    image_path: str | None,
    step_callback: Callable[[dict[str, Any]], None] | None,
    review: Callable[[Path], None] | None,
    end_image_path: str | None = None,
    audio_track: AudioTrack | None = None,
) -> None:
    """Generate at half resolution, spatially upscale 2x, and refine with the distilled pipeline.

    With *review*, the half-size result is decoded to a temporary video and passed to it between the two stages. With
    *end_image_path*, both stages pin the first and last frames (the pipeline resolves ``-1`` to the clip's last frame).
    With *audio_track*, the track is encoded the way the one-stage path encodes it (the stretch past the end of the file is
    silence) and handed to the pipeline as its source audio, which holds it frozen in both stages. The audio-to-video
    pipeline's own ``generate_and_save`` is bypassed, because it reads the track again with the vendored reader and muxes a
    copy of it; the remux stage puts the track on the clip. Without a track the pipeline generates its own sound.
    """
    from ltx_pipelines_mlx.distilled import DistilledPipeline
    from ltx_pipelines_mlx.scheduler import STAGE_2_SIGMAS

    pipe = model.pipeline
    pipe.stepwise = _TwoStageProgress(step_callback, stage2_total=len(STAGE_2_SIGMAS) - 1) if step_callback is not None else None
    source_tokens = None
    if audio_track is not None:
        from ltx_core_mlx.utils.positions import compute_audio_token_count

        waveform = read_track(audio_track, _AUDIO_ENCODER_RATE, num_frames / model.frame_rate)
        source_tokens = _encode_track_audio(pipe, waveform, compute_audio_token_count(num_frames, frame_rate=model.frame_rate))
    pipe._source_audio_tokens = source_tokens  # noqa: SLF001
    try:
        with _review_after_stage1(pipe, review, frame_rate=model.frame_rate, seed=seed) if review is not None else contextlib.nullcontext():
            DistilledPipeline.generate_and_save(
                pipe,
                prompt=prompt,
                output_path=output_path,
                height=height,
                width=width,
                num_frames=num_frames,
                frame_rate=model.frame_rate,
                seed=seed,
                stage1_steps=stage1_steps,
                images=_conditioning_inputs(image_path, end_image_path) if image_path is not None else None,
            )
    finally:
        pipe._source_audio_tokens = None  # noqa: SLF001


def _extend_two_stage(
    model: _LtxModel,
    source: ExtendSource,
    tail: Any,
    *,
    prompt: str,
    window: int,
    seed: int,
    stage1_steps: int,
    step_callback: Callable[[dict[str, Any]], None] | None,
    review: Callable[[Path], None] | None,
    segment: _SegmentTarget,
    track_waveform: np.ndarray | None,
) -> None:
    """Generate an extension window at half size, upscale it 2x and refine it, then decode only its new part into *segment*.

    The tail is pinned at half size in stage 1 and at full size in stage 2 (see ``_pinned_carry``). Both sizes and the tail's
    sound are encoded before the transformer loads. With *track_waveform* the pipeline holds the track's window tokens frozen
    in both stages, as an upscaled clip with a track does, and no sound is carried. With *review*, the decoded half-size window
    is passed to it between the stages, at the source's frame rate.

    Args:
        model: Handle returned by ``load_model`` with upscale.
        source: The clip being continued; the window has its size and frame rate.
        tail: The source's last frames, as ``read_source_tail`` returns them.
        prompt: Text prompt.
        window: Frames of the whole window (carried frames plus new ones).
        seed: Random seed.
        stage1_steps: Distilled steps of the half-size stage.
        step_callback: Receives ``video_upscale_stage_1`` and ``video_upscale_stage_2`` progress events.
        review: Receives the path of the decoded half-size window; it raises to end the generation.
        segment: Where the new part is decoded to.
        track_waveform: The window's whole sound as stereo float32 ``(2, samples)`` at the audio encoder's rate, or ``None``.
    """
    from ltx_core_mlx.utils.positions import compute_audio_token_count
    from ltx_pipelines_mlx.scheduler import STAGE_2_SIGMAS

    pipe = model.pipeline
    fps = source.fps
    carry = _encode_carry(pipe, source, tail, fps=fps, carry_audio=track_waveform is None, half=True)
    track_tokens = _encode_track_audio(pipe, track_waveform, compute_audio_token_count(window, frame_rate=fps)) if track_waveform is not None else None
    pipe.stepwise = _TwoStageProgress(step_callback, stage2_total=len(STAGE_2_SIGMAS) - 1) if step_callback is not None else None
    pipe._source_audio_tokens = track_tokens  # noqa: SLF001
    try:
        with _pinned_carry(pipe, carry), _review_after_stage1(pipe, review, frame_rate=fps, seed=seed) if review is not None else contextlib.nullcontext():
            video_latent, audio_latent = pipe.generate_two_stage(
                prompt=prompt,
                height=source.height,
                width=source.width,
                num_frames=window,
                frame_rate=fps,
                seed=seed,
                stage1_steps=stage1_steps,
            )
    finally:
        pipe._source_audio_tokens = None  # noqa: SLF001
        pipe.stepwise = None
    _decode_window_segment(pipe, video_latent, audio_latent, segment, fps=fps)
    _release_decoders(pipe)


@contextlib.contextmanager
def _env_default(name: str, value: str) -> Iterator[None]:
    """Set the environment variable *name* to *value* for the block; a value the user already set is kept."""
    if name in os.environ:
        yield
        return
    os.environ[name] = value
    try:
        yield
    finally:
        os.environ.pop(name, None)


@contextlib.contextmanager
def _generation_scope(model: _LtxModel) -> Iterator[None]:
    """Run a generation in its context: float16 compute by default, and the MLX buffer cache off while the transformer is streamed.

    Under ``low_memory`` it clears the MLX cache on entry and releases the model when an exception leaves the block.
    """
    pipe = model.pipeline
    if pipe.low_memory:
        from ltx_core_mlx.utils.memory import aggressive_cleanup

        aggressive_cleanup()
    with contextlib.ExitStack() as stack:
        # The pipeline reads the compute dtype each time it loads the transformer, which happens inside a generation.
        stack.enter_context(_env_default(_COMPUTE_DTYPE_ENV, _DEFAULT_COMPUTE_DTYPE))
        if model.low_ram_streaming:
            stack.enter_context(mlx_cache_limit(0))
        try:
            yield
        except BaseException:
            _release_after_aborted_generation(pipe)
            raise


def _bt709_ffmpeg_command(argv: list[str]) -> list[str]:
    """Return the vendored writer's *argv* with the BT.709 conversion and tags added before its output path.

    The vendored argv has no ``-vf`` and ends with the output path; the filter converts with the BT.709 matrix and stamps the
    primaries, transfer and matrix tags (see ``color_filter``).
    """
    return [*argv[:-1], "-vf", color_filter("bt709", "bt709", "bt709"), argv[-1]]


@functools.cache
def _install_bt709_writer() -> None:
    """Make the vendored final write convert to BT.709 and tag the file so, once per process.

    The vendored ffmpeg command converts with ffmpeg's default (BT.601) and tags nothing. Both modules that build it look the
    name up in their own namespace at call time, so each gets a wrapper around the original that passes its argv through
    ``_bt709_ffmpeg_command``. ``tests/contracts/test_ltx_mlx_writer_contract.py`` pins what the wrapper relies on.
    """
    video_vae = importlib.import_module("ltx_core_mlx.model.video_vae.video_vae")
    blocks = importlib.import_module("ltx_pipelines_mlx.utils.blocks")
    original = video_vae.build_ffmpeg_command

    def build_ffmpeg_command(*args: Any, **kwargs: Any) -> list[str]:
        return _bt709_ffmpeg_command(original(*args, **kwargs))

    video_vae.build_ffmpeg_command = build_ffmpeg_command
    blocks.build_ffmpeg_command = build_ffmpeg_command


def _check_upscale_arguments(model: _LtxModel, stage1_steps: int | None, review: Callable[[Path], None] | None) -> None:
    """Refuse a generation whose ``stage1_steps`` and ``review`` do not fit the handle.

    Raises:
        ValueError: If *review* is set without *stage1_steps*, or *stage1_steps* is set exactly when the handle was not loaded for upscale.
    """
    if review is not None and stage1_steps is None:
        raise ValueError("review needs stage1_steps: only the two-stage upscale has a half-size render to review")
    if (stage1_steps is not None) != model.upscale:
        raise ValueError(f"stage1_steps must be set exactly when the model is loaded for upscale (upscale={model.upscale}, stage1_steps={stage1_steps})")


def _generate(
    model: _LtxModel,
    prompt: str,
    width: int,
    height: int,
    num_frames: int,
    seed: int,
    steps: int,
    output_path: str,
    image_path: str | None,
    stage1_steps: int | None,
    step_callback: Callable[[dict[str, Any]], None] | None,
    review: Callable[[Path], None] | None = None,
    end_image_path: str | None = None,
    audio_track: AudioTrack | None = None,
) -> Path:
    """Dispatch to the one-stage or two-stage generator that matches the loaded handle.

    Raises:
        ValueError: If ``stage1_steps`` is set but the handle was not loaded for upscale, or the reverse,
            if ``review`` is set without ``stage1_steps``, or ``end_image_path`` without ``image_path``.
    """
    _install_bt709_writer()
    if end_image_path is not None and image_path is None:
        raise ValueError("end_image_path needs image_path: the clip runs from the first-frame image to the last-frame image")
    _check_upscale_arguments(model, stage1_steps, review)
    # The vendored pipeline opens the images itself, so a sideways or transparent one is handed over as an upright copy.
    with _generation_scope(model), upright_image_copies(image_path, end_image_path) as (image_path, end_image_path):
        if stage1_steps is not None:
            _generate_two_stage(model, prompt, width, height, num_frames, seed, stage1_steps, output_path, image_path, step_callback, review, end_image_path=end_image_path, audio_track=audio_track)
        else:
            track_waveform = read_track(audio_track, _AUDIO_ENCODER_RATE, num_frames / model.frame_rate) if audio_track is not None else None
            _generate_one_stage(model, prompt, width, height, num_frames, seed, steps, output_path, image_path, step_callback, end_image_path=end_image_path, track_waveform=track_waveform)
    return Path(output_path)


class _RefineProgress:
    """Fill the pipeline's ``stepwise`` slot for a file upscale: the refine's start calls *on_start*, and every refine step *on_step*; either may raise to stop it."""

    def __init__(self, on_start: Callable[[], None], on_step: Callable[[], None]) -> None:
        self._on_start = on_start
        self._on_step = on_step

    def bind(self, *, stage: int, **_: Any) -> Callable[[int, int, Any, float], None]:
        """Return the ``on_step`` callable of a stage, calling *on_start* when the refine (stage 2) binds it, just before its first step.

        The latent geometry and decoder arguments are unused.
        """
        if stage == 2:
            self._on_start()

        def on_step(_step_idx: int, _total: int, _x0: Any, _sigma: float) -> None:
            self._on_step()

        return on_step


def _encoder_tiling() -> Any:
    """Return the encoder tiling of a file upscale (``_UPSCALE_ENCODE_TILE_*``)."""
    from ltx_core_mlx.model.video_vae.tiling import SpatialTilingConfig, TemporalTilingConfig, TilingConfig

    return TilingConfig(
        spatial_config=SpatialTilingConfig(tile_size_in_pixels=_UPSCALE_ENCODE_TILE_PIXELS, tile_overlap_in_pixels=_UPSCALE_ENCODE_OVERLAP_PIXELS),
        temporal_config=TemporalTilingConfig(tile_size_in_frames=_UPSCALE_ENCODE_TILE_FRAMES, tile_overlap_in_frames=_UPSCALE_ENCODE_OVERLAP_FRAMES),
    )


def _encode_upscale_video(pipe: Any, source: ExtendSource) -> Any:
    """Return the patchified VAE latent of the whole clip, ``(1, F*H*W, 128)``, encoded in the upscale's tiles.

    Raises:
        RuntimeError: If the clip does not decode to its probed frame count.
    """
    import mlx.core as mx
    from ltx_core_mlx.utils.memory import aggressive_cleanup
    from ltx_pipelines_mlx.utils.media_io import video_preprocess

    with contextlib.closing(stream_frames(source.path, width=source.width, height=source.height)) as frames:
        pixels = video_preprocess(frames, source.height, source.width)
    # Evaluated once, so the float32 copy behind the lazy bf16 cast does not stay alive through the tiled encode.
    mx.eval(pixels)
    if pixels.shape[2] != source.frame_count:
        raise RuntimeError(f"{source.path.name} decoded to {pixels.shape[2]} frames, but its probe reports {source.frame_count}.")
    tiling = _encoder_tiling()

    def _encode(encoder: Any) -> Any:
        latent = encoder.tiled_encode(pixels, tiling).astype(mx.bfloat16)
        mx.eval(latent)
        return latent

    latent = pipe.image_conditioner(_encode, free_after=pipe.low_memory)
    tokens = pipe.video_patchifier.patchify(latent)[0]
    mx.eval(tokens)
    if pipe.low_memory:
        aggressive_cleanup()
    return tokens


def _encode_upscale_audio(pipe: Any, source: ExtendSource, token_count: int) -> Any:
    """Return the clip's sound as audio tokens ``(1, token_count, 128)``: encoded silence for a clip without readable sound."""
    import numpy as np
    from ltx_core_mlx.utils.audio import load_audio

    duration = source.frame_count / source.fps
    audio = load_audio(str(source.path), target_sample_rate=_AUDIO_ENCODER_RATE, start_time=source.video_start, max_duration=duration) if source.has_audio else None
    if audio is None:
        return _encode_track_audio(pipe, np.zeros((2, round(duration * _AUDIO_ENCODER_RATE)), dtype=np.float32), token_count)
    return _encode_audio_tokens(pipe, _pad_with_silence(audio.waveform, round(duration * audio.sample_rate)), audio.sample_rate, token_count)


def _pad_with_silence(waveform: Any, samples: int) -> Any:
    """Return *waveform* ``(1, channels, n)`` padded with silence to *samples*, so a short track does not leave latent zeros at the end."""
    import mlx.core as mx

    short = samples - waveform.shape[-1]
    if short <= 0:
        return waveform
    return mx.concatenate([waveform, mx.zeros((*waveform.shape[:-1], short), dtype=waveform.dtype)], axis=-1)


def _upscale_stage1(video_tokens: Any, audio_tokens: Any, latent_dims: tuple[int, int, int]) -> Any:
    """Wrap the encoded clip as the stage-1 result the pipeline resumes from; it rebuilds the rest for the request."""
    from ltx_pipelines_mlx.distilled import Stage1Result

    return Stage1Result(
        video_tokens=video_tokens,
        audio_tokens=audio_tokens,
        generated_keyframes=None,
        latent_dims=latent_dims,
        resolved_images=[],
        video_embeds=None,
        audio_embeds=None,
        relay_mask=None,
        relay_audio_mask=None,
        x0_model=None,
    )


def _upscale_file(
    model: _LtxModel,
    source: ExtendSource,
    *,
    prompt: str,
    seed: int,
    steps: int,
    video_path: Path,
    progress: Callable[[int, int], None],
    interrupt: Callable[[], None],
) -> int:
    """Encode the clip, upsample its latent 2x, refine it in *steps* distilled steps and stream the decode to *video_path*.

    The encoded clip stands in for the half-size render of a two-stage generation, through the pipeline's resume path,
    so stage 2 runs exactly as in the in-run upscale. The clip's sound is held frozen while the video is refined.

    Returns:
        The frames written.
    """
    from ltx_core_mlx.components.patchifiers import compute_video_latent_shape
    from ltx_core_mlx.utils.memory import aggressive_cleanup
    from ltx_core_mlx.utils.positions import compute_audio_token_count

    pipe = model.pipeline
    total = upscale_progress_units(steps)
    done = 0

    def advance() -> None:
        nonlocal done
        interrupt()
        done += 1
        progress(done, total)

    latent_dims = compute_video_latent_shape(source.frame_count, source.height, source.width)
    video_tokens = _encode_upscale_video(pipe, source)
    audio_tokens = _encode_upscale_audio(pipe, source, compute_audio_token_count(source.frame_count, frame_rate=source.fps))
    interrupt()
    # The first unit ends when the refine starts, so it also holds the model loads and the prompt encode before step 1.
    pipe.stepwise = _RefineProgress(on_start=advance, on_step=advance)
    pipe._source_audio_tokens = audio_tokens  # noqa: SLF001
    try:
        video_latent, _ = pipe.generate_two_stage(
            prompt=prompt,
            height=source.height * VIDEO_UPSCALE_FACTOR,
            width=source.width * VIDEO_UPSCALE_FACTOR,
            num_frames=source.frame_count,
            frame_rate=source.fps,
            seed=seed,
            stage2_steps=steps,
            stage1=_upscale_stage1(video_tokens, audio_tokens, latent_dims),
        )
    finally:
        pipe._source_audio_tokens = None  # noqa: SLF001
        pipe.stepwise = None
    del video_tokens, audio_tokens
    command = build_segment_command(
        source.width * VIDEO_UPSCALE_FACTOR,
        source.height * VIDEO_UPSCALE_FACTOR,
        source.fps_text,
        video_path,
        color_space=source.color_space,
        color_primaries=source.color_primaries,
        color_trc=source.color_trc,
    )
    interrupt()
    written = _stream_decode(pipe, video_latent, command, fps=source.fps, interrupt=interrupt)
    if pipe.low_memory:
        pipe.vae_decoder = None
        aggressive_cleanup()
    progress(total, total)
    return written


def _check_extend_upscale_arguments(model: _LtxModel, source: ExtendSource, stage1_steps: int | None, review: Callable[[Path], None] | None) -> None:
    """Refuse an extension whose upscale arguments do not fit the handle or the clip.

    Raises:
        ValueError: If *review* is set without *stage1_steps*, *stage1_steps* does not match the handle's upscale mode, or
            the clip's sides are not multiples of 64 with *stage1_steps*.
    """
    _check_upscale_arguments(model, stage1_steps, review)
    if stage1_steps is not None and (source.width % _TWO_STAGE_GRID or source.height % _TWO_STAGE_GRID):
        raise ValueError(f"Two-stage upscale needs width and height divisible by {_TWO_STAGE_GRID}, got {source.width}x{source.height}.")


class LtxVideoBackend:
    """Video backend using ltx-pipelines-mlx (dgrauet/ltx-2-mlx)."""

    name: str = "ltx"

    def load_model(
        self,
        model_path: str,
        **kwargs: Any,
    ) -> tuple[Any, VideoModelInfo]:
        """Load an LTX video pipeline.

        Args:
            model_path: Local path or HuggingFace repo ID.
            **kwargs: low_memory (bool), loras (list[tuple[str, float]]), upscale (bool), mlx_packs (the pinned
                packs by reference, each a ``HubFiles``) and mlx_text_encoder (the Gemma 3 reference).
                ``mode``, ``end_image`` and ``also_extend`` are accepted and ignored; the same pipeline serves t2v and i2v, with or without a last-frame image.

        Returns:
            Tuple of (backend-private model handle, VideoModelInfo).

        Raises:
            RuntimeError: If ltx-pipelines-mlx is not installed.
            ValueError: If the pack is LTX-2.5 but its text encoder is not at the folder root.
            FileNotFoundError: If a pinned pack lacks a file its configured list names.
        """
        low_memory: bool = kwargs.get("low_memory", True)
        loras: list[tuple[str, float]] | None = kwargs.get("loras")
        upscale: bool = bool(kwargs.get("upscale"))
        streaming = _use_low_ram_streaming(low_memory, memory_size_bytes())
        model_dir = _resolve_model_dir(model_path, packs=kwargs.get("mlx_packs") or {})
        text_encoder = _text_encoder_options(model_dir, kwargs.get("mlx_text_encoder"))

        try:
            # The constructor reads the LoRA mode, and sets the MLX cache limit to 0 process-wide when streaming; scope both.
            with _env_default(_LORA_MODE_ENV, _DEFAULT_LORA_MODE), mlx_cache_limit(0) if streaming else contextlib.nullcontext():
                if upscale:
                    # The audio-to-video pipeline is the distilled one; it holds a track frozen in both stages when it is given one.
                    from ltx_pipelines_mlx import A2VidDistilledPipeline

                    pipeline = A2VidDistilledPipeline(model_dir=model_dir, low_memory=low_memory, low_ram_streaming=streaming, **text_encoder)
                else:
                    from ltx_pipelines_mlx import BasePipeline

                    pipeline = BasePipeline(model_dir=model_dir, low_memory=low_memory, low_ram_streaming=streaming, **text_encoder)
        except ImportError as exc:
            raise RuntimeError("Video dependency ltx-pipelines-mlx not found. Reinstall with: uv sync") from exc

        from ltx_pipelines_mlx.utils.generation import is_ltx25_pack

        ltx25 = bool(is_ltx25_pack(pipeline.model_dir))
        if ltx25 and ltx_mlx_bundled_text_encoder(Path(pipeline.model_dir)) is None:
            raise ValueError(
                f"{model_path} is an LTX-2.5 pack but has no text_encoder.safetensors and text_encoder_config.json at its root; re-download it so the bundled Gemma 4 text encoder is present."
            )

        with contextlib.ExitStack() as copies:
            if loras:
                # ltx-pipelines-mlx attaches (or, with LTX2_LORA_MODE=fused, fuses) _pending_loras while it loads the transformer
                # It reads LoRAs only from files, so a file with names it cannot match is handed over as a renamed copy.
                readable = copies.enter_context(readable_lora_files([path for path, _ in loras], _LORA_FAMILY, "mlx"))
                pipeline._pending_loras = [(path, strength) for path, (_, strength) in zip(readable, loras, strict=True)]  # noqa: SLF001

            model_info = detect_video_model(model_path)
            model = _LtxModel(pipeline=pipeline, frame_rate=float(model_info.default_fps), upscale=upscale, low_ram_streaming=streaming, ltx25=ltx25)
            release_copies = copies.pop_all().close
        # The transformer loads on the first generation, and with low-RAM streaming every denoising step reads the LoRA
        # file again (BlockLoraSource memory-maps it), so the copies live as long as the handle does: until the job drops it.
        weakref.finalize(model, release_copies)
        return model, model_info

    def text_to_video(
        self,
        model: Any,
        prompt: str,
        width: int,
        height: int,
        num_frames: int,
        seed: int,
        steps: int,
        output_path: str,
        step_callback: Any | None = None,
        audio_track: AudioTrack | None = None,
        **kwargs: Any,
    ) -> Path | None:
        """Generate video from text prompt.

        Args:
            model: Handle returned by load_model.
            prompt: Text prompt.
            width: Video width.
            height: Video height.
            num_frames: Number of frames.
            seed: Random seed.
            steps: Inference steps.
            output_path: Path to save video.
            step_callback: Receives progress event dicts.
            audio_track: The track the clip follows, held as the clip's whole sound.
            **kwargs: stage1_steps for distilled two-stage upscale mode; review, a ``Callable[[Path], None]``
                that receives a temporary video of the half-size render before the upscale (needs stage1_steps).

        Returns:
            Path to generated video.

        Raises:
            ValueError: If stage1_steps does not match the model's upscale mode, or review is set without it.
        """
        return _generate(model, prompt, width, height, num_frames, seed, steps, output_path, None, kwargs.get("stage1_steps"), step_callback, kwargs.get("review"), audio_track=audio_track)

    def image_to_video(
        self,
        model: Any,
        image_path: str,
        prompt: str,
        width: int,
        height: int,
        num_frames: int,
        seed: int,
        steps: int,
        output_path: str,
        step_callback: Any | None = None,
        audio_track: AudioTrack | None = None,
        **kwargs: Any,
    ) -> Path | None:
        """Generate video from image and text prompt.

        Args:
            model: Handle returned by load_model.
            image_path: Path to input image.
            prompt: Text prompt.
            width: Video width.
            height: Video height.
            num_frames: Number of frames.
            seed: Random seed.
            steps: Inference steps.
            output_path: Path to save video.
            step_callback: Receives progress event dicts.
            audio_track: The track the clip follows, held as the clip's whole sound.
            **kwargs: stage1_steps for distilled two-stage upscale mode; review, a ``Callable[[Path], None]``
                that receives a temporary video of the half-size render before the upscale (needs stage1_steps);
                end_image, the path of a last-frame image the clip ends on.

        Returns:
            Path to generated video.

        Raises:
            ValueError: If stage1_steps does not match the model's upscale mode, or review is set without it.
        """
        return _generate(
            model,
            prompt,
            width,
            height,
            num_frames,
            seed,
            steps,
            output_path,
            image_path,
            kwargs.get("stage1_steps"),
            step_callback,
            kwargs.get("review"),
            end_image_path=kwargs.get("end_image"),
            audio_track=audio_track,
        )

    def upscale_video(
        self,
        model: Any,
        source: ExtendSource,
        *,
        prompt: str,
        seed: int,
        steps: int,
        video_path: str | Path,
        progress: Callable[[int, int], None] | None = None,
        interrupt: Callable[[], None] | None = None,
    ) -> int:
        """Upscale a clip 2x with the model's spatial upsampler and a short refine, into the video-only file *video_path*.

        The clip is encoded, its latent upsampled 2x and refined in *steps* distilled steps (the end of the stage-2
        schedule) with the clip's sound held, then decoded in tiles straight to the file. The frame count, frame rate
        and colour tags are the clip's; the sound is not written.

        Args:
            model: Handle returned by ``load_model`` with ``upscale=True``.
            source: The checked clip: sides that are multiples of 32 and an 8k+1 frame count.
            prompt: What the refine is told the clip shows (the scene and the prompt it was made with), or empty.
            seed: Random seed of the refine.
            steps: Refine steps, 1 to the length of the stage-2 schedule.
            video_path: The video-only file to write.
            progress: Called as ``progress(done, total)`` when the refine starts (after the encode and the model
                setup), after each refine step and after the decode (``upscale_progress_units(steps)`` units).
            interrupt: Called after the encode and each refine step, before the decode and between decoded chunks;
                raising from it stops the upscale and frees the model.

        Returns:
            The frames written.

        Raises:
            ValueError: If the model was not loaded for upscale, uses the diffusion video decoder, or the clip's
                size or frame count is off the LTX grid.
            RuntimeError: If the clip cannot be read or the encoder fails.
        """
        if not model.upscale:
            raise ValueError("Upscaling a video file needs the model loaded for upscale (it uses the spatial upsampler).")
        if model.pipeline.video_decoder_block.video_decoder == "diffusion":
            raise ValueError("Upscaling a video file is not supported with the diffusion video decoder.")
        problem = ltx_upscale_problem(source.width, source.height, source.frame_count)
        if problem is not None:
            raise ValueError(problem)
        with _generation_scope(model):
            return _upscale_file(
                model,
                source,
                prompt=prompt,
                seed=seed,
                steps=steps,
                video_path=Path(video_path),
                progress=progress or (lambda _done, _total: None),
                interrupt=interrupt or (lambda: None),
            )

    def extend_video(
        self,
        model: Any,
        source: ExtendSource,
        prompt: str,
        *,
        extend_frames: int,
        seed: int,
        steps: int,
        segment_dir: str | Path,
        audio_output: bool,
        step_callback: Any | None = None,
        audio_track: AudioTrack | None = None,
        stage1_steps: int | None = None,
        review: Callable[[Path], None] | None = None,
    ) -> ExtendSegment | None:
        """Generate the continuation of a clip: new frames, and their sound, that follow its last frame.

        The clip's last 25 frames (and the sound under them) are encoded and pinned at the start of a window of
        ``25 + extend_frames`` frames at the clip's own size and frame rate. The window is generated and decoded,
        and only its new part is written. With *audio_track* the whole window's sound is held instead: the source's
        sound under the carried frames (silence for a silent source), then the track from its start, so no sound is
        carried or written. With *stage1_steps* (the model was loaded with upscale) the window is generated at half size
        with the tail pinned at half size, upscaled 2x, and refined with the tail pinned at full size.

        Args:
            model: Handle returned by ``load_model``.
            source: The checked clip to continue.
            prompt: Text prompt describing the scene and what happens next.
            extend_frames: New frames to generate; a multiple of 8, at least 8.
            seed: Random seed.
            steps: Distilled denoising steps.
            segment_dir: Existing directory that receives ``segment.mp4`` and, with audio, ``segment.wav``.
            audio_output: Whether to write the new part's sound. The sound is only written when the clip has
                any; a silent clip is continued without it. The clip's sound is pinned whenever it has some.
            step_callback: Receives progress event dicts.
            audio_track: The track the extension follows, or ``None``. The backend writes no ``segment.wav`` with a track.
            stage1_steps: Distilled steps of the half-size stage; set exactly when the model was loaded with upscale.
            review: Receives the path of the decoded half-size window before it is upscaled (needs *stage1_steps*); it
                raises to end the generation.

        Returns:
            The generated segment: its video and, when ``audio_output`` is set, the clip has sound and no track is held, its audio.

        Raises:
            ValueError: If *review* is set without *stage1_steps*, *stage1_steps* does not match the model's upscale mode,
                the model uses the diffusion video decoder, ``extend_frames`` is not a positive multiple of 8, or the
                clip's sides are not multiples of 64 with *stage1_steps*.
            RuntimeError: If the clip's tail frames or audio cannot be read.
        """
        _check_extend_upscale_arguments(model, source, stage1_steps, review)
        if model.pipeline.video_decoder_block.video_decoder == "diffusion":
            raise ValueError("Extending a video is not supported with the diffusion video decoder.")
        if extend_frames < EXTEND_FRAME_STEP or extend_frames % EXTEND_FRAME_STEP:
            raise ValueError(f"extend_frames must be a positive multiple of {EXTEND_FRAME_STEP}, got {extend_frames}.")

        directory = Path(segment_dir)
        wants_audio = audio_output and source.has_audio
        target = _SegmentTarget(
            video_path=directory / "segment.mp4",
            width=source.width,
            height=source.height,
            audio_path=directory / "segment.wav" if wants_audio else None,
            extend_frames=extend_frames,
            fps_text=source.fps_text,
            color_space=source.color_space,
            color_primaries=source.color_primaries,
            color_trc=source.color_trc,
        )
        tail = read_source_tail(source)
        track_waveform = window_waveform(source, audio_track, carry_frames=CARRY_FRAMES, extend_frames=extend_frames, rate=_AUDIO_ENCODER_RATE) if audio_track is not None else None
        window = window_frames(extend_frames)
        with _generation_scope(model):
            if stage1_steps is not None:
                _extend_two_stage(
                    model,
                    source,
                    tail,
                    prompt=prompt,
                    window=window,
                    seed=seed,
                    stage1_steps=stage1_steps,
                    step_callback=step_callback,
                    review=review,
                    segment=target,
                    track_waveform=track_waveform,
                )
            else:
                carry = _encode_carry(model.pipeline, source, tail, fps=source.fps, carry_audio=audio_track is None)
                _generate_one_stage(
                    model,
                    prompt,
                    source.width,
                    source.height,
                    window,
                    seed,
                    steps,
                    str(target.video_path),
                    None,
                    step_callback,
                    frame_rate=source.fps,
                    carry=carry,
                    segment=target,
                    track_waveform=track_waveform,
                )
        lead = audio_lead_samples(source.fps) if target.audio_path else 0
        return ExtendSegment(video_path=target.video_path, audio_path=target.audio_path, lead_samples=lead)
