"""MiniMax H3 video backend for Windows and Linux (CUDA).

The model handle holds file paths and settings, never weights. Every clip loads each model just before its stage and
frees it right after, so the stages never overlap in memory:

1. the prompt (and any references and keyframes) become one tokenized presentation;
2. the text encoder, with its vision tower when there are references or keyframes, encodes it;
3. the video VAE encoder turns the references, keyframes or extension tail into latents, then the audio VAE encodes the tail audio;
4. the stored 4-bit transformer copy loads, with the AdaLN tables of the clip's forwards and the user LoRAs. Its text front end (the
   context embedder and the token refiner) runs once, on the GPU, and is let go of before the transformer denoises on the refined text;
5. the video VAE decodes the video, then the audio VAE decodes the sound.

Upscale renders stage 1 at half size and lets a review look at it. It then enlarges the stage-1 latents 2x with a 3D
latent upscaler and refines them at the full size with the last two forwards of the 8-step schedule, in overlapping
windows of latent frames (the user LoRAs applied, the start and end images held as full-size keyframe rows). One decode
of the stitched latents gives the video, which is written with the stage-1 sound.
Extend pins the last 22 frames of a clip, and their sound, at the start of a window and keeps only what follows them.
Every clip ends with the last 7 latent frames it made (an upscaled clip the full-size and the half-size set), stored in
the file by ``utils/extend_data``. An Extend pins those latents when its source holds usable ones and encodes nothing;
otherwise it encodes the tail as before and undoes the tone change of that encode with a colour curve measured on the
carried frames. The curve, saved with the new latents, is applied unchanged to every later Extend's new frames.
An audio track is held the same way for every audio row of the clip: the model then makes the picture only, and the
track's own sound is what the clip is given afterwards.

Reference images run the Ref2VA transformer: stock H3, and any folder that is not converted, loads the stored Ref2VA copy,
while a converted folder runs itself (its partition decides the preset). Each
reference is encoded once at its own size and held ahead of the keyframes in every pass, the upscale's refine windows
included. The prompt gains the model's task tag in front, and an Extend presents its tail as ``<Video 1>``.
"""

from __future__ import annotations

import json
import tempfile
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from zvisiongenerator.backends.cuda.driver import require_cuda
from zvisiongenerator.backends.cuda.memory import release_memory
from zvisiongenerator.backends.cuda.video.encode import encode_video
from zvisiongenerator.backends.cuda.video.h3 import audio as h3_audio
from zvisiongenerator.backends.cuda.video.h3.attention import install_int8_attention
from zvisiongenerator.backends.cuda.video.h3.lean_forward import install_lean_forward
from zvisiongenerator.backends.cuda.video.h3 import conditioning, decode, sampler, schedule, stored_copy, text_conditioning, text_encoder
from zvisiongenerator.backends.cuda.video.h3 import converted as converted_h3
from zvisiongenerator.backends.cuda.video.h3.frames import Geometry, geometry
from zvisiongenerator.backends.cuda.video.h3.sources import resolve_base_files, resolve_files, transformer_files
from zvisiongenerator.backends.cuda.video.runtime import configure_torch_runtime, fit_image
from zvisiongenerator.backends.cuda.video.token_chunking import chunk_tokens
from zvisiongenerator.core.video_types import ExtendSegment
from zvisiongenerator.processing.color_match import apply_color_curves, color_curves
from zvisiongenerator.utils.audio_resample import resample_audio
from zvisiongenerator.utils.audio_track import read_track, window_waveform
from zvisiongenerator.utils.h3_memory import (
    H3_FPS,
    H3_FRAMES_PER_CHUNK,
    H3_REFINE_FORWARDS,
    H3_REFINE_OVERLAP_LATENT_FRAMES,
    H3_REFINE_SCHEDULE,
    H3_ROW_PIXELS,
    h3_audio_latents,
    h3_cuda_system_bytes,
    h3_frames_of_latent_frames,
    h3_latent_frames,
    h3_refine_windows,
    h3_upscale_keeps_transformer,
)
from zvisiongenerator.utils.h3_converted import read_converted_h3
from zvisiongenerator.utils.h3_preset import H3Files, H3Preset, job_preset
from zvisiongenerator.utils.h3_ref2va import load_h3_reference, task_tag
from zvisiongenerator.utils.h3_tail import MATCH_FRAMES, H3Tail, save_h3_tail, usable_h3_tail
from zvisiongenerator.utils.input_images import open_image_upright
from zvisiongenerator.utils.lora_size import lora_files_bytes
from zvisiongenerator.utils.memory_grade import CUDA_RAM_RATIOS, TOO_LARGE, grade
from zvisiongenerator.utils.memory_wording import gb_figure
from zvisiongenerator.utils.paths import get_ziv_data_dir
from zvisiongenerator.utils.video_extend import AUDIO_SAMPLE_RATE as JOIN_SAMPLE_RATE
from zvisiongenerator.utils.video_extend import EXTEND_FPS_TOLERANCE, cut_window_audio
from zvisiongenerator.utils.video_model_detect import VideoModelInfo
from zvisiongenerator.utils.video_splice import build_segment_command, write_pcm16_wav, write_segment_frames
from zvisiongenerator.utils.video_tail import read_source_tail, read_source_tail_audio

if TYPE_CHECKING:
    import numpy as np
    import torch
    from PIL import Image

    from zvisiongenerator.core.video_types import AudioTrack, ExtendSource

__all__ = ["H3VideoBackend"]

_MODEL_INFO = VideoModelInfo(family="h3", backend="h3", supports_i2v=True, default_fps=H3_FPS, frame_alignment=H3_FRAMES_PER_CHUNK, resolution_alignment=H3_ROW_PIXELS)
_MODES = ("t2v", "i2v", "extend")
# What ``load_model`` takes. ``low_memory`` (H3 always streams its blocks) is accepted for the callers that pass it to every backend, and ignored.
_LOAD_KEYS = frozenset({"mode", "low_memory", "loras", "upscale", "model_name", "preset", "end_image", "references", "also_extend"})
_RESOLUTION_FOR_UPSCALE = 2 * H3_ROW_PIXELS  # stage 1 runs at half size, which must stay a multiple of 32
_PHASE = "video"
_PHASE_STAGE_1 = "video_upscale_stage_1"
_PHASE_STAGE_2 = "video_upscale_stage_2"


@dataclass(frozen=True)
class _H3Model:
    """The handle ``load_model`` returns: the resolved files and the settings every clip is made with."""

    files: H3Files
    preset: H3Preset
    copy_dir: Path
    mode: str
    loras: tuple[tuple[Path, float], ...]
    upscale: bool
    device: Any
    also_extend: bool = False


@dataclass(frozen=True)
class _ClipSpec:
    """One clip to render: its canvas, its settled schedule and the media it is conditioned on.

    Attributes:
        keyframes: The keyframe images as given (any size); each render fits them to its own canvas.
        references: The reference images, already prepared; they keep their own size and are never fitted to the canvas.
        anchors: ``"first"`` or ``"last"`` per keyframe.
        tail: The extension tail, ``(22, height, width, 3)`` uint8 at the canvas size.
        tail_latents: The tail's latents when the source stored them: float32 ``(1, 24, 7, height / 16, width / 16)``, pinned instead of
            encoding *tail*. ``None`` encodes the tail.
        half_tail_latents: The same at half size, ``(1, 24, 7, height / 32, width / 32)``, pinned by the upscale's stage 1 in place of
            the half-size tail's encode. ``None`` encodes it.
        tail_audio: The sound that is held, ``(2, samples)`` float32 at the audio VAE's rate: the sound under the tail, or,
            with *track*, the sound of the whole clip.
        track: Whether *tail_audio* is a user's track that holds every audio row of the clip.
        mode: The clip's own input mode for the Ref2VA task tag; ``None`` takes the handle's mode.
        on_step: Receives ``{"phase", "current_step", "total_steps"}`` after every forward.
    """

    prompt: str
    width: int
    height: int
    num_frames: int
    seed: int
    forwards: int
    keyframes: tuple[Image.Image, ...] = ()
    references: tuple[Image.Image, ...] = ()
    anchors: tuple[str, ...] = ()
    tail: np.ndarray | None = None
    tail_latents: torch.Tensor | None = None
    half_tail_latents: torch.Tensor | None = None
    tail_audio: np.ndarray | None = None
    track: bool = False
    mode: str | None = None
    on_step: Callable[[dict[str, Any]], None] | None = None

    @property
    def encodes_tail(self) -> bool:
        """Whether the tail still has to go through the video VAE's encoder: there is one and no stored latents stand in for it."""
        return self.tail is not None and self.tail_latents is None

    @property
    def held_audio_latents(self) -> int:
        """The audio latents held per channel: the clip's all with a track, else the tail's."""
        return h3_audio_latents(self.num_frames) if self.track else conditioning.TAIL_AUDIO_LATENTS

    @property
    def row_set(self) -> str:
        """Which conditioning rows the clip has, as the AdaLN fold keys name them.

        An extension whose source has no sound holds no audio rows, so its forwards use the keys of a keyframe-only clip.
        A clip that holds every audio row (a track) has no generated audio row, so it never uses the ``extend`` keys: it
        uses ``track_keyframe`` with a keyframe or a tail, and ``track`` with neither.
        """
        has_video_rows = bool(self.keyframes) or bool(self.references) or self.tail is not None
        if self.track:
            return "track_keyframe" if has_video_rows else "track"
        if self.tail is not None and self.tail_audio is not None:
            return "extend"
        return "keyframe" if has_video_rows else "plain"


@dataclass(frozen=True)
class _Denoised:
    """The result of the generation stages of a clip, all on the CPU: the latents, and the text conditioning they were made with.

    Attributes:
        video: Video latents ``(1, 24, frames, latent_height, latent_width)``.
        audio: Audio latents ``(2, 32, audio_latents)``.
        embeds: The text conditioning ``(1, rows, hidden)``, refined by the transformer's text front end (what its forwards take).
        token_tags: The modality tag of each row of *embeds*.
        references: The reference latents the clip was made with, encoded once and held again by an upscale's refine windows.
    """

    video: torch.Tensor
    audio: torch.Tensor
    embeds: torch.Tensor
    token_tags: tuple[int, ...]
    references: tuple[torch.Tensor, ...] = ()


@dataclass(frozen=True)
class _Rendered:
    """A decoded clip: 8-bit frames, a stereo waveform ``(2, samples)`` at the audio VAE's sample rate, and the latents the file stores.

    *tail* holds the clip's last 7 latent frames (``None`` for the review's half-size render, which is never extended).
    """

    frames: list[np.ndarray]
    waveform: torch.Tensor
    tail: H3Tail | None = None


@dataclass
class _SharedTransformer:
    """A transformer both passes of an upscale use, loaded on first use so its CPU side is not resident while the encoders run.

    Attributes:
        refine_keys: The fold keys of the refine's forwards; the first load adds those of the stage-1 forwards.
        value: The loaded transformer, or ``None``.
        front_end: The loaded transformer's text front end until stage 1 takes it, else ``None``.
    """

    refine_keys: list[Any]
    value: Any = None
    front_end: text_conditioning.TextFrontEnd | None = None

    def get(self, model: _H3Model, stage_one_keys: Sequence[Any]) -> Any:
        """Return the transformer, loading it the first time with the fold keys of both passes."""
        if self.value is None:
            self.value, self.front_end = _load_transformer(model, list(dict.fromkeys([*stage_one_keys, *self.refine_keys])))
        return self.value

    def take_front_end(self) -> text_conditioning.TextFrontEnd:
        """Hand over the text front end of the loaded transformer, which stage 1 runs once; the refine takes the stage-1 text as it is.

        Raises:
            RuntimeError: If no transformer was loaded, or the front end was taken already.
        """
        front_end, self.front_end = self.front_end, None
        if front_end is None:
            raise RuntimeError("The shared transformer has no text front end to take.")
        return front_end

    def drop(self) -> bool:
        """Let go of the transformer; return whether one was loaded."""
        loaded, self.value, self.front_end = self.value is not None, None, None
        return loaded


# ---- Small pure helpers ---------------------------------------------------------------------------------------------


def _models_dir() -> Path:
    """Return the folder that holds the stored copy."""
    return get_ziv_data_dir() / "models"


def _forwards(preset: H3Preset, steps: int) -> int:
    """Return *steps* when the preset has a schedule for it.

    Raises:
        ValueError: If there is no schedule for *steps*, naming the supported counts.
    """
    if steps not in preset.schedules:
        raise ValueError(f"MiniMax H3 runs {' or '.join(str(count) for count in sorted(preset.schedules))} steps, got {steps}.")
    return steps


def _progress(callback: Callable[[dict[str, Any]], None] | None, phase: str, *, offset: int = 0, total: int | None = None) -> Callable[[dict[str, Any]], None] | None:
    """Return *callback* adapted to report under *phase*, its steps shifted by *offset* and counted out of *total* when given."""
    if callback is None:
        return None

    def _on_step(event: dict[str, Any]) -> None:
        callback({"phase": phase, "current_step": offset + event["current_step"], "total_steps": event["total_steps"] if total is None else total})

    return _on_step


@contextmanager
def _out_of_memory_as_error(width: int, height: int, num_frames: int) -> Iterator[None]:
    """Turn a CUDA out-of-memory error inside the block into a ``RuntimeError`` that tells the user what to change."""
    import torch

    try:
        yield
    except torch.cuda.OutOfMemoryError as exc:
        raise RuntimeError(f"MiniMax H3 ran out of GPU memory at {width}x{height}, {num_frames} frames. Try a shorter clip or a smaller size.") from exc


def _check_upscale_arguments(model: _H3Model, stage1_steps: int | None, review: Callable[[Path], None] | None, width: int, height: int) -> None:
    """Ensure the loaded model and the request agree on whether the run is upscaled, and that stage 1 gets a valid half-size canvas.

    Raises:
        ValueError: If *review* comes without *stage1_steps*, *stage1_steps* is missing for an upscale model, or the
            canvas is not a multiple of 64.
        RuntimeError: If *stage1_steps* is set but the model was not loaded with ``upscale``.
    """
    if review is not None and stage1_steps is None:
        raise ValueError("review needs stage1_steps: only the upscale has a half-size render to review")
    if model.upscale and stage1_steps is None:
        raise ValueError("stage1_steps must be provided when upscale is enabled")
    if not model.upscale and stage1_steps is not None:
        raise RuntimeError("Upscale was requested, but the model was not loaded with upscale=True.")
    if stage1_steps is not None and (width % _RESOLUTION_FOR_UPSCALE or height % _RESOLUTION_FOR_UPSCALE):
        raise ValueError(f"The upscale needs width and height divisible by {_RESOLUTION_FOR_UPSCALE}, got {width}x{height}.")


def _require_mode(model: _H3Model, mode: str) -> None:
    """Raise unless *model* was loaded for *mode*, or for ``"extend"`` as well (``also_extend``) when *mode* is ``"extend"``."""
    if model.mode != mode and not (mode == "extend" and model.also_extend):
        raise RuntimeError(f"This loaded video model was loaded for mode {model.mode!r}, not {mode!r} (load it with mode={mode!r}).")


def _new_audio(waveform: torch.Tensor, extend_frames: int) -> np.ndarray:
    """Return the sound of the new frames of an extension window as ``(2, extend_frames * 2000)`` float32 at the join's rate.

    The window's sound is resampled to the rate the join works at; the samples that cover the carried tail are dropped,
    the samples of the new frames kept, and a window whose sound ends early is faded out and padded with silence.
    """
    samples = resample_audio(waveform.float().cpu().numpy(), h3_audio.AUDIO_SAMPLE_RATE, JOIN_SAMPLE_RATE)
    return cut_window_audio(samples, round(conditioning.TAIL_FRAMES * JOIN_SAMPLE_RATE / H3_FPS), round(extend_frames * JOIN_SAMPLE_RATE / H3_FPS))


def _write_video(clip: _Rendered, output_path: Path) -> None:
    """Encode *clip* with its sound to *output_path* at the model's frame rate."""
    encode_video(clip.frames, fps=H3_FPS, output_path=str(output_path), audio=clip.waveform, audio_sample_rate=h3_audio.AUDIO_SAMPLE_RATE)


def _latent_tail(latents: torch.Tensor) -> np.ndarray:
    """Return the last 7 latent frames of the sampler's video *latents* ``(1, 24, frames, h, w)`` as float16 ``(24, 7, h, w)``.

    The sampler's latents are already normalised, which is how the tail is pinned, so they are stored as they are.
    """
    return latents[0, :, -conditioning.TAIL_LATENT_FRAMES :].detach().cpu().half().contiguous().numpy()


def _pinned(stored: np.ndarray) -> torch.Tensor:
    """Return stored float16 latents ``(24, 7, h, w)`` as the float32 ``(1, 24, 7, h, w)`` tensor the sampler pins."""
    import torch

    return torch.from_numpy(stored).float()[None]


# ---- Stages: each loads its models, returns CPU results and lets go of the models on return -------------------------------


def _encode_text(model: _H3Model, prompt: str, images: Sequence[Image.Image], references: Sequence[Image.Image], tail: np.ndarray | None, has_sound: bool) -> tuple[torch.Tensor, tuple[int, ...]]:
    """Return the text conditioning ``(1, rows, hidden)`` of *prompt* with the pictures in front of it, and the modality tag of each row.

    The pictures are the *references*, then the keyframe *images*. An Extend with references (*tail* given) presents the
    tail as ``<Video 1>`` after them, with ``<Audio 1>`` first when *has_sound*.
    """
    repo = model.files.repo_dir
    if references and tail is not None:
        presentation = text_encoder.tokenize_continuation(prompt, repo / "tokenizer", repo / "processor", references, tail, has_sound)
    else:
        presentation = text_encoder.tokenize_presentation(prompt, repo / "tokenizer", repo / "processor", [*references, *images])
    encoder = text_encoder.load_text_encoder(model.files.text_encoder_dir, model.files.text_encoder_shards, model.device, layers=model.preset.text_encoder_layers, vision=bool(images or references))
    embeds = text_encoder.encode(encoder, presentation, model.device).cpu()
    return embeds, presentation.token_tags


def _encode_visuals(
    model: _H3Model, spec: _ClipSpec, images: Sequence[Image.Image], references: Sequence[Image.Image] = ()
) -> tuple[tuple[torch.Tensor, ...], torch.Tensor | None, tuple[torch.Tensor, ...]]:
    """Return the keyframe latents, the tail latents (``None`` without a tail) and the *references*' latents, encoded by the video VAE's encoder.

    A reference is encoded at its own size, a keyframe at the canvas. The tail is encoded only when *spec* holds no stored latents for
    it (:attr:`_ClipSpec.encodes_tail`); otherwise the stored ones come back as they are.
    """
    encoder = conditioning.load_vae_encoder(model.files.repo_dir / "vae", model.device)
    keyframes = tuple(conditioning.encode_keyframe(encoder, image, spec.width, spec.height) for image in images)
    tail = conditioning.encode_tail(encoder, spec.tail) if spec.encodes_tail else spec.tail_latents
    return keyframes, tail, tuple(conditioning.encode_reference(encoder, image) for image in references)


def _encode_tail_audio(model: _H3Model, tail_audio: np.ndarray, latents: int) -> torch.Tensor:
    """Return the held sound as audio rows ``(2 * latents, 32)``, encoded by the audio VAE."""
    import torch

    audio_vae = h3_audio.load_audio_vae(model.files.repo_dir / "audio_vae", model.device)
    return conditioning.encode_tail_audio(audio_vae, torch.from_numpy(tail_audio), latents)


def _fold_keys(schedulers: tuple[Any, Any], row_set: str, start: int = 0) -> list[Any]:
    """Return the AdaLN fold keys of the forwards of *schedulers* from step *start* on, for a clip with the conditioning rows of *row_set*."""
    from zvisiongenerator.backends.cuda.video.h3 import adaln  # imports torch at its top level

    video, audio = schedulers
    return adaln.unique_keys(adaln.step_keys(video, audio, row_set)[start:])


def _all_fold_keys(preset: H3Preset, repo_dir: Path) -> list[Any]:
    """Return the AdaLN fold keys the stored copy is built for: those of every step count of *preset*."""
    from zvisiongenerator.backends.cuda.video.h3 import adaln

    return adaln.fold_keys(preset.schedules, repo_dir)


def _converted_copy(folder: Path, manifest: dict[str, Any], preset: H3Preset, upscale: bool) -> tuple[H3Files, Path]:
    """Return the stock files (without stock's transformer) and the copy of the converted H3 folder *folder*.

    The folder is the copy itself; it holds its turbo merge (or needs none), so stock's ``h3@q4`` is never written for it.

    Raises:
        RuntimeError: When the folder was converted on macOS, or its copy is not what this machine would write (the same
            check as stock's copy, without the sources): other schedules or turbo strength in the model metadata, or another NF4
            serialization after a bitsandbytes update. Its copy keeps no AdaLN weights to rebuild the tables from.
    """
    if manifest.get("storage") != converted_h3.STORAGE:
        raise RuntimeError(f"{folder.name} was converted on macOS; convert the checkpoint again on this machine.")
    files = resolve_base_files(preset, upscale=upscale)
    scale = preset.lora_scale if manifest.get("turbo") == "merged" else None
    if manifest.get("copy") != stored_copy.copy_settings(scale, _all_fold_keys(preset, files.repo_dir)):
        raise RuntimeError(f"{folder.name} was converted for other H3 settings than this machine's (schedules, turbo strength or the 4-bit format); convert the checkpoint again.")
    return files, folder


def _chunk_feed_forwards(transformer: Any, preset: H3Preset) -> None:
    """Run the feed-forward of every block over at most ``preset.ffn_chunk_tokens`` rows at a time, when the preset sets it.

    The feed-forward widens each row before narrowing it, so its temporaries are the largest tensors of a long clip's
    forward; each row is independent, so chunking gives the same output with a fraction of that memory.
    """
    if preset.ffn_chunk_tokens is not None:
        chunk_tokens([block.ff for block in transformer.transformer_blocks], preset.ffn_chunk_tokens)


def _load_transformer(model: _H3Model, keys: Sequence[Any]) -> tuple[Any, text_conditioning.TextFrontEnd]:
    """Load the transformer from the stored copy for the forwards that use the fold *keys*, with the user LoRAs, the preset's feed-forward chunks, INT8 attention where the card runs it, and a forward that releases the packed embeddings.

    The transformer comes back with its text front end taken off (its forwards take refined text) and the front end beside it, still on the CPU.
    A caller that has no text to refine lets it go.
    """
    transformer = stored_copy.load_copy(model.copy_dir, keys, model.device, loras=model.loras)
    _chunk_feed_forwards(transformer, model.preset)
    install_int8_attention(transformer, model.device)
    install_lean_forward(transformer)
    return transformer, text_conditioning.detach_front_end(transformer)


def _refined_text(front_end: text_conditioning.TextFrontEnd, embeds: torch.Tensor, device: Any) -> torch.Tensor:
    """Return the transformer's text rows for the text encoder's *embeds*, computed once on *device*, and free the GPU memory the front end held."""
    refined = front_end.refine(embeds, device)
    release_memory()
    return refined


def _denoise(
    model: _H3Model,
    spec: _ClipSpec,
    geo: Geometry,
    embeds: torch.Tensor,
    token_tags: Sequence[int],
    schedulers: tuple[Any, Any],
    held: sampler.Conditioning,
    shared: _SharedTransformer | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Denoise the clip's latents and return the video and audio latents and the refined text, all on the CPU.

    The transformer loads here, after the encoders have let go, for the clip's forwards and LoRAs. A *shared* transformer is
    loaded (the first time) with the fold keys of both passes instead, and stays with the caller. The text front end runs once, on the
    text *embeds*, before the first forward and is let go of, so every forward takes the refined text it returns.
    """
    stage_keys = _fold_keys(schedulers, spec.row_set)
    if shared is not None:
        transformer, front_end = shared.get(model, stage_keys), shared.take_front_end()
    else:
        transformer, front_end = _load_transformer(model, stage_keys)
    refined = _refined_text(front_end, embeds, model.device)
    video, audio = sampler.denoise(transformer, refined, geo, schedulers, spec.seed, model.device, conditioning=held, step_callback=spec.on_step, phase=_PHASE, text_token_tags=token_tags)
    return video.cpu(), audio.cpu(), refined.cpu()


def _decode_frames(model: _H3Model, latents: torch.Tensor) -> list[np.ndarray]:
    """Return the 8-bit frames of the video *latents*."""
    vae = decode.load_video_vae(model.files.repo_dir / "vae", model.device)
    return decode.decode_video(vae, latents.to(model.device))


def _decode_waveform(model: _H3Model, latents: torch.Tensor) -> torch.Tensor:
    """Return the stereo waveform ``(2, samples)`` at 32 kHz of the audio *latents*, on the CPU."""
    audio_vae = h3_audio.load_audio_vae(model.files.repo_dir / "audio_vae", model.device)
    return h3_audio.decode_audio(audio_vae, latents.to(model.device))


def _staged(stage: Callable[..., Any], *args: Any) -> Any:
    """Run one stage, then return the memory its models held (also when it fails)."""
    try:
        return stage(*args)
    finally:
        release_memory()


def _generate(model: _H3Model, spec: _ClipSpec, shared: _SharedTransformer | None = None) -> _Denoised:
    """Run the generation stages of one clip in order, releasing each before the next, and return its latents and text conditioning.

    A *shared* transformer serves the forwards instead of one loaded here, and is not released here.
    """
    geo = geometry(spec.width, spec.height, spec.num_frames)
    images = [fit_image(image, spec.width, spec.height) for image in spec.keyframes]
    schedulers = schedule.build_schedulers(model.preset.schedules[spec.forwards], model.files.repo_dir)
    prompt = f"{task_tag(spec.mode or model.mode, spec.track)} {spec.prompt}" if spec.references else spec.prompt
    embeds, token_tags = _staged(_encode_text, model, prompt, images, spec.references, spec.tail, spec.tail_audio is not None)
    needs_encoder = bool(images or spec.references) or spec.encodes_tail
    keyframes, tail_latents, references = _staged(_encode_visuals, model, spec, images, spec.references) if needs_encoder else ((), spec.tail_latents, ())
    tail_audio = _staged(_encode_tail_audio, model, spec.tail_audio, spec.held_audio_latents) if spec.tail_audio is not None else None
    held = sampler.Conditioning(keyframes=keyframes, anchors=spec.anchors, tail_latents=tail_latents, tail_audio=tail_audio, references=references)
    video_latents, audio_latents, refined = _staged(_denoise, model, spec, geo, embeds, token_tags, schedulers, held, shared)
    return _Denoised(video=video_latents, audio=audio_latents, embeds=refined, token_tags=tuple(token_tags), references=references)


def _render(model: _H3Model, spec: _ClipSpec) -> _Rendered:
    """Generate one clip, then decode its frames and its sound, and return them."""
    generated = _generate(model, spec)
    frames = _staged(_decode_frames, model, generated.video)
    waveform = _staged(_decode_waveform, model, generated.audio)
    return _Rendered(frames=frames, waveform=waveform, tail=H3Tail(full=_latent_tail(generated.video)))


# ---- Upscale -----------------------------------------------------------------------------------------------------------


def _upscale_latents(model: _H3Model, latents: torch.Tensor) -> torch.Tensor:
    """Return the stage-1 video *latents* enlarged 2x by the latent upscaler, float32 on the CPU.

    The video VAE's latent statistics, which the upscaler normalises with, come from the repository's ``vae/config.json``.

    Raises:
        RuntimeError: If the upscaler file does not match the network, or the VAE config holds no latent statistics.
    """
    from zvisiongenerator.backends.cuda.video.h3.latent_upsampler import load_latent_upsampler, upscale_latents

    config_path = model.files.repo_dir / "vae" / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if "latents_mean" not in config or "latents_std" not in config:
        raise RuntimeError(f"{config_path} holds no latents_mean and latents_std; the MiniMax H3 download is incomplete.")
    if model.files.latent_upsampler_file is None:
        raise RuntimeError("The model was loaded without the latent upscaler file.")
    net = load_latent_upsampler(model.files.latent_upsampler_file, model.device)
    return upscale_latents(net, latents, config["latents_mean"], config["latents_std"])


def _refine_start(preset: H3Preset) -> int:
    """Return the step of the 8-step schedule the refine starts at: all but its last ``H3_REFINE_FORWARDS`` forwards.

    It comes from the refine schedule alone, never from the stage-1 step count.
    """
    return preset.schedules[H3_REFINE_SCHEDULE].forwards - H3_REFINE_FORWARDS


def _refine(
    model: _H3Model,
    spec: _ClipSpec,
    latents: torch.Tensor,
    stage1: _Denoised,
    keyframes: Sequence[torch.Tensor],
    windows: Sequence[tuple[int, int]],
    start: int,
    step_callback: Callable[[dict[str, Any]], None] | None,
    total: int,
    shared: _SharedTransformer | None = None,
    tail: torch.Tensor | None = None,
) -> torch.Tensor:
    """Refine the enlarged *latents* window by window with the transformer and return them stitched into one latent.

    *spec* is the full-size clip. The transformer loads once, with the fold keys of every row set the windows use (a
    window that holds an image has the ``keyframe`` rows, the others the ``plain`` ones) and the user LoRAs, unless the
    caller passes a *shared* one (loaded with those keys). With references, every window holds the stage-1 reference latents
    (encoded once) ahead of its keyframe, so every window has the ``keyframe`` rows. One noise draw serves all windows. Window *i* reports progress after the
    *spec.forwards* stage-1 steps and the forwards of the windows before it. An Extend's full-size *tail* latents are
    held in the first window, so the new frames continue the source's own pixels.
    """
    from zvisiongenerator.backends.cuda.video.h3 import refine

    refine_schedule = model.preset.schedules[H3_REFINE_SCHEDULE]
    schedulers = schedule.build_schedulers(refine_schedule, model.files.repo_dir)
    forwards = refine_schedule.forwards - start
    held = [refine.window_conditioning(keyframes, spec.anchors, index, len(windows), references=stage1.references) for index in range(len(windows))]
    if tail is not None:
        held[0] = replace(held[0], tail_latents=tail)
    keys = _refine_fold_keys(schedulers, spec.anchors, len(windows), start, references=bool(stage1.references), tail=tail is not None)
    transformer = shared.value if shared is not None else _load_transformer(model, keys)[0]  # its front end goes: the refine takes the stage-1 text refined
    noise_video, noise_audio = refine.draw_refine_noise(latents.shape, stage1.audio.shape, spec.seed)
    latent_frames, audio_latents = latents.shape[2], stage1.audio.shape[2]
    parts = []
    for index, (first, last) in enumerate(windows):
        geo = geometry(spec.width, spec.height, h3_frames_of_latent_frames(last - first))
        offset, count = refine.audio_window(audio_latents, first, latent_frames, geo.num_frames)
        parts.append(
            sampler.refine(
                transformer,
                stage1.embeds,
                geo,
                schedulers,
                latents[:, :, first:last],
                refine.window_audio_rows(stage1.audio, offset, count),
                (noise_video[:, :, first:last], refine.window_audio_rows(noise_audio, offset, count)),
                start=start,
                device=model.device,
                conditioning=held[index],
                keyframe_seed=spec.seed + 2,
                step_callback=_progress(step_callback, _PHASE_STAGE_2, offset=spec.forwards + forwards * index, total=total),
                phase=_PHASE_STAGE_2,
                text_token_tags=stage1.token_tags,
            ).cpu()
        )
    return refine.stitch(parts, windows, latent_frames, H3_REFINE_OVERLAP_LATENT_FRAMES)


def _refine_fold_keys(schedulers: tuple[Any, Any], anchors: Sequence[str], windows: int, start: int, *, references: bool = False, tail: bool = False) -> list[Any]:
    """Return the AdaLN fold keys of the refine's forwards from step *start*: those of every row set its windows use.

    A window that holds an image has the ``keyframe`` rows, the others the ``plain`` ones, which the clip's *anchors* settle.
    With *references* every window holds them, so every window has the ``keyframe`` rows; an Extend *tail* gives the first window them.
    """
    from zvisiongenerator.backends.cuda.video.h3 import refine

    row_sets = dict.fromkeys("keyframe" if references or (tail and index == 0) or refine.window_conditioning(anchors, anchors, index, windows).keyframes else "plain" for index in range(windows))
    return list(dict.fromkeys(key for row_set in row_sets for key in _fold_keys(schedulers, row_set, start)))


def _keeps_transformer(model: _H3Model, spec: _ClipSpec) -> bool:
    """Return whether the upscale of *spec* loads the transformer once for both passes: the card holds the resident transformer beside the stages between them.

    The estimate decides, as it does for the memory note and the time shown, so a card that would not hold it loads twice.
    """
    return h3_upscale_keeps_transformer(
        spec.width,
        spec.height,
        spec.num_frames,
        _gpu_total_bytes(model.device),
        mode=spec.mode or model.mode,
        loras_bytes=lora_files_bytes(path for path, _weight in model.loras),
        references=tuple(image.size for image in spec.references),
    )


def _gpu_total_bytes(device: Any) -> int:
    """Return the memory budget of the GPU *device*: the budget the memory tag judges against (the card's total less the driver's reserve), else the driver's total."""
    import torch

    from zvisiongenerator.backends.cuda.memory import memory_sizes

    sizes = memory_sizes()
    return sizes[0] if sizes is not None else int(torch.cuda.get_device_properties(device).total_memory)


def _review_stage1(clip: _Rendered, review: Callable[[Path], None]) -> None:
    """Write the half-size render to a temporary video file and hand its path to *review*; the file is deleted when *review* returns or raises."""
    with tempfile.TemporaryDirectory(prefix="ziv-review-", ignore_cleanup_errors=True) as directory:
        path = Path(directory) / "small-render.mp4"
        _write_video(clip, path)
        review(path)


def _render_upscaled(
    model: _H3Model,
    spec: _ClipSpec,
    *,
    step_callback: Callable[[dict[str, Any]], None] | None,
    review: Callable[[Path], None] | None,
) -> _Rendered:
    """Render *spec* at half size, review it, enlarge its latents, refine them at the full size and return the frames with the stage-1 sound.

    The stage-1 sound is decoded first and kept; the half-size video is decoded only for *review*. Progress is one run:
    the stage-1 forwards, then ``H3_REFINE_FORWARDS`` for each refine window. An exception from *review* or from the
    progress callback ends the generation before anything is returned.

    An Extend window (*spec* has a tail) is made at half size from the tail box-halved 2x2, with the source's sound held. The
    source's full-size tail is encoded once, before stage 1, and held in the first refine window, so the new frames continue
    the source's own pixels. *review* then sees the half-size window, the carried end included. A source that stored its latents
    has them pinned in place of those encodes: ``spec.half_tail_latents`` in stage 1 and ``spec.tail_latents`` in the refine.

    The result stores the last 7 latent frames of the refined latents and of stage 1, which the review's half-size render does not.

    Without *review* the transformer loads once, with the fold keys of both passes, where the stage-1 forwards need it (after
    the text, vision and keyframe encoders have let go, so its CPU side never overlaps theirs), and stays loaded through the
    sound decode, the latent upscaler and the keyframe encode until the refine uses it, when the card holds it there. With review
    the half-size decode needs the memory, so the stage-1 transformer is released and the refine loads its own.
    """
    windows = h3_refine_windows(h3_latent_frames(spec.num_frames))
    start = _refine_start(model.preset)
    total = spec.forwards + H3_REFINE_FORWARDS * len(windows)
    tail_latents = _staged(_encode_visuals, model, spec, ())[1] if spec.encodes_tail else spec.tail_latents
    small_tail = _half_frames(spec.tail) if spec.tail is not None else None
    small_spec = replace(
        spec,
        width=spec.width // 2,
        height=spec.height // 2,
        tail=small_tail,
        tail_latents=spec.half_tail_latents,
        half_tail_latents=None,
        on_step=_progress(step_callback, _PHASE_STAGE_1, total=total),
    )
    shared = _shared_transformer(model, spec, len(windows), start) if review is None and _keeps_transformer(model, spec) else None
    try:
        small = _generate(model, small_spec, shared)
        waveform = _staged(_decode_waveform, model, small.audio)
        if review is not None:
            preview = _staged(_decode_frames, model, small.video)
            _review_stage1(_Rendered(frames=preview, waveform=waveform), review)
            del preview
        release_memory()
        latents = _staged(_upscale_latents, model, small.video)
        images = [fit_image(image, spec.width, spec.height) for image in spec.keyframes]
        keyframes = _staged(_encode_visuals, model, spec, images)[0] if images else ()  # the references were encoded in stage 1
        refined = _staged(_refine, model, spec, latents, small, keyframes, windows, start, step_callback, total, shared, tail_latents)
    finally:
        if shared is not None and shared.drop():  # let go of the shared transformer, also when a stage fails or the job is cancelled
            release_memory()
    frames = _staged(_decode_frames, model, refined)
    return _Rendered(frames=frames, waveform=waveform, tail=H3Tail(full=_latent_tail(refined), half=_latent_tail(small.video)))


def _shared_transformer(model: _H3Model, spec: _ClipSpec, windows: int, start: int) -> _SharedTransformer:
    """Return the transformer both passes of an upscale use, not yet loaded: its fold keys are those of the stage-1 forwards and of the refine's."""
    schedulers = schedule.build_schedulers(model.preset.schedules[H3_REFINE_SCHEDULE], model.files.repo_dir)
    refine_keys = _refine_fold_keys(schedulers, spec.anchors, windows, start, references=bool(spec.references), tail=spec.tail is not None)
    return _SharedTransformer(refine_keys)


# ---- Extend --------------------------------------------------------------------------------------------------------------


def _check_extend_arguments(model: _H3Model, source: ExtendSource, extend_frames: int) -> None:
    """Raise unless the model can extend, *extend_frames* is a positive multiple of 17, and *source* is a 24 fps clip with a size that is a multiple of 32.

    Raises:
        RuntimeError: If the model was not loaded for extend.
        ValueError: For a bad frame count, a source that is not 24 fps, or a size that is not a multiple of 32.
    """
    _require_mode(model, "extend")
    if extend_frames < H3_FRAMES_PER_CHUNK or extend_frames % H3_FRAMES_PER_CHUNK:
        raise ValueError(f"extend_frames must be a positive multiple of {H3_FRAMES_PER_CHUNK}, got {extend_frames}.")
    if abs(source.fps - H3_FPS) > EXTEND_FPS_TOLERANCE:
        raise ValueError(f"MiniMax H3 extends {H3_FPS} fps clips only; the source runs at {source.fps:g} fps.")
    if source.width % H3_ROW_PIXELS or source.height % H3_ROW_PIXELS:
        raise ValueError(f"MiniMax H3 extends clips whose size is a multiple of {H3_ROW_PIXELS}; the source is {source.width}x{source.height}.")


def _window_curves(clip: _Rendered, given: np.ndarray, stored: H3Tail | None) -> np.ndarray | None:
    """Return the colour curves to apply to the window's new frames: the source's stored ones, or else measured.

    A source with stored latents has its own curves, or none, and they are used as they are. Without stored latents the
    tail was encoded, which shifts the tone, so the curves map the first ``MATCH_FRAMES`` decoded frames of the window back
    to the *given* frames of the source they were made from.
    """
    if stored is not None:
        return stored.curves
    return color_curves(given[:MATCH_FRAMES], clip.frames[:MATCH_FRAMES])


def _write_segment(clip: _Rendered, source: ExtendSource, extend_frames: int, directory: Path, *, audio: bool, given: np.ndarray, stored: H3Tail | None) -> ExtendSegment:
    """Write the new part of a decoded extension window: its frames to ``segment.mp4`` and, with *audio*, its sound to ``segment.wav``.

    The 22 frames of the carried tail, and the sound that covers them, are dropped. The video is encoded with the
    source's size, frame rate and colour tags so that it can be stream-copied onto it. The WAV starts exactly at the new
    part and runs at the join's sample rate. The new frames go through the colour curves of :func:`_window_curves` (*given* is the
    source's tail, *stored* its stored latents). The window's latents, with the curves, are appended to ``segment.mp4`` for the file the part is joined into (``source.frame_count + extend_frames`` frames).

    Raises:
        RuntimeError: If the window did not decode to ``22 + extend_frames`` frames.
    """
    expected = conditioning.TAIL_FRAMES + extend_frames
    if len(clip.frames) != expected:
        raise RuntimeError(f"The extension window decoded to {len(clip.frames)} frames, expected {expected}.")
    video_path = directory / "segment.mp4"
    command = build_segment_command(source.width, source.height, source.fps_text, video_path, color_space=source.color_space, color_primaries=source.color_primaries, color_trc=source.color_trc)
    curves = _window_curves(clip, given, stored)
    new_frames = clip.frames[conditioning.TAIL_FRAMES :]
    write_segment_frames(new_frames if curves is None else (apply_color_curves(frame, curves) for frame in new_frames), command)
    save_h3_tail(video_path, None if clip.tail is None else replace(clip.tail, curves=curves), frame_count=source.frame_count + extend_frames)
    if not audio:
        return ExtendSegment(video_path=video_path)
    audio_path = directory / "segment.wav"
    write_pcm16_wav(_new_audio(clip.waveform, extend_frames), audio_path)
    return ExtendSegment(video_path=video_path, audio_path=audio_path, lead_samples=0)


def _extend(
    model: _H3Model,
    source: ExtendSource,
    prompt: str,
    *,
    extend_frames: int,
    seed: int,
    forwards: int,
    directory: Path,
    audio_output: bool,
    step_callback: Callable[[dict[str, Any]], None] | None,
    audio_track: AudioTrack | None = None,
    references: Sequence[Image.Image] = (),
    upscale: bool = False,
    review: Callable[[Path], None] | None = None,
) -> ExtendSegment:
    """Read the source's tail, render the window that starts with it, and write the new part.

    With *upscale* the window is made at half the source's size and upscaled to it (see :func:`_render_upscaled`), and *review*
    sees the half-size window.
    With an *audio_track* the window's whole sound is held: the source's sound under the tail, then the track. The model
    makes no sound, so no ``segment.wav`` is written: a workflow stage writes it from the same window waveform.

    A source that stored its latents (``usable_h3_tail``; at both sizes with *upscale*) has them pinned: nothing is encoded and
    no curve is measured, and the curves it stored, if any, are applied to the new frames. Any other source has its tail encoded and the
    new frames colour matched (see :func:`_window_curves`). Either way the segment stores the window's latents and the curves.
    """
    stored = usable_h3_tail(source, upscale=upscale)
    tail = read_source_tail(source, frames=conditioning.TAIL_FRAMES)
    if audio_track is not None:
        tail_audio = window_waveform(source, audio_track, carry_frames=conditioning.TAIL_FRAMES, extend_frames=extend_frames, rate=h3_audio.AUDIO_SAMPLE_RATE)
    else:
        tail_audio = read_source_tail_audio(source, h3_audio.AUDIO_SAMPLE_RATE, frames=conditioning.TAIL_FRAMES) if source.has_audio else None
    window = conditioning.TAIL_FRAMES + extend_frames
    spec = _ClipSpec(
        prompt=prompt,
        width=source.width,
        height=source.height,
        num_frames=window,
        seed=seed,
        forwards=forwards,
        tail=tail,
        tail_latents=_pinned(stored.full) if stored is not None else None,
        half_tail_latents=_pinned(stored.half) if stored is not None and stored.half is not None and upscale else None,
        references=tuple(references),
        tail_audio=tail_audio,
        track=audio_track is not None,
        mode="extend",
        on_step=_progress(step_callback, _PHASE),
    )
    with _out_of_memory_as_error(source.width, source.height, window):
        clip = _render_upscaled(model, spec, step_callback=step_callback, review=review) if upscale else _render(model, spec)
    return _write_segment(clip, source, extend_frames, directory, audio=audio_output and source.has_audio, given=tail, stored=stored)


def _half_frames(frames: np.ndarray) -> np.ndarray:
    """Return 8-bit *frames* ``(n, height, width, 3)`` at half size, each output pixel the mean of its 2x2 block."""
    import numpy as np

    n, height, width, channels = frames.shape
    blocks = frames.reshape(n, height // 2, 2, width // 2, 2, channels).astype(np.float32)
    return np.clip(np.rint(blocks.mean(axis=(2, 4))), 0, 255).astype(np.uint8)


# ---- The backend ----------------------------------------------------------------------------------------------------------


def _render_clip(
    model: _H3Model,
    spec: _ClipSpec,
    output_path: Path,
    *,
    stage1_steps: int | None,
    step_callback: Callable[[dict[str, Any]], None] | None,
    review: Callable[[Path], None] | None,
) -> None:
    """Render *spec* in one stage, or at half size plus the latent upscale and refine when *stage1_steps* is set, and write the video to *output_path*.

    The clip's last latent frames are appended to the file (see ``utils/extend_data``) for the Extend that may follow.
    """
    with _out_of_memory_as_error(spec.width, spec.height, spec.num_frames):
        if stage1_steps is None:
            clip = _render(model, replace(spec, on_step=_progress(step_callback, _PHASE)))
        else:
            clip = _render_upscaled(model, spec, step_callback=step_callback, review=review)
        _write_video(clip, output_path)
        save_h3_tail(output_path, clip.tail, frame_count=len(clip.frames))


def _check_system_memory(loras: Sequence[tuple[Path, float]], *, vision: bool = False) -> None:
    """Refuse a load whose job is Too large for system memory, judged as the memory tag judges it.

    The figure is the memory engine's for the job (base, user LoRAs and, with *vision*, the vision tower of a keyframe or references) and the line
    is the one the tag's Too large starts at. A Tight job loads: the command line and the tag have already said so. The decoded frames add to the
    figure per clip, which the load does not know, so it is a floor.

    Raises:
        RuntimeError: If the job is Too large for the machine's system memory.
    """
    import psutil

    total = int(psutil.virtual_memory().total)
    need = h3_cuda_system_bytes(loras_bytes=lora_files_bytes(path for path, _weight in loras), vision=vision)
    if grade(need, total, CUDA_RAM_RATIOS) == TOO_LARGE:
        raise RuntimeError(f"MiniMax H3 needs about {gb_figure(need):g} GB of system memory; this machine has {gb_figure(total):g} GB.")


class H3VideoBackend:
    """Video backend for MiniMax H3 on Windows and Linux: a stored 4-bit transformer copy streamed block by block."""

    name = "h3"

    def load_model(self, model_path: str, **kwargs: Any) -> tuple[_H3Model, VideoModelInfo]:
        """Resolve the model's files and make sure the stored 4-bit copy exists; the models themselves load per clip.

        The first load of a repository writes the copy once, which reads the full transformer and can take several minutes.

        Args:
            model_path: A local H3 folder or the Hub reference of the MiniMax H3 repository.
            **kwargs:
                mode: ``"t2v"`` (default), ``"i2v"`` or ``"extend"``; the clip methods check it.
                preset: The ``H3Preset`` (required).
                loras: ``(path, weight)`` of each user LoRA.
                upscale: Whether the clips are made with the latent upscale; the upscaler's file is then resolved (and downloaded on first use).
                model_name: The name the model was picked by; the stored copy is named after it (see ``stored_copy.copy_name``).
                references: Whether the clips take reference images. Stock H3, and a local or Hub folder that is not converted, then
                    load the Ref2VA transformer's stored copy (written on the first load); a converted folder loads as it is, with
                    the pictures held in the Ref2VA layout. The preset is the partition's, not the pictures': weights of the reference partition run the
                    reference turbo strength and schedules (:func:`~zvisiongenerator.utils.h3_preset.job_preset`). User LoRAs apply to
                    any of them.
                also_extend: Whether the handle also extends clips, whichever mode it was loaded for (one handle then serves a New
                    clip and the Extend parts that follow it).
                low_memory, end_image: Accepted and ignored (a clip method takes its last-frame image).

        Returns:
            Tuple of (backend-private model handle, VideoModelInfo).

        Raises:
            ValueError: For a keyword other than the above (quantize, transformer_source, sampler, image_crf and
                repo_ignore are among those refused), an unknown mode, a missing preset, or an upscale without the 8-step schedule in the preset.
            FileNotFoundError: If a LoRA file, or with upscale the latent upscaler's file, is missing.
            RuntimeError: If CUDA is unavailable, or the load needs more system memory than the machine has.
        """
        unknown = sorted(set(kwargs) - _LOAD_KEYS)
        if unknown:
            raise ValueError(f"MiniMax H3 does not take the option(s): {', '.join(unknown)}.")
        mode = kwargs.get("mode", "t2v")
        if mode not in _MODES:
            raise ValueError(f"Unsupported video generation mode: {mode}")
        preset = kwargs.get("preset")
        if not isinstance(preset, H3Preset):
            raise ValueError("MiniMax H3 needs its preset to load (preset=).")
        references = bool(kwargs.get("references"))
        picked = Path(model_path).expanduser()
        converted = read_converted_h3(picked)
        # The weights decide the turbo strength and shifts, not the pictures; swapped in here, everything below (the copy, its fold keys, sampling and the refine) reads them.
        preset = job_preset(preset, converted, references)
        upscale = bool(kwargs.get("upscale"))
        if upscale and H3_REFINE_SCHEDULE not in preset.schedules:
            raise ValueError(f"The MiniMax H3 upscale refines with the {H3_REFINE_SCHEDULE}-step schedule; the H3 preset has no schedule for it.")
        loras = tuple((Path(path), float(weight)) for path, weight in kwargs.get("loras") or ())
        for path, _weight in loras:
            if not path.exists():
                raise FileNotFoundError(f"LoRA weights not found: {path}")

        import torch

        require_cuda(torch, "MiniMax H3 on Windows and Linux")
        configure_torch_runtime(torch)
        _check_system_memory(loras, vision=references or mode == "i2v")  # a keyframe loads the vision tower as references do
        device = torch.device("cuda")
        if converted is not None:
            files, copy_dir = _converted_copy(picked, converted, preset, upscale)
        elif references:
            # Stock H3 with pictures runs its Ref2VA copy; it is a converted folder, so it takes the converted route.
            ref2va_dir = converted_h3.ensure_ref2va_copy(_models_dir(), preset, device)
            files, copy_dir = _converted_copy(ref2va_dir, read_converted_h3(ref2va_dir), preset, upscale)
        else:
            files = resolve_files(model_path, preset, upscale=upscale)
            shards, config = transformer_files(files.repo_dir)
            copy_dir = stored_copy.ensure_copy(
                _models_dir(), stored_copy.copy_name(kwargs.get("model_name"), model_path), shards, config, files.lora_file, preset.lora_scale, _all_fold_keys(preset, files.repo_dir), device
            )
        return _H3Model(files=files, preset=preset, copy_dir=copy_dir, mode=mode, loras=loras, upscale=upscale, device=device, also_extend=bool(kwargs.get("also_extend"))), _MODEL_INFO

    def text_to_video(
        self,
        model: _H3Model,
        prompt: str,
        width: int,
        height: int,
        num_frames: int,
        seed: int,
        steps: int,
        output_path: str,
        step_callback: Any | None = None,
        audio_track: AudioTrack | None = None,
        references: Sequence[str] = (),
        **kwargs: Any,
    ) -> Path | None:
        """Generate a video, with sound, from a text prompt and write it to *output_path*.

        Args:
            model: Handle returned by ``load_model`` with ``mode="t2v"``.
            prompt: Text prompt.
            width: Video width (a multiple of 32; of 64 with the upscale).
            height: Video height.
            num_frames: Frames at 24 fps, of the form ``17 * n + 5``.
            seed: Random seed.
            steps: Transformer forwards; a step count of the preset's schedules (4 or 8).
            output_path: Path to save the video.
            step_callback: Receives ``{"phase", "current_step", "total_steps"}`` after every forward.
            audio_track: A track to follow: its window from ``start`` is held as the clip's whole sound, so the picture
                follows it. The clip is written with the model's own decoding of that sound; a workflow stage replaces it
                with the track. Not with the upscale.
            references: Paths of reference images. The clip runs on the Ref2VA copy (a converted folder runs itself) with them held at
                their own size, the prompt tagged; with the upscale the refine holds them too.
            **kwargs: ``stage1_steps`` (the forwards of the half-size render, with the upscale) and ``review`` (see
                ``VideoBackend.text_to_video``).

        Returns:
            Path to the generated video.

        Raises:
            ValueError: For unsupported steps, a canvas or frame count off the grid, or inconsistent upscale arguments.
            RuntimeError: If the model was not loaded for this mode, or the GPU runs out of memory.
        """
        _require_mode(model, "t2v")
        stage1_steps, review = kwargs.get("stage1_steps"), kwargs.get("review")
        _check_upscale_arguments(model, stage1_steps, review, width, height)
        forwards = _forwards(model.preset, steps if stage1_steps is None else stage1_steps)
        track_sound = read_track(audio_track, h3_audio.AUDIO_SAMPLE_RATE, num_frames / H3_FPS) if audio_track is not None else None
        spec = _ClipSpec(
            prompt=prompt,
            width=width,
            height=height,
            num_frames=num_frames,
            seed=seed,
            forwards=forwards,
            references=tuple(load_h3_reference(path) for path in references),
            tail_audio=track_sound,
            track=track_sound is not None,
        )
        try:
            _render_clip(model, spec, Path(output_path), stage1_steps=stage1_steps, step_callback=step_callback, review=review)
        finally:
            release_memory()
        return Path(output_path)

    def image_to_video(
        self,
        model: _H3Model,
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
        references: Sequence[str] = (),
        **kwargs: Any,
    ) -> Path | None:
        """Generate a video, with sound, from a first-frame image (and optionally a last-frame image) and a prompt.

        Each image is scaled to cover the canvas and centre-cropped.

        Args:
            model: Handle returned by ``load_model`` with ``mode="i2v"``.
            image_path: The first frame.
            prompt: Text prompt.
            width: Video width.
            height: Video height.
            num_frames: Frames at 24 fps, of the form ``17 * n + 5``.
            seed: Random seed.
            steps: Transformer forwards (4 or 8).
            output_path: Path to save the video.
            step_callback: Receives ``{"phase", "current_step", "total_steps"}`` after every forward.
            audio_track: As for ``text_to_video``.
            references: As for ``text_to_video``; the first frame follows them as the next picture.
            **kwargs: ``end_image`` (the path of the last frame), ``stage1_steps`` and ``review`` (see ``text_to_video``).

        Returns:
            Path to the generated video.

        Raises:
            ValueError: As ``text_to_video``.
            RuntimeError: If the model was not loaded for this mode, or the GPU runs out of memory.
        """
        _require_mode(model, "i2v")
        stage1_steps, review = kwargs.get("stage1_steps"), kwargs.get("review")
        _check_upscale_arguments(model, stage1_steps, review, width, height)
        forwards = _forwards(model.preset, steps if stage1_steps is None else stage1_steps)
        end_image = kwargs.get("end_image")
        images = (open_image_upright(image_path), *((open_image_upright(end_image),) if end_image else ()))
        track_sound = read_track(audio_track, h3_audio.AUDIO_SAMPLE_RATE, num_frames / H3_FPS) if audio_track is not None else None
        spec = _ClipSpec(
            prompt=prompt,
            width=width,
            height=height,
            num_frames=num_frames,
            seed=seed,
            forwards=forwards,
            keyframes=images,
            references=tuple(load_h3_reference(path) for path in references),
            anchors=("first", "last") if end_image else ("first",),
            tail_audio=track_sound,
            track=track_sound is not None,
        )
        try:
            _render_clip(model, spec, Path(output_path), stage1_steps=stage1_steps, step_callback=step_callback, review=review)
        finally:
            release_memory()
        return Path(output_path)

    def extend_video(
        self,
        model: _H3Model,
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
        references: Sequence[str] = (),
        stage1_steps: int | None = None,
        review: Callable[[Path], None] | None = None,
    ) -> ExtendSegment | None:
        """Generate the continuation of a clip: new frames, and their sound, that follow its last frame.

        The clip's last 22 frames, and the sound under them, are pinned at the start of a window of ``22 + extend_frames``
        frames at the clip's own size. The window is generated and decoded, and only its new part is written.

        Args:
            model: Handle returned by ``load_model`` with ``mode="extend"``.
            source: The checked clip to continue (24 fps, a size that is a multiple of 32).
            prompt: Text prompt for what happens next.
            extend_frames: New frames; a positive multiple of 17.
            seed: Random seed.
            steps: Transformer forwards (4 or 8).
            segment_dir: Existing directory that receives ``segment.mp4`` and, with audio, ``segment.wav``.
            audio_output: Whether to write the new part's sound (only when the clip has any). The clip's sound is pinned
                whenever it has some.
            step_callback: Receives ``{"phase", "current_step", "total_steps"}`` after every forward.
            audio_track: A track to follow. The whole window's sound is held instead: the source's sound under the carried
                tail (silence for a silent source), then the track from its start. No ``segment.wav`` is written; the
                Extend sound stage writes it from the same window waveform.
            references: Paths of reference images. The window is generated on the Ref2VA copy (a converted folder runs itself) with
                them held at their own size, the prompt tagged, and the carried tail presented as ``<Video 1>``.
            stage1_steps: With a model loaded with upscale, the forwards of the half-size render: the window is made at half
                the source's size (from its tail halved, with the source's sound held), enlarged 2x and refined at the
                source's size holding its full-size tail. The source's size must then be a multiple of 64.
            review: Called with the path of the decoded half-size window (the carried end included) before the upscale
                (see ``VideoBackend.text_to_video``). Needs *stage1_steps*.

        Returns:
            The generated segment: its video and, with audio, a 48 kHz WAV that starts at the new part.

        Raises:
            ValueError: If ``extend_frames`` is not a positive multiple of 17, the source is not 24 fps or off the size
                grid (64 with the upscale), *steps* is unsupported, or the upscale arguments disagree (*review* without
                *stage1_steps*, or an upscale model without it).
            RuntimeError: If the model was not loaded for extend, *stage1_steps* is set but the model was not loaded with
                upscale, the clip's tail cannot be read, or the GPU runs out of memory.
        """
        _check_extend_arguments(model, source, extend_frames)
        _check_upscale_arguments(model, stage1_steps, review, source.width, source.height)
        forwards = _forwards(model.preset, steps if stage1_steps is None else stage1_steps)
        try:
            return _extend(
                model,
                source,
                prompt,
                extend_frames=extend_frames,
                seed=seed,
                forwards=forwards,
                directory=Path(segment_dir),
                audio_output=audio_output,
                step_callback=step_callback,
                audio_track=audio_track,
                references=tuple(load_h3_reference(path) for path in references),
                upscale=stage1_steps is not None,
                review=review,
            )
        finally:
            release_memory()
