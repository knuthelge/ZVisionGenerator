"""Make a new video file from an existing one (an upscale with SeedVR2, or LTX on macOS, or an HDR copy): check the clip, run the job, emit progress events.

The shell that every such job shares is ``FileJob`` and ``run_file_job``; the upscale jobs are built here.
"""

from __future__ import annotations

import math
import os
import shutil
import tempfile
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from zvisiongenerator.core.progress_events import ProgressCallback, emit_generation_finished, emit_progress, exception_message
from zvisiongenerator.core.types import StageOutcome
from zvisiongenerator.core.video_types import ExtendSource, LtxVideoUpscaleRequest, VideoFileUpscaleRequest
from zvisiongenerator.utils.filename import unique_output_path
from zvisiongenerator.utils.interactive import SkipSignal
from zvisiongenerator.utils.provenance import UPSCALE_METHOD_LTX, UPSCALE_METHOD_SEEDVR2, build_video_upscale_payload, mp4_config_args
from zvisiongenerator.utils.seedvr2 import SEEDVR2_BITS
from zvisiongenerator.utils.upscale import VIDEO_UPSCALE_FACTOR, VIDEO_UPSCALE_SEED, WORK_DIR_PREFIX
from zvisiongenerator.utils.video_extend import build_extend_source, inspect_extend_source
from zvisiongenerator.utils.video_splice import build_audio_prep_command, build_final_mux_command, build_segment_command, run_ffmpeg, write_segment_frames
from zvisiongenerator.utils.video_tail import stream_frames
from zvisiongenerator.utils.video_upscale import ltx_upscale_eta, upscale_progress_units

if TYPE_CHECKING:
    import numpy as np

# The problems that stop a job on a clip file; every other one that Extend reports (a short, off-grid, small, 10-bit or
# already upscaled clip) is fine here.
_REFUSED_CODES = frozenset({"no_video_stream", "unreadable", "unreadable_audio", "hdr", "variable_frame_rate", "interlaced", "non_square_pixels"})
# The progress phase the job card shows as batches.
_PHASE = "video_file_upscale"
# The progress phase of an LTX upscale, whose units are its encode, refine steps and decode.
_LTX_PHASE = "video_file_refine"
_STAGE = "upscale"
_OUTPUT_SUFFIX = f"_{VIDEO_UPSCALE_FACTOR}x"
_FAILURE_MESSAGE = "Video upscale failed."
_UPSCALE_REFUSAL = "can't be upscaled: "
_FINISHED_VIDEO = "the upscaled video"


class _Cancelled(Exception):
    """A quit was requested while the upscale was running."""


def read_video_file_source(path: str | Path, *, refusal: str) -> tuple[ExtendSource, dict[str, Any] | None]:
    """Check a video file and return it as a source for a job that makes a new file from it, with the raw settings recorded in it.

    The clip is checked as for Extend, but only the problems that make such a job itself wrong stop it: no video
    stream, an unreadable file or sound, HDR, a variable frame rate, interlacing and non-square pixels.

    Args:
        path: The video file.
        refusal: What follows the file's name in the message of a refused clip, for example ``"can't be upscaled: "``.

    Returns:
        The checked clip (displayed size, frame rate, colour tags, sound) and its embedded config payload, ``None`` when it has none.

    Raises:
        FileNotFoundError: If *path* is not a file.
        ValueError: If the clip is refused; the message names every refused problem.
    """
    inspection = inspect_extend_source(path)
    refused = [problem for problem in inspection.problems if problem.code in _REFUSED_CODES]
    if refused or inspection.probe is None:
        raise ValueError(f"{Path(path).name} {refusal}" + " ".join(problem.message for problem in refused))
    return build_extend_source(path, inspection.probe, inspection.recorded), inspection.config


def read_video_upscale_source(path: str | Path) -> tuple[ExtendSource, dict[str, Any] | None]:
    """Check a video file and return it as an upscale source with the raw settings recorded in it (see ``read_video_file_source``).

    Raises:
        FileNotFoundError: If *path* is not a file.
        ValueError: If the clip cannot be upscaled; the message names every refused problem.
    """
    return read_video_file_source(path, refusal=_UPSCALE_REFUSAL)


@dataclass(frozen=True)
class FileJob:
    """What one job that makes a new video file from an existing one runs, whatever makes the new frames.

    *write* fills the video-only file it is given and returns the frames written, reporting ``progress(done, total)`` in
    *units* and calling ``interrupt()`` between them. *payload* builds the config embedded in the result from the frames
    written and the seconds the job took. The result is ``<source name><suffix>.mp4`` beside the source. *stage* is the
    workflow stage the job card shows, *phase* the progress phase it reads, *failure* the message of a failure that has
    no better one, *finished* what ffmpeg could not finish when the last step fails ("the upscaled video"), and *eta* the seconds left from when each finished unit ended (seconds from the first report),
    ``None`` while it can't tell.
    """

    source: ExtendSource
    recorded_config: Mapping[str, Any] | None
    output_dir: str
    units: int
    phase: str
    seed: int
    suffix: str
    stage: str
    failure: str
    finished: str
    payload: Callable[[int, float], dict[str, Any]]
    write: Callable[[Path, Callable[[int, int], None], Callable[[], None]], int]
    eta: Callable[[Sequence[float], int], float | None]


def run_video_file_upscale(
    upscaler: Any,
    model: Any,
    request: VideoFileUpscaleRequest,
    *,
    progress_callback: ProgressCallback | None = None,
    skip_signal: SkipSignal | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> StageOutcome:
    """Upscale ``request.source`` with SeedVR2 into ``<name>_2x.mp4`` beside it and emit the events of a one-video batch.

    The frames stream from the source through the engine's ``upscale_video`` into an encoder, so memory stays flat
    for any length. Everything is built in a hidden work folder and moved into place at the end, so a quit or a
    failure leaves no file. The source's first audio stream is prepared before the GPU starts and muxed back in at
    the end, and the clip's recorded settings are embedded in the result.

    Args:
        upscaler: The SeedVR2 engine; it needs ``upscale_video``.
        model: The engine's loaded model.
        request: The checked clip, its settings and the plan.
        progress_callback: Receives the progress events.
        skip_signal: A pending quit stops the upscale at the next batch.
        clock: Seconds, for the time left and the recorded time.

    Returns:
        ``success``, ``skipped`` when the job was stopped, or ``failed``.
    """
    upscale = {
        "method": UPSCALE_METHOD_SEEDVR2,
        "factor": VIDEO_UPSCALE_FACTOR,
        "model": request.upscale_model,
        "quantize": SEEDVR2_BITS,
        "softness": request.softness,
        "seed": VIDEO_UPSCALE_SEED,
    }
    job = FileJob(
        source=request.source,
        recorded_config=request.recorded_config,
        output_dir=request.output_dir,
        units=math.ceil(request.source.frame_count / request.batch_size),
        phase=_PHASE,
        seed=VIDEO_UPSCALE_SEED,
        suffix=_OUTPUT_SUFFIX,
        stage=_STAGE,
        failure=_FAILURE_MESSAGE,
        finished=_FINISHED_VIDEO,
        payload=lambda written, elapsed: _upscale_payload(request, written, upscale, elapsed),
        write=lambda video, progress, interrupt: _write_upscaled_video(upscaler, model, request, video, progress=progress, interrupt=interrupt),
        eta=_even_units_eta,
    )
    return run_file_job(job, progress_callback=progress_callback, skip_signal=skip_signal, clock=clock)


def run_ltx_video_upscale(
    backend: Any,
    model: Any,
    request: LtxVideoUpscaleRequest,
    *,
    progress_callback: ProgressCallback | None = None,
    skip_signal: SkipSignal | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> StageOutcome:
    """Upscale ``request.source`` with LTX into ``<name>_2x.mp4`` beside it and emit the events of a one-video batch.

    The backend's ``upscale_video`` encodes the clip, upsamples its latent 2x, refines it in ``request.steps`` steps and
    writes the video; the rest is the SeedVR2 job's: a hidden work folder, the source's own audio muxed back in and its
    recorded settings embedded, so a quit or a failure leaves no file.

    Args:
        backend: The LTX video backend; it needs ``upscale_video``.
        model: Its model handle, loaded for upscale.
        request: The checked clip, its settings and the refine.
        progress_callback: Receives the progress events, one unit per phase (the encode, each step, the decode).
        skip_signal: A pending quit stops the upscale at the next unit.
        clock: Seconds, for the time left and the recorded time.

    Returns:
        ``success``, ``skipped`` when the job was stopped, or ``failed``.
    """
    upscale = {"method": UPSCALE_METHOD_LTX, "factor": VIDEO_UPSCALE_FACTOR, "model": request.model_name, "steps": request.steps, "seed": request.seed}
    job = FileJob(
        source=request.source,
        recorded_config=request.recorded_config,
        output_dir=request.output_dir,
        units=upscale_progress_units(request.steps),
        phase=_LTX_PHASE,
        seed=request.seed,
        suffix=_OUTPUT_SUFFIX,
        stage=_STAGE,
        failure=_FAILURE_MESSAGE,
        finished=_FINISHED_VIDEO,
        payload=lambda written, elapsed: _upscale_payload(request, written, upscale, elapsed),
        write=lambda video, progress, interrupt: backend.upscale_video(
            model, request.source, prompt=request.prompt, seed=request.seed, steps=request.steps, video_path=video, progress=progress, interrupt=interrupt
        ),
        eta=ltx_upscale_eta,
    )
    return run_file_job(job, progress_callback=progress_callback, skip_signal=skip_signal, clock=clock)


def run_file_job(job: FileJob, *, progress_callback: ProgressCallback | None, skip_signal: SkipSignal | None, clock: Callable[[], float]) -> StageOutcome:
    """Run *job* as a one-video batch: the batch, prompt, workflow and generation events around ``_job_to_output``.

    Everything is built in a hidden work folder and moved into place at the end, so a quit or a failure leaves no file.

    Returns:
        ``success``, ``skipped`` when the job was stopped, or ``failed``.
    """
    skip = skip_signal or SkipSignal()
    stem = job.source.path.stem
    context = {"mode": "video", "run_index": 0, "total_runs": 1, "ran_iterations": 1, "total_iterations": 1, "set_name": stem, "prompt_index": 0, "total_prompts": 1}
    prompt = job.source.prompt or ""
    emit_progress(progress_callback, "batch_started", mode="video", total_iterations=1, total_runs=1)
    emit_progress(progress_callback, "prompt_started", **context, prompt=prompt, seed=job.seed)
    if _quit_pending(skip):
        emit_progress(progress_callback, "batch_cancelled", mode="video", completed_iterations=0, total_iterations=1)
        return StageOutcome.skipped

    stage_fields = {"workflow_stage_index": 1, "workflow_total_stages": 1, "workflow_stage_name": job.stage}
    event_context = {**context, "prompt": prompt, "seed": job.seed, "filename": stem}
    emit_progress(progress_callback, "generation_started", **event_context, retry=0)
    emit_progress(progress_callback, "workflow_started", total_stages=1, stage_name=job.stage, stage_names=[job.stage], **event_context)
    emit_progress(progress_callback, "workflow_stage_started", stage_index=1, total_stages=1, stage_name=job.stage, **event_context)
    started = clock()
    output: Path | None = None
    message: str | None = None
    try:
        output = _job_to_output(job, skip=skip, clock=clock, progress=lambda payload: emit_progress(progress_callback, "step_progress", **context, **stage_fields, **payload))
        outcome = StageOutcome.success
    except _Cancelled:
        outcome = StageOutcome.skipped
    except Exception as exc:  # noqa: BLE001 - any failure of the engine, ffmpeg or the files ends this job, never the worker
        outcome = StageOutcome.failed
        message = exception_message(str(exc) or type(exc).__name__)
    status = {StageOutcome.success: "success", StageOutcome.skipped: "skipped"}.get(outcome, "failed")
    emit_progress(progress_callback, "workflow_stage_completed", stage_index=1, total_stages=1, stage_name=job.stage, outcome=status, **event_context)
    emit_progress(progress_callback, "workflow_finished", total_stages=1, completed_stages=1, stage_name=job.stage, status=status, **event_context)
    emit_generation_finished(
        progress_callback,
        event_context=event_context,
        status=status,
        filename=output.name if output else None,
        generation_time=clock() - started,
        output_path=str(output) if output else None,
        message=(message or job.failure) if status == "failed" else None,
    )
    if status == "success":
        emit_progress(progress_callback, "batch_completed", mode="video", completed_iterations=1, total_iterations=1)
    elif status == "skipped":
        emit_progress(progress_callback, "batch_cancelled", mode="video", completed_iterations=0, total_iterations=1)
    else:
        emit_progress(progress_callback, "batch_failed", mode="video", completed_iterations=1, total_iterations=1, message=message or job.failure)
    return outcome


def _job_to_output(job: FileJob, *, skip: SkipSignal, clock: Callable[[], float], progress: Callable[[dict[str, Any]], None]) -> Path:
    """Build the job's file in a work folder, move it beside the source and return its path.

    Raises:
        _Cancelled: If a quit was requested; nothing is left behind.
        RuntimeError: If the engine or ffmpeg fails.
    """
    source = job.source
    started = clock()
    work = Path(tempfile.mkdtemp(dir=job.output_dir, prefix=WORK_DIR_PREFIX))
    try:
        audio = _prepare_audio(source, work)
        progress({"phase": job.phase, "current_step": 0, "total_steps": job.units})
        units_started = clock()
        unit_ends: list[float] = []

        def report(done: int, total: int) -> None:
            del unit_ends[done:]
            unit_ends.extend([clock() - units_started] * (done - len(unit_ends)))
            progress({"phase": job.phase, "current_step": done, "total_steps": total, "eta_secs": job.eta(unit_ends, total)})

        def interrupt() -> None:
            if _quit_pending(skip):
                raise _Cancelled

        video = work / "video.mp4"
        written = job.write(video, report, interrupt)
        payload = job.payload(written, clock() - started)
        finished = work / "finished.mp4"
        run_ffmpeg(build_final_mux_command(video, audio, finished, video_offset=source.video_start, metadata=mp4_config_args(payload)), f"ffmpeg could not finish {job.finished}")
        interrupt()
        target = unique_output_path(job.output_dir, f"{source.path.stem}{job.suffix}", ".mp4")
        os.replace(finished, target)
        return target
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _upscale_payload(request: VideoFileUpscaleRequest | LtxVideoUpscaleRequest, written: int, upscale: Mapping[str, Any], elapsed: float) -> dict[str, Any]:
    """Return the config embedded in an upscaled clip of *written* frames made in *elapsed* seconds."""
    source = request.source
    return build_video_upscale_payload(
        request.recorded_config,
        source_path=str(source.path),
        source_width=source.width,
        source_height=source.height,
        width=request.width,
        height=request.height,
        frame_count=written,
        audio=source.has_audio,
        upscale=upscale,
        generation_time=elapsed,
    )


def _even_units_eta(finished: Sequence[float], total: int) -> float | None:
    """Return the seconds left when every unit takes as long as the average finished one (SeedVR2's equal batches)."""
    done = len(finished)
    return finished[-1] / done * (total - done) if done else None


def _prepare_audio(source: ExtendSource, work: Path) -> Path | None:
    """Write the source's first audio stream to the work folder as AAC (copied when it already is) and return it; ``None`` without sound."""
    if not source.has_audio:
        return None
    audio = work / "audio.m4a"
    copy = source.probe is not None and source.probe.audio_codec == "aac"
    run_ffmpeg(build_audio_prep_command(source.path, audio, copy=copy), "ffmpeg could not read the video's sound")
    return audio


def _write_upscaled_video(
    upscaler: Any,
    model: Any,
    request: VideoFileUpscaleRequest,
    video: Path,
    *,
    progress: Callable[[int, int], None],
    interrupt: Callable[[], None],
) -> int:
    """Stream the source's frames through the engine into the video-only file *video* and return the frames written.

    The engine's iterator and the reader are always closed here, because the writer stops quietly when its encoder
    exits early, and the engine frees its models only when its iterator ends or is closed.
    """
    source = request.source
    frames = stream_frames(source.path, width=source.width, height=source.height)
    upscaled = upscaler.upscale_video(
        model,
        frames,
        width=request.width,
        height=request.height,
        total_frames=source.frame_count,
        seed=VIDEO_UPSCALE_SEED,
        softness=request.softness,
        batch_size=request.batch_size,
        progress=progress,
        interrupt=interrupt,
    )
    written = 0

    def counted() -> Iterator[np.ndarray]:
        nonlocal written
        for frame in upscaled:
            written += 1
            yield frame

    try:
        command = build_segment_command(request.width, request.height, source.fps_text, video, color_space=source.color_space, color_primaries=source.color_primaries, color_trc=source.color_trc)
        write_segment_frames(counted(), command, description="the upscaled video")
    finally:
        _close(upscaled)
        _close(frames)
    return written


def _close(iterator: Any) -> None:
    """Close *iterator* when it can be closed (a generator is), so what it holds is released."""
    close = getattr(iterator, "close", None)
    if close is not None:
        close()


def _quit_pending(skip: SkipSignal) -> bool:
    """Return whether a quit is queued on *skip* (it stays queued)."""
    return skip.pending() == "quit"
