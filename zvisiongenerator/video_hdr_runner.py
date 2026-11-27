"""Make an HDR copy of one existing video file: the frames go through the chosen look into an HLG BT.2020 HEVC file, with progress events."""

from __future__ import annotations

import contextlib
import itertools
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING

from zvisiongenerator.core.progress_events import ProgressCallback
from zvisiongenerator.core.types import StageOutcome
from zvisiongenerator.core.video_types import ExtendSource, VideoHdrRequest
from zvisiongenerator.utils.hdr_encode import build_hlg_encode_command
from zvisiongenerator.utils.interactive import SkipSignal
from zvisiongenerator.utils.provenance import build_video_hdr_payload
from zvisiongenerator.utils.video_splice import write_raw_frames
from zvisiongenerator.utils.video_tail import stream_frames
from zvisiongenerator.video_file_upscale_runner import FileJob, run_file_job

if TYPE_CHECKING:
    import torch

__all__ = ["run_video_hdr"]

_PHASE = "video_hdr"
_STAGE = "hdr"
_OUTPUT_SUFFIX = "_hdr"
_FAILURE_MESSAGE = "HDR conversion failed."
# A job has no seed; the events carry this one.
_SEED = 0
# The frames of a chunk fill about this many pixels: twelve frames of 1280x704.
_CHUNK_PIXELS = 12 * 1280 * 704
# The looks that read the clip twice: once for their colour field, once to convert it.
_TWO_PASS_LOOKS = frozenset({"vivid"})


def run_video_hdr(
    request: VideoHdrRequest,
    *,
    device: str,
    progress_callback: ProgressCallback | None = None,
    skip_signal: SkipSignal | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> StageOutcome:
    """Make ``<name>_hdr.mp4`` beside ``request.source`` and emit the events of a one-video batch.

    The frames stream from the source in chunks onto *device*, are converted by the look, and stream into an HLG BT.2020
    HEVC encoder, so memory stays flat for Natural at any length. Vivid reads the clip twice: the first pass computes its
    colour field at half resolution for the whole clip (kept in system memory) and smooths it over time a block of frames
    at a time on the device, the second converts, moving each chunk's slice of the field to the device.
    Everything is built in a hidden work folder and moved into place at the end, so a quit or a failure leaves no file.
    The source's first audio stream is muxed back in, and its recorded settings are embedded with the look.

    Args:
        request: The checked clip, its settings and the look.
        device: The torch device the maths runs on (``cuda`` or ``mps``).
        progress_callback: Receives the progress events, one unit per frame and pass.
        skip_signal: A pending quit stops the job after the current chunk.
        clock: Seconds, for the recorded time.

    Returns:
        ``success``, ``skipped`` when the job was stopped, or ``failed``.
    """
    source = request.source
    passes = 2 if request.look in _TWO_PASS_LOOKS else 1
    job = FileJob(
        source=source,
        recorded_config=request.recorded_config,
        output_dir=request.output_dir,
        units=source.frame_count * passes,
        phase=_PHASE,
        seed=_SEED,
        suffix=_OUTPUT_SUFFIX,
        stage=_STAGE,
        failure=_FAILURE_MESSAGE,
        finished="the HDR video",
        payload=lambda written, elapsed: build_video_hdr_payload(request.recorded_config, source_path=str(source.path), look=request.look, generation_time=elapsed),
        write=lambda video, progress, interrupt: _write_hdr_video(request, device, video, progress=progress, interrupt=interrupt),
        eta=lambda *_: None,
    )
    return run_file_job(job, progress_callback=progress_callback, skip_signal=skip_signal, clock=clock)


def _write_hdr_video(request: VideoHdrRequest, device: str, video: Path, *, progress: Callable[[int, int], None], interrupt: Callable[[], None]) -> int:
    """Convert the source into the video-only HDR file *video* and return the frames written.

    The decoder is closed by ``_stream_frames``' ``finally`` when its generator is finalised, because the encoder's writer stops quietly when it exits early.
    """
    import torch

    from zvisiongenerator.processing.hdr import hlg_yuv, vivid_field
    from zvisiongenerator.processing.hdr_vivid import smooth_over_time

    source = request.source
    two_pass = request.look in _TWO_PASS_LOOKS
    total = source.frame_count * (2 if two_pass else 1)
    done = 0

    def counted(frames: int) -> None:
        nonlocal done
        done += frames
        progress(min(done, total), total)
        interrupt()

    with torch.no_grad():
        field = None
        if two_pass:
            all_halves = all_codes = None
            seen = 0
            for batch in _batches(source, device):
                half, code = vivid_field(batch)
                all_halves, all_codes = _store(all_halves, seen, half, source.frame_count), _store(all_codes, seen, code, source.frame_count)
                seen += batch.shape[0]
                counted(batch.shape[0])
            if all_halves is None or all_codes is None:
                raise RuntimeError("The video has no frames to read.")
            field = smooth_over_time(all_halves[:seen], all_codes[:seen], device=device)
            del all_halves, all_codes

        written = 0

        def converted() -> Iterator[bytes]:
            nonlocal written
            for batch in _batches(source, device):
                frames = batch.shape[0]
                yield hlg_yuv(batch, request.look, field_half=None if field is None else field[written : written + frames].to(device))
                written += frames
                counted(frames)

        write_raw_frames(converted(), build_hlg_encode_command(source.width, source.height, source.fps_text, video), description="the HDR video")
    return written


def _store(stack: torch.Tensor | None, start: int, chunk: torch.Tensor, capacity: int) -> torch.Tensor:
    """Copy *chunk* into system memory at frame *start* of *stack* and return the stack.

    The stack is allocated for *capacity* frames on first use, so a long clip's per-frame results never sit on the device
    or get copied again to join them; it grows only if the clip turns out longer than its probe said.
    """
    import torch

    end = start + chunk.shape[0]
    if stack is None:
        stack = torch.empty((max(capacity, end), *chunk.shape[1:]), dtype=chunk.dtype)
    elif end > stack.shape[0]:
        stack = torch.cat([stack, stack.new_empty((end - stack.shape[0], *chunk.shape[1:]))])
    stack[start:end] = chunk.cpu()
    return stack


def _batches(source: ExtendSource, device: str) -> Iterator[torch.Tensor]:
    """Yield the source's frames as uint8 ``(B, H, W, 3)`` tensors on *device*, about ``_CHUNK_PIXELS`` pixels each.

    The decode is ffmpeg's default for every clip: a tagged clip is read by its own tags, an untagged one as BT.601 limited
    range, which is the matrix the app's own encoder wrote it with.
    """
    import numpy as np
    import torch

    size = max(1, _CHUNK_PIXELS // (source.width * source.height))
    with contextlib.closing(stream_frames(source.path, width=source.width, height=source.height)) as frames:
        for group in itertools.batched(frames, size):
            yield torch.from_numpy(np.stack(group)).to(device)
