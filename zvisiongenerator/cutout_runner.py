"""Remove the background of one existing image: check it, cut the subject out, save a transparent copy, emit progress events."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from PIL import Image

from zvisiongenerator.backends import create_matte_chain
from zvisiongenerator.core.progress_events import ProgressCallback, emit_generation_finished, emit_progress, exception_message
from zvisiongenerator.core.types import StageOutcome
from zvisiongenerator.utils.atomic_write import write_new_file
from zvisiongenerator.utils.derived_image import encode_png, read_working_copy
from zvisiongenerator.utils.edit_request import image_is_cutout
from zvisiongenerator.utils.filename import derived_stem
from zvisiongenerator.utils.input_images import image_upright_size
from zvisiongenerator.utils.interactive import SkipSignal
from zvisiongenerator.utils.provenance import image_prompt_text, with_copied_from

if TYPE_CHECKING:
    from zvisiongenerator.core.matte import MatteChain

__all__ = ["CUTOUT_TAG", "CutoutCheck", "CutoutSource", "check_cutout_source", "cutout_config", "read_cutout_source", "run_cutout", "save_cutout"]

CUTOUT_TAG = "cutout"
_REFUSAL = "can't have its background removed: "
_STAGE = "matte"
_FAILURE_MESSAGE = "Background removal failed."


@dataclass(frozen=True)
class CutoutCheck:
    """What the header of an image says about removing its background: its file, upright size and prompt."""

    path: Path
    width: int
    height: int
    prompt: str | None


@dataclass(frozen=True)
class CutoutSource:
    """An image to cut out: its file, upright sRGB RGB pixels, EXIF, prompt and the settings recorded in it (None when it has none)."""

    path: Path
    image: Image.Image
    exif: Image.Exif
    prompt: str | None
    config: dict[str, Any] | None


def check_cutout_source(path: Path) -> CutoutCheck:
    """Check from its header that the image at *path* can have its background removed, without decoding its pixels.

    Args:
        path: An existing image file.

    Returns:
        The file, its upright size and its prompt.

    Raises:
        FileNotFoundError: If *path* does not exist.
        ValueError: If the file is not a readable image or already has a transparent background.
    """
    try:
        with Image.open(path) as image:
            if image_is_cutout(image):
                raise ValueError(_already_transparent(path))
            width, height = image_upright_size(image)
            prompt = image_prompt_text(image)
    except FileNotFoundError:
        raise
    except (OSError, Image.UnidentifiedImageError, Image.DecompressionBombError) as exc:
        raise ValueError(f"{path.name} {_REFUSAL}the file isn't a readable image.") from exc
    return CutoutCheck(path=path, width=width, height=height, prompt=prompt)


def read_cutout_source(path: Path) -> CutoutSource:
    """Read the image at *path* as an upright sRGB RGB picture to cut out, with its prompt and recorded settings.

    Raises:
        FileNotFoundError: If *path* does not exist.
        ValueError: If the file is not a readable image, its pixel format is not supported or it already has a transparent background.
    """
    working, prompt, config = read_working_copy(path, refusal=_REFUSAL)
    if image_is_cutout(working):
        raise ValueError(_already_transparent(path))
    return CutoutSource(path=path, image=working.convert("RGB"), exif=working.getexif(), prompt=prompt, config=config)


def cutout_config(config: dict[str, Any] | None, source_path: Path) -> dict[str, Any] | None:
    """Return the settings to record in the cut-out of *source_path*: *config* marked transparent and as a copy of the source, or ``None`` when it has none."""
    if config is None:
        return None
    generation = {**(config.get("generation") or {}), "transparent": True}
    return with_copied_from({**config, "generation": generation}, source_path)


def save_cutout(source: CutoutSource, cut: Image.Image) -> Path:
    """Save *cut* as ``<name>_cutout.png`` beside the source, or the next free ``_cutout_2`` name, and return its path.

    Raises:
        OSError: If the file cannot be written.
    """
    stem = derived_stem(source.path, CUTOUT_TAG)
    data = encode_png(cut, source.exif, source.prompt, cutout_config(source.config, source.path))
    return write_new_file(source.path.parent / f"{stem}.png", data, stem=stem)


def run_cutout(
    source_path: Path,
    *,
    create_chain: Callable[[], MatteChain] = create_matte_chain,
    progress_callback: ProgressCallback | None = None,
    skip_signal: SkipSignal | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> StageOutcome:
    """Cut the subject out of the image at *source_path*, save ``<name>_cutout.png`` beside it and emit the events of a one-image batch.

    A Stop that arrives before the run or while the cut-out runs writes no file.

    Args:
        source_path: The image to cut out.
        create_chain: Makes the background removal chain.
        progress_callback: Receives the progress events.
        skip_signal: A pending quit ends the job before the file is written.
        clock: Seconds, for the recorded time.

    Returns:
        ``success``, ``skipped`` when the job was stopped, or ``failed``.
    """
    skip = skip_signal or SkipSignal()
    stem = source_path.stem
    context = {"mode": "image", "run_index": 0, "total_runs": 1, "ran_iterations": 1, "total_iterations": 1, "set_name": stem, "prompt_index": 0, "total_prompts": 1}
    emit_progress(progress_callback, "batch_started", mode="image", total_iterations=1, total_runs=1)
    emit_progress(progress_callback, "prompt_started", **context, prompt="", seed=0)
    if skip.pending() == "quit":
        emit_progress(progress_callback, "batch_cancelled", mode="image", completed_iterations=0, total_iterations=1)
        return StageOutcome.skipped

    event_context = {**context, "prompt": "", "seed": 0, "filename": stem}
    emit_progress(progress_callback, "generation_started", **event_context, retry=0)
    emit_progress(progress_callback, "workflow_started", total_stages=1, stage_name=_STAGE, stage_names=[_STAGE], **event_context)
    emit_progress(progress_callback, "workflow_stage_started", stage_index=1, total_stages=1, stage_name=_STAGE, **event_context)
    started = clock()
    output: Path | None = None
    message: str | None = None
    try:
        source = read_cutout_source(source_path)
        chain = create_chain()
        try:
            cut = chain.cut_out(source.image)
        finally:
            chain.close()
        if skip.pending() == "quit":
            outcome = StageOutcome.skipped
        else:
            output = save_cutout(source, cut)
            outcome = StageOutcome.success
    except Exception as exc:  # noqa: BLE001 - any failure of the read, the models or the file ends this job, never the worker
        outcome = StageOutcome.failed
        message = exception_message(str(exc) or type(exc).__name__)
    status = {StageOutcome.success: "success", StageOutcome.skipped: "skipped"}.get(outcome, "failed")
    emit_progress(progress_callback, "workflow_stage_completed", stage_index=1, total_stages=1, stage_name=_STAGE, outcome=status, **event_context)
    emit_progress(progress_callback, "workflow_finished", total_stages=1, completed_stages=1, stage_name=_STAGE, status=status, **event_context)
    emit_generation_finished(
        progress_callback,
        event_context=event_context,
        status=status,
        filename=output.name if output else None,
        generation_time=clock() - started,
        output_path=str(output) if output else None,
        message=(message or _FAILURE_MESSAGE) if status == "failed" else None,
    )
    if status == "success":
        emit_progress(progress_callback, "batch_completed", mode="image", completed_iterations=1, total_iterations=1)
    elif status == "skipped":
        emit_progress(progress_callback, "batch_cancelled", mode="image", completed_iterations=0, total_iterations=1)
    else:
        emit_progress(progress_callback, "batch_failed", mode="image", completed_iterations=1, total_iterations=1, message=message or _FAILURE_MESSAGE)
    return outcome


def _already_transparent(path: Path) -> str:
    """Return the message for an image at *path* that already has a transparent background."""
    return f"{path.name} already has a transparent background."
