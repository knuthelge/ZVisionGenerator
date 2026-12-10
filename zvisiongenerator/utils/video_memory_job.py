"""Build the video :class:`~zvisiongenerator.utils.memory_verdict.MemoryJob` of a clip or an extension window, for the command line and the Web UI alike.

It also plans a job that is Too large in one go as a chain of parts: ``_fit_check`` turns a job into the "does *n* frames fit?" question that
:mod:`~zvisiongenerator.utils.video_parts` asks, and :func:`plan_new_chain` and :func:`plan_extend_chain` judge the parts they find. Only this planning leaves
:data:`_OTHER_PROGRAMS_BYTES` of a discrete card free (:func:`leave_room`); a verdict shown for a clip or a part is always graded against the whole budget.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

from zvisiongenerator.utils.lora_size import lora_files_bytes
from zvisiongenerator.utils.memory_grade import TOO_LARGE
from zvisiongenerator.utils.memory_verdict import MemoryJob, MemoryVerdict, MemoryWeights, judge
from zvisiongenerator.utils.model_files import find_local_model_dir
from zvisiongenerator.utils.model_memory import GIB
from zvisiongenerator.utils.video_parts import ExtendPart, fewest_parts, plan_new
from zvisiongenerator.utils.weight_totals import resolve_ltx_weights

if TYPE_CHECKING:
    import argparse

    from zvisiongenerator.core.video_family import VideoFamily
    from zvisiongenerator.utils.model_memory import MemoryBudget

__all__ = ["ChainPlan", "args_memory_job", "clip_memory_job", "leave_room", "plan_extend_chain", "plan_new_chain", "video_weights"]

# Memory on a discrete card that other programs hold (the desktop, a browser, an idle Web UI). measured twice at about 0.58 GiB: a part sized to 0.5 GiB ran out of memory. Auto chain sizes parts around it.
_OTHER_PROGRAMS_BYTES = int(0.6 * GIB)

_DEFAULT_FORWARDS = 8


def clip_memory_job(
    family: str,
    *,
    width: int,
    height: int,
    frames: int,
    low_memory: bool = False,
    mode: str = "t2v",
    references: int = 0,
    upscale: bool = False,
    review: bool = False,
    steps: int | None = None,
    lora_bytes: int = 0,
) -> MemoryJob:
    """Return the memory job of a clip of *family* (``"ltx"`` or ``"h3"``) that generates *frames* frames at *width* x *height*.

    Args:
        family: The video family.
        width: The width the model draws (an upscale's enlarged size, when the clip is upscaled).
        height: The height the model draws.
        frames: The frames the model generates: the clip's, or an extension's window.
        low_memory: Whether the clip runs with Low memory on (LTX).
        mode: ``"t2v"``, ``"i2v"`` or ``"extend"``.
        references: How many reference images the clip holds.
        upscale: Whether the clip is upscaled 2x.
        review: Whether the upscale pauses to review the small render first; only an upscale has one.
        steps: The steps the run takes, which set MiniMax H3's expected time; the default count when ``None``.
        lora_bytes: The total size of the LoRA files the clip applies.
    """
    return MemoryJob(
        media="video",
        family=family,
        width=width,
        height=height,
        frames=frames,
        low_memory=low_memory,
        mode=mode,
        references=references,
        upscale=upscale,
        review=upscale and review,
        forwards=steps or _DEFAULT_FORWARDS,
        lora_bytes=lora_bytes,
    )


def args_memory_job(args: argparse.Namespace, family: str) -> MemoryJob:
    """Return the memory job of the clip a video run's arguments describe: ``num_frames`` is the clip's frames, or an extension's window.

    Args:
        args: The run's arguments, once its size, frames and steps are settled (``extend_source`` set makes it an extension).
        family: The video family (``"ltx"`` or ``"h3"``).
    """
    mode = "extend" if getattr(args, "extend_source", None) is not None else "i2v" if getattr(args, "image_path", None) else "t2v"
    return clip_memory_job(
        family,
        width=args.width,
        height=args.height,
        frames=args.num_frames,
        low_memory=args.low_memory,
        mode=mode,
        references=len(getattr(args, "reference_paths", None) or ()),
        upscale=bool(args.upscale),
        review=bool(getattr(args, "review", False)),
        steps=getattr(args, "steps", None),
        lora_bytes=lora_files_bytes(getattr(args, "lora_paths", None) or ()),
    )


def video_weights(family: str, name: str, resolved_path: str, *, find_local_dir: Callable[[str], Path | None] = find_local_model_dir) -> MemoryWeights | None:
    """Return what a video model's files hold, as the memory answer and a job's Auto chain judge it; ``None`` when the family has no estimate or the weights are unknown.

    Args:
        family: The video family (``"ltx"`` or ``"h3"``).
        name: The model as picked.
        resolved_path: What the name resolves to: a model folder or ``owner/repo[@revision]``.
        find_local_dir: Locates a downloaded model directory.
    """
    if family == "ltx":
        resolved = resolve_ltx_weights(name, resolved_path, platform_key=sys.platform, find_local_dir=find_local_dir)
        return None if resolved is None else resolved.weights
    return MemoryWeights() if family == "h3" else None


@dataclass(frozen=True)
class ChainPlan:
    """A job made in parts and how one part grades.

    Attributes:
        parts: The parts in order (a New chain's part 1 first); at least two, as only a Too large job or one longer than Longest part is planned.
        verdict: The verdict of one part, graded against the whole budget: the larger of part 1 (New only) and the largest Extend window. No part is Too large (Fits or Tight).
        frames: The frames the model generates for that part, which *verdict* judged.
    """

    parts: tuple[ExtendPart, ...]
    verdict: MemoryVerdict
    frames: int


def leave_room(machine: MemoryBudget) -> MemoryBudget:
    """Return *machine* with :data:`_OTHER_PROGRAMS_BYTES` of its GPU memory set aside, the budget Auto chain sizes parts against.

    A Mac is returned as it is: its verdict is graded against the total unified memory with its own ratios (``MAC_RATIOS``), not against the GPU bytes this reserve comes off.

    Args:
        machine: The memory this machine offers.
    """
    if machine.unified_bytes is not None:
        return machine
    return replace(machine, gpu_bytes=max(0, machine.gpu_bytes - _OTHER_PROGRAMS_BYTES))


def _fit_check(job: MemoryJob, machine: MemoryBudget, weights: MemoryWeights) -> Callable[[int], bool]:
    """Return the question "does *job* with this many frames fit?": ``True`` for a verdict that is not Too large (Fits or Tight) with :func:`leave_room` applied. A frame count the engine cannot judge does not fit.

    Args:
        job: The job in the mode and at the level it is judged at; its ``frames`` are replaced by the count asked about.
        machine: The memory this machine offers.
        weights: What the model's files hold.
    """
    room = leave_room(machine)

    def fits(frames: int) -> bool:
        try:
            return judge(replace(job, frames=frames), room, weights).status != TOO_LARGE
        except ValueError:
            return False

    return fits


def plan_new_chain(job: MemoryJob, family: VideoFamily, machine: MemoryBudget, weights: MemoryWeights, *, longest: int | None = None) -> ChainPlan | None:
    """Return the parts of a New clip *job* that is Too large or longer than *longest*: the longest clip that is not Too large in its own mode, then the fewest Extends that are not; ``None`` when it cannot be split.

    Args:
        job: The clip as set (t2v or i2v, with its references); ``frames`` is the whole length asked, on the family's frame rule.
        family: The model's family on this platform.
        machine: The memory this machine offers.
        weights: What the model's files hold.
        longest: The longest part 1 may be (``longest_part_frames`` with ``extending=False``), shorter than the whole job; ``None`` for no cap.
    """
    extend_job = replace(job, mode="extend")
    parts = plan_new(job.frames, family, _fit_check(job, machine, weights), _fit_check(extend_job, machine, weights), longest=longest)
    if parts is None:
        return None
    return _plan(parts, job, extend_job, machine, weights)


def plan_extend_chain(job: MemoryJob, new_frames: int, family: VideoFamily, machine: MemoryBudget, weights: MemoryWeights, *, longest: int | None = None) -> ChainPlan | None:
    """Return the parts of an Extend *job* that is Too large or adds more than *longest*: the fewest Extends that are not Too large, each as long as it can be and the last taking the rest; ``None`` when it cannot be split.

    Args:
        job: The extension as set (mode ``"extend"``); ``frames`` is its whole window.
        new_frames: The frames the extension adds, a multiple of the family's extend step.
        family: The model's family on this platform.
        machine: The memory this machine offers.
        weights: What the model's files hold.
        longest: The most frames one Extend may add (``longest_part_frames`` with ``extending=True``); ``None`` for no cap.
    """
    parts = fewest_parts(new_frames, family, _fit_check(job, machine, weights), longest=longest)
    if parts is None:
        return None
    return _plan(parts, None, job, machine, weights)


def _plan(parts: tuple[ExtendPart, ...], first_job: MemoryJob | None, extend_job: MemoryJob, machine: MemoryBudget, weights: MemoryWeights) -> ChainPlan:
    """Return *parts* with the verdict of their largest part: part 1 when it is a New clip (*first_job*), or the largest Extend window."""
    extends = parts[1:] if first_job is not None else parts
    window = max(part.window for part in extends)
    candidates = [(replace(extend_job, frames=window), window)]
    if first_job is not None:
        candidates.append((replace(first_job, frames=parts[0].frames), parts[0].frames))
    judged = [(judge(candidate, machine, weights), frames) for candidate, frames in candidates]
    verdict, frames = max(judged, key=lambda item: (item[0].gpu_bytes, item[0].ram_bytes or 0))
    return ChainPlan(parts=parts, verdict=verdict, frames=frames)
