"""Rules of the LTX video file upscale: which clips it takes, its refine steps, its menu option and how its progress is counted."""

from __future__ import annotations

import sys
from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from zvisiongenerator.utils.memory_grade import TIGHT, TOO_LARGE
from zvisiongenerator.utils.prompt_compose import compose_video_prompt
from zvisiongenerator.utils.provenance import optional_int, original_video_workflow
from zvisiongenerator.utils.upscale import SEEDVR2_MEMORY_WARNING, VIDEO_UPSCALE_FACTOR, WARNING_MEMORY, UpscaleOption

if TYPE_CHECKING:
    from zvisiongenerator.utils.memory_verdict import MemoryVerdict
    from zvisiongenerator.utils.model_memory import MemoryBudget

# Pixels per latent cell of the LTX video VAE: an upscaled clip's sides are multiples of it.
_LTX_CELL_PIXELS = 32
# LTX clips have 8k+1 frames: the VAE packs 8 frames into each latent frame after the first.
_LTX_FRAME_STEP = 8


def ltx_upscale_problem(width: int, height: int, frame_count: int) -> str | None:
    """Return why a clip of this size and length can't be upscaled with LTX, or ``None`` when it can.

    LTX refines the clip's own latent, so the clip must already be on its grid: sides that are multiples of 32 and
    8k+1 frames (every LTX render and extension is).
    """
    if width % _LTX_CELL_PIXELS or height % _LTX_CELL_PIXELS:
        return f"Its size, {width}×{height}, isn't a multiple of {_LTX_CELL_PIXELS} on each side, as LTX videos are."
    if frame_count < _LTX_FRAME_STEP + 1 or (frame_count - 1) % _LTX_FRAME_STEP:
        return f"It has {frame_count} frames; LTX videos have 8k+1 (9, 17, … 121, …)."
    return None


def upscale_progress_units(steps: int) -> int:
    """Return the progress units of an LTX upscale with *steps* refine steps: the encode, each step and the decode."""
    return steps + 2


def scene_only_upscale(recorded_config: dict[str, Any] | None) -> bool:
    """Return whether the file behind *recorded_config* is told only its scene when upscaled: an extension, or a video made in parts.

    The record of such a file holds one action, which is wrong for most of the frames, so the refine gets the scene alone.
    An upscale of such a file is read through its own record, which keeps the original's ``parts``.
    """
    return original_video_workflow(recorded_config) == "extend" or (optional_int((recorded_config or {}).get("parts")) or 0) >= 2


def ltx_upscale_prompt(scene: str | None, prompt: str | None, *, extended: bool) -> str:
    """Return what the refine of an LTX upscale is told the clip shows: the scene, then the prompt.

    A clip whose record holds one action for many frames (see ``scene_only_upscale``) gets the scene alone (empty without one).
    """
    return compose_video_prompt(scene, "" if extended else prompt or "")


# Refine steps of an LTX file upscale when the config sets none, and the most it may run (the length of the stage-2 schedule).
DEFAULT_LTX_UPSCALE_STEPS = 2
MAX_LTX_UPSCALE_STEPS = 3


def ltx_upscale_steps(config: dict[str, Any]) -> int:
    """Return the refine steps of an LTX file upscale: ``video_model_presets.ltx.upscale.existing_video_steps``, or the default.

    Raises:
        ValueError: If the value is not an integer from 1 to ``MAX_LTX_UPSCALE_STEPS``.
    """
    upscale = ((config.get("video_model_presets") or {}).get("ltx") or {}).get("upscale") or {}
    steps = upscale.get("existing_video_steps", DEFAULT_LTX_UPSCALE_STEPS) if isinstance(upscale, dict) else DEFAULT_LTX_UPSCALE_STEPS
    if isinstance(steps, bool) or not isinstance(steps, int) or not 1 <= steps <= MAX_LTX_UPSCALE_STEPS:
        raise ValueError(f"video_model_presets.ltx.upscale.existing_video_steps must be an integer from 1 to {MAX_LTX_UPSCALE_STEPS}, got {steps!r}.")
    return steps


def ltx_upscale_verdict(model_ref: str, model_name: str, width: int, height: int, frame_count: int, *, low_memory: bool = True, budget: MemoryBudget | None) -> MemoryVerdict | None:
    """Return the memory verdict of a two-stage LTX render at the upscale's output size (*width* x *height*), which covers the upscale's encode, refine and decode.

    ``None`` when there is no memory budget, or the model's weights cannot be sized from its files or the shipped table.
    """
    from zvisiongenerator.utils.memory_verdict import MemoryJob, judge
    from zvisiongenerator.utils.weight_totals import resolve_ltx_weights

    if budget is None or not budget.gpu_bytes:
        return None
    resolved = resolve_ltx_weights(model_name, model_ref, platform_key=sys.platform)
    if resolved is None:
        return None
    job = MemoryJob(media="video", family="ltx", width=width, height=height, frames=frame_count, low_memory=low_memory, upscale=True)
    try:
        return judge(job, budget, resolved.weights)
    except ValueError:
        return None


def ltx_video_option(width: int, height: int, frame_count: int | None, *, model_ref: str, model_name: str, budget: MemoryBudget | None) -> UpscaleOption:
    """Return the one 2× option of an LTX video upscale, warned when the clip may not fit this computer's memory.

    The warning comes from :func:`ltx_upscale_verdict`. Without a frame count or a memory budget there is no warning. The option is never disabled.
    """
    out_width, out_height = width * VIDEO_UPSCALE_FACTOR, height * VIDEO_UPSCALE_FACTOR
    option = UpscaleOption(factor=VIDEO_UPSCALE_FACTOR, width=out_width, height=out_height, allowed=True)
    if frame_count is None:
        return option
    verdict = ltx_upscale_verdict(model_ref, model_name, out_width, out_height, frame_count, budget=budget)
    if verdict is not None and verdict.status in (TIGHT, TOO_LARGE):
        return replace(option, warning=SEEDVR2_MEMORY_WARNING, warning_code=WARNING_MEMORY)
    return option


# The decode of an LTX upscale takes about this share of one refine step (measured 0.45-0.6 at s and m).
_DECODE_STEP_SHARE = 0.5


def ltx_upscale_eta(finished: Sequence[float], total: int) -> float | None:
    """Return the seconds an LTX upscale has left, from when each of its units finished, or ``None`` before a refine step has.

    The units are the encode, the refine steps and the decode (``upscale_progress_units``). The first unit also holds
    the model loads and the prompt encode and says nothing about the steps, so the estimate starts after the first
    step: the steps' average time for each step left, plus about half a step for the decode.

    Args:
        finished: Seconds from the start of the upscale at which each finished unit ended, in order.
        total: The upscale's progress units.
    """
    done = len(finished)
    if done >= total:
        return 0.0
    if done < 2:
        return None
    per_step = (finished[-1] - finished[0]) / (done - 1)
    steps_left = total - 1 - done
    return per_step * (steps_left + _DECODE_STEP_SHARE)
