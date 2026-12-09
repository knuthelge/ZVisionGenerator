"""Decide what Auto chain does to a video job, for the command line and the Web UI alike.

:func:`auto_chain` judges the job as set, applies the decision to its arguments and returns the :class:`AutoChainDecision`: only a job that grades Too large or is longer than its Longest part changes, and every
other job is made as one clip, as without Auto chain. Both the decision and the parts leave :data:`~zvisiongenerator.utils.video_memory_job.OTHER_PROGRAMS_BYTES` of a discrete card free (:func:`needs_parts`), which no label shows. It prints nothing; the caller words the decision (in its own terms: flags on the command line, switches in the Web UI).
Auto chain never changes Low memory: parts are planned at the job's own setting, and :func:`plan_chain` is the one rule that plans them, for this decision and the Web UI's memory
answer alike.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from zvisiongenerator.utils.config import video_family
from zvisiongenerator.utils.memory_grade import TOO_LARGE
from zvisiongenerator.utils.memory_verdict import MemoryJob, MemoryWeights, judge
from zvisiongenerator.utils.video_memory_job import ChainPlan, args_memory_job, leave_room, plan_extend_chain, plan_new_chain, video_weights
from zvisiongenerator.utils.video_parts import ExtendPart, longest_part_frames
from zvisiongenerator.utils.video_support import unsupported_video_request

if TYPE_CHECKING:
    import argparse

    from zvisiongenerator.core.video_family import VideoFamily
    from zvisiongenerator.utils.model_memory import MemoryBudget

__all__ = [
    "END_IMAGE",
    "LOW_MEMORY",
    "NO_ESTIMATE",
    "NO_PART_FITS",
    "PROMPT_FILE",
    "REFUSED",
    "AutoChainDecision",
    "auto_chain",
    "decide_auto_chain",
    "needs_parts",
    "plan_chain",
    "unsplittable",
]

# The reason codes of a job that runs as one clip although Auto chain is on (``AutoChainDecision.reason``, ``_Unsplittable.code`` and ``plan_chain``'s second value).
NO_ESTIMATE = "no_estimate"
END_IMAGE = "end_image"
PROMPT_FILE = "prompt_file"
REFUSED = "refused"
LOW_MEMORY = "low_memory"
NO_PART_FITS = "too_large"


@dataclass(frozen=True)
class _Unsplittable:
    """Why a job can never be made in parts.

    Attributes:
        code: ``PROMPT_FILE`` or ``END_IMAGE`` (the job itself) or ``REFUSED`` (the family cannot extend a clip here).
        detail: The family's own refusal, for ``REFUSED``.
    """

    code: str
    detail: str | None = None


@dataclass(frozen=True)
class AutoChainDecision:
    """What Auto chain does to one job; the default does nothing.

    Attributes:
        parts: The parts to make the job in (a New clip's part 1 first), or ``None`` for one clip.
        reason: Why the job runs as one clip although Auto chain is on (no estimate, it cannot be split, or even its shortest part is Too large), as a code (``NO_ESTIMATE``,
            ``END_IMAGE``, ``PROMPT_FILE``, ``REFUSED``, ``LOW_MEMORY`` or ``NO_PART_FITS``); ``None`` otherwise.
        detail: The family's own refusal, for ``REFUSED``; ``None`` otherwise.
    """

    parts: tuple[ExtendPart, ...] | None = None
    reason: str | None = None
    detail: str | None = None


def auto_chain(
    args: argparse.Namespace, config: dict[str, Any], model_family: str, model_name: str, resolved_model: str, machine: MemoryBudget | None, *, prompt_file: bool = False
) -> AutoChainDecision:
    """Decide what Auto chain does to the job *args* describe, apply it to *args* and return the decision.

    A job made in parts gets ``video_parts`` and ``num_frames`` set to the window of part 1: its frames for a New clip (the whole length before), its carried and new frames for
    an Extend (whose ``extend_source`` and ``extend_frames`` are set before and stay). Any other job is left as it is.

    Args:
        args: The run's arguments, whose size, frames and Low memory are settled.
        config: The loaded config.
        model_family: The detected video model family.
        model_name: The model as picked.
        resolved_model: What the name resolves to: a model folder or ``owner/repo[@revision]``.
        machine: The memory this machine offers; ``None`` when it has none.
        prompt_file: Whether the job's prompts come from a prompts file, which runs each prompt as one clip.
    """
    decision = decide_auto_chain(args, config, model_family, video_weights(model_family, model_name, resolved_model), machine, prompt_file=prompt_file)
    if decision.parts is not None:
        args.video_parts = decision.parts
        args.num_frames = decision.parts[0].window
    return decision


def decide_auto_chain(
    args: argparse.Namespace, config: dict[str, Any], model_family: str, weights: MemoryWeights | None, machine: MemoryBudget | None, *, prompt_file: bool = False
) -> AutoChainDecision:
    """Return what Auto chain does to the job *args* describe: the plan of the Web UI's tag, or nothing. It changes nothing.

    Only a job that is Too large once the room for other programs is left free (:func:`needs_parts`), or longer than the Longest part (``args.longest_part``, seconds), changes: a clip that grades Tight but would
    be Too large with that room is split, because Auto chain is choosing to run it as one clip. It is made in parts at the Low memory level the job has: a New clip as the longest first clip
    that is not Too large and within the cap, then the fewest Extends that are not; an Extend as the fewest Extends that are not Too large and within the cap; a part may be Tight. A job that cannot be split,
    that cannot be judged (it then ignores the cap), or whose shortest part is still Too large is one clip with a reason.

    Args:
        args: The run's arguments (``extend_source`` set makes it an extension that adds ``extend_frames``; ``end_image_path`` is a last frame; ``longest_part`` is the cap in seconds, ``fps`` the rate it is counted at).
        config: The loaded config.
        model_family: The detected video model family.
        weights: What the model's files hold; ``None`` when they cannot be sized.
        machine: The memory this machine offers; ``None`` when it has none.
        prompt_file: Whether the job's prompts come from a prompts file; a Too large one is then one clip, with the reason ``PROMPT_FILE``.
    """
    family = video_family(config, model_family)
    if family is None or weights is None or machine is None or not machine.gpu_bytes:
        return AutoChainDecision(reason=NO_ESTIMATE)
    job = args_memory_job(args, model_family)
    new_frames = args.extend_frames if getattr(args, "extend_source", None) is not None else None
    longest = _longest_frames(args, family, extending=new_frames is not None)
    try:
        splits = needs_parts(job, machine, weights, length=job.frames if new_frames is None else new_frames, longest=longest)
    except ValueError:
        return AutoChainDecision(reason=NO_ESTIMATE)
    if not splits:
        return AutoChainDecision()
    blocked = unsplittable(config, model_family, extending=new_frames is not None, upscale=job.upscale, end_image=args.end_image_path is not None, prompt_file=prompt_file)
    if blocked is not None:
        return AutoChainDecision(reason=blocked.code, detail=blocked.detail)
    plan, why = plan_chain(job, family, machine, weights, new_frames=new_frames, longest=longest)
    return AutoChainDecision(parts=None if plan is None else plan.parts, reason=why)


def needs_parts(job: MemoryJob, machine: MemoryBudget, weights: MemoryWeights, *, length: int, longest: int | None) -> bool:
    """Return whether Auto chain makes *job* in parts: it is Too large with the room for other programs left free (:func:`~zvisiongenerator.utils.video_memory_job.leave_room`), or *length* is over *longest*.

    The one test Auto chain's decision and the Web UI's memory answer share, so the tag shows the plan a submit makes.

    Args:
        job: The clip as set, or the extension's window.
        machine: The memory this machine offers.
        weights: What the model's files hold.
        length: The frames the job adds: the clip's, or the extension's new frames.
        longest: The longest a part may be, in frames; ``None`` for no cap.

    Raises:
        ValueError: If the job cannot be judged (see :func:`~zvisiongenerator.utils.memory_verdict.judge`).
    """
    return judge(job, leave_room(machine), weights).status == TOO_LARGE or (longest is not None and length > longest)


def _longest_frames(args: argparse.Namespace, family: VideoFamily, *, extending: bool) -> int | None:
    """Return the Longest part of the job *args* describe in frames (``longest_part_frames``), or ``None`` when it has none."""
    seconds = getattr(args, "longest_part", None)
    return None if seconds is None else longest_part_frames(seconds, args.fps, family, extending=extending)


def plan_chain(job: MemoryJob, family: VideoFamily, machine: MemoryBudget, weights: MemoryWeights, *, new_frames: int | None, longest: int | None = None) -> tuple[ChainPlan | None, str | None]:
    """Return the parts of a *job* that is Too large or longer than *longest* at its own Low memory level, or why it has none: the one rule Auto chain and the Web UI's memory answer share.

    Args:
        job: The clip as set, or the extension's window.
        family: The model's family on this platform.
        machine: The memory this machine offers.
        weights: What the model's files hold.
        new_frames: The frames an extension adds; ``None`` for a New clip.
        longest: The longest a part may be, from ``longest_part_frames`` (part 1's limit for a New clip, the most an Extend adds for an extension); ``None`` for no cap.

    Returns:
        ``(plan, None)``, or ``(None, code)`` where *code* is ``"low_memory"`` (an LTX job with Low memory off that Low memory on would not leave Too large) or ``"too_large"``
        (even the shortest part is Too large).
    """
    plan = _plan(job, family, machine, weights, new_frames, longest)
    if plan is not None:
        return plan, None
    return None, LOW_MEMORY if _low_memory_helps(job, family, machine, weights, new_frames, longest) else NO_PART_FITS


def _plan(job: MemoryJob, family: VideoFamily, machine: MemoryBudget, weights: MemoryWeights, new_frames: int | None, longest: int | None) -> ChainPlan | None:
    """Return the plan of a *job* made in parts: a New clip's, or an Extend's when *new_frames* is set."""
    if new_frames is None:
        return plan_new_chain(job, family, machine, weights, longest=longest)
    return plan_extend_chain(job, new_frames, family, machine, weights, longest=longest)


def _low_memory_helps(job: MemoryJob, family: VideoFamily, machine: MemoryBudget, weights: MemoryWeights, new_frames: int | None, longest: int | None) -> bool:
    """Return whether an LTX *job* with Low memory off would not be Too large as one clip, or would be made in parts, with Low memory on."""
    if job.family != "ltx" or job.low_memory:
        return False
    on = replace(job, low_memory=True)
    try:
        verdict = judge(on, leave_room(machine), weights)
    except ValueError:
        return False
    return verdict.status != TOO_LARGE or _plan(on, family, machine, weights, new_frames, longest) is not None


def unsplittable(config: dict[str, Any], model_family: str, *, extending: bool, upscale: bool, end_image: bool, prompt_file: bool = False) -> _Unsplittable | None:
    """Return why a job can never be made in parts, whatever the memory says, or ``None`` when nothing blocks it.

    The one rule the Web UI's memory answer and Auto chain's decision share. A model that cannot extend here, or cannot upscale an extension
    when the clip is upscaled, has no parts to offer. A last frame only blocks a New clip, because its request already refuses one for an extension. A prompts file blocks
    both, before any other reason: it runs each prompt as one clip.

    Args:
        config: The loaded config.
        model_family: The detected video model family.
        extending: Whether the job extends a video (a New clip otherwise).
        upscale: Whether the clip is upscaled, as every part of it is.
        end_image: Whether the clip ends on a last frame.
        prompt_file: Whether the job's prompts come from a prompts file.
    """
    if prompt_file:
        return _Unsplittable(PROMPT_FILE)
    try:
        refusal = unsupported_video_request(config, model_family, image=False, extend=True, upscale=upscale)
    except ValueError:
        refusal = None
    if refusal is not None:
        return _Unsplittable(REFUSED, refusal)
    if extending:
        return None
    return _Unsplittable(END_IMAGE) if end_image else None
