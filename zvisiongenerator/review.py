"""Shared mechanics of the review of an image or a video: announce the pause and wait for the decision."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from zvisiongenerator.core.progress_events import ProgressCallback, emit_progress
from zvisiongenerator.utils.interactive import SkipSignal

__all__ = ["REVIEW_PROMPT", "ReviewOutcome", "await_review_decision", "image_review_enabled"]

REVIEW_PROMPT = "Approve upscale? [y] yes  [r] retake  [n] discard  [q] quit"


@dataclass
class ReviewOutcome:
    """Working state of the review within one generation attempt."""

    wait_seconds: float = 0.0
    decision: str | None = None

    @property
    def declined(self) -> bool:
        """Whether the review ended the attempt: the user discarded the render, retook it, skipped the image or quit."""
        return self.decision in ("discard", "retake", "skip", "quit")


def image_review_enabled(args: Any) -> bool:
    """Return whether *args* ask for the review of an image before its upscale: an upscale is on and ``review`` is set."""
    return bool(getattr(args, "upscale", None) and getattr(args, "review", False))


def await_review_decision(
    skip: SkipSignal,
    *,
    progress_callback: ProgressCallback | None,
    mode: str,
    completed_iterations: int,
    total_iterations: int,
    review: dict[str, Any],
    approved: str | None = None,
    declined: str | None = None,
    asks_prompt: bool = False,
    edits_next: bool = False,
    **paused_extra: Any,
) -> str:
    """Emit ``job_paused``, wait for the review decision, emit ``job_resumed`` and return the decision.

    Timing the wait is up to the caller, as it differs between the image and the video path.

    Args:
        skip: The job's control signal; its review state carries the decision.
        progress_callback: Receives the events; ``None`` emits nothing.
        mode: ``"image"`` or ``"video"``, for the events.
        completed_iterations: Finished iterations when the review starts.
        total_iterations: Iterations in the batch.
        review: The ``review`` payload of ``job_paused``.
        approved: The message the ``y`` key shows; the review's own default when ``None``.
        declined: The message the ``n`` key shows; the review's own default when ``None``.
        asks_prompt: Whether the caller asks for a new prompt with ``SkipSignal.read_lines`` after a retake (a video in a terminal).
        edits_next: Whether the ``e`` key approves and lets the caller ask for the next part's text (a video part with a next part
            in a terminal); the caller then asks with ``SkipSignal.read_lines`` when the decision is ``"approve_edit"``.
        **paused_extra: Further keys of ``job_paused``, such as the ``preview`` image.

    Returns:
        ``"approve"``, ``"approve_edit"`` (only with *edits_next*), ``"retake"``, ``"discard"``, ``"skip"`` (Next) or ``"quit"``.
    """
    options: dict[str, Any] = {key: message for key, message in (("approved", approved), ("declined", declined)) if message is not None}
    if asks_prompt:
        options["asks_prompt"] = True
    if edits_next:
        options["edits_next"] = True
    skip.begin_review(**options)
    emit_progress(
        progress_callback,
        "job_paused",
        mode=mode,
        completed_iterations=completed_iterations,
        total_iterations=total_iterations,
        review=review,
        **paused_extra,
    )
    decision = skip.wait_for_review()
    emit_progress(progress_callback, "job_resumed", mode=mode, completed_iterations=completed_iterations, total_iterations=total_iterations)
    return decision
