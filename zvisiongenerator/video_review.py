"""Review of a video clip or part: show it, wait for the decision and turn the decision into the control exception the runner acts on."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from zvisiongenerator.core.progress_events import ProgressCallback
from zvisiongenerator.review import await_review_decision
from zvisiongenerator.utils.interactive import SkipSignal

if TYPE_CHECKING:
    from zvisiongenerator.core.video_types import ExtendSpec, VideoWorkingArtifacts

__all__ = ["VideoCancelled", "VideoDiscarded", "VideoRetaken", "VideoSkipped", "discard_label", "make_video_review", "review_start", "timed_review"]


class VideoCancelled(Exception):
    """Raised from a step callback or the review callable to stop a running video when Quit is queued."""


class VideoSkipped(Exception):
    """Raised from a step callback or the review callable to stop a running video when Next is queued."""


class VideoDiscarded(Exception):
    """Raised from the review callable when the user takes the third action: the clip or part under review is dropped."""


class VideoRetaken(Exception):
    """Raised from the review callable when the user retakes the clip or part, so the same step is made again with a new seed.

    Attributes:
        prompt: The edited prompt of the retake, or ``None`` to keep the text.
    """

    def __init__(self, prompt: str | None = None) -> None:
        super().__init__(prompt)
        self.prompt = prompt


def timed_review(review: Callable[[Path], None], artifacts: VideoWorkingArtifacts) -> Callable[[Path], None]:
    """Wrap *review* so the seconds it blocks, also when it raises, are added to ``artifacts.review_wait``."""

    def _timed(path: Path) -> None:
        started = time.monotonic()
        try:
            review(path)
        finally:
            artifacts.review_wait += time.monotonic() - started

    return _timed


def discard_label(part: int, extends: bool) -> str:
    """Return what the third action of a review keeps, named for the clip or part *part* (1-based) under review.

    Args:
        part: The part under review; 1 for a single clip.
        extends: Whether the job continues a clip (an Extend), which changes what the first part's discard drops.
    """
    if part <= 1:
        return "Discard extension" if extends else "Discard video"
    if part == 2:
        return "Keep only part 1"
    return f"Keep only parts 1–{part - 1}"


def review_start(extend: ExtendSpec | None, *, num_frames: int, upscale: bool) -> float:
    """Return the second of the reviewed clip where the new footage starts; ``0`` for a New clip.

    Without an upscale the reviewed file is the source with the new frames joined on, so the new footage starts after the source.
    With one it is the window the backend made, which starts with the frames it carried from the source.

    Args:
        extend: What the clip continues, or ``None`` for a New clip.
        num_frames: The frames the request generates (the window of an Extend).
        upscale: Whether the clip is reviewed as the small render before an upscale.
    """
    if extend is None:
        return 0.0
    frames = num_frames - extend.frames if upscale else extend.source.frame_count
    return round(frames / extend.source.fps, 3)


def make_video_review(
    skip: SkipSignal,
    *,
    progress_callback: ProgressCallback | None,
    ran_iterations: int,
    attempt: int,
    completed_iterations: int,
    total_iterations: int,
    prompt: str,
    start: float,
    discard_label: str,
    upscale: bool,
) -> Callable[[Path], None]:
    """Build the ``review`` callable of one clip or part.

    The callable is called with the path of the clip (the decoded half-size render before an upscale), shows it and waits for the
    decision. It returns on approve only: it raises ``VideoDiscarded`` on the third action, ``VideoRetaken`` (with the edited
    prompt, if any) on retake, ``VideoSkipped`` on Next and ``VideoCancelled`` on Quit (which stays queued).

    Without a *progress_callback* the job runs in a terminal: the path and the choices are printed, and after a retake the new
    prompt is asked for with ``SkipSignal.read_line``, which also starts the key listener again. A web job's edit comes with its
    decision.

    Args:
        skip: The job's control signal; its review state carries the decision.
        progress_callback: Receives ``job_paused`` (with ``review`` and, under the private key ``review_path``, the file
            for the web runner to serve) and ``job_resumed``.
        ran_iterations: The 1-based iteration under review.
        attempt: The 1-based attempt within that iteration (a Repeat starts the next one).
        completed_iterations: Finished iterations when the review starts.
        total_iterations: Iterations in the batch.
        prompt: The text of the clip or part, as it was sent.
        start: The second where the new footage starts (see :func:`review_start`).
        discard_label: What the third action is called (see :func:`discard_label`).
        upscale: Whether an upscale follows the approval.
    """
    terminal = progress_callback is None
    choices = f"Approve? [y] yes  [r] retake  [n] {discard_label.lower()}  [q] quit"

    def _review(path: Path) -> None:
        if terminal:
            print(f"\n{'Small render' if upscale else 'Clip'}: {path}", flush=True)
            print(choices, flush=True)
        decision = await_review_decision(
            skip,
            progress_callback=progress_callback,
            mode="video",
            completed_iterations=completed_iterations,
            total_iterations=total_iterations,
            review={"iteration": ran_iterations, "attempt": attempt, "prompt": prompt, "start": start, "discard_label": discard_label},
            approved="✔  [y] approved — upscaling." if upscale else "✔  [y] approved.",
            declined=f"✖  [n] {discard_label.lower()}.",
            asks_prompt=terminal,
            **({} if terminal else {"review_path": str(path)}),
        )
        if decision == "quit":
            raise VideoCancelled
        if decision == "discard":
            raise VideoDiscarded
        if decision == "retake":
            raise VideoRetaken(_retake_prompt(skip, prompt, terminal=terminal))
        if decision == "skip":
            raise VideoSkipped

    return _review


def _retake_prompt(skip: SkipSignal, current: str, *, terminal: bool) -> str | None:
    """Return the edited prompt of a retake, or ``None`` to keep *current*.

    In a terminal the ``r`` key has stopped the key listener, so ``read_line`` must always follow; it starts the listener again, also
    when showing the text fails. A blank answer keeps the text. A web job's edit is read only here, for a retake.
    """
    if not terminal:
        return (skip.take_retake_prompt() or "").strip() or None
    try:
        print(f"Prompt: {current}", flush=True)
    finally:
        answer = skip.read_line("New prompt (Enter keeps it): ")
    return answer.strip() or None
