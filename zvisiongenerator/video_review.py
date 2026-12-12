"""Review of a video clip or part: show it, wait for the decision and turn the decision into the control exception the runner acts on."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from zvisiongenerator.core.progress_events import ProgressCallback
from zvisiongenerator.review import await_review_decision
from zvisiongenerator.utils.interactive import SkipSignal

if TYPE_CHECKING:
    from zvisiongenerator.core.video_types import ExtendSpec, VideoWorkingArtifacts

__all__ = [
    "NextPart",
    "VideoCancelled",
    "VideoDiscarded",
    "VideoRetaken",
    "VideoSkipped",
    "discard_label",
    "make_video_review",
    "review_start",
    "timed_review",
]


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
        scene: The edited scene of the retake, stripped, for the part and every later one; ``""`` is a blank scene and ``None`` keeps it.
    """

    def __init__(self, prompt: str | None = None, scene: str | None = None) -> None:
        super().__init__(prompt, scene)
        self.prompt = prompt
        self.scene = scene


@dataclass
class NextPart:
    """The next part's text as a review offers it, and the text the review was approved with for it.

    Attributes:
        text: What the next part would be sent now (``{a|b}`` choices not drawn yet, blank for a part with no text).
        edited: The text the user approved the review with, stripped and possibly blank, or ``None`` to keep *text*.
        edited_scene: The scene the user approved the review with for the next part and every one after it, stripped and possibly
            blank, or ``None`` to keep it.
    """

    text: str
    edited: str | None = None
    edited_scene: str | None = None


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
    scene: str,
    start: float,
    discard_label: str,
    upscale: bool,
    next_part: NextPart | None = None,
) -> Callable[[Path], None]:
    """Build the ``review`` callable of one clip or part.

    The callable is called with the path of the clip (the decoded half-size render before an upscale), shows it and waits for the
    decision. It returns on approve only: it raises ``VideoDiscarded`` on the third action, ``VideoRetaken`` (with the edited
    prompt and scene, if any) on retake, ``VideoSkipped`` on Next and ``VideoCancelled`` on Quit (which stays queued).

    Without a *progress_callback* the job runs in a terminal: the path and the choices are printed, and after a retake the new
    prompt and the scene are asked for with ``SkipSignal.read_lines``, which also starts the key listener again. A web job's edit
    comes with its decision.

    With a *next_part* the review offers its text (``next_prompt`` of the payload; the choices line lists ``e`` in a terminal),
    and an approval may come with a replacement text and scene, which the callable leaves in ``next_part.edited`` and
    ``next_part.edited_scene``: an approve cannot return them, as a backend calls the review in the middle of its workflow and
    ignores what it returns.

    Args:
        skip: The job's control signal; its review state carries the decision.
        progress_callback: Receives ``job_paused`` (with ``review`` and, under the private key ``review_path``, the file
            for the web runner to serve) and ``job_resumed``.
        ran_iterations: The 1-based iteration under review.
        attempt: The 1-based attempt within that iteration (a Repeat starts the next one).
        completed_iterations: Finished iterations when the review starts.
        total_iterations: Iterations in the batch.
        prompt: The text of the clip or part, as it was sent.
        scene: The scene of the clip or part, as it was sent and as later parts will be (``""`` without one).
        start: The second where the new footage starts (see :func:`review_start`).
        discard_label: What the third action is called (see :func:`discard_label`).
        upscale: Whether an upscale follows the approval.
        next_part: The holder of the next part's text when the clip is a part with a next part in the same video; ``None`` for the
            last part and a single clip.
    """
    terminal = progress_callback is None
    edit_choice = "[e] yes, edit the next part  " if next_part is not None else ""
    choices = f"Approve? [y] yes  {edit_choice}[r] retake  [n] {discard_label.lower()}  [q] quit"
    next_prompt = {} if next_part is None else {"next_prompt": next_part.text}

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
            review={
                "iteration": ran_iterations,
                "attempt": attempt,
                "prompt": prompt,
                "scene": scene,
                "start": start,
                "discard_label": discard_label,
                **next_prompt,
            },
            approved="✔  [y] approved — upscaling." if upscale else "✔  [y] approved.",
            declined=f"✖  [n] {discard_label.lower()}.",
            asks_prompt=terminal,
            edits_next=terminal and next_part is not None,
            **({} if terminal else {"review_path": str(path)}),
        )
        if decision == "quit":
            raise VideoCancelled
        if decision == "discard":
            raise VideoDiscarded
        if decision == "retake":
            raise VideoRetaken(*_retake_texts(skip, prompt, scene, terminal=terminal, later=next_part is not None))
        if decision == "skip":
            raise VideoSkipped
        if next_part is not None:
            if decision == "approve_edit":
                next_part.edited, next_part.edited_scene = _next_part_texts(skip, next_part.text, scene)
            elif decision == "approve" and not terminal:
                texts = skip.take_texts()
                next_part.edited = None if texts.prompt is None else texts.prompt.strip()
                next_part.edited_scene = _scene_edit(texts.scene, scene)

    return _review


def _scene_edit(answer: str | None, shown: str) -> str | None:
    """Return the scene a decision was given, stripped (``""`` is a blank scene), or ``None`` to keep the one *shown*.

    ``None`` and a scene equal to *shown* once stripped are no change.
    """
    if answer is None:
        return None
    text = answer.strip()
    return None if text == shown.strip() else text


def _scene_question(*, next_part: bool, later: bool) -> str:
    """Return the terminal question for the scene: of the next part and the ones after it (*next_part*), of this part and the ones after it (*later*), or of this clip."""
    if next_part:
        return "New scene for the next part and the ones after it (Enter keeps it): "
    if later:
        return "New scene for this part and the ones after it (Enter keeps it): "
    return "New scene (Enter keeps it): "


def _show_scene(scene: str) -> None:
    """Print the scene a terminal review is about to ask for, ``(none)`` when blank."""
    print(f"Scene: {scene if scene.strip() else '(none)'}", flush=True)


def _retake_texts(skip: SkipSignal, current: str, scene: str, *, terminal: bool, later: bool) -> tuple[str | None, str | None]:
    """Return the edited prompt and scene of a retake; ``None`` keeps *current* or *scene*.

    *later* is whether parts follow the one under review, which a new scene also reaches. In a terminal the ``r`` key has stopped the
    key listener, so ``read_lines`` must always follow; it starts the listener again, also when showing the texts fails. Enter keeps
    a text (a terminal cannot blank the scene). A web job's edit is read only here, for a retake.
    """
    if not terminal:
        texts = skip.take_texts()
        return (texts.prompt or "").strip() or None, _scene_edit(texts.scene, scene)
    try:
        print(f"Prompt: {current}", flush=True)
        _show_scene(scene)
    finally:
        answers = skip.read_lines("New prompt (Enter keeps it): ", _scene_question(next_part=False, later=later))
    return answers[0].strip() or None, _scene_edit(answers[1].strip() or None, scene)


def _next_part_texts(skip: SkipSignal, current: str, scene: str) -> tuple[str | None, str | None]:
    """Return the text and the scene a terminal user typed for the next part (and the ones after it); ``None`` keeps *current* or *scene*.

    The ``e`` key has stopped the key listener, so ``read_lines`` must always follow; it starts the listener again, also when
    showing the texts fails. Enter keeps a text; anything else, stripped, replaces it.
    """
    try:
        print(f"Next part: {current}", flush=True)
        _show_scene(scene)
    finally:
        answers = skip.read_lines("New text for the next part (Enter keeps it): ", _scene_question(next_part=True, later=True))
    return answers[0].strip() or None, _scene_edit(answers[1].strip() or None, scene)
