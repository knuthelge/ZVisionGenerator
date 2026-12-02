"""Describe a job's images once with the loaded enhancer, so the prompt writers can read what they show.

The module does no model or file I/O of its own: the enhancer, the image reader and the cancel check are passed in.
"""

from __future__ import annotations

import argparse
import logging
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from PIL import Image

from zvisiongenerator.utils.input_images import open_image_upright
from zvisiongenerator.utils.prompt_enhance import ImageNotes

if TYPE_CHECKING:
    from zvisiongenerator.core.prompt_enhancer import PromptEnhancer

NOTE_MAX_PIXELS = 262_144
NOTE_MAX_TOKENS = 160
FRAME_NOTE_INSTRUCTION = "Describe this image for a prompt writer in 1-3 plain sentences: who or what is in it, what they wear or look like, where it is, the light. No guessing, no story."
REFERENCE_NOTE_INSTRUCTION = (
    "Name what this picture shows in a few words: the main person, animal or thing, and the kind of place if it shows one. Leave out pose, action, light and weather. No sentence, no guessing."
)
CANCELLED_MESSAGE = "Prompt enhancement was cancelled."
CANT_SEE_MESSAGE = "The enhancer model can't see images, so the prompts are written without them."
NOTE_FRAME = "frame"
NOTE_REFERENCE = "reference"
LAST_FRAME_ROLE = "the last frame"

_log = logging.getLogger(__name__)


@dataclass(frozen=True)
class NoteSources:
    """The image files of a job to describe, as host paths only.

    Attributes:
        start: The start image (a video's first frame), or None.
        end: The last frame (video only), or None.
        references: The reference images in order; reference N is at index N - 1. A reference that could not be read is ``""``.
    """

    start: str | None = None
    end: str | None = None
    references: tuple[str, ...] = ()

    @property
    def empty(self) -> bool:
        """Whether there is no image to describe."""
        return not (self.start or self.end or any(self.references))


@dataclass(frozen=True)
class NotesOutcome:
    """The result of describing a job's images.

    Attributes:
        notes: What was seen; ``""`` marks an image that was not described.
        failures: The roles of the images that could not be described ("the last frame", "image 2"), in order.
    """

    notes: ImageNotes
    failures: tuple[str, ...] = ()


class NoteMemory(Protocol):
    """A store of the notes made on images, so an image seen before is not described again.

    A note is stored per kind (``NOTE_FRAME`` or ``NOTE_REFERENCE``) and image path; the store decides when a note is stale.
    """

    def recall(self, kind: str, path: str) -> str | None:
        """Return the note stored for the image at *path*, or None."""
        ...

    def remember(self, kind: str, path: str, note: str) -> None:
        """Store *note* for the image at *path*."""
        ...


def reference_role(number: int) -> str:
    """Return how a failure names reference *number* (counted from 1): ``"image 2"``."""
    return f"image {number}"


def frame_role(mode: str) -> str:
    """Return how a failure names the start image: ``"the first frame"`` for a video, else ``"the start image"``."""
    return "the first frame" if mode == "video" else "the start image"


def job_note_sources(args: argparse.Namespace, *, mode: str) -> NoteSources:
    """Return the images of a job's arguments that the writers get notes on: the start image, the last frame (video only) and the references.

    A video that extends a clip has none: its images are not at hand when the prompt is written.
    """
    if mode == "video" and getattr(args, "extend_source", None) is not None:
        return NoteSources()
    end = getattr(args, "end_image_path", None) if mode == "video" else None
    return NoteSources(
        start=getattr(args, "image_path", None) or None,
        end=end or None,
        references=tuple(str(path) for path in getattr(args, "reference_paths", None) or ()),
    )


def load_note_image(path: str) -> Image.Image:
    """Return the image at *path* upright, on white and in RGB, shrunk to at most ``NOTE_MAX_PIXELS`` pixels (aspect ratio kept, never enlarged)."""
    image = open_image_upright(path)
    width, height = image.size
    if width * height <= NOTE_MAX_PIXELS:
        return image
    scale = math.sqrt(NOTE_MAX_PIXELS / (width * height))
    size = (max(1, math.floor(width * scale)), max(1, math.floor(height * scale)))
    return image.resize(size, Image.Resampling.LANCZOS)


def describe_sources(
    enhancer: PromptEnhancer,
    sources: NoteSources,
    *,
    mode: str,
    read_image: Callable[[str], Image.Image] = load_note_image,
    cancelled: Callable[[], bool] | None = None,
    memory: NoteMemory | None = None,
) -> NotesOutcome:
    """Describe each image of *sources* once with *enhancer* and return the notes and the roles that failed.

    A frame (the start image, or a video's first and last frame) gets ``FRAME_NOTE_INSTRUCTION`` and a reference
    ``REFERENCE_NOTE_INSTRUCTION``, each with ``NOTE_MAX_TOKENS`` tokens. An image that can't be read or described, or that
    gets a blank answer, is left out of the notes and its role goes in ``failures``; the others are still described.

    Args:
        mode: ``"image"`` or ``"video"``: names the start image's role ("the start image" or "the first frame").
        read_image: Return the image at a path; the default is ``load_note_image``.
        cancelled: Checked after each image.
        memory: Where notes of images seen before are read from; an image that is described is stored there, one that fails is not.

    Raises:
        RuntimeError: When *cancelled* returns True after an image.
    """
    failures: list[str] = []

    def describe(path: str | None, role: str, kind: str, instruction: str) -> str:
        if not path:
            return ""
        text = memory.recall(kind, path) if memory is not None else None
        try:
            if text is None:
                text = " ".join(enhancer.describe(read_image(path), instruction, max_tokens=NOTE_MAX_TOKENS, cancelled=cancelled).split())
                if not text:
                    raise RuntimeError("The model returned no description.")
                if memory is not None and not _is_cancelled(cancelled):
                    memory.remember(kind, path, text)
        except Exception as error:
            if not _is_cancelled(cancelled):
                _log.warning("Could not describe %s: %s", role, error)
                failures.append(role)
            text = ""
        if _is_cancelled(cancelled):
            raise RuntimeError(CANCELLED_MESSAGE)
        return text

    start = describe(sources.start, frame_role(mode), NOTE_FRAME, FRAME_NOTE_INSTRUCTION)
    end = describe(sources.end, LAST_FRAME_ROLE, NOTE_FRAME, FRAME_NOTE_INSTRUCTION)
    references = tuple(describe(path, reference_role(number), NOTE_REFERENCE, REFERENCE_NOTE_INSTRUCTION) for number, path in enumerate(sources.references, start=1))
    return NotesOutcome(notes=ImageNotes(start=start, end=end, references=references), failures=tuple(failures))


def _is_cancelled(cancelled: Callable[[], bool] | None) -> bool:
    """Return whether *cancelled* exists and says to stop."""
    return cancelled is not None and cancelled()


def unseen_message(outcome: NotesOutcome) -> str | None:
    """Return the one sentence that says images were not looked at, or None when every image was described."""
    if not outcome.failures:
        return None
    roles = outcome.failures[0] if len(outcome.failures) == 1 else f"{', '.join(outcome.failures[:-1])} and {outcome.failures[-1]}"
    return f"Could not look at {roles}; the prompts are written without {'it' if len(outcome.failures) == 1 else 'them'}."
