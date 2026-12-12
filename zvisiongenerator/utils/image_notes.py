"""Describe a job's images once with the loaded enhancer, so the prompt writers can read what they show.

The default image and frame readers do file and ffmpeg I/O and can be swapped for others; the enhancer and the cancel check are passed in.
"""

from __future__ import annotations

import argparse
import io
import logging
import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from PIL import Image

from zvisiongenerator.utils.input_images import open_image_upright
from zvisiongenerator.utils.prompt_enhance import ImageNotes

if TYPE_CHECKING:
    from zvisiongenerator.core.prompt_enhancer import PromptEnhancer
    from zvisiongenerator.core.video_types import ExtendCut, ExtendSource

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
CLIP_END_ROLE = "the end of the clip"

_log = logging.getLogger(__name__)


@dataclass(frozen=True)
class ClipFrame:
    """One frame of a video file to describe, read from the file when it is needed.

    Attributes:
        path: The video file, as a host path.
        frame: The frame's index, counted from 0.
    """

    path: str
    frame: int


@dataclass(frozen=True)
class NoteSources:
    """The images of a job to describe: image files as host paths, and the frame a clip extension continues from.

    Attributes:
        start: The start image (a video's first frame), or None.
        end: The last frame (video only), or None.
        references: The reference images in order; reference N is at index N - 1. A reference that could not be read is ``""``.
        clip_end: The frame of the source clip an extension continues from (video only), or None.
    """

    start: str | None = None
    end: str | None = None
    references: tuple[str, ...] = ()
    clip_end: ClipFrame | None = None

    @property
    def empty(self) -> bool:
        """Whether there is no image to describe."""
        return not (self.start or self.end or any(self.references) or self.clip_end)


@dataclass(frozen=True)
class NotesOutcome:
    """The result of describing a job's images.

    Attributes:
        notes: What was seen; ``""`` marks an image that was not described.
        failures: The roles of the images that could not be described ("the last frame", "image 2", "the end of the clip"), in order.
    """

    notes: ImageNotes
    failures: tuple[str, ...] = ()


class NoteMemory(Protocol):
    """A store of the notes made on images, so an image seen before is not described again.

    A note is stored per kind (``NOTE_FRAME``, ``NOTE_REFERENCE``, or ``frame@<index>`` for a frame of a clip) and image path; the store decides when a note is stale.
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


def clip_end_of(source: ExtendSource, cut: ExtendCut | None) -> ClipFrame:
    """Return the frame an extension of *source* continues from: its last frame, or with a *cut* the last frame it keeps."""
    return ClipFrame(str(source.path), (cut.keep_frames if cut else source.frame_count) - 1)


def job_note_sources(args: argparse.Namespace, *, mode: str) -> NoteSources:
    """Return the images of a job's arguments that the writers get notes on.

    A video that extends a clip has the frame it continues from (its last frame, or the last kept frame at a cut) and the
    references; its start and last images are not used. Any other job has the start image, the last frame (video only) and the references.
    """
    references = tuple(str(path) for path in getattr(args, "reference_paths", None) or ())
    source = getattr(args, "extend_source", None) if mode == "video" else None
    if source is not None:
        return NoteSources(clip_end=clip_end_of(source, getattr(args, "extend_cut", None)), references=references)
    end = getattr(args, "end_image_path", None) if mode == "video" else None
    return NoteSources(start=getattr(args, "image_path", None) or None, end=end or None, references=references)


def _fit_note_image(image: Image.Image) -> Image.Image:
    """Return *image* shrunk to at most ``NOTE_MAX_PIXELS`` pixels (aspect ratio kept, never enlarged)."""
    width, height = image.size
    if width * height <= NOTE_MAX_PIXELS:
        return image
    scale = math.sqrt(NOTE_MAX_PIXELS / (width * height))
    size = (max(1, math.floor(width * scale)), max(1, math.floor(height * scale)))
    return image.resize(size, Image.Resampling.LANCZOS)


def load_note_image(path: str) -> Image.Image:
    """Return the image at *path* upright, on white and in RGB, shrunk to at most ``NOTE_MAX_PIXELS`` pixels (aspect ratio kept, never enlarged)."""
    return _fit_note_image(open_image_upright(path))


def load_note_frame(frame: ClipFrame) -> Image.Image:
    """Return *frame* of its video in RGB, shrunk to at most ``NOTE_MAX_PIXELS`` pixels; nothing is written to disk.

    Raises:
        RuntimeError: If ffprobe or ffmpeg fails, runs too long or finds no frame.
        ValueError: If the clip has no video stream, or its video stream has no size.
    """
    from zvisiongenerator.utils.video_frame import extract_frame_png_at

    with Image.open(io.BytesIO(extract_frame_png_at(Path(frame.path), frame.frame))) as png:
        return _fit_note_image(png.convert("RGB"))


def describe_sources(
    enhancer: PromptEnhancer,
    sources: NoteSources,
    *,
    mode: str,
    read_image: Callable[[str], Image.Image] = load_note_image,
    read_frame: Callable[[ClipFrame], Image.Image] = load_note_frame,
    cancelled: Callable[[], bool] | None = None,
    memory: NoteMemory | None = None,
) -> NotesOutcome:
    """Describe each image of *sources* once with *enhancer* and return the notes and the roles that failed.

    The frame a clip extension continues from is described first. A frame (it, the start image, or a video's first and last frame) gets ``FRAME_NOTE_INSTRUCTION`` and a reference
    ``REFERENCE_NOTE_INSTRUCTION``, each with ``NOTE_MAX_TOKENS`` tokens. An image that can't be read or described, or that
    gets a blank answer, is left out of the notes and its role goes in ``failures``; the others are still described.

    Args:
        mode: ``"image"`` or ``"video"``: names the start image's role ("the start image" or "the first frame").
        read_image: Return the image at a path; the default is ``load_note_image``.
        read_frame: Return a frame of a video; the default is ``load_note_frame``.
        cancelled: Checked after each image.
        memory: Where notes of images seen before are read from; an image that is described is stored there, one that fails is not.
            A clip frame is stored under the kind ``"frame@<index>"`` and the video's path.

    Raises:
        RuntimeError: When *cancelled* returns True after an image.
    """
    failures: list[str] = []

    def describe(key_path: str | None, role: str, kind: str, instruction: str, read: Callable[[], Image.Image]) -> str:
        if not key_path:
            return ""
        text = memory.recall(kind, key_path) if memory is not None else None
        try:
            if text is None:
                text = " ".join(enhancer.describe(read(), instruction, max_tokens=NOTE_MAX_TOKENS, cancelled=cancelled).split())
                if not text:
                    raise RuntimeError("The model returned no description.")
                if memory is not None and not _is_cancelled(cancelled):
                    memory.remember(kind, key_path, text)
        except Exception as error:
            if not _is_cancelled(cancelled):
                _log.warning("Could not describe %s: %s", role, error)
                failures.append(role)
            text = ""
        if _is_cancelled(cancelled):
            raise RuntimeError(CANCELLED_MESSAGE)
        return text

    clip_end = sources.clip_end
    clip_end_note = describe(clip_end.path, CLIP_END_ROLE, f"{NOTE_FRAME}@{clip_end.frame}", FRAME_NOTE_INSTRUCTION, partial(read_frame, clip_end)) if clip_end is not None else ""
    start = describe(sources.start, frame_role(mode), NOTE_FRAME, FRAME_NOTE_INSTRUCTION, partial(read_image, sources.start))
    end = describe(sources.end, LAST_FRAME_ROLE, NOTE_FRAME, FRAME_NOTE_INSTRUCTION, partial(read_image, sources.end))
    references = tuple(describe(path, reference_role(number), NOTE_REFERENCE, REFERENCE_NOTE_INSTRUCTION, partial(read_image, path)) for number, path in enumerate(sources.references, start=1))
    return NotesOutcome(notes=ImageNotes(start=start, end=end, references=references, clip_end=clip_end_note), failures=tuple(failures))


def _is_cancelled(cancelled: Callable[[], bool] | None) -> bool:
    """Return whether *cancelled* exists and says to stop."""
    return cancelled is not None and cancelled()


def unseen_message(outcome: NotesOutcome) -> str | None:
    """Return the one sentence that says images were not looked at, or None when every image was described."""
    if not outcome.failures:
        return None
    roles = outcome.failures[0] if len(outcome.failures) == 1 else f"{', '.join(outcome.failures[:-1])} and {outcome.failures[-1]}"
    return f"Could not look at {roles}; the prompts are written without {'it' if len(outcome.failures) == 1 else 'them'}."
