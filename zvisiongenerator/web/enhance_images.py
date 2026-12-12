"""The images an on-demand prompt enhancement looks at: reading them from the request, and the notes kept on them.

The module does no model I/O of its own: the image resolvers are passed in.
"""

from __future__ import annotations

import os
from collections import OrderedDict
from collections.abc import Callable, Sequence
from typing import Any

from zvisiongenerator.utils.image_notes import LAST_FRAME_ROLE, NoteMemory, NoteSources, frame_role, reference_role
from zvisiongenerator.utils.prompt_enhance import EnhanceContext

NOTE_CACHE_SIZE = 32


class NoteCache:
    """A bounded cache of image notes, so pressing Enhance again, or a job that follows, does not describe the same images again.

    A note is keyed by the enhancer model, the kind of note (a reference, or a frame, whose kind carries its index so the
    frames of one video do not share a note), the image's path and its modification time. An upload is saved under a content-hashed name, so the same upload maps to the same path. The oldest entry
    is dropped past ``size`` entries. :meth:`view` gives the cache the shape :func:`describe_sources` takes.
    """

    def __init__(self, size: int = NOTE_CACHE_SIZE) -> None:
        self._size = size
        self._notes: OrderedDict[tuple[str, str | None, str, str, int], str] = OrderedDict()

    def get(self, key: tuple[str, str | None, str, str, int]) -> str | None:
        """Return the note stored under *key* and mark it as recently used, or None."""
        note = self._notes.get(key)
        if note is not None:
            self._notes.move_to_end(key)
        return note

    def put(self, key: tuple[str, str | None, str, str, int], note: str) -> None:
        """Store *note* under *key*, dropping the oldest entry past the size."""
        self._notes[key] = note
        self._notes.move_to_end(key)
        while len(self._notes) > self._size:
            self._notes.popitem(last=False)

    def view(self, repo: str, revision: str | None) -> NoteMemory:
        """Return the notes of the enhancer model ``repo`` at ``revision`` as a store that keys each image by its path and modification time."""
        return _ModelNotes(self, repo, revision)


class _ModelNotes:
    """The notes of one enhancer model in a :class:`NoteCache`."""

    def __init__(self, cache: NoteCache, repo: str, revision: str | None) -> None:
        self._cache = cache
        self._repo = repo
        self._revision = revision

    def recall(self, kind: str, path: str) -> str | None:
        """Return the note stored for the image at *path*, or None."""
        return self._cache.get(self._key(kind, path))

    def remember(self, kind: str, path: str, note: str) -> None:
        """Store *note* for the image at *path*."""
        self._cache.put(self._key(kind, path), note)

    def _key(self, kind: str, path: str) -> tuple[str, str | None, str, str, int]:
        """Return the cache key of the note on *path*: the model, the note's kind, the path and its modification time."""
        try:
            stamp = os.stat(path).st_mtime_ns
        except OSError:
            stamp = -1
        return (self._repo, self._revision, kind, path, stamp)


def read_enhance_sources(
    form: Any,
    *,
    output_dir: str,
    mode: str,
    context: EnhanceContext,
    resolve_image: Callable[..., str | None],
    reference_rows: Sequence[Any],
    resolve_reference: Callable[[Any, str], str | None],
) -> tuple[NoteSources, tuple[str, ...]]:
    """Return the images of an enhance request that the writers get notes on, as host paths, and the roles of the images that could not be read.

    Only the slots the context's flags use are read: the start image for ``reference_image``, the last frame for
    ``end_image`` and the first ``references`` reference rows. A clip extension's flags give its references only; the frame it
    continues from is not in the form, the caller reads it from the job. The resolvers are Generate's, so an
    upload is saved once under a content-hashed name and a path is checked the same way. A slot whose resolver raises
    ``ValueError`` (a path that is not an image on the host, an upload that is not a readable image) is left out, and its role
    is returned so the rewrite still runs and says which image it did not look at. A failed reference keeps its place
    in ``references`` as ``""``, so the others keep their numbers.

    Args:
        form: The submitted multipart form.
        output_dir: The output folder uploads are saved under.
        mode: ``"image"`` or ``"video"``: names the start image's role.
        context: The request's job facts; its flags say which images the job has.
        resolve_image: Return the image a path field (``path_key=``) or its upload carries, or None.
        reference_rows: The values of the form's repeated reference field, in row order.
        resolve_reference: Return the path of one reference row, or None for a blank row (which has no number).
    """
    failed: list[str] = []

    def frame(path_key: str, role: str) -> str | None:
        try:
            return resolve_image(form, output_dir, path_key=path_key)
        except ValueError:
            failed.append(role)
            return None

    start = frame("image_path", frame_role(mode)) if context.reference_image else None
    end = frame("end_image_path", LAST_FRAME_ROLE) if context.end_image else None
    references: list[str] = []
    for row in reference_rows:
        if len(references) >= context.references:
            break
        try:
            path = resolve_reference(row, output_dir)
        except ValueError:
            path = ""
            failed.append(reference_role(len(references) + 1))
        if path is not None:
            references.append(path)
    return NoteSources(start=start, end=end, references=tuple(references)), tuple(failed)
