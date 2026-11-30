"""Name the trigger text of an installed LoRA file, and the trigger words of the LoRAs a job uses.

The trigger comes from the first of these that names one, in this order of trust:

1. a trigger the user typed;
2. the curated entry's trigger (a file is a curated entry when its name and size match);
3. the model card's ``instance_prompt``, saved when the file was downloaded;
4. a header ``ss_tag_frequency`` that holds a single caption.

The file name and ``ss_output_name`` are never a trigger. The Triggers menu of the Web UI and the prompts written from an
idea (CLI and Web) read the trigger through here, so they agree.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
import warnings

from zvisiongenerator.utils.curated_loras import CuratedLora, curated_by_id, curated_by_name
from zvisiongenerator.utils.lora_index import lookup as lookup_lora_headers
from zvisiongenerator.utils.lora_sources import SOURCES, LoraSourceRow, LoraSources, LoraSourcesError

__all__ = ["LoraFacts", "installed_rows", "job_triggers", "lora_facts", "lora_triggers", "resolve_trigger", "trigger_words"]


@dataclass(frozen=True)
class LoraFacts:
    """What is known of an installed LoRA file: its size, its stored source row and the curated entry it is.

    Attributes:
        size: The file's size in bytes, or None when it cannot be read.
        row: The stored source row, only while the file still has the size it was stored with.
        curated: The curated entry the file is, if any.
    """

    size: int | None
    row: LoraSourceRow | None
    curated: CuratedLora | None


def resolve_trigger(*, curated: CuratedLora | None, row: LoraSourceRow | None, header: str | None) -> tuple[str | None, str | None]:
    """Return ``(trigger, where it came from)`` by the order of trust, or ``(None, None)``.

    Args:
        curated: The curated entry the file is, if any.
        row: The file's stored source row, if any and still valid.
        header: The single caption in the file's header, if any.

    Returns:
        The trigger and its origin: ``"user"``, ``"curated"``, ``"card"`` or ``"header"``.
    """
    if row is not None and row.user_trigger:
        return row.user_trigger, "user"
    if curated is not None and curated.trigger:
        return curated.trigger, "curated"
    if row is not None and row.auto_trigger and row.trigger_source == "card":
        return row.auto_trigger, "card"
    if row is not None and row.auto_trigger and row.trigger_source == "curated" and curated is None:
        return row.auto_trigger, "curated"
    if header:
        return header, "header"
    return None, None


def _names_trigger(curated: CuratedLora | None, row: LoraSourceRow | None) -> bool:
    """Return whether the curated entry or the stored row names a trigger, so the header's caption is not needed."""
    return (curated is not None and bool(curated.trigger)) or (row is not None and bool(row.auto_trigger or row.user_trigger))


def lora_facts(loras_dir: Path, names: Sequence[str], rows: Mapping[str, LoraSourceRow]) -> dict[str, LoraFacts]:
    """Return the :class:`LoraFacts` of each LoRA in *names*; a stored row only counts while the file still has the size it was stored with."""
    known: dict[str, LoraFacts] = {}
    for name in names:
        try:
            size = (loras_dir / f"{name}.safetensors").stat().st_size
        except OSError:
            size = None
        row = rows.get(name)
        if row is not None and row.size_bytes != size:
            row = None
        candidate = curated_by_name(name)
        curated = candidate if candidate is not None and size is not None and candidate.size_bytes == size else None
        if curated is None and row is not None and row.curated_id is not None:
            curated = curated_by_id(row.curated_id)
        known[name] = LoraFacts(size, row, curated)
    return known


def lora_triggers(loras_dir: Path, facts: Mapping[str, LoraFacts]) -> dict[str, tuple[str | None, str | None]]:
    """Return ``(trigger, origin)`` per LoRA of *facts* (see :func:`resolve_trigger`).

    A header caption is the last resort, so only a file nothing else names a trigger for is looked up (in the index, which reads a header once per change).
    """
    unsettled = [name for name, fact in facts.items() if not _names_trigger(fact.curated, fact.row)]
    captions = lookup_lora_headers(loras_dir, unsettled, prune=False)
    return {name: resolve_trigger(curated=fact.curated, row=fact.row, header=captions[name].caption if name in captions else None) for name, fact in facts.items()}


def installed_rows(names: Sequence[str], *, sources: LoraSources = SOURCES) -> dict[str, LoraSourceRow]:
    """Return the stored source rows of *names* from *sources*; they only add to what is known, so unreadable rows give none (with a warning)."""
    try:
        return sources.rows(names)
    except LoraSourcesError as exc:
        warnings.warn(f"The LoRA sources are unavailable ({exc}); LoRAs are listed without their sources.", stacklevel=2)
        return {}


def trigger_words(trigger: str | None) -> tuple[str, ...]:
    """Return the words of a comma-separated trigger line: trimmed, inner spaces collapsed, blanks dropped, repeats dropped in any case."""
    words: list[str] = []
    for part in (trigger or "").split(","):
        word = " ".join(part.split())
        if word and all(word.casefold() != seen.casefold() for seen in words):
            words.append(word)
    return tuple(words)


def job_triggers(lora_paths: Sequence[str]) -> tuple[str, ...]:
    """Return every trigger word of the LoRA files in *lora_paths*, in order, without repeats (any case).

    A LoRA's trigger line is the one the Triggers menu shows (:func:`resolve_trigger`). A path that is not a ``.safetensors``
    file, and a LoRA with no trigger, give none.
    """
    words: list[str] = []
    for raw in lora_paths:
        path = Path(raw)
        if path.suffix != ".safetensors":
            continue
        facts = lora_facts(path.parent, [path.stem], installed_rows([path.stem]))
        trigger, _origin = lora_triggers(path.parent, facts)[path.stem]
        words.extend(word for word in trigger_words(trigger) if all(word.casefold() != seen.casefold() for seen in words))
    return tuple(words)
