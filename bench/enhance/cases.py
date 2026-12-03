"""Load and validate the bench cases from YAML."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from zvisiongenerator.utils.audio_writers import (
    FILL_FIELDS,
    FillSettings,
    LyricsSettings,
    ScriptSettings,
    check_fill_request,
    check_lyrics_request,
    check_script_request,
    fill_settings_from_mapping,
    lyrics_settings_from_mapping,
    script_settings_from_mapping,
)
from zvisiongenerator.utils.prompt_enhance import EnhanceSettings, settings_from_mapping, validate_settings
from zvisiongenerator.utils.prompt_enhance_audio import AudioEnhanceContext, AudioEnhanceSettings, audio_settings_from_mapping

CASES_PATH = Path(__file__).with_name("cases.yaml")
IMAGES_DIR = Path(__file__).with_name("images")
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".webp")
IMAGE_ROLES = frozenset({"start", "first", "end", "last", "references"})
AUDIO_MODES = ("audio-sound", "audio-style", "audio-lyrics", "audio-script", "audio-fill")
IDEA_MODES = ("idea-image", "idea-video")
CASE_MODES = ("image", "video", "caption", *IDEA_MODES, *AUDIO_MODES)
DEFAULT_TAKES = 4
CONTEXT_KEYS = frozenset(
    {
        "ratio",
        "width",
        "height",
        "frames",
        "fps",
        "audio",
        "reference_image",
        "references",
        "end_image",
        "images",
        "extends",
        "previous",
        "extract_from",
        "new_frames",
        "prompt_is_original",
        "part_seconds",
    }
)
IMAGE_FLAG_KEYS = ("reference_image", "references", "end_image")
"""The context keys that say which images a job has; a case that lists ``images`` gets them from the files and may not set them."""
AUDIO_CONTEXT_KEYS = frozenset({"lyrics", "instrumental", "tempo", "key", "seconds", "sound_type"})
LYRICS_CONTEXT_KEYS = frozenset({"style"})
SCRIPT_CONTEXT_KEYS: frozenset[str] = frozenset()
FILL_CONTEXT_KEYS = frozenset({"style", "lyrics", "text", "tempo", "key"})
_SOUND_TYPES = ("auto", "ambience", "effect", "one-shot")
# Seeds are at least eight digits and stable per case id, so reordering or adding cases never changes another case's seeds.
_SEED_FLOOR = 10_000_000
_SEED_SPAN = 900_000_000
_CASE_KEYS = frozenset({"id", "tags", "mode", "prompt", "scene", "settings", "context", "family", "keep", "count", "forbid", "takes", "next_parts"})


@dataclass(frozen=True)
class CaseImages:
    """The image files of a vision case, as names under the bench images folder.

    Attributes:
        start: The start image (img2img's image, or a video's first frame), or None.
        end: The last frame (video only), or None.
        references: The reference images in order; reference N is at index N - 1.
    """

    start: str | None = None
    end: str | None = None
    references: tuple[str, ...] = ()

    @property
    def empty(self) -> bool:
        """Whether the case has no image."""
        return not (self.start or self.end or self.references)


@dataclass(frozen=True)
class Case:
    """One bench case: the input, its enhance settings and job context, and what the output must keep or avoid."""

    id: str
    tags: tuple[str, ...]
    mode: str
    prompt: str
    scene: str
    settings: EnhanceSettings | AudioEnhanceSettings | LyricsSettings | ScriptSettings | FillSettings
    raw_settings: dict[str, Any]
    context: dict[str, Any]
    family: str | None
    keep: tuple[str, ...]
    count: str | None
    forbid: tuple[str, ...]
    audio_context: AudioEnhanceContext | None = None
    takes: int = DEFAULT_TAKES
    images: CaseImages = CaseImages()
    next_parts: tuple[str, ...] = ()

    @property
    def media(self) -> str:
        """Return the enhancer mode the case runs in: ``audio``, ``video`` or ``image`` (captions are images)."""
        if self.is_audio:
            return "audio"
        return "video" if self.mode in ("video", "idea-video") else "image"

    @property
    def is_idea(self) -> bool:
        """Return whether the case writes prompts from an idea (``takes`` of them per seed) instead of rewriting a prompt."""
        return self.mode in IDEA_MODES

    @property
    def part_seconds(self) -> tuple[float, ...]:
        """Return the length in seconds of each part of a video made in parts (an idea, or an Enhance of the user's boxes); empty for any other case (one clip)."""
        return tuple(float(seconds) for seconds in self.context.get("part_seconds") or ())

    @property
    def part_texts(self) -> tuple[str, ...]:
        """Return the user's text for each part of an Enhance of a video made in parts, part 1 first (``prompt``, then ``next_parts``), blank boxes as ``""``; empty for any other case."""
        if self.is_idea or not self.part_seconds:
            return ()
        texts = (self.prompt.strip(), *self.next_parts)
        return texts + ("",) * (len(self.part_seconds) - len(texts))

    @property
    def is_audio(self) -> bool:
        """Return whether the case rewrites audio text (a sound, a music style, a song's lyrics, a speech script or a fill from an idea)."""
        return self.mode in AUDIO_MODES

    @property
    def task(self) -> str:
        """Return the audio task of the case: ``sound``, ``style``, ``lyrics``, ``script`` or ``fill``."""
        return self.mode.removeprefix("audio-")

    @property
    def source(self) -> str:
        """Return the text the rewrite works from: the prompt."""
        return self.prompt.strip()


def case_seeds(case_id: str, count: int) -> tuple[int, ...]:
    """Return *count* consecutive seeds for *case_id*, starting at a stable eight- or nine-digit base."""
    digest = int.from_bytes(hashlib.sha256(case_id.encode()).digest()[:8], "big")
    base = _SEED_FLOOR + digest % _SEED_SPAN
    return tuple(base + offset for offset in range(count))


def load_cases(path: Path = CASES_PATH, *, images_dir: Path = IMAGES_DIR) -> tuple[Case, ...]:
    """Load every case from *path*; the image files of a vision case must exist in *images_dir*.

    Raises:
        ValueError: Naming the case when one is malformed or two share an id.
    """
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    entries = data.get("cases")
    if not isinstance(entries, list):
        raise ValueError(f"{path.name}: expected a top-level 'cases' list.")
    cases = tuple(parse_case(entry, images_dir=images_dir) for entry in entries)
    seen: set[str] = set()
    for case in cases:
        if case.id in seen:
            raise ValueError(f"Duplicate case id '{case.id}'.")
        seen.add(case.id)
    return cases


def parse_case(entry: Any, *, images_dir: Path = IMAGES_DIR) -> Case:
    """Build one case from its YAML mapping.

    Raises:
        ValueError: For unknown keys, a bad mode, invalid settings or context, no text to enhance, or images that are listed wrongly or missing from *images_dir*.
    """
    if not isinstance(entry, dict) or not isinstance(entry.get("id"), str):
        raise ValueError(f"Every case needs a mapping with a string 'id', got {entry!r}.")
    case_id = entry["id"]
    unknown = sorted(set(entry) - _CASE_KEYS)
    if unknown:
        raise ValueError(f"Case '{case_id}': unknown key(s) {', '.join(unknown)}.")
    mode = entry.get("mode", "image")
    if mode not in CASE_MODES:
        raise ValueError(f"Case '{case_id}': mode must be one of {', '.join(CASE_MODES)}.")
    audio = mode in AUDIO_MODES
    allowed_context = {"audio-lyrics": LYRICS_CONTEXT_KEYS, "audio-script": SCRIPT_CONTEXT_KEYS, "audio-fill": FILL_CONTEXT_KEYS}.get(mode, AUDIO_CONTEXT_KEYS) if audio else CONTEXT_KEYS
    context = entry.get("context") or {}
    if not isinstance(context, dict) or set(context) - allowed_context:
        raise ValueError(f"Case '{case_id}': context keys must be among {', '.join(sorted(allowed_context))}.")
    if audio and not isinstance(entry.get("family"), str):
        raise ValueError(f"Case '{case_id}': an audio case needs a family (the model whose caption rules it runs).")
    prompt = str(entry.get("prompt") or "")
    scene = str(entry.get("scene") or "")
    if mode != "video" and scene:
        raise ValueError(f"Case '{case_id}': only video cases take a scene.")
    takes = _takes(case_id, entry, idea=mode in IDEA_MODES)
    if "part_seconds" in context:
        _check_part_seconds(case_id, mode, context["part_seconds"])
    next_parts = _next_parts(case_id, entry, context)
    images = CaseImages()
    if not audio:
        context = dict(context)
        images = _case_images(case_id, mode, context, images_dir)
        _check_image_flags(case_id, context)
        context |= _image_flags(images)
    if mode in IDEA_MODES and not prompt.strip():
        raise ValueError(f"Case '{case_id}': an idea case needs the idea in its prompt.")
    if mode in IDEA_MODES and context.get("extends"):
        raise ValueError(f"Case '{case_id}': an idea can't extend a clip.")
    if not (prompt.strip() or scene.strip() or (mode == "video" and context.get("extends"))):
        raise ValueError(f"Case '{case_id}': needs a prompt or a scene.")
    raw_settings = dict(entry.get("settings") or {})
    media = "video" if mode in ("video", "idea-video") else "image"
    audio_context = None
    try:
        if mode == "audio-lyrics":
            settings = lyrics_settings_from_mapping(raw_settings)
            check_lyrics_request(prompt, settings)
            audio_context = _audio_context(context)
        elif mode == "audio-fill":
            settings = fill_settings_from_mapping(raw_settings, kind=_fill_kind(raw_settings))
            check_fill_request(prompt)
            audio_context = _audio_context(context)
        elif mode == "audio-script":
            settings = script_settings_from_mapping(raw_settings)
            check_script_request(prompt)
            audio_context = _audio_context(context)
        elif audio:
            settings = audio_settings_from_mapping(raw_settings, task=mode.removeprefix("audio-"))
            audio_context = _audio_context(context)
        else:
            settings = settings_from_mapping(raw_settings, mode=media)
            validate_settings(settings, mode=media)
            if mode in IDEA_MODES and settings.parts is not None:
                raise ValueError("an idea writes the whole prompt; 'parts' does not apply.")
    except ValueError as exc:
        raise ValueError(f"Case '{case_id}': {exc}") from exc
    return Case(
        id=case_id,
        tags=tuple(str(tag) for tag in entry.get("tags") or ()),
        mode=mode,
        prompt=prompt,
        scene=scene,
        settings=settings,
        raw_settings=raw_settings,
        context=dict(context),
        family=entry.get("family"),
        keep=tuple(str(item) for item in entry.get("keep") or ()),
        count=entry.get("count"),
        forbid=tuple(str(item) for item in entry.get("forbid") or ()),
        audio_context=audio_context,
        takes=takes,
        images=images,
        next_parts=next_parts,
    )


def _case_images(case_id: str, mode: str, context: dict[str, Any], images_dir: Path) -> CaseImages:
    """Return the images a case's ``images`` context entry names, checked against *images_dir*; none without the entry.

    The entry maps ``start`` (or ``first``), ``end`` (or ``last``) and ``references`` to file names in *images_dir*.

    Raises:
        ValueError: Naming the case, when the entry is not a mapping of known roles to file names that exist, names a role twice (``start`` and ``first``),
            is used by a caption or an extension (which have no notes), or gives a text-to-image or image case a last frame.
    """
    if "images" not in context:
        return CaseImages()
    entry = context["images"]
    if not isinstance(entry, dict) or not entry or set(entry) - IMAGE_ROLES:
        raise ValueError(f"Case '{case_id}': images must map {', '.join(sorted(IMAGE_ROLES))} to file names.")
    if mode == "caption":
        raise ValueError(f"Case '{case_id}': a caption case takes no images.")
    if context.get("extends"):
        raise ValueError(f"Case '{case_id}': a case that extends a clip takes no images.")
    for first, second in (("start", "first"), ("end", "last")):
        if first in entry and second in entry:
            raise ValueError(f"Case '{case_id}': images sets both '{first}' and '{second}'.")
    video = mode in ("video", "idea-video")
    end = entry.get("end", entry.get("last"))
    if end is not None and not video:
        raise ValueError(f"Case '{case_id}': only a video case takes a last frame.")
    references = entry.get("references") or ()
    if not isinstance(references, list | tuple):
        raise ValueError(f"Case '{case_id}': images references must be a list of file names.")
    start = entry.get("start", entry.get("first"))
    names = [name for name in (start, end, *references) if name is not None]
    for name in names:
        _check_image_file(case_id, name, images_dir)
    return CaseImages(start=start, end=end, references=tuple(references))


def _check_image_file(case_id: str, name: Any, images_dir: Path) -> None:
    """Check that *name* is a plain image file name that exists in *images_dir*.

    Raises:
        ValueError: Naming the case, when it is not.
    """
    if not isinstance(name, str) or Path(name).name != name or Path(name).suffix.lower() not in IMAGE_SUFFIXES:
        raise ValueError(f"Case '{case_id}': image {name!r} must be a plain file name ending in {', '.join(IMAGE_SUFFIXES)}.")
    if not (images_dir / name).is_file():
        raise ValueError(f"Case '{case_id}': image {name!r} is not in {images_dir.name}/.")


def _check_image_flags(case_id: str, context: dict[str, Any]) -> None:
    """Check the image flags a case may set itself (``references`` as a count, ``end_image``), and that a case with ``images`` sets none.

    Raises:
        ValueError: Naming the case, when ``images`` is listed beside a flag, or ``references`` or ``end_image`` has the wrong type.
    """
    if "images" in context and (clash := [key for key in IMAGE_FLAG_KEYS if key in context]):
        raise ValueError(f"Case '{case_id}': images sets {', '.join(IMAGE_FLAG_KEYS)} itself; remove {', '.join(clash)} from the context.")
    references = context.get("references", 0)
    if isinstance(references, bool) or not isinstance(references, int) or references < 0:
        raise ValueError(f"Case '{case_id}': context 'references' must be a count of zero or more.")
    if not isinstance(context.get("end_image", False), bool):
        raise ValueError(f"Case '{case_id}': context 'end_image' must be true or false.")


def _image_flags(images: CaseImages) -> dict[str, Any]:
    """Return the context flags that the files of *images* set: a start image, a last frame and the number of references."""
    flags: dict[str, Any] = {}
    if images.start:
        flags["reference_image"] = True
    if images.end:
        flags["end_image"] = True
    if images.references:
        flags["references"] = len(images.references)
    return flags


def _check_part_seconds(case_id: str, mode: str, value: Any) -> None:
    """Check the ``part_seconds`` of a case's context: two or more positive lengths, and only for an ``idea-video`` or ``video`` case.

    Raises:
        ValueError: Naming the case, when the lengths are not a list of at least two positive numbers or the case is neither an idea video nor an Enhance of a video.
    """
    if mode not in ("idea-video", "video"):
        raise ValueError(f"Case '{case_id}': part_seconds applies only to an idea-video or video case.")
    if not isinstance(value, list) or len(value) < 2 or not all(isinstance(item, (int, float)) and not isinstance(item, bool) and item > 0 for item in value):
        raise ValueError(f"Case '{case_id}': part_seconds must be a list of at least two positive numbers.")


def _next_parts(case_id: str, entry: dict[str, Any], context: dict[str, Any]) -> tuple[str, ...]:
    """Return the user's texts for parts 2 to N of a video case made in parts (``next_parts``): one string for each, ``""`` for a box left empty; none when unset.

    Raises:
        ValueError: Naming the case, when the entry is not a list of strings, the case is not a ``video`` case with ``part_seconds`` (an idea has no boxes),
            or the list does not hold one text for each part after the first.
    """
    if "next_parts" not in entry:
        return ()
    value = entry["next_parts"]
    if entry.get("mode") != "video" or "part_seconds" not in context:
        raise ValueError(f"Case '{case_id}': next_parts applies only to a video case with part_seconds.")
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value) or len(value) != len(context["part_seconds"]) - 1:
        raise ValueError(f"Case '{case_id}': next_parts must be a list of one string for each part after the first (an empty string for an empty box).")
    return tuple(item.strip() for item in value)


def _takes(case_id: str, entry: dict[str, Any], *, idea: bool) -> int:
    """Return the prompts an idea case writes per seed (``DEFAULT_TAKES`` when unset).

    Raises:
        ValueError: When a non-idea case sets ``takes``, or the value is not a positive integer.
    """
    if "takes" not in entry:
        return DEFAULT_TAKES
    if not idea:
        raise ValueError(f"Case '{case_id}': only idea cases take 'takes'.")
    takes = entry["takes"]
    if isinstance(takes, bool) or not isinstance(takes, int) or takes < 1:
        raise ValueError(f"Case '{case_id}': takes must be a positive integer.")
    return takes


def _fill_kind(raw_settings: dict[str, Any]) -> str:
    """Return the kind a fill case runs for: speech when it asks for a Vibe or a Text, else music."""
    fields = raw_settings.get("fields")
    speech = isinstance(fields, list) and any(field in FILL_FIELDS["speech"] for field in fields)
    return "speech" if speech else "music"


def _audio_context(context: dict[str, Any]) -> AudioEnhanceContext:
    """Return the audio rewrite context for a case's ``context`` mapping.

    Raises:
        ValueError: For a value of the wrong type or an unknown ``sound_type``.
    """
    for key in ("lyrics", "style", "key"):
        if key in context and not isinstance(context[key], str):
            raise ValueError(f"context '{key}' must be a string.")
    if "instrumental" in context and not isinstance(context["instrumental"], bool):
        raise ValueError("context 'instrumental' must be true or false.")
    for key in ("tempo", "seconds"):
        if key in context and (isinstance(context[key], bool) or not isinstance(context[key], int | float) or context[key] <= 0):
            raise ValueError(f"context '{key}' must be a positive number.")
    if context.get("sound_type", "auto") not in _SOUND_TYPES:
        raise ValueError(f"context 'sound_type' must be one of {', '.join(_SOUND_TYPES)}.")
    return AudioEnhanceContext(**context)


def select_cases(cases: tuple[Case, ...], *, tags: set[str] | None = None, ids: set[str] | None = None, skip_tags: set[str] | None = None) -> tuple[Case, ...]:
    """Return the cases that carry any of *tags*, whose id is in *ids* and that carry none of *skip_tags*; ``None`` means no filter."""
    return tuple(case for case in cases if (not tags or tags & set(case.tags)) and (not ids or case.id in ids) and not (skip_tags and skip_tags & set(case.tags)))
