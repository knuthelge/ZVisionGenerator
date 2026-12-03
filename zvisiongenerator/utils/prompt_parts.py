"""Write a video made in parts (Auto chain): a look-only scene and one action per part, from an idea or from the user's boxes (no model I/O).

One reply holds a ``SCENE:`` and a ``PART k:`` for each part asked for. The scene says only how things look and is sent with every part; each action says everything that
happens in its own part's seconds, camera included, because a part is sent with the scene alone. Idea (``write_parts`` with an idea) and Enhance (``enhance_parts``) share
this writer; they differ in the user message, the one rule that says what to write, and which parts are asked for.
"""

from __future__ import annotations

import math
import re
import warnings
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Literal

from zvisiongenerator.utils.prompt_compose import split_quoted_lines
from zvisiongenerator.utils.prompt_enhance import (
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_TEMPERATURE,
    FORM_ACTION,
    FORM_PARTS,
    PICTURE_PRESERVATION_RULES,
    PRESERVATION_RULES,
    QUOTES_CHANGED_WARNING,
    REFERENCES_DROPPED_WARNING,
    STYLE_AXIS,
    MOOD_AXIS,
    EnhanceContext,
    EnhanceSettings,
    LengthPlan,
    action_rules,
    clean_output,
    context_rules,
    described_references,
    direction_rules,
    duration_beats,
    enforced_quotes,
    framing_rules,
    frames_seen,
    generate_raw,
    has_pictures,
    is_unusable,
    length_instruction,
    missing_references,
    palette_rules,
    perception_rule,
    picture_detail_rules,
    quote_rules,
    reference_restorer,
    reference_retry_messages,
    resolve_parts,
    speech_rules,
    strip_reasoning,
    system_message,
    theme_rules,
    validate_settings,
    with_notes,
    with_reference_length,
    word_count,
)
from zvisiongenerator.utils.prompt_enhance_video import (
    _KEEP_SCENE_OUT_RULE,
    MARKER_LEAD,
    MARKER_TAIL,
    PARTS_FALLBACK_WARNING,
    part_plan,
    plan_pair_length,
    previous_rule,
    rewrite_problem,
)
from zvisiongenerator.utils.prompt_quotes import missing_quotes, quoted_texts

if TYPE_CHECKING:
    from zvisiongenerator.core.prompt_enhancer import PromptEnhancer

__all__ = [
    "PARTS_BASE_WORDS",
    "PARTS_FAILED_MESSAGE",
    "PART_FLOOR_WORDS",
    "PartsInput",
    "PartsPlan",
    "PartsResult",
    "Reading",
    "asked_parts",
    "build_parts_messages",
    "enhance_parts",
    "move_speech_to_first",
    "parse_parts",
    "parts_reading",
    "plan_parts_length",
    "write_parts",
]

Reading = Literal["scene", "story", "parts"]
"""What the user's boxes hold: only a Scene (``scene``), one Action for the whole video (``story``), or any later box (``parts``)."""

PARTS_BASE_WORDS = 50
"""The words one part's prompt (scene and action) aims at before Length applies, as for a one-clip prompt written from nothing."""
PART_FLOOR_WORDS = 8
"""The fewest words a part's action aims at."""
PARTS_FAILED_MESSAGE = "The enhancer could not write a text for each part. Try again."

_SCENE_WORDS = 32
_REPLY_WORDS_PER_TOKEN = 0.7
"""Words one reply token carries on average; the actions of a chain are capped so that the whole reply stays within ``max_tokens`` of them."""
_SCENE_LEAD = "For the SCENE: "
_SCENE_END = (".", "!", "?", "…")
_CLOSERS = "\"”'’)"
_INTRO_IDEA = (
    "You write prompts for a text-to-video model that makes one video in {count} parts, each continuing the one before. "
    "The user gives an Idea: what they would like to see. Write the video as a SCENE and one PART for each part."
)
_INTRO_ENHANCE = (
    "You rewrite prompts for a text-to-video model that makes one video in {count} parts, each continuing the one before. "
    "The user gives a Scene and the text of each part. Write the video as {written}."
)
_SCENE_RULE = (
    "SCENE: how things look, sent with every part: short noun phrases separated by semicolons, with no verbs: who, with their clothes; each place the video goes to; "
    '{look}the style and the light{voices}. For example: "an old fisherman in a yellow raincoat; a small stone harbour at dawn; grainy film look, cold blue light".'
)
_PART_RULE = (
    "PART 1 to PART {count}: each part is sent with the SCENE alone, so it says everything that happens in its own seconds: start from where the part before ended, "
    "then what happens in time order and how the camera moves during it. Never repeat an earlier part's events or lines."
)
_SPEECH_IN_PART = "Put each line of quoted speech in the PART where it is said"
_SPEECH_RULE = f"{_SPEECH_IN_PART}, never in the SCENE. Describe each speaker's voice and the steady ambient sound in the SCENE."
_KEPT_SCENE_RULE = "The Scene is kept exactly as written and is sent with every part: do not restate or change it."
_READING_RULES: dict[str, str] = {
    "scene": "The user wrote only a Scene: write what happens in it, part by part, in order.",
    "story": "The Story is the whole video: divide its events over the parts in order, each part with its own share, so every part moves it on; PART 1 starts with the Story's first event, and no event or quoted line is written twice.",
}
_SCENE_RE = re.compile(rf"{MARKER_LEAD}SCENE{MARKER_TAIL}", re.IGNORECASE)
_PART_RE = re.compile(rf"{MARKER_LEAD}PART\s*(\d+)(?:\s*\([^)\n]{{0,30}}\))?{MARKER_TAIL}", re.IGNORECASE)
_EMPTY = "(empty)"


@dataclass(frozen=True)
class PartsInput:
    """What a video in parts is written from: an idea, or the user's Scene and one text per part (Action first; blanks keep their place).

    Attributes:
        idea: The idea to write from; ``""`` when the writer rewrites the user's texts.
        scene: The user's Scene (Enhance); ``""`` for none.
        actions: The user's text for each part, part 1 first, as many as there are parts; ``()`` for an idea.
        keep_scene: Keep *scene* exactly: the writer writes the parts only.
    """

    idea: str = ""
    scene: str = ""
    actions: tuple[str, ...] = ()
    keep_scene: bool = False


@dataclass(frozen=True)
class PartsResult:
    """A written video in parts: the scene (``""`` when it was kept) and exactly one action per part, part 1 first.

    ``clamped`` says the Length request could not apply; ``warning`` carries the notice of a flawed best attempt (a changed quote, a dropped ``<Picture N>``)
    or of a Rewrite choice that fell back.
    """

    scene: str
    actions: tuple[str, ...]
    clamped: bool = False
    warning: str | None = None


@dataclass(frozen=True)
class PartsPlan:
    """The word budget of a video in parts.

    Attributes:
        total: What one part's prompt (scene and action) aims at, as for a one-clip video.
        scene: The scene's range.
        beats: The range of each part's action, one per part.
    """

    total: LengthPlan
    scene: LengthPlan
    beats: tuple[LengthPlan, ...]


def parts_reading(actions: tuple[str, ...]) -> Reading:
    """Return how *actions* (the user's text for each part, part 1 first) are read: ``"scene"`` when all are blank, ``"story"`` when only the first holds text, else ``"parts"``."""
    if not any(text.strip() for text in actions):
        return "scene"
    if not any(text.strip() for text in actions[1:]):
        return "story"
    return "parts"


def asked_parts(actions: tuple[str, ...], reading: Reading) -> tuple[int, ...]:
    """Return the 1-based numbers of the parts the model writes: all of them, except in the ``"parts"`` reading, where only the ones the user filled in."""
    if reading == "parts":
        return tuple(number for number, text in enumerate(actions, start=1) if text.strip())
    return tuple(range(1, len(actions) + 1))


def plan_parts_length(
    source_words: int,
    length: str,
    *,
    part_seconds: tuple[float, ...],
    ceiling: int,
    max_tokens: int,
    length_cfg: dict[str, Any] | None = None,
) -> PartsPlan:
    """Return the word plan of a video's scene and one action per part, sized from *source_words* (at least ``PARTS_BASE_WORDS`` is the caller's job).

    One part's prompt aims at the words of a one-clip video as long as part 1: the scene a fixed ``_SCENE_WORDS`` and the action the whole action budget of a
    one-clip video, scaled by the part's seconds over part 1's (at least ``PART_FLOOR_WORDS``). Each part's upper bounds stay within *ceiling*, and those of the
    whole reply within the words that *max_tokens* carry, each action's cap being its share of the room by seconds.
    """
    pair = plan_pair_length(0, source_words, length, ceiling=ceiling, length_cfg=length_cfg)
    clamped = pair.total.clamped
    scene = part_plan(length, _SCENE_WORDS, hi_cap=max(_SCENE_WORDS, ceiling // 2), clamped=clamped)
    share = max(PART_FLOOR_WORDS, pair.action.target)
    room = int(max_tokens * _REPLY_WORDS_PER_TOKEN) - scene.hi
    ceiling_cap = max(PART_FLOOR_WORDS, ceiling - scene.hi)
    total_seconds = sum(part_seconds)
    beats = tuple(
        part_plan(
            length,
            max(PART_FLOOR_WORDS, round(share * seconds / part_seconds[0])),
            hi_cap=min(ceiling_cap, max(PART_FLOOR_WORDS, math.floor(room * seconds / total_seconds))),
            clamped=clamped,
        )
        for seconds in part_seconds
    )
    return PartsPlan(total=pair.total, scene=scene, beats=beats)


def build_parts_messages(
    source: PartsInput,
    settings: EnhanceSettings,
    *,
    plan: PartsPlan,
    part_seconds: tuple[float, ...],
    context: EnhanceContext | None = None,
) -> list[dict[str, str]]:
    """Build the system + user chat messages that ask for a ``SCENE:`` (unless it is kept) and a ``PART k:`` for each part asked for.

    An idea's user message is ``Idea: ...``. An Enhance message is ``Scene: ...`` and one ``Part k: ...`` line per box, a blank box written ``(empty)``, or ``Scene: ...`` and ``Story: ...`` when only part 1 holds text; its one reading
    rule says what to write (see ``parts_reading``), and an extension adds what just happened. Each asked part states its own length in seconds and words, so the job-wide
    ``Duration:`` rule is left out.
    """
    context = context or EnhanceContext()
    count = len(part_seconds)
    idea = source.idea.strip()
    reading, numbers = _reading_of(source, count)
    with_scene = not source.keep_scene
    shorter = settings.length == "shorter" and not plan.total.clamped
    if idea:
        rules = _idea_rules(idea, settings, context, count=count, shorter=shorter)
    else:
        rules = _enhance_rules(source, reading, numbers, settings, context, count=count, shorter=shorter, unchanged=settings.length == "same" or plan.total.clamped)
    if with_scene:
        rules.append(length_instruction(plan.scene, "SCENE length"))
    for number in numbers:
        seconds, beat = part_seconds[number - 1], plan.beats[number - 1]
        rules.append(f"Part {number} lasts about {max(1, round(seconds))} seconds: {duration_beats(seconds, settings.pace)}. {length_instruction(beat, f'Part {number} length')}")
    intro = _INTRO_IDEA.format(count=count) if idea else _enhance_intro(source, reading, count)
    closing = f"Reply with {'`SCENE:`, then ' if with_scene else ''}{_labels(numbers)}, each on a new line and followed by plain prose: no preamble, no headings, no quotes around a part."
    user = f"Idea: {idea}" if idea else _enhance_user(source)
    return [{"role": "system", "content": system_message(intro, rules, closing)}, {"role": "user", "content": with_notes(user, context, mode="video")}]


def _reading_of(source: PartsInput, count: int) -> tuple[Reading, tuple[int, ...]]:
    """Return how *source* is read and the numbers of the parts the model writes: an idea is read as ``"scene"`` and writes every part."""
    if source.idea.strip():
        return "scene", tuple(range(1, count + 1))
    reading = parts_reading(source.actions)
    return reading, asked_parts(source.actions, reading)


def _labels(numbers: tuple[int, ...]) -> str:
    """Return the ``PART k:`` labels of a reply: ``PART 1:`` to ``PART N:`` for an unbroken run of two or more, else each one listed."""
    if len(numbers) > 1 and numbers == tuple(range(numbers[0], numbers[0] + len(numbers))):
        return f"`PART {numbers[0]}:` to `PART {numbers[-1]}:`"
    return ", ".join(f"`PART {number}:`" for number in numbers)


def _scene_rules(context: EnhanceContext) -> list[str]:
    """Return the rule that says what the SCENE holds: none when a seen first frame's rule already says it, and without "the look" when pictures supply it."""
    if frames_seen(context):
        return []
    look = "" if context.references > 0 else "the look, "
    return [_SCENE_RULE.format(look=look, voices=", the voices and the steady ambient sound" if context.audio else "")]


def _idea_rules(idea: str, settings: EnhanceSettings, context: EnhanceContext, *, count: int, shorter: bool) -> list[str]:
    """Return the rules of the system message of a video in parts written from *idea*, up to the lengths."""
    # prompt_idea imports this module for its chain branch, so its rule helpers are imported where they are used.
    from zvisiongenerator.utils.prompt_idea import _COPY_NAMES_RULE, _ENGLISH_RULE, _freedom_rule, _guidance_rules, _variation

    spans = enforced_quotes(idea, mode="video", context=context)
    rules = [
        _freedom_rule(_variation("video", context)),
        _COPY_NAMES_RULE,
        *quote_rules(spans),
        *speech_rules("idea", audio=context.audio, spans=spans),
        perception_rule("video", context),
        *context_rules("video", replace(context, seconds=None), pace=settings.pace, text="idea", form=FORM_PARTS),
        *_scene_rules(context),
        _PART_RULE.format(count=count),
    ]
    if context.audio:
        rules.append(_SPEECH_RULE)
    rules.extend([*_guidance_rules(settings, shorter=shorter, lead=_SCENE_LEAD), *action_rules(settings, context), *direction_rules(settings), _ENGLISH_RULE])
    return rules


def _enhance_intro(source: PartsInput, reading: Reading, count: int) -> str:
    """Return the opening line of an Enhance system message: it writes the SCENE (unless kept) and a PART for each part, or for each filled part in the Parts reading."""
    parts = "one PART for each part" if reading != "parts" else "a PART for each part the user filled in"
    return _INTRO_ENHANCE.format(count=count, written=parts if source.keep_scene else f"a SCENE and {parts}")


def _enhance_rules(source: PartsInput, reading: Reading, numbers: tuple[int, ...], settings: EnhanceSettings, context: EnhanceContext, *, count: int, shorter: bool, unchanged: bool) -> list[str]:
    """Return the rules of the system message of a rewrite of the user's Scene and part texts, up to the lengths; *unchanged* asks the rewrite to differ from its input."""
    keep = source.keep_scene
    spans = _enhance_spans(source, context)
    pictures = has_pictures(context)
    rules = [
        *(PICTURE_PRESERVATION_RULES if pictures else PRESERVATION_RULES),
        *quote_rules(spans),
        *speech_rules("prompt", audio=context.audio, spans=spans),
        perception_rule("video", context),
        *context_rules(
            "video",
            replace(context, references=0 if context.extends else context.references, seconds=None),
            pace=settings.pace,
            text="prompt",
            form=FORM_ACTION if keep else FORM_PARTS,
        ),
        *([_KEPT_SCENE_RULE, _KEEP_SCENE_OUT_RULE] if keep else _scene_rules(context)),
        _reading_rule(reading, source.actions, numbers),
        _PART_RULE.format(count=count),
    ]
    if context.audio:
        rules.append(f"{_SPEECH_IN_PART}." if keep else _SPEECH_RULE)
    previous = previous_rule(context) if context.extends else None
    if previous is not None:
        rules.append(previous)
    if not keep:
        rules.extend(_scene_guidance(settings, context, shorter=shorter))
    rules.extend([*action_rules(settings, context), *direction_rules(settings)])
    if unchanged and not pictures:
        rules.append("Apply the options above; don't return the input unchanged.")
    return rules


def _reading_rule(reading: Reading, actions: tuple[str, ...], numbers: tuple[int, ...]) -> str:
    """Return the one rule that says what an Enhance writes in *reading*; the Parts reading names the parts it leaves empty."""
    if reading != "parts":
        return _READING_RULES[reading]
    empty = [number for number in range(1, len(actions) + 1) if number not in numbers]
    rule = "Rewrite only the parts the user filled in, each keeping its events and quoted lines and adding none from another part."
    if empty:
        rule += f" {_join_numbers('Part', empty)} left empty: they pass with the SCENE alone, so do not write them."
    return rule


def _join_numbers(label: str, numbers: list[int]) -> str:
    """Return ``Part 2 is`` / ``Parts 2 and 4 are`` style text for the empty parts: the label, the numbers and the verb."""
    if len(numbers) == 1:
        return f"{label} {numbers[0]} is"
    listed = ", ".join(str(number) for number in numbers[:-1])
    return f"{label}s {listed} and {numbers[-1]} are"


def _scene_guidance(settings: EnhanceSettings, context: EnhanceContext, *, shorter: bool) -> list[str]:
    """Return the Style, Mood, Theme, Framing, Palette and Focus-on rules that shape a written scene."""
    return [
        f"{_SCENE_LEAD}{STYLE_AXIS.option(settings.style).instruction}",
        f"{_SCENE_LEAD}{MOOD_AXIS.option(settings.mood).instruction}",
        *theme_rules(settings, lead=_SCENE_LEAD),
        *framing_rules(settings, lead=_SCENE_LEAD),
        *palette_rules(settings, lead=_SCENE_LEAD),
        *picture_detail_rules(settings, context, shorter=shorter, lead=_SCENE_LEAD),
    ]


def _enhance_spans(source: PartsInput, context: EnhanceContext) -> tuple[str, ...]:
    """Return the quoted texts of the user's texts that a rewrite must copy exactly: the written scene's and every part's; a kept scene's stay in the scene."""
    texts = (*(() if source.keep_scene else (source.scene,)), *source.actions)
    return enforced_quotes("\n".join(texts), mode="video", context=context)


def _enhance_user(source: PartsInput) -> str:
    """Return the user message of an Enhance: the Scene and one line per part, a blank one as ``(empty)``."""
    lines = [f"Scene: {source.scene.strip() or '(none)'}"]
    if parts_reading(source.actions) == "story":
        return "\n".join((*lines, f"Story: {source.actions[0].strip()}"))
    lines.extend(f"Part {number}: {text.strip() or _EMPTY}" for number, text in enumerate(source.actions, start=1))
    return "\n".join(lines)


def parse_parts(text: str, numbers: tuple[int, ...], count: int, *, with_scene: bool = True) -> tuple[str, tuple[str, ...]] | None:
    """Split model output into its scene and *count* actions, or return None when it does not have exactly the asked shape.

    Reasoning blocks are dropped first. The ``PART k:`` labels (bold and heading marks allowed, and one short parenthetical such as ``PART 2 (4 seconds):`` before the colon)
    must be exactly *numbers*, in order, each with text, and come after a ``SCENE:`` with text unless *with_scene* is False. An action for a part not in *numbers* is ``""``,
    so a part the model was not asked for is never filled. A scene that does not end in ``.``, ``!``, ``?`` or ``…`` gets a period, so scene and action read as two sentences.
    """
    body = strip_reasoning(text)
    labels = list(_PART_RE.finditer(body))
    if not numbers or [int(label.group(1)) for label in labels] != list(numbers) or not all(1 <= number <= count for number in numbers):
        return None
    scene = ""
    if with_scene:
        marker = _SCENE_RE.search(body[: labels[0].start()])
        scene = clean_output(body[marker.end() : labels[0].start()]) if marker is not None else ""
        if not scene:
            return None
        if not scene.rstrip(_CLOSERS).endswith(_SCENE_END):
            scene += "."
    ends = [label.start() for label in labels[1:]] + [len(body)]
    written = [clean_output(body[label.end() : end]) for label, end in zip(labels, ends, strict=True)]
    if not all(written):
        return None
    actions = [""] * count
    for number, action in zip(numbers, written, strict=True):
        actions[number - 1] = action
    return scene, tuple(actions)


def _held_in(line: str, texts: tuple[str, ...]) -> bool:
    """Return whether every quoted text of the sentence *line* is held by one of *texts*, in any case; a sentence with no quoted text is not held."""
    quotes = quoted_texts(line)
    return bool(quotes) and all(any(not missing_quotes((quote.lower(),), text.lower()) for text in texts) for quote in quotes)


def move_speech_to_first(scene: str, actions: tuple[str, ...]) -> tuple[str, tuple[str, ...]] | None:
    """Take every quoted sentence out of *scene* and put the ones no action holds yet at the start of the first non-empty action; None when that leaves either empty.

    The scene is sent with every part, so a quoted line in it would be spoken in each. A removed sentence whose quoted text an action already holds (in any case) is dropped;
    the others go in front of that action, in order, each followed by a space (see ``split_quoted_lines`` for what a quoted sentence is). A scene without a quote comes back as it is.
    """
    rest, lines = split_quoted_lines(scene)
    if not lines:
        return scene, actions
    first = next((index for index, text in enumerate(actions) if text.strip()), None)
    if not rest or first is None:
        return None
    moved: list[str] = []
    for line in lines:
        if not _held_in(line, (*actions, *moved)):
            moved.append(line)
    written = list(actions)
    written[first] = " ".join((*moved, actions[first]))
    return rest, tuple(written)


def _source_words(source: PartsInput, numbers: tuple[int, ...]) -> int:
    """Return the words that size a part's prompt: the idea's (or the user's texts' per part asked for), never fewer than ``PARTS_BASE_WORDS``."""
    if source.idea.strip():
        return max(PARTS_BASE_WORDS, word_count(source.idea))
    per_part = sum(word_count(text) for text in source.actions) / max(1, len(numbers))
    return max(PARTS_BASE_WORDS, math.ceil(per_part))


def _own_text(source: PartsInput) -> str:
    """Return the text a rewrite must not echo and whose ``<Picture N>`` references it must keep: the idea, or the user's written scene and part texts (a kept scene is not rewritten)."""
    if source.idea.strip():
        return source.idea
    return "\n".join((*(() if source.keep_scene else (source.scene,)), *source.actions))


def _accepted(raw: str, source: PartsInput, numbers: tuple[int, ...], count: int) -> tuple[str, tuple[str, ...]] | None:
    """Return the scene and actions of *raw* when it parses and is neither a refusal nor an echo, else None.

    With an idea the written scene may not echo the idea. Without one the whole written text (the written scene unless the scene is kept, then the asked parts) may not echo
    the whole source text (the user's scene unless it is kept, then the source texts of the asked parts), so a look-only scene the user typed may come back unchanged.
    """
    parsed = parse_parts(raw, numbers, count, with_scene=not source.keep_scene)
    if parsed is None:
        return None
    if source.idea.strip():
        written, original = parsed[0], source.idea
    else:
        scene_in, scene_out = ((), ()) if source.keep_scene else ((source.scene,), (parsed[0],))
        written = "\n".join((*scene_out, *(parsed[1][number - 1] for number in numbers)))
        original = "\n".join((*scene_in, *(source.actions[number - 1] for number in numbers)))
    return None if is_unusable(written, original) else parsed


def _problem(source: PartsInput, spans: tuple[str, ...], result: PartsResult, context: EnhanceContext) -> tuple[str | None, int]:
    """Return the warning of a written video (None when it is sound) and how many quoted lines of *spans* it lost.

    With audio a line counts only when an action holds it, since a line in the scene would be spoken in every part; a silent video keeps lettering anywhere.
    """
    written = "\n".join((result.scene, *result.actions))
    lost = len(missing_quotes(spans, "\n".join(result.actions) if context.audio else written))
    if lost:
        return QUOTES_CHANGED_WARNING, lost
    kept = source.scene if source.keep_scene else ""
    return rewrite_problem((), _own_text(source), written, context, kept=kept), 0


def write_parts(
    enhancer: PromptEnhancer,
    source: PartsInput,
    settings: EnhanceSettings,
    *,
    part_seconds: tuple[float, ...],
    seed: int,
    ceiling: int,
    context: EnhanceContext,
    length_cfg: dict[str, Any] | None,
    temperature: float,
    max_tokens: int,
    cancelled: Callable[[], bool] | None,
    failure: str,
) -> PartsResult:
    """Write the scene and the parts of *source* with *enhancer*: up to two attempts (seeds *seed* and *seed* + 1), and return the best with its warning.

    With audio, the quoted sentences of the written scene move to the first written part first (``move_speech_to_first``). An attempt is unusable when it does not parse (see
    ``parse_parts``), or when it is a refusal or an echo (see ``_accepted``: the scene alone for an idea, the whole text otherwise), or when nothing is left of the scene once its
    speech moved out. One that changes or drops a quoted text of the source (with audio, one that no action holds) or drops a ``<Picture N>`` is flawed. The first clean attempt is
    returned with no warning; with none, the flawed one that lost fewer quoted lines (the later on a tie) with its warning. The caller applies the Length reference rule to *settings*.

    Raises:
        RuntimeError: When cancelled, or with *failure* when neither attempt is usable.
    """
    count = len(part_seconds)
    idea = source.idea.strip()
    _, numbers = _reading_of(source, count)
    plan = plan_parts_length(_source_words(source, numbers), settings.length, part_seconds=part_seconds, ceiling=ceiling, max_tokens=max_tokens, length_cfg=length_cfg)
    messages = build_parts_messages(source, settings, plan=plan, part_seconds=part_seconds, context=context)
    spans = enforced_quotes(idea, mode="video", context=context) if idea else _enhance_spans(source, context)
    own = _own_text(source)
    flawed: tuple[PartsResult, str, int] | None = None
    current = messages
    for attempt in range(2):
        raw = generate_raw(
            enhancer, current, seed=seed + attempt, max_tokens=max_tokens, temperature=temperature, on_text=None, cancelled=cancelled, restore=reference_restorer(context.references, video=True)
        )
        parsed = _accepted(raw, source, numbers, count)
        if parsed is not None and context.audio and not source.keep_scene:
            parsed = move_speech_to_first(*parsed)
        if parsed is None:
            continue
        result = PartsResult(scene=parsed[0], actions=parsed[1], clamped=plan.total.clamped)
        problem, lost = _problem(source, spans, result, context)
        if problem is None:
            return result
        if problem == REFERENCES_DROPPED_WARNING:
            written = "\n".join((result.scene, *result.actions))
            missing = missing_references(own, f"{source.scene}\n{written}" if source.keep_scene else written, context.references, video=True, required=described_references(context))
            current = reference_retry_messages(messages, raw, missing, video=True)
        if flawed is None or lost <= flawed[2]:
            flawed = (replace(result, warning=problem), problem, lost)
    if flawed is None:
        raise RuntimeError(failure)
    return flawed[0]


def enhance_parts(
    enhancer: PromptEnhancer,
    scene: str,
    actions: tuple[str, ...],
    settings: EnhanceSettings,
    *,
    part_seconds: tuple[float, ...],
    seed: int,
    ceiling: int,
    context: EnhanceContext | None = None,
    length_cfg: dict[str, Any] | None = None,
    temperature: float = DEFAULT_TEMPERATURE,
    max_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    cancelled: Callable[[], bool] | None = None,
) -> PartsResult:
    """Rewrite the user's *scene* and one text per part as a video in parts, read as the reading table says (see ``parts_reading``).

    *actions* are the texts of the parts, part 1 first, as many as *part_seconds*, with their ``{a|b}`` choices already picked and fitted to the plan by the caller. In the
    Parts reading only the filled texts are rewritten and a blank one comes back ``""`` (it is never asked for). ``settings.parts`` (see ``resolve_parts``) decides whether the
    scene is kept exactly (the result's scene is then ``""``) or written look-only; ``"action"`` with a blank scene falls back to writing it, with ``PARTS_FALLBACK_WARNING``.
    Failures and a flawed best attempt are reported as ``write_parts`` does, with ``PARTS_FAILED_MESSAGE``; the warning is also raised as a ``UserWarning``.

    Raises:
        ValueError: For invalid settings, fewer than two parts, a text count that is not the part count, or no text at all in a job that does not extend a clip.
        RuntimeError: When cancelled, or with ``PARTS_FAILED_MESSAGE`` when neither attempt is usable.
    """
    scene = (scene or "").strip()
    actions = tuple(text.strip() for text in actions)
    context = context or EnhanceContext()
    if len(part_seconds) < 2 or len(actions) != len(part_seconds):
        raise ValueError("A video in parts needs a text for each of its two or more parts.")
    if not context.extends and not scene and not any(actions):
        raise ValueError("Enter a scene or a prompt to enhance.")
    words = word_count(scene) + sum(word_count(text) for text in actions)
    settings = with_reference_length(settings, context, in_words=words, ceiling=ceiling, length_cfg=length_cfg)
    validate_settings(settings, mode="video")
    keep = resolve_parts(settings, scene=scene, extends=context.extends, reference_image=context.reference_image) == "action"
    fallback = PARTS_FALLBACK_WARNING if settings.parts == "action" and not scene else None
    if fallback is not None:
        warnings.warn(fallback, stacklevel=2)
    result = write_parts(
        enhancer,
        PartsInput(scene=scene, actions=actions, keep_scene=keep),
        settings,
        part_seconds=part_seconds,
        seed=seed,
        ceiling=ceiling,
        context=context,
        length_cfg=length_cfg,
        temperature=temperature,
        max_tokens=max_tokens,
        cancelled=cancelled,
        failure=PARTS_FAILED_MESSAGE,
    )
    if result.warning is not None:
        warnings.warn(result.warning, stacklevel=2)
    notices = " ".join(notice for notice in (fallback, result.warning) if notice)
    return replace(result, warning=notices or None)
