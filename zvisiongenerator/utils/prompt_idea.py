"""Write a prompt from an idea: variation rules, word plans, chat messages and the model run (no model I/O).

A video made in two or more parts (Auto chain) has its own writer: one reply holds a scene, a camera text that runs through the
whole video and one beat per part, each sized to its part. The story lives only in the beats. The camera text is returned where
a one-clip video has its action (``IdeaResult.prompt``). It is idea-only; Enhance never writes part texts.
"""

from __future__ import annotations

import math
import re
import warnings
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from zvisiongenerator.utils.prompt_compose import split_quoted_lines
from zvisiongenerator.utils.prompt_enhance import (
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_TEMPERATURE,
    ENHANCE_AXES,
    KEEP,
    LENGTH_AXIS,
    MOOD_AXIS,
    STYLE_AXIS,
    FORM_PAIR,
    FORM_PARTS,
    EnhanceContext,
    EnhanceSettings,
    QUOTES_CHANGED_WARNING,
    REFERENCES_DROPPED_WARNING,
    LengthPlan,
    clean_output,
    context_rules,
    described_references,
    detail_rules,
    direction_rules,
    duration_beats,
    enforced_quotes,
    frames_seen,
    framing_rules,
    generate_raw,
    is_unusable,
    length_config,
    length_instruction,
    missing_references,
    palette_rules,
    perception_rule,
    plan_length,
    quote_rules,
    resolve_enhance_ceiling,
    reference_restorer,
    reference_retry_messages,
    run_rewrite,
    strip_reasoning,
    speech_rules,
    system_message,
    theme_rules,
    validate_settings,
    with_notes,
    with_reference_length,
    word_count,
)
from zvisiongenerator.utils.prompt_enhance_video import (
    MARKER_LEAD,
    MARKER_TAIL,
    PAIR_REPLY_FORMAT,
    PairAttempt,
    PairLengthPlan,
    action_role_rule,
    action_rules,
    part_plan,
    plan_pair_length,
    rewrite_problem,
    run_pair_rewrite,
    scene_role_rules,
)
from zvisiongenerator.utils.prompt_quotes import missing_quotes, quoted_texts

if TYPE_CHECKING:
    from zvisiongenerator.core.prompt_enhancer import PromptEnhancer

__all__ = [
    "IDEA_BASE_WORDS",
    "IDEA_BEAT_FLOOR_WORDS",
    "IDEA_CAMERA_MAX_WORDS",
    "IDEA_FAILED_ITEM",
    "IDEA_FAILED_MESSAGE",
    "IDEA_KEEP_DESCRIPTION",
    "IDEA_NONE_WRITTEN_MESSAGE",
    "IDEA_PAIR_FALLBACK_WARNING",
    "IDEA_PARTS_FAILED_MESSAGE",
    "IDEA_SKIPPED_ITEM",
    "IdeaPartsPlan",
    "IdeaResult",
    "build_idea_messages",
    "build_idea_pair_messages",
    "build_idea_parts_messages",
    "idea_contract",
    "idea_triggers",
    "move_speech_to_part_one",
    "parse_idea_parts",
    "plan_idea_length",
    "plan_idea_pair_length",
    "plan_idea_parts_length",
    "with_idea_triggers",
    "write_from_idea",
]

IDEA_BASE_WORDS = 50
IDEA_BEAT_FLOOR_WORDS = 8
IDEA_CAMERA_MAX_WORDS = 15
"""The most words the camera text of a video made in parts aims at; the rest of a part's budget goes to its beat."""
IDEA_KEEP_DESCRIPTION = "Left to the idea"
IDEA_FAILED_MESSAGE = "The enhancer could not write a prompt from the idea (empty, a copy of the idea, or a refusal)."
IDEA_PARTS_FAILED_MESSAGE = "The enhancer could not write a prompt from the idea (empty, a copy of the idea, a refusal, or no text for each part)."
IDEA_NONE_WRITTEN_MESSAGE = "No prompt could be written from the idea. Try again, or change the idea or its options."
IDEA_PAIR_FALLBACK_WARNING = "The enhancer did not return a scene and an action; its text is used as the action."
IDEA_FAILED_ITEM = "Not made: no prompt could be written for it from the idea."
IDEA_SKIPPED_ITEM = "Not made: its prompt was skipped."

_INTRO_IMAGE = "You write prompts for a text-to-image model. The user gives an Idea: what they would like to see. Write one prompt for a picture of it."
_CLOSING_IMAGE = "Output only the prompt as plain prose: no preamble, no headings, no quotes around it."
_INTRO_VIDEO = "You write prompts for a text-to-video model. The user gives an Idea: what they would like to see. Write one clip of it as a SCENE and an ACTION."
_COPY_NAMES_RULE = "Copy names and quoted words from the idea exactly as written."
_ENGLISH_RULE = "Write the prompt in English; keep quoted text exactly as it is."
_SCENE_LEAD = "For the SCENE: "
_PARTS_SCENE_RULE = "SCENE: who and where, {look}the style and the light{voices}. No actions, no events, no camera."
_PARTS_CAMERA_RULE = "CAMERA: the camera's setup and its one move through the whole video, sent with every part; no people, no actions, no events."
_PARTS_SPEECH_RULE = "Put each line of quoted speech in the PART where it is said, never in the SCENE or the CAMERA. Describe each speaker's voice and the steady ambient sound in the SCENE."
_REPLY_WORDS_PER_TOKEN = 0.7
"""Words one reply token carries on average; the beats of a chain are capped so that the whole reply stays within ``max_tokens`` of them."""
_SCENE_RE = re.compile(rf"{MARKER_LEAD}SCENE{MARKER_TAIL}", re.IGNORECASE)
_CAMERA_RE = re.compile(rf"{MARKER_LEAD}(?:CAMERA|ACTION|PROMPT){MARKER_TAIL}", re.IGNORECASE)
"""The shared slot of a video made in parts: ``CAMERA:``, and ``ACTION:`` or ``PROMPT:`` when the model writes it out of habit."""
_PART_RE = re.compile(rf"{MARKER_LEAD}PART\s*(\d+)(?:\s*\([^)\n]{{0,30}}\))?{MARKER_TAIL}", re.IGNORECASE)


@dataclass(frozen=True)
class IdeaResult:
    """A prompt written from an idea.

    Attributes:
        scene: The written scene; ``""`` for an image and after a video format fallback.
        prompt: The written prompt, or the action of a video (the camera text of a video made in parts).
        next_parts: One written beat per part of a video made in parts, part 1's included; ``()`` for an image and a one-clip video.
    """

    scene: str
    prompt: str
    next_parts: tuple[str, ...] = ()


@dataclass(frozen=True)
class IdeaPartsPlan:
    """The word budget of a video written from an idea in parts.

    Attributes:
        total: What one part's prompt (scene, camera and beat) aims at, as for a one-clip video.
        scene: The scene's range.
        camera: The range of the camera text that is sent with every part.
        beats: The range of each part's beat, one per part.
    """

    total: LengthPlan
    scene: LengthPlan
    camera: LengthPlan
    beats: tuple[LengthPlan, ...]


@dataclass(frozen=True)
class _Variation:
    """What a job's context fixes and what the writer may invent and vary.

    Attributes:
        fixed: What the supplied images fix, or ``None`` without images.
        invent: What the writer invents beyond the idea.
    """

    fixed: str | None
    invent: str


def plan_idea_length(idea: str, length: str, *, ceiling: int, length_cfg: dict[str, Any] | None = None) -> LengthPlan:
    """Return the word plan of an image prompt written from *idea*: ``IDEA_BASE_WORDS``, or the idea's own length when longer."""
    return plan_length(max(IDEA_BASE_WORDS, word_count(idea)), length, ceiling=ceiling, length_cfg=length_cfg)


def plan_idea_pair_length(idea: str, length: str, *, ceiling: int, length_cfg: dict[str, Any] | None = None) -> PairLengthPlan:
    """Return the word plan of a video scene and action written from *idea*, split as for a prompt with no scene."""
    return plan_pair_length(0, max(IDEA_BASE_WORDS, word_count(idea)), length, ceiling=ceiling, length_cfg=length_cfg)


def plan_idea_parts_length(
    idea: str,
    length: str,
    *,
    part_seconds: tuple[float, ...],
    ceiling: int,
    max_tokens: int,
    length_cfg: dict[str, Any] | None = None,
) -> IdeaPartsPlan:
    """Return the word plan of a video's scene, camera text and one beat per part, written from *idea*.

    One part's prompt (scene, camera and beat) aims at the words of a one-clip video as long as part 1: the camera gets a third
    of a one-clip action's share (from ``IDEA_BEAT_FLOOR_WORDS`` to ``IDEA_CAMERA_MAX_WORDS``) and the beat the rest, scaled by its
    part's seconds over part 1's (at least ``IDEA_BEAT_FLOOR_WORDS``). Each part's upper bounds stay within *ceiling*, and those of
    the whole reply within the words that *max_tokens* carry, each beat's cap being its share of the room by seconds.
    """
    pair = plan_idea_pair_length(idea, length, ceiling=ceiling, length_cfg=length_cfg)
    clamped = pair.total.clamped
    camera_target = min(IDEA_CAMERA_MAX_WORDS, max(IDEA_BEAT_FLOOR_WORDS, round(pair.action.target / 3)))
    camera = part_plan(length, camera_target, hi_cap=pair.action.hi, clamped=clamped)
    share = max(IDEA_BEAT_FLOOR_WORDS, pair.action.target - camera_target)
    room = int(max_tokens * _REPLY_WORDS_PER_TOKEN) - pair.scene.hi - camera.hi
    ceiling_cap = max(IDEA_BEAT_FLOOR_WORDS, ceiling - pair.scene.hi - camera.hi)
    total_seconds = sum(part_seconds)
    beats = tuple(
        part_plan(
            length,
            max(IDEA_BEAT_FLOOR_WORDS, round(share * seconds / part_seconds[0])),
            hi_cap=min(ceiling_cap, max(IDEA_BEAT_FLOOR_WORDS, math.floor(room * seconds / total_seconds))),
            clamped=clamped,
        )
        for seconds in part_seconds
    )
    return IdeaPartsPlan(total=pair.total, scene=pair.scene, camera=camera, beats=beats)


def _variation(mode: str, context: EnhanceContext) -> _Variation:
    """Return what may vary for a job: free subject and setting, a start picture's style and light, references' composition, or a clip's action.

    What a start picture or first frame fixes is said by the rule of the picture itself (``frame_rules``); a start picture leaves the writer the style, mood, light and detail.
    """
    video = mode == "video"
    if context.reference_image:
        if video:
            return _Variation("The first frame fixes who and where", "the action and the moment")
        return _Variation(None, "the style, mood, light and detail")
    if context.references > 0:
        if video:
            return _Variation("The idea says what each reference picture supplies", "the action, the camera move and the moment")
        return _Variation("The idea says what each reference picture supplies", "the composition, pose, light, mood and detail around them")
    invent = "who and where, what happens, the composition and the light" if video else "the subject's details, the setting, the composition and the light"
    return _Variation(None, invent)


def _freedom_rule(variation: _Variation) -> str:
    """Return the rule that tells the writer to invent what the idea leaves open."""
    task = f"{variation.invent} that the idea leaves open, staying within the idea."
    return f"{variation.fixed}; invent {task}" if variation.fixed else f"Invent {task}"


def _guidance_rules(settings: EnhanceSettings, *, shorter: bool, lead: str = "") -> list[str]:
    """Return the style guidance of *settings*: Style and Mood when picked, then Theme, Framing, Palette and the Focus-on detail when picked.

    A kept axis adds nothing: with no prompt of the user's there is nothing to keep. No detail rule is added without a picked
    detail, since "add detail where the prompt is thin" would invent the subject and setting that a start image fixes.
    """
    rules = [f"{lead}{axis.option(getattr(settings, axis.key)).instruction}" for axis in (STYLE_AXIS, MOOD_AXIS) if getattr(settings, axis.key) != KEEP]
    rules.extend(theme_rules(settings, lead=lead))
    rules.extend(framing_rules(settings, lead=lead))
    rules.extend(palette_rules(settings, lead=lead))
    if settings.details:
        rules.extend(detail_rules(settings, shorter=shorter, lead=lead))
    return rules


def build_idea_messages(idea: str, settings: EnhanceSettings, *, plan: LengthPlan, context: EnhanceContext | None = None) -> list[dict[str, str]]:
    """Build the system + user chat messages that ask for one image prompt written from *idea*.

    The model invents what the idea leaves open (what is left depends on the start image and references in *context*),
    copies names and quoted text and applies the options that are not Keep.
    """
    context = context or EnhanceContext()
    variation = _variation("image", context)
    rules = [
        _freedom_rule(variation),
        _COPY_NAMES_RULE,
        *quote_rules(enforced_quotes(idea, mode="image", context=context)),
        perception_rule("image", context),
        *context_rules("image", context, text="idea"),
        *_guidance_rules(settings, shorter=settings.length == "shorter" and not plan.clamped),
        *direction_rules(settings),
        _ENGLISH_RULE,
        length_instruction(plan),
    ]
    return _messages(system_message(_INTRO_IMAGE, rules, _CLOSING_IMAGE), idea, context, mode="image")


def build_idea_pair_messages(idea: str, settings: EnhanceSettings, *, plan: PairLengthPlan, context: EnhanceContext | None = None) -> list[dict[str, str]]:
    """Build the system + user chat messages that ask for a ``SCENE:`` and an ``ACTION:`` part written from *idea*.

    Style, mood and details shape the scene; motion, camera, pace and sound shape the action; the direction applies to both.
    With a first frame the scene says who and where in a few words and the action describes the change, as in Enhance; that rule is stated once
    (``frame_rules``), for the first frame alone or with a last frame.
    """
    context = context or EnhanceContext()
    variation = _variation("video", context)
    rules = [
        _freedom_rule(variation),
        _COPY_NAMES_RULE,
        *quote_rules(enforced_quotes(idea, mode="video", context=context)),
        *speech_rules("idea", audio=context.audio, spans=enforced_quotes(idea, mode="video", context=context)),
        perception_rule("video", context),
        *context_rules("video", context, pace=settings.pace, text="idea", form=FORM_PAIR),
        *scene_role_rules(context),
        action_role_rule(context),
        *_guidance_rules(settings, shorter=settings.length == "shorter" and not plan.total.clamped, lead=_SCENE_LEAD),
        *action_rules(settings, context, for_pair=True),
        *direction_rules(settings, both_parts=True),
        _ENGLISH_RULE,
        length_instruction(plan.scene, "SCENE length"),
        length_instruction(plan.action, "ACTION length"),
    ]
    return _messages(system_message(_INTRO_VIDEO, rules, PAIR_REPLY_FORMAT), idea, context, mode="video")


def build_idea_parts_messages(
    idea: str,
    settings: EnhanceSettings,
    *,
    plan: IdeaPartsPlan,
    part_seconds: tuple[float, ...],
    context: EnhanceContext | None = None,
) -> list[dict[str, str]]:
    """Build the system + user chat messages that ask for a ``SCENE:``, a ``CAMERA:`` and one ``PART k:`` per part written from *idea*.

    The story lives only in the parts. The camera text runs through the whole video and is sent with every part, so it holds only the
    camera's setup and its one move; the scene holds who and where, the look and light and, with audio, the voices and the steady
    ambient sound. Whatever happens, and any speech, goes in its part. Each part states its own length in seconds and words, so the
    job-wide ``Duration:`` rule is left out. A first frame keeps the scene short.
    """
    context = context or EnhanceContext()
    count = len(part_seconds)
    variation = _variation("video", context)
    rules = [
        _freedom_rule(variation),
        _COPY_NAMES_RULE,
        *quote_rules(enforced_quotes(idea, mode="video", context=context)),
        *speech_rules("idea", audio=context.audio, spans=enforced_quotes(idea, mode="video", context=context)),
        perception_rule("video", context),
        *context_rules("video", replace(context, seconds=None), pace=settings.pace, text="idea", form=FORM_PARTS),
        *_parts_scene_rules(context),
        _PARTS_CAMERA_RULE,
        f"PART 1 to PART {count}: what happens in that part only, in time order, following on from the part before, keeping the SCENE's light and time of day. Never repeat an earlier part's events or lines.",
    ]
    if context.audio:
        rules.append(_PARTS_SPEECH_RULE)
    rules.extend(
        [
            *_guidance_rules(settings, shorter=settings.length == "shorter" and not plan.total.clamped, lead=_SCENE_LEAD),
            *action_rules(settings, context),
            *direction_rules(settings),
            _ENGLISH_RULE,
            length_instruction(plan.scene, "SCENE length"),
            length_instruction(plan.camera, "CAMERA length"),
        ]
    )
    for number, (seconds, beat) in enumerate(zip(part_seconds, plan.beats, strict=True), start=1):
        rules.append(f"Part {number} lasts about {max(1, round(seconds))} seconds: {duration_beats(seconds, settings.pace)}. {length_instruction(beat, f'Part {number} length')}")
    intro = (
        f"You write prompts for a text-to-video model that makes one video in {count} parts, each continuing the one before. "
        "The user gives an Idea: what they would like to see. Write the video as a SCENE, a CAMERA and one PART for each part."
    )
    closing = f"Reply with `SCENE:`, then `CAMERA:`, then `PART 1:` to `PART {count}:`, each on a new line and followed by plain prose: no preamble, no headings, no quotes around a part."
    return _messages(system_message(intro, rules, closing), idea, context, mode="video")


def _parts_scene_rules(context: EnhanceContext) -> list[str]:
    """Return the rule that says what the SCENE of a video made in parts holds: none when a seen first frame's rule already says it, and without "the look" when pictures supply it."""
    if frames_seen(context):
        return []
    look = "" if context.references > 0 else "the look, "
    return [_PARTS_SCENE_RULE.format(look=look, voices=", the voices and the steady ambient sound" if context.audio else "")]


def _parse_scene_camera(text: str) -> tuple[str, str] | None:
    """Split the head of a reply into its ``SCENE:`` and shared-slot text, or return None when either marker or text is missing."""
    scene_match = _SCENE_RE.search(text)
    if scene_match is None:
        return None
    camera_match = _CAMERA_RE.search(text, scene_match.end())
    if camera_match is None:
        return None
    scene = clean_output(text[scene_match.end() : camera_match.start()])
    camera = clean_output(text[camera_match.end() :])
    return (scene, camera) if scene and camera else None


def parse_idea_parts(text: str, count: int) -> tuple[str, str, tuple[str, ...]] | None:
    """Split model output into its scene, camera text and *count* beats, or return None when it does not have exactly that shape.

    Reasoning blocks are dropped first. The ``PART k:`` labels (bold and heading marks allowed, and one short parenthetical such as
    ``PART 2 (4 seconds):`` before the colon) must number 1 to *count* in order and come after a valid ``SCENE:``/``CAMERA:`` pair
    (``ACTION:`` and ``PROMPT:`` also name the second slot); every beat must hold text.
    """
    body = strip_reasoning(text)
    labels = list(_PART_RE.finditer(body))
    if [int(label.group(1)) for label in labels] != list(range(1, count + 1)):
        return None
    head = _parse_scene_camera(body[: labels[0].start()])
    if head is None:
        return None
    ends = [label.start() for label in labels[1:]] + [len(body)]
    beats = tuple(clean_output(body[label.end() : end]) for label, end in zip(labels, ends, strict=True))
    if not all(beats):
        return None
    return head[0], head[1], beats


def _holds(text: str, word: str) -> bool:
    """Return whether *text* has *word* as a whole word or phrase, in any case (the rule of the Triggers menu's ``containsTrigger``)."""
    phrase = r"\s+".join(re.escape(part) for part in word.split())
    return re.search(rf"(?<!\w){phrase}(?!\w)", text, re.IGNORECASE) is not None


def _missing_triggers(text: str, words: tuple[str, ...]) -> tuple[str, ...]:
    """Return the *words* that *text* does not hold, in order."""
    return tuple(word for word in words if not _holds(text, word))


def idea_triggers(idea: str, words: tuple[str, ...]) -> tuple[str, ...]:
    """Return the *words* (cleaned, as ``trigger_words`` gives them) that *idea* holds as a whole word or phrase, in order: the ones a written prompt must keep."""
    return tuple(word for word in words if _holds(idea, word))


def with_idea_triggers(result: IdeaResult, words: tuple[str, ...]) -> IdeaResult:
    """Return *result* with the trigger *words* its text lacks put at the start of its scene, or of its action when there is no scene.

    A word is held when the scene or the action (the camera text of a video made in parts) has it, in any case: both are sent with every part of a video made in
    parts, so one of them is enough. The beats are not changed.
    """
    missing = _missing_triggers(f"{result.scene}\n{result.prompt}", words)
    if not missing:
        return result
    if result.scene:
        return replace(result, scene=", ".join((*missing, result.scene)))
    return replace(result, prompt=", ".join((*missing, result.prompt)))


def _messages(system: str, idea: str, context: EnhanceContext, *, mode: str) -> list[dict[str, str]]:
    """Return the chat messages of a write: *system*, then the idea after an ``Idea:`` label, behind the notes block of *context* when it has one."""
    return [{"role": "system", "content": system}, {"role": "user", "content": with_notes(f"Idea: {idea.strip()}", context, mode=mode)}]


def write_from_idea(
    enhancer: PromptEnhancer,
    idea: str,
    settings: EnhanceSettings,
    *,
    mode: str,
    seed: int,
    ceiling: int,
    context: EnhanceContext | None = None,
    part_seconds: tuple[float, ...] = (),
    length_cfg: dict[str, Any] | None = None,
    temperature: float = DEFAULT_TEMPERATURE,
    max_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    cancelled: Callable[[], bool] | None = None,
) -> IdeaResult:
    """Write a prompt (an image prompt, or a video's scene and action) from *idea* with *enhancer*.

    Generates up to two attempts (seeds *seed* and *seed* + 1). The idea is never returned as the prompt. A text that
    changed a quote or dropped an "image N" is kept when no attempt is clean, with a warning. A video reply with no valid
    ``SCENE:``/``ACTION:`` pair gives its action with an empty scene and ``IDEA_PAIR_FALLBACK_WARNING``.

    A video made in parts (*part_seconds* of two or more) is written as a scene, a camera text and one beat per part, and returned
    with the camera text as ``IdeaResult.prompt`` and the beats in ``IdeaResult.next_parts``. It has no format fallback: a reply without exactly one beat per part is not
    usable, since one action repeated in every part is what the beats avoid.

    Args:
        mode: ``"image"`` or ``"video"``.
        context: Job facts (audio track, clip length, frame shape, start image, references).
        part_seconds: The length in seconds of each part of a video made in parts; fewer than two means one clip. Ignored for an image.
        cancelled: Polled per token; when it returns True generation stops and ``RuntimeError`` is raised.

    Raises:
        ValueError: For a blank idea, invalid settings, ``settings.parts`` or a context that extends a clip.
        RuntimeError: When cancelled (cancel message), or with ``IDEA_FAILED_MESSAGE`` (``IDEA_PARTS_FAILED_MESSAGE`` for a video made in parts) when neither attempt is usable.
    """
    if not idea.strip():
        raise ValueError("Enter an idea to write a prompt from.")
    validate_settings(settings, mode=mode)
    if settings.parts is not None:
        raise ValueError("An idea writes the whole prompt; the Rewrite choice does not apply.")
    context = context or EnhanceContext()
    if context.extends:
        raise ValueError("An idea can't extend a clip.")
    settings = with_reference_length(settings, context, in_words=max(IDEA_BASE_WORDS, word_count(idea)), ceiling=ceiling, length_cfg=length_cfg)
    idea = idea.strip()
    spans = enforced_quotes(idea, mode=mode, context=context)
    if mode == "video" and len(part_seconds) >= 2:
        result, problem = _run_video_parts(
            enhancer,
            idea,
            settings,
            spans=spans,
            seed=seed,
            ceiling=ceiling,
            context=context,
            part_seconds=part_seconds,
            length_cfg=length_cfg,
            temperature=temperature,
            max_tokens=max_tokens,
            cancelled=cancelled,
        )
        if problem is not None:
            warnings.warn(problem, stacklevel=2)
        return result
    run = _run_video if mode == "video" else _run_image
    attempt = run(enhancer, idea, settings, spans=spans, seed=seed, ceiling=ceiling, context=context, length_cfg=length_cfg, temperature=temperature, max_tokens=max_tokens, cancelled=cancelled)
    if attempt.format_fallback:
        warnings.warn(IDEA_PAIR_FALLBACK_WARNING, stacklevel=2)
    elif attempt.problem is not None:
        warnings.warn(attempt.problem, stacklevel=2)
    return IdeaResult(scene=attempt.scene, prompt=attempt.action)


def _run_image(
    enhancer: PromptEnhancer,
    idea: str,
    settings: EnhanceSettings,
    *,
    spans: tuple[str, ...],
    seed: int,
    ceiling: int,
    context: EnhanceContext,
    length_cfg: dict[str, Any] | None,
    temperature: float,
    max_tokens: int,
    cancelled: Callable[[], bool] | None,
) -> PairAttempt:
    """Run the image write of *idea* and return it as an attempt with no scene (it never falls back)."""
    plan = plan_idea_length(idea, settings.length, ceiling=ceiling, length_cfg=length_cfg)
    messages = build_idea_messages(idea, settings, plan=plan, context=context)
    output, problem = run_rewrite(
        enhancer,
        messages,
        source=idea,
        spans=spans,
        references=context.references,
        required=described_references(context),
        video=False,
        seed=seed,
        max_tokens=max_tokens,
        temperature=temperature,
        on_text=None,
        cancelled=cancelled,
        failure=IDEA_FAILED_MESSAGE,
    )
    return PairAttempt(scene="", action=output, problem=problem)


def _run_video(
    enhancer: PromptEnhancer,
    idea: str,
    settings: EnhanceSettings,
    *,
    spans: tuple[str, ...],
    seed: int,
    ceiling: int,
    context: EnhanceContext,
    length_cfg: dict[str, Any] | None,
    temperature: float,
    max_tokens: int,
    cancelled: Callable[[], bool] | None,
) -> PairAttempt:
    """Run the video write of *idea*: a scene and an action, or a format fallback with the action alone."""
    plan = plan_idea_pair_length(idea, settings.length, ceiling=ceiling, length_cfg=length_cfg)
    messages = build_idea_pair_messages(idea, settings, plan=plan, context=context)
    return run_pair_rewrite(
        enhancer,
        messages,
        user_scene="",
        echo=idea,
        previous=None,
        spans=spans,
        context=context,
        seed=seed,
        max_tokens=max_tokens,
        temperature=temperature,
        on_text=None,
        cancelled=cancelled,
        failure=IDEA_FAILED_MESSAGE,
        allow_new_quotes=True,
    )


def _accept_parts(raw: str, idea: str, count: int) -> tuple[str, str, tuple[str, ...]] | None:
    """Return the scene, camera text and beats of *raw* when it parses to *count* beats and the camera text is not empty, an echo of *idea* or a refusal, else None."""
    parsed = parse_idea_parts(raw, count)
    if parsed is None or is_unusable(parsed[1], idea):
        return None
    return parsed


def _held_in(line: str, texts: tuple[str, ...]) -> bool:
    """Return whether every quoted text of the sentence *line* is held by one of *texts*, in any case; a sentence with no quoted text is not held."""
    quotes = quoted_texts(line)
    return bool(quotes) and all(any(not missing_quotes((quote.lower(),), text.lower()) for text in texts) for quote in quotes)


def move_speech_to_part_one(scene: str, camera: str, beats: tuple[str, ...]) -> tuple[str, str, tuple[str, ...]] | None:
    """Take every quoted sentence out of *scene* and *camera*, and put the ones no beat holds yet at the start of the first beat; None when that leaves either empty.

    Both are sent with every part, so a quoted line in them would be spoken in each. A removed sentence whose quoted text a beat already holds (in any case) is
    dropped; the others go in front of the first beat, in order, each followed by a space (see ``split_quoted_lines`` for what a quoted sentence is). A scene
    and camera text without a quote come back as they are.
    """
    scene_rest, scene_lines = split_quoted_lines(scene)
    camera_rest, camera_lines = split_quoted_lines(camera)
    if not scene_lines and not camera_lines:
        return scene, camera, beats
    if not scene_rest or not camera_rest:
        return None
    moved: list[str] = []
    for line in (*scene_lines, *camera_lines):
        if not _held_in(line, (*beats, *moved)):
            moved.append(line)
    return scene_rest, camera_rest, (" ".join((*moved, beats[0])), *beats[1:])


def _parts_problem(spans: tuple[str, ...], idea: str, result: IdeaResult, context: EnhanceContext) -> tuple[str | None, int]:
    """Return the warning of a written chain (None when it is sound) and how many quoted lines of *spans* it lost.

    With audio a line counts only when a beat holds it, since a line in the scene or the camera text would be spoken in every part; a silent video keeps lettering anywhere.
    """
    whole = "\n".join((result.scene, result.prompt, *result.next_parts))
    lost = len(missing_quotes(spans, "\n".join(result.next_parts) if context.audio else whole))
    if lost:
        return QUOTES_CHANGED_WARNING, lost
    return rewrite_problem((), idea, whole, context), 0


def _run_video_parts(
    enhancer: PromptEnhancer,
    idea: str,
    settings: EnhanceSettings,
    *,
    spans: tuple[str, ...],
    seed: int,
    ceiling: int,
    context: EnhanceContext,
    part_seconds: tuple[float, ...],
    length_cfg: dict[str, Any] | None,
    temperature: float,
    max_tokens: int,
    cancelled: Callable[[], bool] | None,
) -> tuple[IdeaResult, str | None]:
    """Run the video write of *idea* in parts: up to two attempts (seeds *seed* and *seed* + 1), and return the result with its problem.

    With audio, the quoted sentences of the scene and camera text move to the beats first (``move_speech_to_part_one``). An attempt is unusable without a scene, a
    camera text and exactly one beat per part (see ``parse_idea_parts``), or with a camera text that is empty, an echo of the idea or a refusal, or that nothing
    is left of once its speech moved out. One that changes or drops a quoted text of *spans* (with audio, one that no beat holds) or drops a ``<Picture N>`` is flawed.
    The first clean attempt is returned with no problem; with none, the flawed one that lost fewer quoted lines (the later on a tie) with its warning.

    Raises:
        RuntimeError: When cancelled, or with ``IDEA_PARTS_FAILED_MESSAGE`` when neither attempt is usable.
    """
    plan = plan_idea_parts_length(idea, settings.length, part_seconds=part_seconds, ceiling=ceiling, max_tokens=max_tokens, length_cfg=length_cfg)
    messages = build_idea_parts_messages(idea, settings, plan=plan, part_seconds=part_seconds, context=context)
    flawed: tuple[IdeaResult, str, int] | None = None
    current = messages
    for attempt in range(2):
        raw = generate_raw(
            enhancer, current, seed=seed + attempt, max_tokens=max_tokens, temperature=temperature, on_text=None, cancelled=cancelled, restore=reference_restorer(context.references, video=True)
        )
        parsed = _accept_parts(raw, idea, len(part_seconds))
        if parsed is not None and context.audio:
            parsed = move_speech_to_part_one(*parsed)
        if parsed is None:
            continue
        scene, camera, beats = parsed
        result = IdeaResult(scene=scene, prompt=camera, next_parts=beats)
        problem, lost = _parts_problem(spans, idea, result, context)
        if problem is None:
            return result, None
        if problem == REFERENCES_DROPPED_WARNING:
            written = "\n".join((scene, camera, *beats))
            missing = missing_references(idea, written, context.references, video=True, required=described_references(context))
            current = reference_retry_messages(messages, raw, missing, video=True)
        if flawed is None or lost <= flawed[2]:
            flawed = (result, problem, lost)
    if flawed is None:
        raise RuntimeError(IDEA_PARTS_FAILED_MESSAGE)
    return flawed[0], flawed[1]


def idea_contract(config: dict[str, Any]) -> dict[str, Any]:
    """Serialize what the Web UI shows in Idea mode: a "Left to the idea" description for every Keep option and the word target of each Length option.

    The targets use the global word ceiling of *config*; a model family with its own ceiling can write fewer words.
    """
    ceiling = resolve_enhance_ceiling(config, family=None, mode="image")
    lengths = length_config(config)
    descriptions: dict[str, dict[str, str]] = {axis.key: {KEEP: IDEA_KEEP_DESCRIPTION} for axis in ENHANCE_AXES if KEEP in axis.slugs()}
    descriptions.setdefault(LENGTH_AXIS.key, {}).update({slug: f"About {plan_idea_length('', slug, ceiling=ceiling, length_cfg=lengths).target} words" for slug in LENGTH_AXIS.slugs()})
    return {"descriptions": descriptions}
