"""Rewrite a video prompt as a scene and an action: word plans, chat messages, output parsing and the model run (no model I/O)."""

from __future__ import annotations

import re
import warnings
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from zvisiongenerator.utils.prompt_compose import strip_quoted_lines
from zvisiongenerator.utils.prompt_enhance import (
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_TEMPERATURE,
    MOOD_AXIS,
    NO_USABLE_MESSAGE,
    FORM_ACTION,
    FORM_PAIR,
    PICTURE_PRESERVATION_RULES,
    PRESERVATION_RULES,
    QUOTES_CHANGED_WARNING,
    REFERENCES_DROPPED_WARNING,
    STYLE_AXIS,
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
    frame_rule,
    frames_seen,
    generate_raw,
    has_pictures,
    is_unusable,
    length_instruction,
    missing_references,
    normalize_text,
    notes_text,
    perception_rule,
    picture_detail_rules,
    plan_length,
    quote_rules,
    reference_restorer,
    reference_retry_messages,
    reference_text,
    references_rule,
    resolve_parts,
    speech_rules,
    strip_reasoning,
    system_message,
    framing_rules,
    palette_rules,
    theme_rules,
    validate_settings,
    with_notes,
    with_reference_length,
    word_count,
)
from zvisiongenerator.utils.prompt_quotes import contains_text, missing_quotes, quoted_texts

if TYPE_CHECKING:
    from zvisiongenerator.core.prompt_enhancer import PromptEnhancer

PAIR_ACTION_FLOOR_WORDS = 12
SCENE_HEAVY_RATIO = 0.8
SCENE_HEAVY_WARNING = "The scene uses most of the word budget; the action may be cut short."
PARTS_FALLBACK_WARNING = "parts=action needs a scene to keep; with no scene the prompt is split into scene and action (parts=both)."
PAIR_FALLBACK_WARNING = "The enhancer did not return a scene and an action in the requested format; its rewrite is used as the action and the scene is left as written."
SCENE_ROLE_RULE = "SCENE: who and where, their look, the style and the camera setup. No events, no camera moves, no quoted speech."
# With reference pictures the pictures supply the look, and each reference's token has its place in the scene.
REFERENCE_SCENE_ROLE_RULE = "SCENE: who and where, each with its token, the style and the camera setup. No events, no camera moves, no quoted speech."
PAIR_REPLY_FORMAT = "Reply with `SCENE:` then `ACTION:`, each followed by plain prose: no preamble, no headings, no quotes around a part."

# A marker starts a line or follows whitespace, ``*``, ``#`` or ``-`` (so ``**Scene:**`` and ``## Scene:`` both count).
MARKER_LEAD = r"(?<![^\s*#\-])[*#\-\s]*"
MARKER_TAIL = r"\**\s*:\**"
_SCENE_RE = re.compile(f"{MARKER_LEAD}SCENE{MARKER_TAIL}", re.I)
_ACTION_RE = re.compile(f"{MARKER_LEAD}(?:ACTION|PROMPT){MARKER_TAIL}", re.I)
_PARTIAL_TAIL_RE = re.compile(r"(?<![^\s*#\-])([*#\-]*)\s*([A-Za-z]*)\s*[*#\-]*$")
_BLANK_LINE_RE = re.compile(r"\n\s*\n")
_QUOTED_RE = re.compile(r'"([^"]+)"|“([^”]+)”')
_SCENE_WORDS = ("SCENE", "ACTION", "PROMPT")
_ACTION_WORDS = ("ACTION", "PROMPT")
_NON_WORD_RE = re.compile(r"\W+")

CONTINUE_NATURALLY = "Continue the scene naturally."
# Word-set Jaccard similarity from which a rewrite counts as a repeat of the previous prompt.
_PREVIOUS_CLOSENESS = 0.9
# A quoted line of at least this many words also counts as repeated when a longer new line contains it.
_MIN_CONTAINED_LINE_WORDS = 3

# An action written beside a kept scene keeps the user's intent but not "every detail": the scene's details must not be repeated.
ACTION_PRESERVATION_RULES = ("Keep the user's intent and every element they mention.", PRESERVATION_RULES[1])
# Action-only rewrites see the scene as context; small models tend to repeat its details unless told exactly how to refer to it.
_KEEP_SCENE_OUT_RULE = (
    "Refer to people and things already in the scene by a pronoun or a short name, as the scene does. Never repeat their clothing, appearance or the setting; the scene already says it."
)


@dataclass(frozen=True)
class EnhancePairResult:
    """The enhanced scene and action of a video prompt, whether the length request was clamped, and an optional notice.

    ``scene`` is ``""`` when the scene was not rewritten (an action-only run, or the format fallback): callers then keep
    the user's scene and never copy it into an enhanced field. ``format_fallback`` is set when the model did not answer
    in the requested scene and action format and its rewrite was used as the action; ``warning`` then ends with
    ``PAIR_FALLBACK_WARNING``.
    """

    scene: str
    prompt: str
    clamped: bool
    warning: str | None = None
    format_fallback: bool = False


@dataclass(frozen=True)
class PairLengthPlan:
    """The word budget of a scene and action rewrite: the total, each part, and whether the scene crowds out the action."""

    total: LengthPlan
    scene: LengthPlan
    action: LengthPlan
    scene_heavy: bool


def repeats_source(action: str, *, previous: str) -> bool:
    """Return whether *action* repeats the earlier prompt *previous*: one of its quoted lines, or nearly all of its words.

    Quoted lines are compared by their words only (case, punctuation and spacing do not matter). A line counts
    as repeated when a quoted span of *action* equals it or, for lines of three or more words, contains it.
    Closeness is the word-set Jaccard similarity of *action* and *previous* without its quoted sentences.
    """
    action_spans = [_word_key(straight or curly) for straight, curly in _QUOTED_RE.findall(action)]
    for straight, curly in _QUOTED_RE.findall(previous):
        line = _word_key(straight or curly)
        if line and any(_contains_line(span, line) for span in action_spans):
            return True
    action_words = set(_word_key(action).split())
    previous_words = set(_word_key(strip_quoted_lines(previous)).split())
    union = action_words | previous_words
    return bool(union) and len(action_words & previous_words) / len(union) >= _PREVIOUS_CLOSENESS


def _word_key(text: str) -> str:
    """Return *text* lowercased with punctuation and whitespace runs collapsed to single spaces."""
    return _NON_WORD_RE.sub(" ", text.lower()).strip()


def _contains_line(span: str, line: str) -> bool:
    """Return whether the quoted *span* is *line* or, for a longer line, contains it as whole words."""
    return span == line or (len(line.split()) >= _MIN_CONTAINED_LINE_WORDS and f" {line} " in f" {span} ")


def plan_pair_length(scene_words: int, prompt_words: int, length: str, *, ceiling: int, length_cfg: dict[str, Any] | None = None) -> PairLengthPlan:
    """Split the word budget of a video rewrite between its scene and its action.

    The total follows ``plan_length`` over both inputs. The scene gets its share of the total (a third when
    either input is empty); the action gets the rest, never fewer than ``PAIR_ACTION_FLOOR_WORDS`` words, which
    are taken from the scene. Both upper bounds together stay within *ceiling*, the scene trimmed first.
    """
    total = plan_length(scene_words + prompt_words, length, ceiling=ceiling, length_cfg=length_cfg)
    if scene_words > 0 and prompt_words > 0:
        scene_target = round(total.target * scene_words / (scene_words + prompt_words))
    else:
        scene_target = round(total.target / 3)
    action_target = max(total.target - max(1, scene_target), min(PAIR_ACTION_FLOOR_WORDS, ceiling))
    scene_target = max(1, total.target - action_target)
    action = part_plan(length, action_target, hi_cap=max(ceiling, action_target), clamped=total.clamped)
    scene = part_plan(length, scene_target, hi_cap=max(1, ceiling - action.hi), clamped=total.clamped)
    return PairLengthPlan(total=total, scene=scene, action=action, scene_heavy=scene_words >= SCENE_HEAVY_RATIO * ceiling)


def part_plan(length: str, target: int, *, hi_cap: int, clamped: bool) -> LengthPlan:
    """Return the plan for one part: a ±15% range (at least 3 words) around *target*, capped at *hi_cap*."""
    span = max(3, round(target * 0.15))
    hi = max(1, min(target + span, hi_cap))
    target = min(target, hi)
    return LengthPlan(length=length, target=target, lo=max(1, target - span), hi=hi, clamped=clamped)


def build_pair_messages(scene: str, prompt: str, settings: EnhanceSettings, *, plan: PairLengthPlan, context: EnhanceContext | None = None) -> list[dict[str, str]]:
    """Build the system + user chat messages that ask for a ``SCENE:`` and an ``ACTION:`` part.

    Style, mood and details shape the scene; motion and sound shape the action; the direction applies to both.
    With a reference image the scene stays short and the action describes the change.
    """
    context = context or EnhanceContext()
    shorter = settings.length == "shorter" and not plan.total.clamped
    pictures = has_pictures(context)
    rules = [
        *(PICTURE_PRESERVATION_RULES if pictures else PRESERVATION_RULES),
        *quote_rules(_pair_quotes(scene, prompt, context)),
        *speech_rules("prompt", audio=context.audio, spans=_pair_quotes(scene, prompt, context)),
        perception_rule("video", context),
        *context_rules(
            "video",
            replace(context, references=0 if context.extends else context.references, seconds=None if context.extends else context.seconds),
            pace=settings.pace,
            text="prompt",
            form=FORM_PAIR,
        ),
        *scene_role_rules(context),
        action_role_rule(context),
        *(_extend_pair_rules(context, scene=scene, pace=settings.pace) if context.extends else pair_workflow_rules(context)),
        f"For the SCENE: {STYLE_AXIS.option(settings.style).instruction}",
        f"For the SCENE: {MOOD_AXIS.option(settings.mood).instruction}",
        *theme_rules(settings, lead="For the SCENE: "),
        *framing_rules(settings, lead="For the SCENE: "),
        *palette_rules(settings, lead="For the SCENE: "),
        *picture_detail_rules(settings, context, shorter=shorter, lead="For the SCENE: "),
    ]
    rules.extend(action_rules(settings, context, for_pair=True))
    rules.extend(direction_rules(settings, both_parts=True))
    if not prompt.strip() and not context.extends:
        rules.append("The Prompt is (none): write an ACTION that suits the scene.")
    rules.append(length_instruction(plan.scene, "SCENE length"))
    rules.append(length_instruction(plan.action, "ACTION length"))
    if (settings.length == "same" or plan.total.clamped) and not pictures:
        rules.append("Apply the options above; don't return the input unchanged.")
    system = system_message(
        "You rewrite prompts for a text-to-video model. The user gives a Scene and a Prompt; you write a SCENE and an ACTION.",
        rules,
        PAIR_REPLY_FORMAT,
    )
    if context.extends and scene.strip():
        user = reference_text(f"Scene: {scene.strip()}\nWhat happens next: {_extend_user_message(prompt, context)}", context.references, video=True)
    elif context.extends:
        user = reference_text(_extend_user_message(prompt, context), context.references, video=True)
    else:
        user = with_notes(f"Scene: {scene.strip() or '(none)'}\nPrompt: {prompt.strip() or '(none)'}", context, mode="video")
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def action_role_rule(context: EnhanceContext) -> str:
    """Return the rule that says what the ACTION part holds; sound and quoted dialogue only when the clip has an audio track."""
    return "ACTION: what happens, in time order, with camera moves" + (", sound and quoted dialogue." if context.audio else ".")


def _own_prompt(prompt: str, context: EnhanceContext) -> str:
    """Return the user's own new text: *prompt*, or ``""`` for an extension with no new direction (it may be the old prompt)."""
    return "" if context.extends and _continues_naturally(prompt, context) else prompt


def _pair_quotes(scene: str, prompt: str, context: EnhanceContext) -> tuple[str, ...]:
    """Return the quoted texts of the user's scene and own prompt that a scene-and-action rewrite must copy exactly."""
    return enforced_quotes(f"{scene}\n{_own_prompt(prompt, context)}", mode="video", context=context)


def _continues_naturally(prompt: str, context: EnhanceContext) -> bool:
    """Return whether an extension has no new direction: the prompt is blank or still the old prompt of a source without a scene."""
    return not prompt.strip() or (context.prompt_is_original and bool(context.extract_from))


def _extend_user_message(prompt: str, context: EnhanceContext) -> str:
    """Return the user message of an extension: the user's prompt, or ``CONTINUE_NATURALLY`` when there is no new direction."""
    return CONTINUE_NATURALLY if _continues_naturally(prompt, context) else prompt.strip()


def _previous_rule(context: EnhanceContext) -> str | None:
    """Return the "what just happened" line for an extension, or None without a previous prompt."""
    if not (context.previous or "").strip():
        return None
    return f"What just happened (do not repeat its actions or quoted lines): {reference_text(context.previous.strip(), context.references, video=True)}"


def _extend_rules(context: EnhanceContext, *, pace: str = "keep") -> list[str]:
    """Return the rules for writing the part that follows an existing clip (how much action fits depends on *pace*)."""
    rules = [
        "Start from where the clip ends: the people and objects are in their final positions and poses.",
        "The people in the scene are present; describe speakers as before.",
    ]
    if context.orientation is not None:
        rules.append(frame_rule(context.orientation))
    if context.new_seconds is not None:
        window = f" of a {max(1, round(context.seconds))} second window" if context.seconds is not None else ""
        beats = duration_beats(context.new_seconds, pace)
        rules.append(f"Write the next action in time order, fitted to {max(1, round(context.new_seconds))} seconds{window}: {beats}.")
    else:
        rules.append("Write the next action in time order.")
    if context.references > 0:
        rules.append(references_rule(context.references, video=True, text="prompt", seen=False))
    return rules


def _extend_pair_rules(context: EnhanceContext, *, scene: str = "", pace: str = "keep") -> list[str]:
    """Return the scene-and-action rules for an extension: the scene is the user's, or extracted from the earlier prompt when blank."""
    rules = []
    has_scene = bool(scene.strip())
    if has_scene:
        rules.append("The user's Scene is the clip's scene: rewrite it, keeping its facts, and write the ACTION for what happens next. Do not repeat the earlier action or quoted lines.")
    elif context.extract_from:
        rules.append(
            f"Extract the scene (who, where, look, style, camera) from this earlier prompt: {reference_text(context.extract_from.strip(), context.references, video=True)}. "
            "Write the action for what happens next. Do not repeat the earlier prompt's actions or quoted lines."
        )
    previous = _previous_rule(context)
    if previous is not None and (has_scene or (context.previous or "").strip() != (context.extract_from or "").strip()):
        rules.append(previous)
    return [*rules, *_extend_rules(context, pace=pace)]


def _action_only_messages(
    preamble: list[str], situation: list[str], settings: EnhanceSettings, plan: LengthPlan, context: EnhanceContext, user: str, *, quotes: tuple[str, ...] = ()
) -> list[dict[str, str]]:
    """Build the system + user chat messages of a rewrite that writes only the action beside a kept scene.

    Args:
        preamble: The opening lines of the system message: the task and the kept scene.
        situation: The rules about the clip the action is written for, between the shared opening rules and the motion, sound and direction rules.
        user: The user message.
        quotes: The quoted texts of the user's prompt that the action must copy exactly.
    """
    rules = [
        *ACTION_PRESERVATION_RULES,
        *quote_rules(quotes),
        *speech_rules("prompt", audio=context.audio, spans=quotes),
        _KEEP_SCENE_OUT_RULE,
        perception_rule("video", context),
        *situation,
        *action_rules(settings, context),
        *direction_rules(settings),
        length_instruction(plan, "Length"),
    ]
    system = system_message("\n".join(preamble), rules, "Output only the action as plain prose: no preamble, no headings, no scene description, no quotes around it.")
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def build_extend_messages(scene: str, prompt: str, settings: EnhanceSettings, *, plan: LengthPlan, context: EnhanceContext) -> list[dict[str, str]]:
    """Build the system + user chat messages that ask for only the action that follows an existing clip.

    The *scene* is context the model must not restate, and the source's prompt (``context.previous``) is "what
    just happened"; neither is in the user message, which is the user's *prompt* or ``CONTINUE_NATURALLY``.
    Motion, sound and the direction shape the action; style, mood and details belong to the kept scene and are left out.
    """
    preamble = [
        "You write only the action for the next part of a clip for a text-to-video model. The user tells you what happens next.",
        f"The scene (kept as is, do not restate): {reference_text(scene.strip(), context.references, video=True)}",
    ]
    previous = _previous_rule(context)
    if previous is not None:
        preamble.append(previous)
    quotes = _action_quotes(prompt, context)
    user = reference_text(_extend_user_message(prompt, context), context.references, video=True)
    return _action_only_messages(preamble, _extend_rules(context, pace=settings.pace), settings, plan, context, user, quotes=quotes)


def build_action_messages(scene: str, prompt: str, settings: EnhanceSettings, *, plan: LengthPlan, context: EnhanceContext) -> list[dict[str, str]]:
    """Build the system + user chat messages that ask for only the action of a video that is not an extension, beside a kept scene.

    The *scene* is fixed context the model must not restate or change. The user message is the user's *prompt*, or a
    request for an action that suits the scene when it is blank. With a reference image the action describes the
    change from that first frame. Motion, sound and the direction shape the action; style, mood and details belong
    to the kept scene and are left out.
    """
    preamble = [
        "You write only the action of a clip for a text-to-video model. The user tells you what happens.",
        f"The scene (kept exactly as written, do not restate or change it): {reference_text(scene.strip(), context.references, video=True)}",
    ]
    situation = [*context_rules("video", context, pace=settings.pace, text="prompt", form=FORM_ACTION), "Write what happens in time order, fitted to the scene."]
    user = with_notes(prompt.strip() or "(none): write an action that suits the scene.", context, mode="video")
    return _action_only_messages(preamble, situation, settings, plan, context, user, quotes=_action_quotes(prompt, context))


def _action_quotes(prompt: str, context: EnhanceContext) -> tuple[str, ...]:
    """Return the quoted texts of the user's own prompt that an action written beside a kept scene must copy exactly."""
    return enforced_quotes(_own_prompt(prompt, context), mode="video", context=context)


def scene_role_rules(context: EnhanceContext) -> list[str]:
    """Return the rule that says what the SCENE part holds: none when a seen first frame's rule already says it, and without "their look" when references supply it."""
    if frames_seen(context):
        return []
    return [REFERENCE_SCENE_ROLE_RULE if context.references > 0 and not context.extends else SCENE_ROLE_RULE]


def pair_workflow_rules(context: EnhanceContext) -> list[str]:
    """Return the rule on how the user's text maps onto scene and action; none when a seen first frame's rule already says it."""
    if frames_seen(context):
        return []
    return [
        "Sort the user's text: who, where, look, style and camera setup go in the SCENE; events, camera moves and sound go in the ACTION. "
        "The user may have written everything in the Prompt, or mixed both boxes: split it, keep the Scene's facts, and expand both parts."
    ]


def parse_scene_action(text: str) -> tuple[str, str] | None:
    """Split model output into its ``SCENE:`` and ``ACTION:`` parts, or return None when either is missing.

    Reasoning blocks are dropped first. The scene marker is the first ``SCENE:``; the action marker is the first
    ``ACTION:`` (or its alias ``PROMPT:``) after it, inline or on a new line, with optional bold markers. Anything
    after the action marker, including the word "scene", is action text.
    """
    body = strip_reasoning(text)
    scene_match = _SCENE_RE.search(body)
    if scene_match is None:
        return None
    action_match = _ACTION_RE.search(body, scene_match.end())
    if action_match is None:
        return None
    scene = clean_output(body[scene_match.end() : action_match.start()])
    action = clean_output(body[action_match.end() :])
    return (scene, action) if scene and action else None


def split_scene_action(raw: str, *, action_only: bool = False) -> tuple[str, str]:
    """Split in-progress model text into a scene and an action for live display.

    Reasoning blocks are hidden. A trailing, still-incomplete marker (``ACT``, ``**Sc``) is held back so it
    never flashes as text. Text before a ``SCENE:`` marker shows as the action; after the action marker nothing is
    treated as a marker. Use ``parse_scene_action`` for the finished text.

    Args:
        action_only: Treat all of *raw* as the action (workflows that write no scene).
    """
    if action_only:
        return "", raw
    text = strip_reasoning(raw)
    scene_match = _SCENE_RE.search(text)
    if scene_match is None:
        return "", _hold_back_partial_marker(text, _SCENE_WORDS).strip()
    action_match = _ACTION_RE.search(text, scene_match.end())
    if action_match is None:
        return _hold_back_partial_marker(text, _ACTION_WORDS)[scene_match.end() :].strip(), ""
    return text[scene_match.end() : action_match.start()].strip(), text[action_match.end() :].strip()


def _hold_back_partial_marker(text: str, words: tuple[str, ...]) -> str:
    """Return *text* without a trailing fragment that may still become one of the marker *words*."""
    match = _PARTIAL_TAIL_RE.search(text)
    if match is None:
        return text
    stars, letters = match.group(1), match.group(2).upper()
    if letters and not any(word.startswith(letters) for word in words):
        return text
    return text[: match.start()] if letters or stars else text


def _quotes_known(scene: str, user_scene: str, prompt: str, notes: str = "") -> bool:
    """Return whether every quoted span in *scene* is in *user_scene*, quoted in *prompt* or held by the image *notes*, i.e. the model invented none.

    Any of the user's quotes may move into the scene: the video model reads the scene and action as one prompt, so where
    a quote lands only changes the split, and telling lettering from speech by its wording is a guess.
    """
    known = normalize_text("\n".join((user_scene, *quoted_texts(prompt), notes)))
    return all(contains_text(known, normalize_text(straight or curly)) for straight, curly in _QUOTED_RE.findall(scene))


def _accept_pair(raw: str, user_scene: str, prompt: str, *, previous: str | None = None, allow_new_quotes: bool = False, notes: str = "") -> tuple[str, str] | None:
    """Return the parsed scene and action of *raw* when they pass validation, else None.

    An echoed scene is fine; the action must not echo *prompt*, refuse, or repeat *previous* (see ``repeats_source``);
    the scene may only quote what the user wrote or what the image *notes* show (see ``_quotes_known``) unless *allow_new_quotes* is set.
    """
    parsed = parse_scene_action(raw)
    if parsed is None:
        return None
    scene, action = parsed
    if is_unusable(action, prompt) or _repeats(action, previous) or not (allow_new_quotes or _quotes_known(scene, user_scene, prompt, notes)):
        return None
    return parsed


def _repeats(action: str, previous: str | None) -> bool:
    """Return whether *action* repeats the earlier prompt *previous*; False without one."""
    return bool(previous and previous.strip()) and repeats_source(action, previous=previous)


def _fallback_action(raw: str) -> str:
    """Return the best action in output that is not a valid pair: the action segment, else the text after the scene segment, else all of it.

    The scene segment (up to the first blank line, else the first line) never ends up in the action.
    """
    body = strip_reasoning(raw)
    scene_match = _SCENE_RE.search(body)
    action_match = _ACTION_RE.search(body, scene_match.end() if scene_match else 0)
    if action_match is not None:
        return clean_output(body[action_match.end() :])
    if scene_match is None:
        return clean_output(body)
    after = body[scene_match.end() :].lstrip()
    blank = _BLANK_LINE_RE.search(after)
    return clean_output(after[blank.end() :] if blank else after.partition("\n")[2])


def enhance_video_prompt(
    enhancer: PromptEnhancer,
    scene: str | None,
    prompt: str | None,
    settings: EnhanceSettings,
    *,
    seed: int,
    ceiling: int,
    context: EnhanceContext | None = None,
    length_cfg: dict[str, Any] | None = None,
    temperature: float = DEFAULT_TEMPERATURE,
    max_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    on_text: Callable[[str], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> EnhancePairResult:
    """Rewrite a video's *scene* and *prompt* into an enhanced scene and action with one model call.

    Retries once with the next seed when the output has no valid ``SCENE:``/``ACTION:`` pair. If the retry is
    no better, its action (see ``_fallback_action``) is used with the user's scene kept, and the result carries a warning.
    Expand ``{a|b}`` choices before calling.

    ``settings.parts`` (see ``resolve_parts``) picks what is written. For ``"action"`` with a *scene*, the scene is kept
    exactly and the model writes only an action that fits it, as plain text with no markers, and the result's ``scene``
    is ``""`` (it was not rewritten). Otherwise the output is a ``SCENE:``/``ACTION:`` pair; a blank *scene* is
    extracted or written new, so ``"action"`` without one falls back to this. Unset ``parts`` means ``"action"`` when
    extending a clip that has a scene and ``"both"`` otherwise.

    When ``context.extends`` the video continues an existing clip and both inputs may be blank (the model then
    continues the scene naturally). The model then also gets the clip's previous prompt, and output that repeats
    ``context.previous`` is retried.

    Args:
        scene: Who and where, look, style and camera; may be blank (the prompt is then split into both parts).
        prompt: What happens; may be blank when *scene* is not.
        context: Job facts (audio track, clip length, frame shape, reference image, extension).
        on_text: Receives the full in-progress raw text (``SCENE: … ACTION: …``; see ``split_scene_action``, with
            ``action_only=True`` when only the action is written) at most every ``TEXT_UPDATE_INTERVAL_SECONDS``,
            then the final text; a retry starts over from an empty string.
        cancelled: Polled per token; when it returns True generation stops and ``RuntimeError`` is raised.

    Raises:
        ValueError: For invalid settings, or when both *scene* and *prompt* are blank and the job does not extend.
        RuntimeError: When cancelled, or when no usable action came out of either attempt.
    """
    scene = (scene or "").strip()
    prompt = (prompt or "").strip()
    context = context or EnhanceContext()
    extends = context.extends
    if not extends and not scene and not prompt:
        raise ValueError("Enter a scene or a prompt to enhance.")
    settings = with_reference_length(settings, context, in_words=sum(_pair_word_counts(scene, prompt, context)), ceiling=ceiling, length_cfg=length_cfg)
    validate_settings(settings, mode="video")
    if resolve_parts(settings, scene=scene, extends=extends, reference_image=context.reference_image) == "action":
        return _enhance_action_only(
            enhancer, scene, prompt, settings, seed=seed, ceiling=ceiling, context=context, length_cfg=length_cfg, temperature=temperature, max_tokens=max_tokens, on_text=on_text, cancelled=cancelled
        )
    scene_words, prompt_words = _pair_word_counts(scene, prompt, context)
    plan = plan_pair_length(scene_words, prompt_words, settings.length, ceiling=ceiling, length_cfg=length_cfg)
    warning = SCENE_HEAVY_WARNING if plan.scene_heavy else None
    if warning is not None:
        warnings.warn(warning, stacklevel=2)
    messages = build_pair_messages(scene, prompt, settings, plan=plan, context=context)
    # While an extension has no new direction, the prompt is not the user's text to echo (it may be the old prompt).
    echo = _own_prompt(prompt, context)
    previous = (context.previous or context.extract_from) if extends else None
    spans = _pair_quotes(scene, prompt, context)
    attempt = run_pair_rewrite(
        enhancer,
        messages,
        user_scene=scene,
        echo=echo,
        previous=previous,
        spans=spans,
        context=context,
        seed=seed,
        max_tokens=max_tokens,
        temperature=temperature,
        on_text=on_text,
        cancelled=cancelled,
    )
    if attempt.format_fallback:
        return EnhancePairResult(scene="", prompt=attempt.action, clamped=plan.total.clamped, warning=_join(warning, PAIR_FALLBACK_WARNING), format_fallback=True)
    if attempt.problem is not None:
        warnings.warn(attempt.problem, stacklevel=2)
        return EnhancePairResult(scene=attempt.scene, prompt=attempt.action, clamped=plan.total.clamped, warning=_join(warning, attempt.problem))
    return EnhancePairResult(scene=attempt.scene, prompt=attempt.action, clamped=plan.total.clamped, warning=warning)


@dataclass(frozen=True)
class PairAttempt:
    """The outcome of ``run_pair_rewrite``.

    Attributes:
        scene: The written scene; ``""`` after a format fallback.
        action: The written action.
        problem: The warning for a changed quote or dropped reference, or ``None`` when the pair is clean.
        format_fallback: Whether no valid pair came out and *action* is the best text of the last reply.
    """

    scene: str
    action: str
    problem: str | None = None
    format_fallback: bool = False


def run_pair_rewrite(
    enhancer: PromptEnhancer,
    messages: list[dict[str, str]],
    *,
    user_scene: str,
    echo: str,
    previous: str | None,
    spans: tuple[str, ...],
    context: EnhanceContext,
    seed: int,
    max_tokens: int,
    temperature: float,
    on_text: Callable[[str], None] | None,
    cancelled: Callable[[], bool] | None,
    failure: str = NO_USABLE_MESSAGE,
    allow_new_quotes: bool = False,
) -> PairAttempt:
    """Generate up to two ``SCENE:``/``ACTION:`` replies (seeds *seed* and *seed* + 1) and return the best pair.

    A reply is valid when it parses to a pair whose action is not an echo of *echo*, a refusal or a repeat of
    *previous* and whose scene only quotes what the user wrote or the image notes show (see ``_accept_pair``; *allow_new_quotes* lifts that). The first clean pair is
    returned; with none, the last flawed pair (a changed quote or a dropped ``<Picture N>``) is returned with its
    problem. With no valid pair, the best action of the last reply is returned as a format fallback. The final text is
    reported to *on_text*; nothing is warned here, the caller does that.

    Args:
        user_scene: The user's own scene (``""`` when there is none); quoted text in it is known.
        echo: The text the action must not echo.
        previous: The earlier prompt the action must not repeat, if any.
        spans: Quoted texts the pair must copy exactly.
        failure: Message of the ``RuntimeError`` raised when even the fallback action is unusable.
        allow_new_quotes: Accept a scene that quotes text the user never wrote (an idea's writer may invent lettering).

    Raises:
        RuntimeError: When cancelled, or with *failure* when no usable action came out of either attempt.
    """
    raw = ""
    flawed: tuple[str, tuple[str, str], str] | None = None
    current = messages
    for attempt in range(2):
        raw = generate_raw(
            enhancer, current, seed=seed + attempt, max_tokens=max_tokens, temperature=temperature, on_text=on_text, cancelled=cancelled, restore=reference_restorer(context.references, video=True)
        )
        pair = _accept_pair(raw, user_scene, echo, previous=previous, allow_new_quotes=allow_new_quotes, notes=notes_text(context))
        if pair is None:
            continue
        source, written = f"{user_scene}\n{echo}", f"{pair[0]}\n{pair[1]}"
        problem = rewrite_problem(spans, source, written, context)
        if problem is None:
            _report(on_text, clean_output(raw))
            return PairAttempt(scene=pair[0], action=pair[1])
        if problem == REFERENCES_DROPPED_WARNING:
            current = reference_retry_messages(messages, raw, _missing(source, written, context), video=True)
        flawed = (raw, pair, problem)
    if flawed is not None:
        _report(on_text, clean_output(flawed[0]))
        return PairAttempt(scene=flawed[1][0], action=flawed[1][1], problem=flawed[2])
    _report(on_text, clean_output(raw))
    action = _fallback_action(raw)
    if is_unusable(action, echo) or _repeats(action, previous):
        raise RuntimeError(failure)
    return PairAttempt(scene="", action=action, format_fallback=True)


def _missing(source: str, output: str, context: EnhanceContext, *, kept: str = "") -> tuple[int, ...]:
    """Return the ``<Picture N>`` references that *source* names or that have a note and that *kept* and *output* together lack."""
    return missing_references(source, f"{kept}\n{output}" if kept else output, context.references, video=True, required=described_references(context))


def rewrite_problem(spans: tuple[str, ...], source: str, output: str, context: EnhanceContext, *, kept: str = "") -> str | None:
    """Return the warning for a usable *output* that changed a quoted text of *spans* or dropped a ``<Picture N>`` that *source* names or that has a note, or ``None`` when it is sound.

    Quotes are judged on *output*. References are judged on *kept* (a scene kept beside an action-only *output*) and *output* together.
    """
    if missing_quotes(spans, output):
        return QUOTES_CHANGED_WARNING
    if _missing(source, output, context, kept=kept):
        return REFERENCES_DROPPED_WARNING
    return None


def _join(*notices: str | None) -> str:
    """Return the given notices as one sentence run, skipping empty ones."""
    return " ".join(notice for notice in notices if notice)


def _report(on_text: Callable[[str], None] | None, text: str) -> None:
    """Send *text* to *on_text* as the final text, when there is a receiver."""
    if on_text is not None:
        on_text(text)


def _pair_word_counts(scene: str, prompt: str, context: EnhanceContext) -> tuple[int, int]:
    """Return the scene and prompt word counts that size a scene-and-action rewrite.

    An extension without a scene is sized by the earlier prompt it extracts the scene from, plus the user's
    direction unless that direction is blank or the earlier prompt itself.
    """
    if context.extends and not scene and context.extract_from:
        direction = 0 if _continues_naturally(prompt, context) else word_count(prompt)
        return 0, word_count(context.extract_from) + direction
    return word_count(scene), word_count(prompt)


def _kept_scene_action_plan(scene_words: int, prompt_words: int, length: str, *, ceiling: int, length_cfg: dict[str, Any] | None, extends: bool) -> tuple[LengthPlan, bool]:
    """Return the word plan of an action written beside a kept scene, and whether the scene crowds it out.

    The action is at least ``PAIR_ACTION_FLOOR_WORDS`` words and no more than what the scene leaves under *ceiling*.
    Its wanted size is two thirds of the total for the action that follows a clip (*extends*), and otherwise the share
    of the total that a scene-and-action rewrite would give it.
    """
    if extends:
        total = plan_length(scene_words + prompt_words, length, ceiling=ceiling, length_cfg=length_cfg)
        wanted = round(2 * total.target / 3)
    else:
        pair = plan_pair_length(scene_words, prompt_words, length, ceiling=ceiling, length_cfg=length_cfg)
        total, wanted = pair.total, pair.action.target
    room = ceiling - scene_words
    target = max(PAIR_ACTION_FLOOR_WORDS, min(wanted, room))
    return part_plan(length, target, hi_cap=max(room, target), clamped=total.clamped), scene_words >= SCENE_HEAVY_RATIO * ceiling


def _strip_action_marker(text: str) -> str:
    """Return *text* without a leading ``ACTION:`` marker that a model may add although none was asked for."""
    match = _ACTION_RE.match(text)
    return text[match.end() :].strip() if match else text


def _action_only_output(raw: str) -> str:
    """Return the action in the output of an action-only rewrite, or "" when it is unusable.

    A model that ignores "no markers" and writes ``SCENE: … ACTION: …`` contributes only its action segment;
    a ``SCENE:`` without an action segment gives "".
    """
    if _SCENE_RE.search(strip_reasoning(raw)):
        parsed = parse_scene_action(raw)
        return parsed[1] if parsed else ""
    return _strip_action_marker(clean_output(raw))


def _enhance_action_only(
    enhancer: PromptEnhancer,
    scene: str,
    prompt: str,
    settings: EnhanceSettings,
    *,
    seed: int,
    ceiling: int,
    context: EnhanceContext,
    length_cfg: dict[str, Any] | None,
    temperature: float,
    max_tokens: int,
    on_text: Callable[[str], None] | None,
    cancelled: Callable[[], bool] | None,
) -> EnhancePairResult:
    """Write only the action (the one that follows an existing clip, when extending), keeping *scene* as is; retry once on an unusable or repeating output, a changed quote or a dropped ``<Picture N>``.

    The result's ``scene`` is ``""``: the scene was not rewritten.

    Raises:
        RuntimeError: When cancelled, or when both attempts are unusable.
    """
    plan, scene_heavy = _kept_scene_action_plan(word_count(scene), word_count(prompt), settings.length, ceiling=ceiling, length_cfg=length_cfg, extends=context.extends)
    warning = SCENE_HEAVY_WARNING if scene_heavy else None
    if warning is not None:
        warnings.warn(warning, stacklevel=3)
    build = build_extend_messages if context.extends else build_action_messages
    messages = build(scene, prompt, settings, plan=plan, context=context)
    spans = _action_quotes(prompt, context)
    flawed: tuple[str, str] | None = None
    current = messages
    for attempt in range(2):
        raw = generate_raw(
            enhancer, current, seed=seed + attempt, max_tokens=max_tokens, temperature=temperature, on_text=on_text, cancelled=cancelled, restore=reference_restorer(context.references, video=True)
        )
        output = _action_only_output(raw)
        if is_unusable(output, prompt) or _repeats(output, context.previous):
            continue
        own = _own_prompt(prompt, context)
        problem = rewrite_problem(spans, own, output, context, kept=scene)
        if problem is None:
            _report(on_text, output)
            return EnhancePairResult(scene="", prompt=output, clamped=plan.clamped, warning=warning)
        if problem == REFERENCES_DROPPED_WARNING:
            current = reference_retry_messages(messages, raw, _missing(own, output, context, kept=scene), video=True)
        flawed = (output, problem)
    if flawed is None:
        raise RuntimeError(NO_USABLE_MESSAGE)
    _report(on_text, flawed[0])
    warnings.warn(flawed[1], stacklevel=3)
    return EnhancePairResult(scene="", prompt=flawed[0], clamped=plan.clamped, warning=_join(warning, flawed[1]))
