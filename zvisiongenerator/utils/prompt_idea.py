"""Write a prompt from an idea: variation rules, word plans, chat messages and the model run (no model I/O)."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from zvisiongenerator.utils.prompt_enhance import (
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_TEMPERATURE,
    ENHANCE_AXES,
    KEEP,
    LENGTH_AXIS,
    MOOD_AXIS,
    STYLE_AXIS,
    EnhanceContext,
    EnhanceSettings,
    LengthPlan,
    context_rules,
    detail_rules,
    direction_rules,
    enforced_quotes,
    framing_rules,
    length_config,
    length_instruction,
    palette_rules,
    perception_rule,
    plan_length,
    quote_rules,
    resolve_enhance_ceiling,
    run_rewrite,
    system_message,
    theme_rules,
    validate_settings,
    word_count,
)
from zvisiongenerator.utils.prompt_enhance_video import (
    FIRST_FRAME_PAIR_RULE,
    PAIR_REPLY_FORMAT,
    SCENE_ROLE_RULE,
    PairAttempt,
    PairLengthPlan,
    action_role_rule,
    action_rules,
    plan_pair_length,
    run_pair_rewrite,
)

if TYPE_CHECKING:
    from zvisiongenerator.core.prompt_enhancer import PromptEnhancer

__all__ = [
    "IDEA_BASE_WORDS",
    "IDEA_FAILED_ITEM",
    "IDEA_FAILED_MESSAGE",
    "IDEA_KEEP_DESCRIPTION",
    "IDEA_NONE_WRITTEN_MESSAGE",
    "IDEA_PAIR_FALLBACK_WARNING",
    "IDEA_SKIPPED_ITEM",
    "IdeaResult",
    "build_idea_messages",
    "build_idea_pair_messages",
    "idea_contract",
    "plan_idea_length",
    "plan_idea_pair_length",
    "write_from_idea",
]

IDEA_BASE_WORDS = 50
IDEA_KEEP_DESCRIPTION = "Left to the idea"
IDEA_FAILED_MESSAGE = "The enhancer could not write a prompt from the idea (empty, a copy of the idea, or a refusal)."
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


@dataclass(frozen=True)
class IdeaResult:
    """A prompt written from an idea; *scene* is ``""`` for an image and after a video format fallback."""

    scene: str
    prompt: str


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


def _variation(mode: str, context: EnhanceContext) -> _Variation:
    """Return what may vary for a job: free subject and setting, a start image's style and light, references' composition, or a clip's action."""
    video = mode == "video"
    if context.reference_image:
        if video:
            return _Variation("The first frame fixes who and where", "the action, the camera move and the moment")
        return _Variation("The start image fixes the subjects and layout", "the style, mood, light and detail")
    if context.references > 0:
        if video:
            return _Variation("The reference images supply who appears", "the action, the camera move and the moment")
        return _Variation("The reference images supply the subjects", "the composition, pose, light, mood and detail around them")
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
        *context_rules("image", context),
        *_guidance_rules(settings, shorter=settings.length == "shorter" and not plan.clamped),
        *direction_rules(settings),
        _ENGLISH_RULE,
        length_instruction(plan),
    ]
    return _messages(system_message(_INTRO_IMAGE, rules, _CLOSING_IMAGE), idea)


def build_idea_pair_messages(idea: str, settings: EnhanceSettings, *, plan: PairLengthPlan, context: EnhanceContext | None = None) -> list[dict[str, str]]:
    """Build the system + user chat messages that ask for a ``SCENE:`` and an ``ACTION:`` part written from *idea*.

    Style, mood and details shape the scene; motion, camera, pace and sound shape the action; the direction applies to both.
    With a first frame the scene stays short and the action describes the change, as in Enhance; that rule is stated once
    (``FIRST_FRAME_PAIR_RULE``), except that a last frame keeps its own first-and-last-frames rule.
    """
    context = context or EnhanceContext()
    variation = _variation("video", context)
    rules = [
        _freedom_rule(variation),
        _COPY_NAMES_RULE,
        *quote_rules(enforced_quotes(idea, mode="video", context=context)),
        perception_rule("video", context),
        *context_rules("video", replace(context, reference_image=context.reference_image and context.end_image), pace=settings.pace),
        FIRST_FRAME_PAIR_RULE if context.reference_image else SCENE_ROLE_RULE,
        action_role_rule(context),
        *_guidance_rules(settings, shorter=settings.length == "shorter" and not plan.total.clamped, lead=_SCENE_LEAD),
        *action_rules(settings, context, for_pair=True),
        *direction_rules(settings, both_parts=True),
        _ENGLISH_RULE,
        length_instruction(plan.scene, "SCENE length"),
        length_instruction(plan.action, "ACTION length"),
    ]
    return _messages(system_message(_INTRO_VIDEO, rules, PAIR_REPLY_FORMAT), idea)


def _messages(system: str, idea: str) -> list[dict[str, str]]:
    """Return the chat messages of a write: *system*, then the idea after an ``Idea:`` label."""
    return [{"role": "system", "content": system}, {"role": "user", "content": f"Idea: {idea.strip()}"}]


def write_from_idea(
    enhancer: PromptEnhancer,
    idea: str,
    settings: EnhanceSettings,
    *,
    mode: str,
    seed: int,
    ceiling: int,
    context: EnhanceContext | None = None,
    length_cfg: dict[str, Any] | None = None,
    temperature: float = DEFAULT_TEMPERATURE,
    max_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    cancelled: Callable[[], bool] | None = None,
) -> IdeaResult:
    """Write a prompt (an image prompt, or a video's scene and action) from *idea* with *enhancer*.

    Generates up to two attempts (seeds *seed* and *seed* + 1). The idea is never returned as the prompt. A text that
    changed a quote or dropped an "image N" is kept when no attempt is clean, with a warning. A video reply with no valid
    ``SCENE:``/``ACTION:`` pair gives its action with an empty scene and ``IDEA_PAIR_FALLBACK_WARNING``.

    Args:
        mode: ``"image"`` or ``"video"``.
        context: Job facts (audio track, clip length, frame shape, start image, references).
        cancelled: Polled per token; when it returns True generation stops and ``RuntimeError`` is raised.

    Raises:
        ValueError: For a blank idea, invalid settings, ``settings.parts`` or a context that extends a clip.
        RuntimeError: When cancelled (cancel message), or with ``IDEA_FAILED_MESSAGE`` when neither attempt is usable.
    """
    if not idea.strip():
        raise ValueError("Enter an idea to write a prompt from.")
    validate_settings(settings, mode=mode)
    if settings.parts is not None:
        raise ValueError("An idea writes the whole prompt; the Rewrite choice does not apply.")
    context = context or EnhanceContext()
    if context.extends:
        raise ValueError("An idea can't extend a clip.")
    idea = idea.strip()
    spans = enforced_quotes(idea, mode=mode, context=context)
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


def idea_contract(config: dict[str, Any]) -> dict[str, Any]:
    """Serialize what the Web UI shows in Idea mode: a "Left to the idea" description for every Keep option and the word target of each Length option.

    The targets use the global word ceiling of *config*; a model family with its own ceiling can write fewer words.
    """
    ceiling = resolve_enhance_ceiling(config, family=None, mode="image")
    lengths = length_config(config)
    descriptions: dict[str, dict[str, str]] = {axis.key: {KEEP: IDEA_KEEP_DESCRIPTION} for axis in ENHANCE_AXES if KEEP in axis.slugs()}
    descriptions.setdefault(LENGTH_AXIS.key, {}).update({slug: f"About {plan_idea_length('', slug, ceiling=ceiling, length_cfg=lengths).target} words" for slug in LENGTH_AXIS.slugs()})
    return {"descriptions": descriptions}
