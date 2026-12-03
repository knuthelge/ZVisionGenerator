"""Rules shared by the writers of a prompt from an idea: what may vary, the copy and language rules, and the style guidance (no model I/O).

``utils/prompt_idea`` builds the one-clip messages from them and ``utils/prompt_parts`` the messages of a video in parts, so both import them from here.
"""

from __future__ import annotations

from dataclasses import dataclass

from zvisiongenerator.utils.prompt_enhance import (
    KEEP,
    MOOD_AXIS,
    STYLE_AXIS,
    EnhanceContext,
    EnhanceSettings,
    detail_rules,
    framing_rules,
    palette_rules,
    theme_rules,
)

__all__ = [
    "COPY_NAMES_RULE",
    "ENGLISH_RULE",
    "SCENE_LEAD",
    "IdeaVariation",
    "freedom_rule",
    "guidance_rules",
    "idea_variation",
]

COPY_NAMES_RULE = "Copy names and quoted words from the idea exactly as written."
ENGLISH_RULE = "Write the prompt in English; keep quoted text exactly as it is."
SCENE_LEAD = "For the SCENE: "


@dataclass(frozen=True)
class IdeaVariation:
    """What a job's context fixes and what the writer may invent and vary.

    Attributes:
        fixed: What the supplied images fix, or ``None`` without images.
        invent: What the writer invents beyond the idea.
    """

    fixed: str | None
    invent: str


def idea_variation(mode: str, context: EnhanceContext) -> IdeaVariation:
    """Return what may vary for a job: free subject and setting, a start picture's style and light, references' composition, or a clip's action.

    What a start picture or first frame fixes is said by the rule of the picture itself (``frame_rules``); a start picture leaves the writer the style, mood, light and detail.
    """
    video = mode == "video"
    if context.reference_image:
        if video:
            return IdeaVariation("The first frame fixes who and where", "the action and the moment")
        return IdeaVariation(None, "the style, mood, light and detail")
    if context.references > 0:
        if video:
            return IdeaVariation("The idea says what each reference picture supplies", "the action, the camera move and the moment")
        return IdeaVariation("The idea says what each reference picture supplies", "the composition, pose, light, mood and detail around them")
    invent = "who and where, what happens, the composition and the light" if video else "the subject's details, the setting, the composition and the light"
    return IdeaVariation(None, invent)


def freedom_rule(variation: IdeaVariation) -> str:
    """Return the rule that tells the writer to invent what the idea leaves open."""
    task = f"{variation.invent} that the idea leaves open, staying within the idea."
    return f"{variation.fixed}; invent {task}" if variation.fixed else f"Invent {task}"


def guidance_rules(settings: EnhanceSettings, *, shorter: bool, lead: str = "") -> list[str]:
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
