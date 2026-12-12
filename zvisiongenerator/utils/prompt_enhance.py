"""Build, run, and post-process local-LLM prompt enhancement (pure logic, no model I/O)."""

from __future__ import annotations

import re
import time
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any


from zvisiongenerator.utils.model_metadata import load_model_metadata
from zvisiongenerator.utils.color_names import color_name, parse_hex
from zvisiongenerator.utils.prompt_quotes import lettering_spans, missing_quotes, quoted_texts

if TYPE_CHECKING:
    from zvisiongenerator.core.prompt_enhancer import PromptEnhancer

ENHANCE_MODES = ("image", "video")
# What an image rewrite writes: a prompt (``text``) or a structured JSON caption (``json``) for models that take one.
ENHANCE_FORMATS = ("text", "json")
DEFAULT_LENGTH_CONFIG: dict[str, Any] = {
    "percent": {"shorter": 50, "same": 100, "longer": 200, "extra": 300},
    "floor_words": {"shorter": 12, "same": 25, "longer": 40, "extra": 80},
    "max_words": 300,
}
DEFAULT_TEMPERATURE = 0.7
DEFAULT_MAX_NEW_TOKENS = 700
DEFAULT_IDLE_RELEASE_SECONDS = 120.0
TEXT_UPDATE_INTERVAL_SECONDS = 0.1

_WORD_RE = re.compile(r"\w+")
_THINK_RE = re.compile(r"<think>.*?(?:</think>|$)", re.S)
_SPECIAL_TOKEN_RE = re.compile(r"<\|[^|>]*\|>")
_META_NOTE_RE = re.compile(r"\s*\(Note\b(?:(?!\(Note\b).)*\)\s*$", re.S)
_LABEL_RE = re.compile(r"^\s*(?:rewritten prompt|enhanced prompt|prompt)\s*:\s*", re.I)
_REFUSAL_RE = re.compile(r"^\s*(?:I can['’]t|I cannot|I won['’]t|I'm sorry|I’m sorry|I am sorry|As an AI)\b", re.I)
# Only double quotes: single quotes double as apostrophes ("Moe's"), so stripping them would cut real text.
_QUOTE_PAIRS = {'"': '"', "“": "”"}
PRESERVATION_RULES = (
    "EVERY DETAIL IS IMPORTANT: keep the user's subject, intent and every element they mention.",
    "Never add new people, animals, characters or major objects.",
)
# A job with pictures keeps the user's subject and intent without the shouted "every detail", which pulls toward re-describing what the pictures show.
PICTURE_PRESERVATION_RULES = ("Keep the user's subject, intent and every element they mention.", PRESERVATION_RULES[1])
QUOTES_CHANGED_WARNING = "A quoted text was changed in the rewrite."
REFERENCES_DROPPED_WARNING = "A reference image was left out of the rewrite."
_REFERENCE_MENTION_RE = re.compile(r"\bimage\s+(\d+)\b", re.I)
_PICTURE_MENTION_RE = re.compile(r"<Picture\s*(\d+)>")
# A reference phrase next to the word "token" or "label" ("image 1 token", "label of <Picture 1>"): the writer talked about the mechanism instead of naming the picture.
_IMAGE_MECHANISM_RE = re.compile(r"\bimage\s+\d+\s+(?:token|label)s?\b|\b(?:token|label)s?\s+(?:of\s+)?image\s+\d+\b", re.I)
_PICTURE_MECHANISM_RE = re.compile(r"<Picture\s*\d+>\s+(?:token|label)s?\b|\b(?:token|label)s?\s+(?:of\s+)?<Picture\s*\d+>", re.I)
# What a writer may make of the "<Reference N>" token: any case, spaces inside the brackets or none between the word and the number.
_REFERENCE_TOKEN_RE = re.compile(r"<\s*reference\s*(\d+)\s*>", re.I)
NO_USABLE_MESSAGE = "The enhancer returned no usable rewrite (empty, unchanged, or a refusal). Try different settings."


@dataclass(frozen=True)
class EnhanceOption:
    """One selectable value on an enhancement axis.

    Attributes:
        description: One line for the Web UI menu: what the option asks the enhancer for.
        group: The menu group it is listed under (Style: Photo or Art; Theme: its five groups), or None.
        swatches: The ``#RRGGBB`` colours a Palette option shows and puts in a JSON caption's palette; empty elsewhere.
    """

    slug: str
    label: str
    instruction: str
    description: str = ""
    group: str | None = None
    swatches: tuple[str, ...] = ()


@dataclass(frozen=True)
class EnhanceAxis:
    """One axis of the enhancement option matrix; a single-choice axis starts with its ``keep`` option where it has one."""

    key: str
    label: str
    multi: bool
    video_only: bool
    options: tuple[EnhanceOption, ...]
    default: tuple[str, ...]

    def slugs(self) -> tuple[str, ...]:
        """Return the valid option slugs in display order."""
        return tuple(option.slug for option in self.options)

    def option(self, slug: str) -> EnhanceOption:
        """Return the option for *slug*."""
        for option in self.options:
            if option.slug == slug:
                return option
        raise ValueError(f"Unknown {self.key} '{slug}'. Valid values: {', '.join(self.slugs())}.")


KEEP = "keep"
# Every Photo style asks for a real photograph: the camera, the light source and natural skin and surface texture, without
# the words that push image models toward a glossy, waxy, rendered look. Listing pores, wear or dust as examples made the
# enhancer age people and dirty scenes (bench picture sheet), so the rule names the look to avoid instead.
PHOTO_REALISM = (
    "Write it as a real photograph: say what camera or lens took it and where the light comes from. "
    "Show skin and surfaces as a camera sees them: natural skin texture, not airbrushed or waxy; "
    "never make people older, dirtier or more worn than the prompt says. "
    'Use plain, specific words; never "hyperrealistic", "8k", "masterpiece", "flawless", "perfect" or "smooth skin".'
)


def _photo(slug: str, label: str, what: str, description: str) -> EnhanceOption:
    return EnhanceOption(slug, label, f"Style: {what} {PHOTO_REALISM}", description, "Photo")


def _art(slug: str, label: str, what: str, description: str) -> EnhanceOption:
    return EnhanceOption(slug, label, f"Style: {what}", description, "Art")


def _keep(axis: str) -> EnhanceOption:
    return EnhanceOption(KEEP, "Keep", f"{axis}: keep the user's existing {axis.lower()}; do not impose a new one.", "Don't impose one; keep what your prompt says")


STYLE_AXIS = EnhanceAxis(
    key="style",
    label="Style",
    multi=False,
    video_only=False,
    options=(
        _keep("Style"),
        _photo("photo", "Natural photo", "a natural photograph in real, natural light; nothing staged.", "A real photograph in natural light; real skin and surface texture"),
        _photo(
            "candid",
            "Candid",
            "a candid snapshot: an unposed, casual phone photo of everyday life with available light or a phone flash and slightly imperfect framing; no studio lighting, retouching or color grading.",
            "An unposed phone snapshot of everyday life",
        ),
        _photo("street", "Street", "street photography: a documentary 35mm photograph of public life, with available light and a moment caught in motion.", "A 35mm documentary photo of public life"),
        _photo(
            "film",
            "Analog film",
            "an analog film photograph: name the film stock (such as Portra 400 or Tri-X), its grain, color and slight softness.",
            "A named film stock: its grain, color and softness",
        ),
        _photo("bw", "Black & white", "a black-and-white photograph: describe the tonal range, contrast and light instead of colors.", "Tones, contrast and light instead of color"),
        _photo(
            "portrait",
            "Studio portrait",
            "a studio portrait or fashion editorial: describe the lighting setup (key, fill, rim), the backdrop, the lens and the pose.",
            "Lighting setup, backdrop, lens and pose",
        ),
        _photo("product", "Product", "a commercial product photograph: describe the studio lighting, the surface, the backdrop and the reflections.", "Studio light, surface, backdrop, reflections"),
        _photo("cinematic", "Cinematic", "a still from a film: name the shot size, the lens look, the lighting setup and the color grade.", "A film still: shot size, lens look, lighting, grade"),
        _art("illustration", "Illustration", "a digital illustration: name the technique, the line and edge quality and the palette.", "Digital illustration: technique, line, palette"),
        _art("anime", "Anime", "anime art: name the line work, the cel shading, the palette and the background treatment.", "Line work, cel shading, palette, background"),
        _art("comic", "Comic", "comic book art: inked line work, flat color or halftone, and panel-like framing.", "Inked lines, flat color or halftone"),
        _art("3d", "3D render", "a 3D render: name the render style (stylized or realistic), the materials, the lighting and the camera.", "Render style, materials, lighting, camera"),
        _art("painterly", "Oil painting", "a classical oil painting: name the brushwork, the palette and the light.", "Brushwork, palette and light"),
        _art("watercolor", "Watercolor", "a watercolor painting: soft washes, colors bleeding at the edges, visible paper texture.", "Soft washes, bleeding edges, paper"),
        _art("gouache", "Gouache", "a gouache painting: opaque matte paint and flat, layered shapes with soft edges.", "Opaque matte paint, flat layered shapes"),
        _art("sketch", "Sketch", "a pencil or ink sketch: line weight, hatching and the paper, with little or no color.", "Pencil or ink: line weight, hatching"),
        _art("pixel", "Pixel art", "pixel art: a low-resolution look, a limited palette and crisp, visible pixels.", "Limited palette, crisp pixels"),
        _art("concept", "Concept art", "digital concept art: painterly forms, dramatic mood lighting and a sense of scale.", "Painterly forms, mood light, scale"),
        _art("graphic", "Graphic design", "graphic design or a poster: a clear layout, flat shapes, areas for type and a limited palette.", "Layout, flat shapes, type"),
        _art("isometric", "Isometric", "an isometric 3D diorama: a small, clean world seen from above at an angle, with neat edges.", "A small-world diorama seen at an angle"),
        _art("claymation", "Claymation", "claymation: sculpted clay figures and sets with fingerprints and a stop-motion look.", "Clay figures, fingerprints, stop-motion"),
        _art("ukiyo-e", "Ukiyo-e", "a ukiyo-e woodblock print: bold outlines, flat color areas and visible paper grain.", "Woodblock print: outlines, flat color"),
        _art("papercraft", "Papercraft", "papercraft: layered cut paper with soft shadows between the layers.", "Layered cut paper, soft shadows"),
    ),
    default=(KEEP,),
)


def _mood(slug: str, label: str, instruction: str, description: str) -> EnhanceOption:
    return EnhanceOption(slug, label, instruction, description)


MOOD_AXIS = EnhanceAxis(
    key="mood",
    label="Mood",
    multi=False,
    video_only=False,
    options=(
        _keep("Mood"),
        _mood("serene", "Serene", "Mood: calm and serene. Convey stillness and peace through soft light, gentle color and quiet surroundings.", "Stillness, soft light, gentle color"),
        _mood("cozy", "Cozy", "Mood: cozy and warm. Convey comfort through warm low light, soft textures and a sheltered, lived-in space.", "Warm low light, soft textures, enclosed"),
        _mood("joyful", "Joyful", "Mood: joyful and upbeat. Convey warmth and energy through bright light, lively color and open expressions.", "Bright light, lively color, open faces"),
        _mood("romantic", "Romantic", "Mood: romantic and intimate. Convey tenderness through warm, soft light and close, gentle framing.", "Warm soft light, close tender framing"),
        _mood("whimsical", "Whimsical", "Mood: whimsical and playful. Convey a dreamlike lightness through gentle color and charming detail.", "Playful, dreamlike, charming detail"),
        _mood("nostalgic", "Nostalgic", "Mood: nostalgic. Convey a fond memory through warm, faded color and soft, golden light.", "Warm faded color, golden light"),
        _mood("melancholic", "Melancholic", "Mood: melancholic and wistful. Convey solitude through muted color, subdued light and empty space.", "Muted color, subdued light, empty space"),
        _mood("mysterious", "Mysterious", "Mood: mysterious. Convey intrigue through shadow, haze and partly hidden detail.", "Shadow, haze, partly hidden detail"),
        _mood("eerie", "Eerie", "Mood: eerie and unsettling. Convey unease through cold tones, odd stillness and ominous shadow.", "Cold tones, odd stillness, ominous shadow"),
        _mood("dramatic", "Dramatic", "Mood: dramatic and tense. Convey intensity through hard contrast, charged light and a decisive moment.", "Hard contrast, charged light, a decisive moment"),
        _mood("epic", "Epic", "Mood: epic and awe-inspiring. Convey grandeur through vast scale, sweeping depth and majestic light.", "Vast scale, sweeping depth, majestic light"),
    ),
    default=(KEEP,),
)


def _theme(slug: str, label: str, cues: str, description: str, group: str) -> EnhanceOption:
    instruction = f"Theme: {label.lower()}. Carry it through {cues}, in the styling, materials, color, composition and small details; never add people, animals or major objects for it."
    return EnhanceOption(slug, label, instruction, description, group)


THEME_AXIS = EnhanceAxis(
    key="theme",
    label="Theme",
    multi=False,
    video_only=False,
    options=(
        _keep("Theme"),
        _theme("zen", "Zen", "stillness, simplicity, natural materials and balanced empty space", "Stillness, simplicity, natural materials, empty space", "Calm & sacred"),
        _theme("spiritual", "Spiritual", "reverence, soft radiant light and sacred, ritual details", "Reverence, radiant light, sacred detail", "Calm & sacred"),
        _theme("rustic", "Rustic", "worn wood, handmade things and earthy textures", "Worn wood, handmade things, earthy textures", "Calm & sacred"),
        _theme("sensual", "Sensual", "intimacy and allure: pose, light on skin, soft fabrics and closeness", "Intimacy and allure: pose, light on skin, soft fabric", "Allure"),
        _theme("glamorous", "Glamorous", "luxury: polished surfaces, fashion and elegant styling", "Luxury: polish, fashion, elegant styling", "Allure"),
        _theme("gothic", "Gothic", "dark romance: ornate architecture, candles and deep shadow", "Dark romance: ornate, candles, deep shadow", "Dark"),
        _theme("noir", "Noir", "hard shadows, smoke, rain-slick streets and a 1940s crime feel", "Hard shadows, smoke, 1940s crime", "Dark"),
        _theme("horror", "Horror", "dread: unsettling details, a sense of wrongness and darkness at the edges", "Dread, wrongness, darkness at the edges", "Dark"),
        _theme("dystopian", "Dystopian", "decay, control, brutal architecture and a broken future", "Decay, control, a broken future", "Dark"),
        _theme("fairytale", "Fairytale", "enchantment, storybook charm and soft magic", "Enchantment, storybook charm", "Wonder"),
        _theme("mythic", "Mythic", "legend: ancient grandeur, heroic scale and timeless symbols", "Legend: ancient grandeur, heroic scale", "Wonder"),
        _theme("surreal", "Surreal", "dream logic: impossible scale and odd juxtapositions", "Dream logic, impossible juxtapositions", "Wonder"),
        _theme("retro", "Retro", "a past era's design and faded palette (the era the prompt names, or mid-century)", "A past era's design and faded palette", "Era & tech"),
        _theme("futuristic", "Futuristic", "sleek forms, advanced technology and clean light", "Sleek forms, advanced technology", "Era & tech"),
        _theme("cyberpunk", "Cyberpunk", "neon tech-noir, a dense city, high tech and low life", "Neon tech-noir, dense city", "Era & tech"),
        _theme("steampunk", "Steampunk", "brass, gears and Victorian machinery", "Brass, gears, Victorian machinery", "Era & tech"),
    ),
    default=(KEEP,),
)


SHOT_AXIS = EnhanceAxis(
    key="shot",
    label="Shot",
    multi=False,
    video_only=False,
    options=(
        EnhanceOption(KEEP, "Keep", "", "The framing your prompt implies"),
        EnhanceOption("extreme-close-up", "Extreme close-up", "an extreme close-up: one detail, such as an eye, a hand or a texture, fills the frame", "One detail fills the frame"),
        EnhanceOption("close-up", "Close-up", "a close-up: the face or the main object fills most of the frame", "A face or object fills the frame"),
        EnhanceOption("medium", "Medium", "a medium shot: a person from the waist up, or the main object with a little of its surroundings", "Waist up, or the object and a little around it"),
        EnhanceOption("full", "Full body", "a full-length shot: the whole subject from head to toe, with some ground around it", "The whole subject, head to toe"),
        EnhanceOption("wide", "Wide", "a wide shot: the subject small within its own surroundings", "The subject within its surroundings"),
        EnhanceOption("extreme-wide", "Extreme wide", "an extreme wide shot: a vast view of the subject's own setting, in which the subject is a small figure", "A vast view; the subject is small"),
    ),
    default=(KEEP,),
)
# Angles a bare keyword rarely achieves (low, worm's-eye, Dutch, from behind) say where the camera is, which way it looks
# and what that view shows behind the subject, which models follow far more often than the angle's name alone.
ANGLE_AXIS = EnhanceAxis(
    key="angle",
    label="Angle",
    multi=False,
    video_only=False,
    options=(
        EnhanceOption(KEEP, "Keep", "", "The angle your prompt implies"),
        EnhanceOption("eye-level", "Eye level", "an eye-level view: the camera at the subject's eye height, looking straight at it", "Straight on, at eye height"),
        EnhanceOption("high", "High angle", "a high-angle view: the camera is above the subject and looks down at it, so the ground around it fills the background", "From above, looking down"),
        EnhanceOption(
            "low",
            "Low angle",
            "a low-angle view: the camera is low near the ground and looks up at the subject, who towers over the viewer; always show the sky or ceiling above and behind them",
            "From below, looking up",
        ),
        EnhanceOption(
            "overhead",
            "Overhead",
            "a top-down overhead view: the camera directly above looking straight down, so the floor, ground or table is the whole background",
            "Straight down from above",
        ),
        EnhanceOption(
            "worms-eye",
            "Worm's-eye",
            "a worm's-eye view: the camera lies on the ground looking steeply up, so the nearest part of the subject looms large, the rest shrinks upward and the sky or ceiling fills the background",
            "From the ground, steeply up",
        ),
        EnhanceOption(
            "dutch",
            "Dutch angle",
            "a Dutch-angle view: the whole image is rotated about 20 degrees, so the horizon, the ground and every upright line slant diagonally across the frame",
            "Tilted; the horizon runs diagonally",
        ),
        EnhanceOption(
            "over-shoulder",
            "Over the shoulder",
            "an over-the-shoulder view: the subject's own shoulder and the back of their head fill one side of the frame, very close to the camera, "
            "out of focus and cut off by the frame edge, while what they look at is sharp in the rest of the frame",
            "Past the subject's shoulder",
        ),
        EnhanceOption(
            "behind", "From behind", "a view from behind: the camera is behind the subject, who faces away; we see their back and the back of their head, never their face", "The subject faces away"
        ),
    ),
    default=(KEEP,),
)


# The Palette option that uses your own colours (``colors``) instead of a preset's swatches.
CUSTOM_PALETTE = "custom"


def _palette(slug: str, label: str, swatches: tuple[str, ...], names: str, description: str) -> EnhanceOption:
    return EnhanceOption(slug, label, names, description, swatches=swatches)


PALETTE_AXIS = EnhanceAxis(
    key="palette",
    label="Palette",
    multi=False,
    video_only=False,
    options=(
        EnhanceOption(KEEP, "Keep", "", "The colours your prompt and options suggest"),
        _palette(
            "teal-orange", "Teal & orange", ("#0F5257", "#1F8A8A", "#F28C28", "#CC5500", "#F3E5C0"), "deep teal, teal, warm orange, burnt orange and cream", "Cinematic teal shadows, warm orange"
        ),
        _palette("pastel", "Pastel", ("#F2C9CF", "#B5E8C8", "#C6DDF0", "#FCEFA1", "#C8A2C8"), "blush pink, mint green, powder blue, pale yellow and lilac", "Soft, light, airy colours"),
        _palette("earth", "Earth tones", ("#6B4226", "#C8643B", "#6B7032", "#C2A878", "#F3E5C0"), "brown, terracotta, olive green, sand and cream", "Browns, terracotta, olive, sand"),
        _palette("film", "Film", ("#F2E3C9", "#E6A57E", "#9DB8C2", "#8C9A6B", "#5A4636"), "cream, soft peach, dusty blue, faded olive and warm brown", "Soft, faded film colours"),
        _palette("neutrals", "Neutrals", ("#F0EEE9", "#D6CFC4", "#A89F91", "#6E6A64", "#2F2F2F"), "off-white, greige, taupe, stone grey and charcoal", "Off-white, greige, taupe"),
        _palette("forest", "Forest", ("#1F3B2D", "#3E6B48", "#8DA47E", "#C9C29A", "#5B3A29"), "forest green, moss green, sage, pale khaki and bark brown", "Deep greens, moss, bark"),
        _palette("cool", "Cool blues", ("#1B2A4A", "#1E5AA8", "#6FA8DC", "#C6DDF0", "#F7F7F5"), "navy blue, blue, sky blue, powder blue and white", "Shades of blue"),
        _palette("warm", "Warm gold", ("#3E2416", "#A64B2A", "#F28C28", "#D4AF37", "#FFF8E7"), "dark brown, rust, amber, gold and ivory", "Amber, gold, rust"),
        _palette("neon", "Neon", ("#111111", "#FF3E9A", "#00E5FF", "#7F3FBF", "#39FF14"), "deep black, hot pink, electric cyan, violet and neon green", "Glowing colours on black"),
        _palette("jewel", "Jewel tones", ("#0E7C4A", "#0047AB", "#6D1A2B", "#5E2750", "#D4AF37"), "emerald green, sapphire blue, burgundy, plum and gold", "Rich emerald, sapphire, ruby"),
        _palette("primary", "Primary", ("#D32F2F", "#FFD92F", "#1E5AA8", "#F7F7F5", "#111111"), "bold red, bright yellow, blue, white and black", "Bold red, yellow and blue"),
        _palette("sunset", "Sunset", ("#2C1E4A", "#7F3FBF", "#F27561", "#FFB07C", "#FFD92F"), "deep indigo, violet, coral, peach and golden yellow", "Indigo, coral, peach, gold"),
        _palette("retro", "Retro", ("#F3E9D2", "#D9A441", "#C8553D", "#7C8B3A", "#6B4226"), "cream, mustard, burnt orange, avocado green and brown", "Mustard, avocado, burnt orange"),
        EnhanceOption(CUSTOM_PALETTE, "Custom", "", "Up to five colours you pick"),
    ),
    default=(KEEP,),
)
DETAILS_AXIS = EnhanceAxis(
    key="details",
    label="Focus on",
    multi=True,
    video_only=False,
    options=(
        EnhanceOption("lighting", "Lighting", "lighting", "The light: its source, direction, quality and color"),
        EnhanceOption("composition", "Composition", "composition and framing", "Framing: what is where, foreground and background"),
        EnhanceOption(
            "camera",
            "Camera & viewpoint",
            "camera and viewpoint (for a photo the camera, lens, angle and depth of field; for art the viewpoint and framing)",
            "Camera, lens and angle; viewpoint for art",
        ),
        EnhanceOption("materials", "Materials & textures", "materials and textures", "What things are made of and how they feel"),
        EnhanceOption("color", "Color palette", "the color palette and where each color appears", "The palette and where each color appears"),
        EnhanceOption("environment", "Environment", "environment and background", "The setting and background"),
        EnhanceOption("subject", "Subject", "the subject's appearance, clothing and pose", "The main subject's looks, clothing and pose"),
        EnhanceOption("expression", "Expression", "faces, gaze and body language: the emotion the people show", "Faces, gaze and body language"),
    ),
    default=(),
)
LENGTH_AXIS = EnhanceAxis(
    key="length",
    label="Length",
    multi=False,
    video_only=False,
    options=(
        EnhanceOption("shorter", "Shorter", "shorter", "About half, keeping every element you named"),
        EnhanceOption("same", "Same", "same", "Your length; short prompts grow to about 25 words"),
        EnhanceOption("longer", "Longer", "longer", "About double, at least 40 words"),
        EnhanceOption("extra", "Extra long", "extra", "About triple, at least 80 words"),
    ),
    default=("same",),
)
MOTION_AXIS = EnhanceAxis(
    key="motion",
    label="Describe",
    multi=True,
    video_only=True,
    options=(
        EnhanceOption("action", "Action sequence", "the action as a clear sequence of events", "What happens, as clear beats in time order"),
        EnhanceOption("secondary", "Secondary motion", "the secondary motion that moves along with it: hair, cloth, water, smoke, leaves or dust", "Hair, cloth, water, smoke, leaves, dust"),
    ),
    default=(),
)


def _camera(slug: str, label: str, move: str, description: str) -> EnhanceOption:
    return EnhanceOption(slug, label, move, description)


CAMERA_AXIS = EnhanceAxis(
    key="camera",
    label="Camera",
    multi=False,
    video_only=True,
    options=(
        EnhanceOption(KEEP, "Keep", "", "Only what your prompt says; nothing added"),
        _camera("auto", "Auto", "describe one camera movement that suits the action.", "The enhancer picks a move that suits the action"),
        _camera("static", "Static", "a locked-off camera that does not move; only the subject moves.", "Locked off; only the subject moves"),
        _camera("push-in", "Push in", "a slow dolly push in toward the subject.", "A slow dolly toward the subject"),
        _camera("pull-back", "Pull back", "a slow dolly pulling back from the subject, revealing more of the scene.", "A slow dolly away, revealing more"),
        _camera("pan", "Pan", "the camera pans sideways across the scene.", "The camera turns sideways"),
        _camera("tilt", "Tilt", "the camera tilts up or down to reveal the scene.", "The camera turns up or down"),
        _camera("tracking", "Tracking", "a tracking shot that follows the subject alongside.", "The camera follows alongside"),
        _camera("orbit", "Orbit", "the camera orbits around the subject.", "The camera circles the subject"),
        _camera("handheld", "Handheld", "a handheld camera, slightly shaky and close, documentary style.", "Slightly shaky, close, documentary"),
        _camera("aerial", "Aerial", "an aerial drone shot moving over the scene from above.", "A drone shot moving over the scene"),
    ),
    default=(KEEP,),
)
PACE_AXIS = EnhanceAxis(
    key="pace",
    label="Pace",
    multi=False,
    video_only=True,
    options=(
        EnhanceOption(KEEP, "Keep", "", "Natural speed"),
        EnhanceOption("slow-motion", "Slow motion", "slow motion; time is stretched so every movement and detail is visible.", "Time stretched; every detail visible"),
        EnhanceOption("slow", "Slow", "slow, unhurried movement.", "Unhurried movement"),
        EnhanceOption("brisk", "Brisk", "brisk, lively movement.", "Lively movement"),
        EnhanceOption("fast", "Fast", "fast, quick action.", "Quick action, more beats in the clip"),
    ),
    default=(KEEP,),
)
# How much action fits a clip at each pace: the clip's seconds are scaled before they are turned into beats.
_PACE_BEAT_SCALE = {KEEP: 1.0, "slow-motion": 0.5, "slow": 0.75, "brisk": 1.5, "fast": 2.0}
SOUND_AXIS = EnhanceAxis(
    key="sound",
    label="Sound",
    multi=True,
    video_only=True,
    options=(
        EnhanceOption("ambient", "Ambience", "the ambient soundscape of the setting", "The setting's soundscape"),
        EnhanceOption("effects", "Sound effects", "sound effects synced to the visible action", "Sounds synced to the action"),
        EnhanceOption(
            "dialogue",
            "Dialogue",
            "speech: keep any quoted lines word for word, or write short lines that fit the scene when there are none, and say who speaks and in what voice",
            "Your quoted lines, or short lines that fit",
        ),
        EnhanceOption("music", "Music", "music: whether it plays in the scene or as a score, its genre and tempo", "In the scene or as a score: genre, tempo"),
    ),
    default=(),
)
# Display order in the Web UI: Look (Style, Mood, Theme), Framing (Shot, Angle), Palette, Focus on, Motion (Camera, Pace, Describe), Sound, then Length.
ENHANCE_AXES: tuple[EnhanceAxis, ...] = (STYLE_AXIS, MOOD_AXIS, THEME_AXIS, SHOT_AXIS, ANGLE_AXIS, PALETTE_AXIS, DETAILS_AXIS, CAMERA_AXIS, PACE_AXIS, MOTION_AXIS, SOUND_AXIS, LENGTH_AXIS)
_AXES_BY_KEY = {axis.key: axis for axis in ENHANCE_AXES}
# Axes that only apply when the video has an audio track.
AUDIO_AXES = frozenset({SOUND_AXIS.key})
NOTE_KEY = "note"
NOTE_MAX_CHARS = 300
# Your own colours: up to five ``#RRGGBB`` codes, used by Palette Custom (``custom``) only.
COLORS_KEY = "colors"
COLORS_MAX = 5
# Which parts of a video prompt the rewrite writes: ``both`` (scene and action) or ``action`` (the scene is kept as written).
# It is video only and not an option axis: ``None`` on the settings means "auto" (see ``resolve_parts``).
PARTS_KEY = "parts"
PARTS_OPTIONS = (("both", "Scene and action"), ("action", "Action only"))
PARTS_VALUES = tuple(slug for slug, _label in PARTS_OPTIONS)
PARTS_DESCRIPTIONS = {"both": "Rewrite both parts; a blank scene is written from your text", "action": "Keep your scene exactly; write the action to fit it"}
_SETTING_KEYS = (*_AXES_BY_KEY, COLORS_KEY, NOTE_KEY, PARTS_KEY)
_DURATION_BEATS = ((5.0, "one continuous action"), (10.0, "two or three beats at most"))


@dataclass(frozen=True)
class EnhanceSettings:
    """A choice on every axis of the option matrix, plus the video-only ``parts`` choice.

    ``parts`` is ``"both"`` (rewrite scene and action), ``"action"`` (keep the scene, rewrite only the action) or
    ``None`` for auto, which ``resolve_parts`` turns into ``"action"`` when extending a clip that has a scene, or
    starting from an image with a scene, and
    ``"both"`` otherwise. Image rewrites ignore it.
    """

    style: str = STYLE_AXIS.default[0]
    mood: str = MOOD_AXIS.default[0]
    theme: str = THEME_AXIS.default[0]
    shot: str = SHOT_AXIS.default[0]
    angle: str = ANGLE_AXIS.default[0]
    palette: str = PALETTE_AXIS.default[0]
    colors: tuple[str, ...] = ()
    details: tuple[str, ...] = DETAILS_AXIS.default
    length: str = LENGTH_AXIS.default[0]
    camera: str = CAMERA_AXIS.default[0]
    pace: str = PACE_AXIS.default[0]
    motion: tuple[str, ...] = MOTION_AXIS.default
    sound: tuple[str, ...] = SOUND_AXIS.default
    note: str = ""
    parts: str | None = None


@dataclass(frozen=True)
class ImageNotes:
    """What the enhancer saw in the job's images: a short description of each, written once per job and only read by the writers.

    ``start`` is the start image (a video's first frame), ``end`` the last frame, ``clip_end`` the frame a clip extension
    continues from, and ``references[n - 1]`` reference ``n``. ``""`` means not described. The notes are working text: they are never recorded.
    """

    start: str = ""
    end: str = ""
    references: tuple[str, ...] = ()
    clip_end: str = ""

    @property
    def has_start(self) -> bool:
        """Whether the start image (a video's first frame) was described."""
        return bool(self.start.strip())

    def has_reference(self, number: int) -> bool:
        """Whether reference *number* (counted from 1) was described."""
        return number <= len(self.references) and bool(self.references[number - 1].strip())


@dataclass(frozen=True)
class EnhanceContext:
    """Facts about the job that shape a rewrite: audio track, clip length, frame shape, start image, references and last frame.

    ``reference_image`` is the start image (img2img's image, or a video's first frame); ``references`` counts the
    reference images the prompt names as "image 1", "image 2" (a video's as "<Picture 1>", "<Picture 2>"). ``notes``
    holds what the enhancer saw in those images, when it could look at them.

    The last five fields describe extending an existing clip. ``seconds`` is then the whole window (the carried
    frames plus the new ones) and ``new_seconds`` the part the new action fills. ``previous`` is the source's
    recorded prompt ("what just happened"); ``extract_from`` is set for a source recorded without a scene;
    ``prompt_is_original`` says the user's prompt still equals that old prompt.
    """

    audio: bool = False
    seconds: float | None = None
    orientation: str | None = None
    reference_image: bool = False
    references: int = 0
    end_image: bool = False
    extends: bool = False
    previous: str | None = None
    extract_from: str | None = None
    prompt_is_original: bool = False
    new_seconds: float | None = None
    notes: ImageNotes = ImageNotes()


@dataclass(frozen=True)
class LengthPlan:
    """The word target and accepted range sent to the model for one enhancement."""

    length: str
    target: int
    lo: int
    hi: int
    clamped: bool


@dataclass(frozen=True)
class EnhanceResult:
    """The final enhanced prompt, whether its length request was clamped, and an optional notice (a changed quote)."""

    prompt: str
    clamped: bool
    warning: str | None = None


def matrix_contract() -> dict[str, Any]:
    """Serialize the option matrix and defaults for the Web UI.

    ``parts`` describes the video-only Rewrite choice; its ``default`` is ``None`` (auto: ``action`` when extending a
    clip that has a scene or starting from an image with a scene, else ``both``), and ``defaults.parts`` is ``None`` too.
    """
    return {
        "parts": {
            "key": PARTS_KEY,
            "label": "Rewrite",
            "video_only": True,
            "options": [{"slug": slug, "label": label, "description": PARTS_DESCRIPTIONS[slug]} for slug, label in PARTS_OPTIONS],
            "default": None,
        },
        "axes": [
            {
                "key": axis.key,
                "label": axis.label,
                "multi": axis.multi,
                "video_only": axis.video_only,
                "audio_only": axis.key in AUDIO_AXES,
                "options": [{"slug": option.slug, "label": option.label, "description": option.description, "group": option.group, "swatches": list(option.swatches)} for option in axis.options],
                "default": list(axis.default),
            }
            for axis in ENHANCE_AXES
        ],
        "defaults": settings_to_mapping(EnhanceSettings()),
    }


def settings_to_mapping(settings: EnhanceSettings) -> dict[str, Any]:
    """Return *settings* as a JSON-friendly mapping."""
    return {
        "style": settings.style,
        "mood": settings.mood,
        "theme": settings.theme,
        "shot": settings.shot,
        "angle": settings.angle,
        "palette": settings.palette,
        "colors": list(settings.colors),
        "details": list(settings.details),
        "length": settings.length,
        "camera": settings.camera,
        "pace": settings.pace,
        "motion": list(settings.motion),
        "sound": list(settings.sound),
        "note": settings.note,
        "parts": settings.parts,
    }


def enhance_context(
    *,
    mode: str,
    width: int | None = None,
    height: int | None = None,
    ratio: str | None = None,
    frames: int | None = None,
    fps: float | None = None,
    audio: bool = False,
    reference_image: bool = False,
    references: int = 0,
    end_image: bool = False,
    extends: bool = False,
    previous: str | None = None,
    extract_from: str | None = None,
    prompt_is_original: bool = False,
    new_frames: int | None = None,
) -> EnhanceContext:
    """Build the rewrite context from a job's shape; audio and duration apply to video only.

    The orientation comes from *width* and *height* when both are set, else from a ``W:H`` *ratio*.

    Args:
        frames: The clip's frame count; when *extends*, the whole window (carried plus new frames).
        reference_image: Whether a start image (img2img's image, or a video's first frame) is supplied.
        references: How many reference images are supplied; the prompt names them "image 1", "image 2" ("<Picture 1>", "<Picture 2>" for a video).
        end_image: Whether the clip also ends on a supplied image (video only; the rewrite then knows both frames are fixed).
        extends: Whether the job extends an existing video (video only); the fields below apply only then.
        previous: The source video's recorded prompt, "what just happened".
        extract_from: The source's prompt when it was recorded without a scene.
        prompt_is_original: Whether the user's prompt still equals the source's recorded prompt.
        new_frames: The frames the new action fills; with *fps* it gives ``new_seconds``.
    """
    _check_mode(mode)
    video = mode == "video"
    seconds = frames / fps if video and frames and fps else None
    extending = video and extends
    return EnhanceContext(
        audio=video and audio,
        seconds=seconds,
        orientation=_orientation(width, height, ratio),
        reference_image=reference_image,
        references=references,
        extends=extending,
        previous=previous if extending else None,
        extract_from=extract_from if extending else None,
        prompt_is_original=extending and prompt_is_original,
        new_seconds=new_frames / fps if extending and new_frames and fps else None,
        end_image=video and end_image,
    )


def _orientation(width: float | None, height: float | None, ratio: str | None) -> str | None:
    """Return ``portrait``, ``landscape`` or ``square`` for the frame, or None when its shape is unknown."""
    if not (width and height) and ratio:
        w_text, _sep, h_text = ratio.partition(":")
        try:
            width, height = float(w_text), float(h_text)
        except ValueError:
            return None
    if not width or not height or width <= 0 or height <= 0:
        return None
    if width == height:
        return "square"
    return "portrait" if height > width else "landscape"


def _check_mode(mode: str) -> None:
    if mode not in ENHANCE_MODES:
        raise ValueError(f"Unknown enhancement mode '{mode}'. Valid values: {', '.join(ENHANCE_MODES)}.")


def parse_axis_value(axis: EnhanceAxis, raw: Any) -> str | tuple[str, ...]:
    """Return *raw* as the slug (single-choice axis) or the tuple of slugs (multi axis) of *axis*; a ``+``-separated string is a list.

    Raises:
        ValueError: On an unknown slug, a wrong type, or an empty value for a single-choice axis.
    """
    if axis.multi:
        if raw is None:
            items: list[str] = []
        elif isinstance(raw, str):
            items = [part.strip() for part in raw.split("+") if part.strip()]
        elif isinstance(raw, (list, tuple)):
            items = [str(part).strip() for part in raw if str(part).strip()]
        else:
            raise ValueError(f"{axis.label} must be a list of values. Valid values: {', '.join(axis.slugs())}.")
        for item in items:
            axis.option(item)
        return tuple(dict.fromkeys(items))
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"{axis.label} must be one of: {', '.join(axis.slugs())}.")
    return axis.option(raw.strip()).slug


def _parse_parts(raw: Any) -> str | None:
    """Return the ``parts`` slug, or None (auto) for a missing value."""
    if raw is None:
        return None
    if not isinstance(raw, str) or raw.strip() not in PARTS_VALUES:
        raise ValueError(f"Rewrite must be one of: {', '.join(PARTS_VALUES)}.")
    return raw.strip()


def parse_note(raw: Any) -> str:
    """Return the direction note as one trimmed line.

    Raises:
        ValueError: When *raw* is not text or is longer than ``NOTE_MAX_CHARS``.
    """
    if raw is None:
        return ""
    if not isinstance(raw, str):
        raise ValueError(f"Direction must be text, got {type(raw).__name__}.")
    note = " ".join(raw.split())
    if len(note) > NOTE_MAX_CHARS:
        raise ValueError(f"Direction is too long ({len(note)} characters); keep it to {NOTE_MAX_CHARS}.")
    return note


def _parse_colors(raw: Any) -> tuple[str, ...]:
    """Return your own colours as uppercase ``#RRGGBB`` codes, from a list or a ``+``-separated string."""
    if raw is None:
        return ()
    if isinstance(raw, str):
        items = [part for part in raw.split("+") if part.strip()]
    elif isinstance(raw, (list, tuple)):
        items = [str(part) for part in raw if str(part).strip()]
    else:
        raise ValueError(f"Colors must be a list of hex codes, got {type(raw).__name__}.")
    colors = tuple(dict.fromkeys(parse_hex(item) for item in items))
    if len(colors) > COLORS_MAX:
        raise ValueError(f"Too many colors ({len(colors)}); pick up to {COLORS_MAX}.")
    return colors


def settings_from_mapping(data: dict[str, Any], *, mode: str, motion_in_image: str = "error") -> EnhanceSettings:
    """Build settings from a mapping; omitted keys keep their defaults.

    Args:
        data: Mapping with any of ``style``, ``mood``, ``theme``, ``shot``, ``angle``, ``palette``, ``colors``, ``details``, ``length``,
            ``camera``, ``pace``, ``motion``, ``sound``, ``note``, ``parts``. ``colors`` lists up to five ``#RRGGBB`` codes and needs
            ``palette`` to be ``custom``.
        mode: ``"image"`` or ``"video"``.
        motion_in_image: ``"error"`` to reject the video-only keys (``camera``, ``pace``, ``motion``, ``sound``, ``parts``) in image mode,
            ``"warn"`` to warn and ignore them.

    Raises:
        ValueError: On unknown keys or values, a video-only key in image mode with ``motion_in_image="error"``, or ``colors`` with a
            palette other than ``custom`` (including the default Keep).
    """
    _check_mode(mode)
    if not isinstance(data, dict):
        raise ValueError(f"Enhancement settings must be a mapping, got {type(data).__name__}.")
    unknown = sorted(set(data) - set(_SETTING_KEYS))
    if unknown:
        raise ValueError(f"Unknown enhancement setting(s): {', '.join(unknown)}. Valid keys: {', '.join(_SETTING_KEYS)}.")
    values: dict[str, Any] = {}
    for key, raw in data.items():
        if key == NOTE_KEY:
            values[key] = parse_note(raw)
            continue
        if key == COLORS_KEY:
            values[key] = _parse_colors(raw)
            continue
        if (key == PARTS_KEY or _AXES_BY_KEY[key].video_only) and mode != "video":
            if motion_in_image == "warn":
                warnings.warn(f"'{key}' only applies to video prompts and is ignored for images.", stacklevel=2)
                continue
            raise ValueError(f"'{key}' only applies to video prompts.")
        values[key] = _parse_parts(raw) if key == PARTS_KEY else parse_axis_value(_AXES_BY_KEY[key], raw)
    if values.get(COLORS_KEY):
        palette = values.get(PALETTE_AXIS.key, KEEP)
        if palette != CUSTOM_PALETTE:
            raise ValueError(f"Colors need palette={CUSTOM_PALETTE} (Custom), not palette={palette}.")
    return EnhanceSettings(**values)


def parse_spec_pairs(spec: str | None) -> dict[str, str]:
    """Split a CLI spec such as ``style=cinematic,details=lighting+camera`` into its ``key=value`` pairs; an empty or ``None`` spec has none.

    Raises:
        ValueError: When a part is not ``key=value``, or the spec sets ``note`` (that is ``--enhance-note``'s: it may contain commas).
    """
    if spec is None or not spec.strip():
        return {}
    data: dict[str, str] = {}
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        key, sep, value = part.partition("=")
        if not sep:
            raise ValueError(f"Invalid enhancement setting '{part}'. Use key=value, e.g. style=cinematic,details=lighting+camera,length=longer.")
        if key.strip() == NOTE_KEY:
            raise ValueError("Set the direction with --enhance-note, not in the --enhance spec.")
        data[key.strip()] = value.strip()
    return data


def parse_enhance_spec(spec: str | None, *, mode: str) -> EnhanceSettings:
    """Parse a CLI spec such as ``style=cinematic,details=lighting+camera,length=longer``.

    An empty or ``None`` spec returns the defaults. The free-text ``note`` is not part of the
    grammar (it may contain commas); the CLIs take it from ``--enhance-note``.
    """
    _check_mode(mode)
    return settings_from_mapping(parse_spec_pairs(spec), mode=mode)


def format_enhance_spec(settings: EnhanceSettings, *, mode: str = "video") -> str:
    """Serialize *settings* to the CLI spec grammar, compactly: only the values that differ from the defaults.

    Video-only values (``camera``, ``pace``, ``motion``, ``sound``, ``parts``) are written for video only and ``note`` never.
    Settings that are all defaults give ``style=keep``, so the result is never empty.
    """
    current, defaults = settings_to_mapping(settings), settings_to_mapping(EnhanceSettings())
    parts = []
    for axis in ENHANCE_AXES:
        if (axis.video_only and mode != "video") or current[axis.key] == defaults[axis.key]:
            continue
        value = current[axis.key]
        parts.append(f"{axis.key}={'+'.join(value) if axis.multi else value}")
    if settings.colors:
        parts.append(f"{COLORS_KEY}={'+'.join(color.removeprefix('#') for color in settings.colors)}")
    if mode == "video" and settings.parts is not None:
        parts.append(f"{PARTS_KEY}={settings.parts}")
    return ",".join(parts) or f"{STYLE_AXIS.key}={KEEP}"


def parse_enhance_entry(value: Any, *, mode: str, where: str) -> EnhanceSettings | None:
    """Parse a prompt-file entry's ``enhance:`` value (``true``, ``false``, or a mapping).

    Raises:
        ValueError: Naming *where* when the value is invalid.
    """
    if value is None or value is False:
        return None
    if value is True:
        return EnhanceSettings()
    if isinstance(value, dict):
        try:
            return settings_from_mapping(value, mode=mode, motion_in_image="warn")
        except ValueError as exc:
            raise ValueError(f"Invalid 'enhance' in {where}: {exc}") from exc
    raise ValueError(f"Invalid 'enhance' in {where}: expected true, false, or a mapping, got {type(value).__name__}.")


def validate_settings(settings: EnhanceSettings, *, mode: str) -> None:
    """Reject unknown slugs. Every combination is a rewrite: with nothing picked it is the general rewrite (see ``detail_rules``)."""
    _check_mode(mode)
    if settings.parts is not None and settings.parts not in PARTS_VALUES:
        raise ValueError(f"Rewrite must be one of: {', '.join(PARTS_VALUES)}.")
    for axis in ENHANCE_AXES:
        value = getattr(settings, axis.key)
        for slug in value if axis.multi else (value,):
            axis.option(slug)


def resolve_enhance_ceiling(config: dict[str, Any], *, family: str | None, mode: str) -> int:
    """Return the max enhanced-prompt word count for a model family (an image family's own ceiling, else the global one)."""
    preset = load_model_metadata()["image_families"].get(family or "", {}) if mode == "image" else {}
    value = preset.get("enhance_max_words")
    if isinstance(value, int) and value > 0:
        return value
    return int(length_config(config)["max_words"])


def length_config(config: dict[str, Any]) -> dict[str, Any]:
    """Return the ``prompt_enhancer.length`` section merged over the built-in defaults."""
    section = ((config.get("prompt_enhancer") or {}).get("length") or {}) if isinstance(config, dict) else {}
    return {
        "percent": {**DEFAULT_LENGTH_CONFIG["percent"], **(section.get("percent") or {})},
        "floor_words": {**DEFAULT_LENGTH_CONFIG["floor_words"], **(section.get("floor_words") or {})},
        "max_words": section.get("max_words", DEFAULT_LENGTH_CONFIG["max_words"]),
    }


def enhance_options(config: dict[str, Any]) -> dict[str, Any]:
    """Return enhancer knobs (temperature, max tokens, idle release, length config) from ``prompt_enhancer`` config."""
    section = (config.get("prompt_enhancer") or {}) if isinstance(config, dict) else {}
    return {
        "temperature": float(section.get("temperature", DEFAULT_TEMPERATURE)),
        "max_new_tokens": int(section.get("max_new_tokens", DEFAULT_MAX_NEW_TOKENS)),
        "idle_release_seconds": float(section.get("idle_release_seconds", DEFAULT_IDLE_RELEASE_SECONDS)),
        "length": length_config(config),
    }


def resolve_item_enhance(*, disabled: bool, override: EnhanceSettings | None, entry: EnhanceSettings | None) -> EnhanceSettings | None:
    """Apply enhancement precedence for one prompt: disabled > job-wide override > entry YAML > off."""
    if disabled:
        return None
    if override is not None:
        return override
    return entry


def entry_enhance(enhance_by_set: dict[str, list[EnhanceSettings | None]] | None, set_name: str, index: int) -> EnhanceSettings | None:
    """Return the YAML ``enhance:`` settings for prompt *index* of *set_name*, if any."""
    entries = (enhance_by_set or {}).get(set_name) or []
    return entries[index] if 0 <= index < len(entries) else None


def entry_scene(scene_by_set: dict[str, list[str | None]] | None, set_name: str, index: int, job_scene: str | None) -> str | None:
    """Return the trimmed ``scene:`` for prompt *index* of *set_name*, else the trimmed *job_scene*, else ``None``; blank texts are skipped."""
    scenes = (scene_by_set or {}).get(set_name) or []
    own = scenes[index] if 0 <= index < len(scenes) else None
    for candidate in (own, job_scene):
        if candidate and candidate.strip():
            return candidate.strip()
    return None


def resolve_parts(settings: EnhanceSettings, *, scene: str | None, extends: bool = False, reference_image: bool = False) -> str:
    """Return ``"action"`` or ``"both"``: which parts of a video prompt one rewrite writes.

    An explicit ``parts`` wins, except that ``"action"`` needs a scene to keep: with a blank *scene* it falls back to
    ``"both"`` (the text is split into scene and action), without error. With ``parts`` unset (auto), an extension of a
    clip that has a scene writes only the action, and so does an image-to-video job with a scene (the scene describes
    the starting image, which the rewrite must not restyle); every other video job writes both.
    """
    has_scene = bool((scene or "").strip())
    wanted = settings.parts if settings.parts is not None else ("action" if extends or reference_image else "both")
    return "action" if wanted == "action" and has_scene else "both"


def only_video_options(settings: EnhanceSettings) -> bool:
    """Return whether *settings* change only video options (camera, pace, motion, sound, Rewrite) and leave every other at its default."""
    current, defaults = settings_to_mapping(settings), settings_to_mapping(EnhanceSettings())
    video_keys = {axis.key for axis in ENHANCE_AXES if axis.video_only} | {PARTS_KEY}
    changed = {key for key in current if current[key] != defaults[key]}
    return bool(changed) and changed <= video_keys


def image_enhance_entries(enhance_by_set: dict[str, list[EnhanceSettings | None]] | None, *, caption: bool = False) -> dict[str, list[EnhanceSettings | None]] | None:
    """Return the prompt-file ``enhance:`` entries of an image run: entries that set only video options are not enhanced, with one warning.

    Such an entry asks for a video rewrite; in an image run its options do nothing, and enhancing it anyway would give a
    general rewrite nobody asked for. ``enhance: true`` (nothing set) still gives the general rewrite.

    Args:
        caption: The run writes JSON captions. Every entry is then enhanced: its prompt becomes a caption either way.
    """
    if not enhance_by_set or caption:
        return enhance_by_set
    dropped = sum(1 for entries in enhance_by_set.values() for entry in entries if entry is not None and only_video_options(entry))
    if not dropped:
        return enhance_by_set
    noun = "entry sets" if dropped == 1 else "entries set"
    warnings.warn(f"{dropped} prompt-file 'enhance:' {noun} only video options (camera, pace, motion, sound or parts); not enhanced in this image run.", stacklevel=2)
    return {name: [None if entry is not None and only_video_options(entry) else entry for entry in entries] for name, entries in enhance_by_set.items()}


def enhancement_requested(*, disabled: bool, override: EnhanceSettings | None, enhance_by_set: dict[str, list[EnhanceSettings | None]] | None) -> bool:
    """Return whether any prompt in the job will be enhanced."""
    if disabled:
        return False
    return override is not None or any(entry is not None for entries in (enhance_by_set or {}).values() for entry in entries)


def with_reference_length(settings: EnhanceSettings, context: EnhanceContext, *, in_words: int, ceiling: int, length_cfg: dict[str, Any] | None = None) -> EnhanceSettings:
    """Return *settings* with Length Shorter when the job has references, Length is at its default and Shorter would cut the text.

    Reference pictures supply the look, so a long text only adds filler. Shorter cuts when its word cap is below the *in_words* of the user's text;
    a short text, whose Shorter band still holds it, keeps the default Length rather than being told to shorten what it can't.
    """
    if context.references > 0 and not context.extends and settings.length == LENGTH_AXIS.default[0] and plan_length(in_words, "shorter", ceiling=ceiling, length_cfg=length_cfg).hi < in_words:
        return replace(settings, length="shorter")
    return settings


def plan_length(in_words: int, length: str, *, ceiling: int, length_cfg: dict[str, Any] | None = None) -> LengthPlan:
    """Turn a Length choice into a word target and range (percent of input, floors, ceiling, clamp-to-same).

    Same keeps the input's length but grows a short prompt to its floor, since the rewrite adds the chosen details.
    A Shorter, Longer or Extra request that cannot apply keeps the input's own length, without the floor.
    """
    LENGTH_AXIS.option(length)
    cfg = length_cfg or DEFAULT_LENGTH_CONFIG
    in_words = max(1, in_words)
    same_target = min(in_words, ceiling)
    clamped = False
    if length == "same":
        target = min(max(in_words, int(cfg["floor_words"].get("same", 1))), ceiling)
    else:
        target = round(in_words * cfg["percent"][length] / 100)
        target = max(target, int(cfg["floor_words"].get(length, 1)))
        target = min(target, ceiling)
        if (length == "shorter" and target >= in_words) or (length in ("longer", "extra") and target <= in_words):
            target, clamped = same_target, True
    span = max(3, round(target * 0.15))
    # The upper bound is what the model is told not to exceed, so it must respect the text-encoder ceiling too.
    return LengthPlan(length=length, target=target, lo=max(1, target - span), hi=min(target + span, max(ceiling, target)), clamped=clamped)


def length_instruction(plan: LengthPlan, label: str = "Length") -> str:
    if plan.length == "shorter" and not plan.clamped:
        return f"{label}: at most {plan.hi} words (aim for {plan.target}). Cut only redundancy and filler, never an element the user named."
    if plan.length == "same" or plan.clamped:
        return f"{label}: {plan.lo}-{plan.hi} words. Do not exceed {plan.hi} words."
    return f"{label}: {plan.lo}-{plan.hi} words."


def word_count(text: str) -> int:
    """Count whitespace-separated tokens that contain a letter or digit (stray punctuation is not a word)."""
    return sum(1 for token in text.split() if any(char.isalnum() for char in token))


def strip_reasoning(text: str) -> str:
    """Return *text* without reasoning: only what follows the last ``</think>``, and no ``<think>`` block, including one that is still open."""
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    return _THINK_RE.sub("", text)


def strip_meta_note(text: str) -> str:
    """Return *text* without a trailing parenthetical note to the user that starts with ``(Note``."""
    return _META_NOTE_RE.sub("", text)


def duration_beats(seconds: float, pace: str = KEEP) -> str:
    """Return how many beats of action fit *seconds* at *pace*: one continuous action, two or three beats, or a short sequence.

    A faster pace fits more action into the same time, slow motion less.
    """
    seconds *= _PACE_BEAT_SCALE.get(pace, 1.0)
    return next((text for limit, text in _DURATION_BEATS if seconds <= limit), "a short sequence of beats")


def clean_output(text: str) -> str:
    """Strip reasoning, special tokens, leading labels, a trailing ``(Note ...)`` and wrapping quotes from model output."""
    text = strip_reasoning(text)
    text = _SPECIAL_TOKEN_RE.sub("", text)
    text = _LABEL_RE.sub("", text.strip())
    return strip_wrapping_quotes(strip_meta_note(text.strip()).strip())


def strip_wrapping_quotes(text: str) -> str:
    """Return *text* without double quotes that wrap all of it as one pair; quotes that also appear inside stay."""
    while len(text) >= 2 and _QUOTE_PAIRS.get(text[0]) == text[-1] and not _has_inner_quote(text):
        text = text[1:-1].strip()
    return text


def _has_inner_quote(text: str) -> bool:
    """Return whether the wrapping quote characters also appear inside, so they are not one pair around everything."""
    inner = text[1:-1]
    return text[0] in inner or text[-1] in inner


def normalize_text(text: str) -> str:
    return " ".join(text.lower().split())


def _echo_key(text: str) -> str:
    """Return the words of *text* in lower case, without punctuation, so a rewrite that only recases or repunctuates is an echo."""
    return " ".join(_WORD_RE.findall(text.casefold()))


def is_echo(output: str, original: str) -> bool:
    """Return whether *output* says *original* again: the same words, case, punctuation and spacing aside (so an output with no words at all is an echo of ``""``)."""
    return _echo_key(output) == _echo_key(original)


def is_unusable(output: str, original: str) -> bool:
    """Return whether *output* is empty, an echo of *original* (case and punctuation aside), or starts with a refusal."""
    if not output.strip():
        return True
    if is_echo(output, original):
        return True
    return bool(_REFUSAL_RE.match(output))


def perception_rule(mode: str, context: EnhanceContext) -> str:
    """Return the rule on which senses the rewrite may describe (sound only for video with audio)."""
    if mode == "video" and context.audio:
        return (
            "Describe only what is seen and heard (visible motion, camera movement and sounds, in time order): "
            "no smells, temperatures felt, thoughts, backstory or narrative commentary. "
            "Keep every sound and every line of quoted speech the user wrote, word for word."
        )
    visible = "Describe only what is visible"
    if mode == "video":
        visible += " (and for video: visible motion and camera movement, in time order)"
    return f"{visible}: no sounds, smells, temperatures felt, thoughts, backstory or narrative commentary."


def speech_rules(text: str, *, audio: bool, spans: tuple[str, ...]) -> list[str]:
    """Return the rule that has the writer write the words someone speaks or sings, in double quotes; none without an audio track or when *text* already has quoted words.

    Args:
        text: What the user's text is called in the rule: ``"idea"`` or ``"prompt"``.
        audio: Whether the clip has an audio track.
        spans: The quoted texts of the user's text (what ``quote_rules`` lists); any of them means the user wrote the words.
    """
    return [f"When the {text} says someone speaks or sings, write the words in double quotes."] if audio and not spans else []


def enforced_quotes(text: str, *, mode: str, context: EnhanceContext) -> tuple[str, ...]:
    """Return the quoted texts of *text* a rewrite must copy exactly; a silent video keeps lettering only, not speech."""
    return lettering_spans(text) if mode == "video" and not context.audio else quoted_texts(text)


def quote_rules(spans: tuple[str, ...]) -> list[str]:
    """Return the rule that lists the quoted texts to copy exactly, or none when there are none."""
    if not spans:
        return []
    listed = ", ".join(f'"{span}"' for span in spans)
    return [f"Text in quotes is lettering or speech: copy it exactly, with its case, punctuation and quote marks: {listed}."]


def reference_token(number: int) -> str:
    """Return the token that stands for reference *number* (counted from 1) in a writer's messages and replies: ``"<Reference 2>"``."""
    return f"<Reference {number}>"


def to_reference_tokens(text: str, *, video: bool) -> str:
    """Return *text* with each reference phrase ("image N", or "<Picture N>" when *video*) written as its ``<Reference N>`` token."""
    pattern = _PICTURE_MENTION_RE if video else _REFERENCE_MENTION_RE
    return pattern.sub(lambda match: reference_token(int(match.group(1))), text)


def from_reference_tokens(text: str, *, video: bool) -> str:
    """Return *text* with each ``<Reference N>`` token (any case, spaces inside the brackets allowed) written as the phrase the model reads: "image N", or "<Picture N>" when *video*.

    A bare "Reference 1" without brackets is plain text and stays.
    """
    return _REFERENCE_TOKEN_RE.sub(lambda match: f"<Picture {match.group(1)}>" if video else f"image {match.group(1)}", text)


def reference_text(text: str, references: int, *, video: bool) -> str:
    """Return *text* as a writer reads it: its reference phrases as tokens when the job has *references*, else unchanged."""
    return to_reference_tokens(text, video=video) if references else text


def reference_restorer(references: int, *, video: bool) -> Callable[[str], str]:
    """Return the function that turns a writer's tokens back into reference phrases: ``from_reference_tokens`` when the job has *references*, else the identity."""
    if not references:
        return lambda text: text
    return lambda text: from_reference_tokens(text, video=video)


def _listed_tokens(numbers: Sequence[int]) -> str:
    """Return the ``<Reference N>`` tokens of *numbers* as a list: ``"<Reference 1>"``, ``"<Reference 1> and <Reference 2>"``, ``"<Reference 1>, <Reference 2> and <Reference 3>"``."""
    tokens = [reference_token(number) for number in numbers]
    return tokens[0] if len(tokens) == 1 else f"{', '.join(tokens[:-1])} and {tokens[-1]}"


def references_rule(count: int, *, video: bool, text: str, seen: bool) -> str:
    """Return the rule for *count* reference pictures: write each one's ``<Reference N>`` token right after a plain noun for it and spend the rest of the reply on what the user's text adds.

    With *seen* the writer can tell which picture each of the user's words means (it gets a note on each picture);
    without, the user's own words carry the tokens and the rule only says where to keep them.

    Args:
        video: Whether the model is a video model (its reply also covers the action, the camera move and the light).
        text: What the user's text is called in the rule: ``"idea"`` or ``"prompt"``.
        seen: Whether the writer sees the pictures.
    """
    numbers = range(1, count + 1)
    listed = _listed_tokens(numbers)
    kind = "video" if video else "image"
    head = (
        f"The {kind} model also receives {count} reference picture{'s' if count > 1 else ''}, {listed}, and takes how the people, animals, things and places in them look from the pictures themselves."
    )
    rest = "the action, the camera move and the light" if video else "the action, the pose, the light, the weather and the composition"
    if not seen:
        return f"{head} Keep each token in your reply right after the noun the {text} gives it. Spend the rest of the reply on what the {text} adds: {rest}."
    example = (
        f'with a picture of a violinist, "he plays on this bridge" becomes "the violinist from {reference_token(1)} plays on the bridge of {reference_token(2)}"'
        if count > 1
        else (
            f'with a picture of a violinist, "he plays on a bridge" becomes "the violinist from {reference_token(1)} plays on a bridge"; '
            f'with a picture of a meadow, "a kite drifts over this meadow" becomes "a kite drifts over the meadow of {reference_token(1)}"'
        )
    )
    return (
        f'{head} Work out which picture each word of the {text} means, such as "he", "the horse" or "this bridge", and write that picture\'s token right after a plain noun for it: '
        f"{example}. "
        f"Each picture supplies only what the {text} uses it for: the violinist from a portrait, not the stage behind him. "
        f"A picture the {text} does not mention supplies what it most plainly shows. "
        f"Spend the rest of the reply on what the {text} adds: {rest}."
    )


def reference_closing(numbers: Sequence[int]) -> str:
    """Return the closing line of a writer's user message that asks for the tokens of the references *numbers*."""
    return f"Write {_listed_tokens(numbers)} in your reply, with the angle brackets."


def reference_retry_messages(messages: list[dict[str, str]], reply: str, missing: Sequence[int], *, video: bool) -> list[dict[str, str]]:
    """Return *messages* extended by the flawed *reply* and a correction that names the *missing* reference tokens; with nothing missing, *messages* unchanged.

    *reply* is written back in tokens (``to_reference_tokens``), the form the writer produced it in.
    """
    if not missing:
        return messages
    place = "right after the noun for that picture" if len(missing) == 1 else "each right after the noun for its picture"
    example = f'"the bridge of {reference_token(1)}"'
    correction = f"That reply does not contain {_listed_tokens(missing)}. Write a new version of it with {_listed_tokens(missing)} {place}, as in {example}."
    return [*messages, {"role": "assistant", "content": to_reference_tokens(reply, video=video)}, {"role": "user", "content": correction}]


def described_references(context: EnhanceContext) -> tuple[int, ...]:
    """Return the 1-based numbers of the references that have a note in *context*, in order."""
    return tuple(number for number in range(1, len(context.notes.references) + 1) if context.notes.has_reference(number))


def missing_references(prompt: str, output: str, count: int, *, video: bool = False, required: tuple[int, ...] = ()) -> tuple[int, ...]:
    """Return the references from 1 to *count* (as "image N", or "<Picture N>" for a video) that *prompt* names or that *required* lists and *output* lacks, in order.

    A phrase of *output* that sits next to the word "token" or "label" does not name its reference.
    """
    pattern = _PICTURE_MENTION_RE if video else _REFERENCE_MENTION_RE
    mechanism = _PICTURE_MECHANISM_RE if video else _IMAGE_MECHANISM_RE

    def named(text: str) -> set[int]:
        return {number for number in map(int, pattern.findall(text)) if 1 <= number <= count}

    return tuple(sorted((named(prompt) | {number for number in required if 1 <= number <= count}) - named(mechanism.sub("", output))))


def drops_reference(prompt: str, output: str, count: int, *, video: bool = False, required: tuple[int, ...] = ()) -> bool:
    """Return whether *output* lacks a reference from 1 to *count* (as "image N", or "<Picture N>" for a video) that *prompt* names or that *required* lists."""
    return bool(missing_references(prompt, output, count, video=video, required=required))


def frame_rule(orientation: str) -> str:
    """Return the rule that fits the composition to a ``portrait``, ``landscape`` or ``square`` shot without naming its shape."""
    return f"Compose for a {orientation} shot; don't mention its shape."


# How a video writer's reply is laid out, which decides how the first-frame rule says what the writer writes.
FORM_PAIR = "pair"
FORM_ACTION = "action"
FORM_PARTS = "parts"
START_PICTURE_RULE = (
    "The new image is an edit of the start picture. Write the finished picture in full: the subjects, the place and the layout that stay, with the {text}'s changes, as one scene with its light. "
    "Where the {text} changes something, write only the {text}'s version."
)
FIRST_FRAME_RULES = {
    FORM_PAIR: "The clip starts at the first frame. In the SCENE, say who and where so it matches the first frame, and the style; the ACTION is what moves and changes from there.",
    FORM_ACTION: "The clip starts at the first frame. Write what moves and changes from it.",
    FORM_PARTS: "The clip starts at the first frame. In the SCENE, say who and where so it matches the first frame, and the style; what moves and changes from there goes in the PARTs.",
}
FIRST_LAST_FRAME_RULES = {
    FORM_PAIR: (
        "The clip starts at the first frame and ends at the last frame. In the SCENE, say who and where so it matches the first frame, and the style; "
        "the ACTION is how it gets from the first frame to the last."
    ),
    FORM_ACTION: "The clip starts at the first frame and ends at the last frame. Write how it gets from the first frame to the last.",
    FORM_PARTS: FIRST_FRAME_RULES[FORM_PARTS],
}
# What the writer is told about a start picture or frames it cannot see.
UNSEEN_START_PICTURE_RULE = "The new image is an edit of the start picture, which you cannot see. Write only what the {text} changes or adds."
UNSEEN_FIRST_FRAME_RULE = "The clip starts at the first frame, which you cannot see. Write what moves and changes from it."
UNSEEN_FIRST_LAST_FRAME_RULE = "The clip starts at the first frame and ends at the last frame, which you cannot see. Write how it gets from the first frame to the last."


def has_pictures(context: EnhanceContext) -> bool:
    """Return whether the job supplies pictures the writer works from: a start image or first frame, a last frame or references (a clip extension continues from its clip rather than from these, so it has none)."""
    return not context.extends and (context.reference_image or context.end_image or context.references > 0)


def frames_seen(context: EnhanceContext) -> bool:
    """Return whether the writer sees the job's start image or first frame."""
    return context.reference_image and context.notes.has_start


def frame_rules(mode: str, context: EnhanceContext, *, text: str, form: str = FORM_PAIR) -> list[str]:
    """Return the one rule for the job's start image (image) or first frame and last frame (video), or none without a start image.

    A writer that sees the picture is told what the picture fixes and what it writes; one that cannot see it is told that and to write only what changes.

    Args:
        text: What the user's text is called in the rule: ``"idea"`` or ``"prompt"``.
        form: How a video's reply is laid out: ``FORM_PAIR`` (SCENE and ACTION), ``FORM_ACTION`` (the action beside a kept scene) or ``FORM_PARTS`` (SCENE, CAMERA and PARTs).
    """
    if not context.reference_image:
        return []
    seen = frames_seen(context)
    if mode != "video":
        return [(START_PICTURE_RULE if seen else UNSEEN_START_PICTURE_RULE).format(text=text)]
    if context.end_image:
        return [FIRST_LAST_FRAME_RULES[form] if seen else UNSEEN_FIRST_LAST_FRAME_RULE]
    return [FIRST_FRAME_RULES[form] if seen else UNSEEN_FIRST_FRAME_RULE]


def context_rules(mode: str, context: EnhanceContext, *, pace: str = KEEP, text: str = "prompt", form: str = FORM_PAIR) -> list[str]:
    """Return the rules for the start image or frames, references, frame shape and clip length (how much action fits depends on *pace*).

    Args:
        text: What the user's text is called in the rules: ``"idea"`` or ``"prompt"``.
        form: How a video's reply is laid out (see ``frame_rules``).
    """
    rules = frame_rules(mode, context, text=text, form=form)
    if context.references:
        rules.append(references_rule(context.references, video=mode == "video", text=text, seen=bool(described_references(context))))
    if context.orientation is not None:
        rules.append(frame_rule(context.orientation))
    if mode == "video" and context.seconds is not None:
        beats = duration_beats(context.seconds, pace)
        rules.append(f"Duration: about {max(1, round(context.seconds))} seconds; fit the action to it: {beats}.")
    return rules


def action_rules(settings: EnhanceSettings, context: EnhanceContext, *, for_pair: bool = False) -> list[str]:
    """Return the camera, pace, motion and sound rules of a video rewrite; sound only when the job has an audio track.

    They open with their own names ("Camera: ...", "Motion: describe ..."), or with "For the ACTION" in a scene-and-action rewrite.
    """
    motion_lead, sound_lead = ("For the ACTION", "For the ACTION") if for_pair else ("Motion", "Sound")
    camera_lead, pace_lead = ("For the ACTION, camera", "For the ACTION, pace") if for_pair else ("Camera", "Pace")
    rules = []
    if settings.camera != KEEP:
        rules.append(f"{camera_lead}: {CAMERA_AXIS.option(settings.camera).instruction}")
    if settings.pace != KEEP:
        rules.append(f"{pace_lead}: {PACE_AXIS.option(settings.pace).instruction}")
    if settings.motion:
        rules.append(f"{motion_lead}: describe {', '.join(MOTION_AXIS.option(slug).instruction for slug in settings.motion)}.")
    if context.audio and settings.sound:
        sounds = "; ".join(SOUND_AXIS.option(slug).instruction for slug in settings.sound)
        rules.append(f"{sound_lead}: describe {sounds}. Put spoken lines in double quotes; only people already in the scene speak.")
    return rules


def theme_rules(settings: EnhanceSettings, *, lead: str = "") -> list[str]:
    """Return the Theme rule, or none when the theme is kept; *lead* ("For the SCENE: ") prefixes it."""
    if settings.theme == KEEP:
        return []
    return [f"{lead}{THEME_AXIS.option(settings.theme).instruction}"]


def detail_rules(settings: EnhanceSettings, *, shorter: bool, lead: str = "") -> list[str]:
    """Return the Focus on rule: where to add detail (or what to keep while cutting), or a general rewrite when nothing is picked.

    Args:
        shorter: The rewrite cuts (Length Shorter, not clamped): picked aspects are kept, and nothing picked adds no rule.
        lead: Prefixes the rule ("For the SCENE: "); without it the rule starts with a capital.
    """
    if settings.details:
        aspects = ", ".join(DETAILS_AXIS.option(slug).instruction for slug in settings.details)
        text = f"keep these aspects while cutting: {aspects}." if shorter else f"add detail on: {aspects}."
    elif shorter:
        return []
    else:
        text = "add concrete visual detail where the prompt is thin: the subject, the setting and the light."
    return [f"{lead}{text}" if lead else text[0].upper() + text[1:]]


def framing_rules(settings: EnhanceSettings, *, lead: str = "") -> list[str]:
    """Return the Shot and Angle rule, or none when both are kept; *lead* ("For the SCENE: ") prefixes it.

    Models follow a camera angle far more often when it opens the prompt and the scene agrees with it, so the rule asks for both.
    """
    chosen = [axis.option(getattr(settings, axis.key)) for axis in (SHOT_AXIS, ANGLE_AXIS) if getattr(settings, axis.key) != KEEP]
    if not chosen:
        return []
    return [
        f"{lead}Framing: {'; '.join(option.instruction for option in chosen)}. Open the rewrite with this framing and say where the camera is and which way it looks "
        "(the camera's view, not where the subject looks), then describe what that view shows behind and around the subject in the prompt's own setting. "
        f'Write it as a view ("{framing_view(settings)} of ..."), never with a camera or photographer in the scene. Still name the style.'
    ]


def framing_view(settings: EnhanceSettings) -> str:
    """Return how the rewrite opens ("A low-angle view", "A close-up"), so an example never names another framing.

    It is the chosen angle's own phrase, or the shot's when the angle is kept: each instruction starts with it, before the colon.
    """
    axis = ANGLE_AXIS if settings.angle != KEEP else SHOT_AXIS
    lead = axis.option(getattr(settings, axis.key)).instruction.split(":", 1)[0]
    return lead[0].upper() + lead[1:]


def palette_colors(settings: EnhanceSettings) -> tuple[str, ...]:
    """Return the ``#RRGGBB`` colours the rewrite uses: your own colours for Custom, else the Palette option's swatches."""
    return settings.colors if settings.palette == CUSTOM_PALETTE else PALETTE_AXIS.option(settings.palette).swatches


def palette_rules(settings: EnhanceSettings, *, lead: str = "") -> list[str]:
    """Return the Palette rule naming the colours to use, or none without a palette; *lead* ("For the SCENE: ") prefixes it.

    Image models follow colour names far better than hex codes, so your own colours are sent as the nearest plain names.
    """
    if settings.palette == CUSTOM_PALETTE and settings.colors:
        names = list(dict.fromkeys(color_name(color) for color in settings.colors))
        listed = names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"
    elif settings.palette not in (KEEP, CUSTOM_PALETTE):
        listed = PALETTE_AXIS.option(settings.palette).instruction
    else:
        return []
    return [
        f"{lead}Colors: use this palette: {listed}. Color the things already in the prompt and their surroundings (surfaces, walls, clothing) with it, "
        "naming each color where it appears; never add objects, clothing or accessories to show a color. "
        "It replaces colors the style, mood or theme suggest, but keep every color the prompt names."
    ]


def direction_rules(settings: EnhanceSettings, *, both_parts: bool = False) -> list[str]:
    """Return the rule that carries the user's free-text direction, or none when there is no direction."""
    return note_rules(settings.note, both_parts=both_parts)


def note_rules(note: str, *, both_parts: bool = False) -> list[str]:
    """Return the rule that carries the free-text direction *note*, or none when it is empty."""
    if not note:
        return []
    return [f"Direction from the user (follow it{' in both parts' if both_parts else ''}): {note}"]


def notes_block(context: EnhanceContext, *, mode: str) -> str:
    """Return the notes of a writer's user message, or ``""`` without notes.

    The lines are ``The start picture shows: ...`` (image mode) or, for a video, ``The clip so far ends on: ...`` (a clip extension),
    ``The first frame shows: ...`` and ``The last frame shows: ...``, then ``Which picture is which:`` with one ``<Reference N>: ...`` line per described reference.
    """
    video = mode == "video"
    notes = context.notes
    lines = [("The clip so far ends on", notes.clip_end)] if video else []
    lines.append((f"The {'first frame' if video else 'start picture'} shows", notes.start))
    if video:
        lines.append(("The last frame shows", notes.end))
    shown = [f"{label}: {' '.join(note.split())}" for label, note in lines if note.strip()]
    references = [f"{reference_token(number)}: {' '.join(note.split())}" for number, note in enumerate(notes.references, start=1) if note.strip()]
    if references:
        shown.extend(("Which picture is which:", *references))
    return "\n".join(shown)


def with_notes(user: str, context: EnhanceContext, *, mode: str) -> str:
    """Return the user message of a writer: *user* (its reference phrases as tokens) behind the notes on the job's images, or *user* itself when there are no notes.

    When references are described, a closing line after *user* asks for their tokens.
    """
    user = reference_text(user, context.references, video=mode == "video")
    block = notes_block(context, mode=mode)
    if not block:
        return user
    numbers = described_references(context)
    closing = f"\n\n{reference_closing(numbers)}" if numbers else ""
    return f"{block}\n\n{user}{closing}"


def notes_text(context: EnhanceContext) -> str:
    """Return every note of *context* joined by new lines (what the writers may quote from), or ``""`` without notes."""
    notes = context.notes
    return "\n".join(note for note in (notes.clip_end, notes.start, notes.end, *notes.references) if note.strip())


def system_message(intro: str, rules: list[str], closing: str) -> str:
    """Return a rewrite's system message: *intro*, the *rules* as a bulleted list, then *closing* (the output format)."""
    return f"{intro}\nRules:\n" + "\n".join(f"- {rule}" for rule in rules) + f"\n{closing}"


def build_messages(prompt: str, settings: EnhanceSettings, *, mode: str, plan: LengthPlan, context: EnhanceContext | None = None) -> list[dict[str, str]]:
    """Build the system + user chat messages for one enhancement.

    A job with pictures reads them as the new image's (or clip's) starting point, so it gets no add-detail rule unless Focus on picks one,
    and no rule to change the input.
    """
    _check_mode(mode)
    context = context or EnhanceContext()
    kind = "text-to-video" if mode == "video" else "text-to-image"
    pictures = has_pictures(context)
    quotes = enforced_quotes(prompt, mode=mode, context=context)
    rules = [
        prompt_rule("the new image" if pictures and mode == "image" else "the clip" if mode == "video" else "the image"),
        *(PICTURE_PRESERVATION_RULES if pictures else PRESERVATION_RULES),
        *quote_rules(quotes),
        *speech_rules("prompt", audio=mode == "video" and context.audio, spans=quotes),
        perception_rule(mode, context),
        *context_rules(mode, context, pace=settings.pace, text="prompt"),
    ]
    rules.append(STYLE_AXIS.option(settings.style).instruction)
    rules.append(MOOD_AXIS.option(settings.mood).instruction)
    rules.extend(theme_rules(settings))
    rules.extend(framing_rules(settings))
    rules.extend(palette_rules(settings))
    rules.extend(picture_detail_rules(settings, context, shorter=plan.length == "shorter" and not plan.clamped))
    if mode == "video":
        rules.extend(action_rules(settings, context))
    rules.extend(direction_rules(settings))
    rules.append(length_instruction(plan))
    if (plan.length == "same" or plan.clamped) and not pictures:
        rules.append("Apply the options above; don't return the input unchanged.")
    system = system_message(f"You rewrite prompts for a {kind} model.", rules, "Output only the rewritten prompt as plain prose: no preamble, no headings, no quotes around it.")
    return [{"role": "system", "content": system}, {"role": "user", "content": with_notes(labelled_prompt(prompt), context, mode=mode)}]


def picture_detail_rules(settings: EnhanceSettings, context: EnhanceContext, *, shorter: bool, lead: str = "") -> list[str]:
    """Return the Focus on rule like ``detail_rules``, but with no general add-detail rule when the job has pictures: they supply the subject and the setting."""
    if has_pictures(context) and not settings.details:
        return []
    return detail_rules(settings, shorter=shorter, lead=lead)


def prompt_rule(subject: str) -> str:
    """Return the rule that the labelled Prompt is text to rewrite as a description of *subject*, never a request to follow."""
    return f"The user gives a Prompt. Rewrite it as a description of {subject}; never answer it or carry it out as a request."


def labelled_prompt(prompt: str) -> str:
    """Return the user message of a rewrite: *prompt* after a ``Prompt:`` label, so it reads as text to rewrite."""
    return f"Prompt: {prompt}"


def enhance_prompt(
    enhancer: PromptEnhancer,
    prompt: str,
    settings: EnhanceSettings,
    *,
    mode: str,
    seed: int,
    ceiling: int,
    context: EnhanceContext | None = None,
    length_cfg: dict[str, Any] | None = None,
    temperature: float = DEFAULT_TEMPERATURE,
    max_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    on_text: Callable[[str], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> EnhanceResult:
    """Rewrite *prompt* with *enhancer*: generate, clean, and retry once if unusable, a quoted text was changed or a referenced "image N" was dropped.

    Expand ``{a|b}`` choices before calling: the model rewrites one concrete prompt. When no attempt keeps every quoted
    text and every "image N" the prompt names, the last usable one is returned with ``QUOTES_CHANGED_WARNING`` or
    ``REFERENCES_DROPPED_WARNING`` (also issued as a warning).

    Args:
        context: Job facts (audio track, clip length, frame shape, start image, references).
        on_text: Receives the full in-progress text at most every
            ``TEXT_UPDATE_INTERVAL_SECONDS``, then the final text; a retry starts over from an empty string.
        cancelled: Polled per token; when it returns True generation stops and ``RuntimeError`` is raised.

    Raises:
        ValueError: For invalid settings or an empty prompt.
        RuntimeError: When cancelled, or when both attempts are unusable.
    """
    if not prompt.strip():
        raise ValueError("Enter a prompt to enhance.")
    context = context or EnhanceContext()
    settings = with_reference_length(settings, context, in_words=word_count(prompt), ceiling=ceiling, length_cfg=length_cfg)
    validate_settings(settings, mode=mode)
    plan = plan_length(word_count(prompt), settings.length, ceiling=ceiling, length_cfg=length_cfg)
    messages = build_messages(prompt, settings, mode=mode, plan=plan, context=context)
    spans = enforced_quotes(prompt, mode=mode, context=context)
    output, problem = run_rewrite(
        enhancer,
        messages,
        source=prompt,
        spans=spans,
        references=context.references,
        required=described_references(context),
        video=mode == "video",
        seed=seed,
        max_tokens=max_tokens,
        temperature=temperature,
        on_text=on_text,
        cancelled=cancelled,
    )
    if problem is not None:
        warnings.warn(problem, stacklevel=2)
    return _final(EnhanceResult(prompt=output, clamped=plan.clamped, warning=problem), on_text)


def run_rewrite(
    enhancer: PromptEnhancer,
    messages: list[dict[str, str]],
    *,
    source: str,
    spans: tuple[str, ...],
    references: int,
    video: bool,
    seed: int,
    max_tokens: int,
    temperature: float,
    on_text: Callable[[str], None] | None,
    cancelled: Callable[[], bool] | None,
    failure: str = NO_USABLE_MESSAGE,
    required: tuple[int, ...] = (),
) -> tuple[str, str | None]:
    """Generate up to two cleaned attempts (seeds *seed* and *seed* + 1) and return the best one with its problem.

    An attempt is unusable when it is empty, an echo of *source* or a refusal. A usable attempt is flawed when it
    changed a quoted text of *spans* (``QUOTES_CHANGED_WARNING``) or dropped an "image N" that *source* names or that
    *required* lists (``REFERENCES_DROPPED_WARNING``). The first clean attempt is returned with no problem; otherwise the last flawed
    attempt is returned with its warning text. Nothing is warned or reported as final text here; the caller does that.

    Args:
        source: The text an attempt must not echo and whose "image N" references it must keep.
        references: Number of reference images ("image N" can name 1 to *references*).
        required: The reference numbers (1 to *references*) the output must name even when *source* does not (the described ones).
        video: Whether the output is for a video (picture references are judged as ``<Picture N>``).
        failure: Message of the ``RuntimeError`` raised when no attempt is usable.

    Returns:
        The text and its problem (``None`` when clean).

    Raises:
        RuntimeError: When cancelled, or with *failure* when both attempts are unusable.
    """
    flawed: tuple[str, str] | None = None
    current = messages
    for attempt in range(2):
        raw = generate_raw(
            enhancer, current, seed=seed + attempt, max_tokens=max_tokens, temperature=temperature, on_text=on_text, cancelled=cancelled, restore=reference_restorer(references, video=video)
        )
        output = clean_output(raw)
        if is_unusable(output, source):
            continue
        missing = missing_references(source, output, references, video=video, required=required)
        if missing_quotes(spans, output):
            problem = QUOTES_CHANGED_WARNING
        elif missing:
            problem = REFERENCES_DROPPED_WARNING
            current = reference_retry_messages(messages, output, missing, video=video)
        else:
            return output, None
        flawed = (output, problem)
    if flawed is None:
        raise RuntimeError(failure)
    return flawed


def _final(result: EnhanceResult, on_text: Callable[[str], None] | None) -> EnhanceResult:
    """Report *result*'s prompt as the final text and return it."""
    if on_text is not None:
        on_text(result.prompt)
    return result


def generate_raw(
    enhancer: PromptEnhancer,
    messages: list[dict[str, str]],
    *,
    seed: int,
    max_tokens: int,
    temperature: float,
    on_text: Callable[[str], None] | None,
    cancelled: Callable[[], bool] | None,
    clean: Callable[[str], str] = clean_output,
    restore: Callable[[str], str] | None = None,
) -> str:
    """Stream one generation, reporting throttled text cleaned by *clean* to *on_text*, and return the raw text.

    *restore* (``reference_restorer``) turns the writer's reference tokens back into reference phrases, in what is reported and in the text returned.

    Raises:
        RuntimeError: When *cancelled* returns True.
    """
    raw = ""
    last_update = float("-inf")
    if on_text is not None:
        on_text("")
    for delta in enhancer.generate(messages, seed=seed, max_tokens=max_tokens, temperature=temperature, cancelled=cancelled):
        raw += delta
        now = time.monotonic()
        if on_text is not None and now - last_update >= TEXT_UPDATE_INTERVAL_SECONDS:
            last_update = now
            on_text(clean(restore(raw) if restore else raw))
    if cancelled is not None and cancelled():
        raise RuntimeError("Prompt enhancement was cancelled.")
    return restore(raw) if restore else raw
