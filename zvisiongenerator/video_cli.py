"""Video CLI — entry point for ziv-video command."""

from __future__ import annotations

import argparse
import contextlib
import logging
import math
import os
import sys
import warnings
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from zvisiongenerator.backends import accelerator_memory_budget_or_none, get_video_backend, supports_video_audio, supports_video_extend
from zvisiongenerator.core.video_family import ANY_FRAMES, UNDESCRIBED_UPSCALE_STEPS, settle_video_steps
from zvisiongenerator.core.video_types import AudioTrack
from zvisiongenerator.preflight import run_preflight
from zvisiongenerator.utils.model_metadata import alias_map
from zvisiongenerator.utils.alignment import aligned_video_dims
from zvisiongenerator.utils.app_log import setup_logging
from zvisiongenerator.utils.audio_track import continue_track, require_readable_track
from zvisiongenerator.utils.config import load_config, resolve_video_defaults, select_ratio_size_defaults, validate_video_size_choice, video_family, video_load_options
from zvisiongenerator.utils.ffmpeg import ensure_ffmpeg
from zvisiongenerator.utils.interactive import SkipSignal, stdin_is_interactive
from zvisiongenerator.utils.lora import parse_lora_arg, resolve_lora_references
from zvisiongenerator.utils.references import check_reference_files, parse_reference_paths
from zvisiongenerator.utils.memory_rows import judge_rows, low_memory_key, low_memory_rows
from zvisiongenerator.utils.memory_verdict import MemoryJob, MemoryVerdict, MemoryWeights, judge
from zvisiongenerator.utils.memory_wording import judged_heading, memory_rows_line, memory_warning
from zvisiongenerator.utils.memory_grade import TOO_LARGE
from zvisiongenerator.utils.auto_chain import (
    END_IMAGE,
    LOW_MEMORY,
    NO_ESTIMATE,
    NO_PART_FITS,
    REFUSED,
    AutoChainDecision,
    auto_chain,
    decide_auto_chain,
)
from zvisiongenerator.utils.video_memory_job import args_memory_job, video_weights
from zvisiongenerator.utils.model_memory import MemoryBudget
from zvisiongenerator.downloads import describe_refusal
from zvisiongenerator.downloads.plans import video_model_downloaded, video_plan
from zvisiongenerator.licence_cli import print_licence_notice
from zvisiongenerator.utils.paths import canonical_model_name, resolve_lora_path, resolve_model_path
from zvisiongenerator.utils.prompt_compose import is_original_prompt
from zvisiongenerator.utils.prompts import inspect_prompts_file
from zvisiongenerator.utils.video_cut import applied_extend_cut, extend_cut_point, moved_track_end
from zvisiongenerator.utils.video_extend import DEFAULT_EXTEND_SECONDS, EXTEND_FRAME_STEP, apply_extend_args, extend_step, load_extend_source, require_extend_family, resolve_extend_frames
from zvisiongenerator.utils.video_parts import clean_part_lines, is_new_chain
from zvisiongenerator.utils.video_support import unsupported_video_request
from zvisiongenerator.utils.video_model_detect import detect_video_model
from zvisiongenerator.video_runner import run_video_batch
from zvisiongenerator.enhance_cli import add_enhance_arguments, add_idea_argument, parse_enhance_args, parse_idea_args
from zvisiongenerator.workflows import build_video_workflow

if TYPE_CHECKING:
    from zvisiongenerator.core.video_types import ExtendSource

logger = logging.getLogger(__name__)

_DEFAULT_PROMPTS_FILE = "prompts.yaml"
# Options that choose a size or a frame count; an extension keeps the source's size and takes its own length.
_EXTEND_REFUSED_OPTIONS = (
    ("image_path", "--image", "an extension continues the source video, not an image"),
    ("end_image_path", "--end-image", "an extension continues the source video, not an image"),
    ("ratio", "--ratio", "an extension keeps the source video's size"),
    ("size", "--size", "an extension keeps the source video's size"),
    ("width", "--width", "an extension keeps the source video's size"),
    ("height", "--height", "an extension keeps the source video's size"),
    ("frames", "--frames", "use --extend-seconds or --extend-frames for the length of an extension"),
)


def _build_video_parser(*, prog: str = "ziv-video") -> argparse.ArgumentParser:
    """Build the argument parser for ziv-video."""
    parser = argparse.ArgumentParser(
        prog=prog,
        description="Z-Vision Video Generator — text-to-video and image-to-video.",
        epilog=f"Example usage: {prog} -m models/ltx-mlx --ratio 16:9 --size m --prompt 'a sunset'",
    )
    parser.add_argument("-m", "--model", type=str, default=None, help="Model alias, local path, or supported/configured HuggingFace repo ID. With --extend, defaults to the source video's model.")
    parser.add_argument("-p", "--prompts-file", type=str, default=None, help=f"Path to YAML prompts file (default: {_DEFAULT_PROMPTS_FILE}).")
    parser.add_argument("-r", "--runs", type=int, default=1, help="Number of batch runs.")
    parser.add_argument("--prompt", type=str, default=None, help="Inline prompt: what happens (overrides --prompts-file). May be empty when --scene or --extend is given.")
    add_idea_argument(parser, mode="video")
    parser.add_argument(
        "--scene",
        type=str,
        default=None,
        help="Scene: who and where, look, style, camera. Sent before the prompt. Alone it makes a scene-only run; with --prompts-file it fills entries without their own 'scene:'. With --extend, defaults to the source video's scene.",
    )
    parser.add_argument(
        "--extend",
        dest="extend_path",
        type=str,
        default=None,
        metavar="SRC",
        help="Continue the video SRC: generate what happens next and append it, writing a new file. The prompt may be empty.",
    )
    parser.add_argument(
        "--extend-from",
        type=float,
        default=None,
        metavar="SECONDS",
        help="Continue --extend from this point in the video instead of its end: the frame at that time is kept and what follows it is dropped. Needs at least 25 frames before the point. The source file is not changed.",
    )
    extend_length = parser.add_mutually_exclusive_group()
    extend_length.add_argument(
        "--extend-seconds",
        type=float,
        default=None,
        metavar="S",
        help=f"Length to add with --extend in seconds, converted at the source's frame rate (default: {DEFAULT_EXTEND_SECONDS:g}).",
    )
    extend_length.add_argument(
        "--extend-frames",
        type=int,
        default=None,
        metavar="N",
        help=f"Frames to add with --extend, rounded to a multiple of the model's extension step ({EXTEND_FRAME_STEP} for LTX, 17 for MiniMax H3; at least one step).",
    )
    parser.add_argument(
        "--auto-chain",
        action="store_true",
        default=False,
        help="When the video is too large for memory in one go, or longer than --longest-part, make it in parts, each continuing the last; the parts are private to the run, and when it ends "
        "the newest finished part is saved as the one video. "
        "The same plan as the Web UI's Auto chain: a new clip's first part is the longest that is not Too large, the rest are the fewest Extends that are not (a clip whose shortest part is still Too large is made in one go). "
        "Parts are planned at your --low-memory setting; with it off, the run says when --low-memory would make it fit. Not with --end-image (the video is then made in one go). With --upscale every part is upscaled.",
    )
    parser.add_argument(
        "--longest-part",
        type=float,
        default=None,
        metavar="S",
        help="With --auto-chain: the most new footage one part makes, in seconds, rounded up to whole Extend steps. A video longer than that is made in parts even when it fits in memory in one go. "
        "Memory can still make parts shorter. Not set: only memory limits a part.",
    )
    parser.add_argument(
        "--next-part",
        action="append",
        dest="next_parts",
        default=None,
        metavar="TEXT",
        help="With --auto-chain: the action of one part after the first; --prompt is part 1. The first --next-part is part 2, the next part 3, and so on; "
        '"" keeps a place, which gets the scene only (with no --scene, it continues from the last frames), and extra ones join the last part. Used only when the video is made in parts; not with --idea or a prompts file.',
    )
    parser.add_argument("--image", dest="image_path", type=str, default=None, help="First frame for image-to-video.")
    parser.add_argument("--end-image", dest="end_image_path", type=str, default=None, help="Last frame: the clip runs from --image to it. Needs --image.")
    parser.add_argument(
        "--reference",
        dest="reference_paths",
        type=parse_reference_paths,
        default=[],
        metavar="PATH[,PATH...]",
        help="Comma-separated reference images (up to 9 on MiniMax H3). Name them in your prompt as <Picture 1>, <Picture 2> and so on. Works with --image and --extend.",
    )
    parser.add_argument("--ratio", type=str, default=None, help="Aspect ratio for generated video (e.g. 16:9, 9:16, 1:1).")
    parser.add_argument("-s", "--size", type=str, default=None, help="Resolution scale (e.g. s, m, l). Default from config.")
    parser.add_argument("-W", "--width", type=int, default=None, help="Override video width. LTX: must be divisible by 32.")
    parser.add_argument("-H", "--height", type=int, default=None, help="Override video height. LTX: must be divisible by 32.")
    parser.add_argument(
        "--frames", type=int, default=None, help="Number of frames. LTX: must follow 8k+1 pattern (9,17,...,97,121). MiniMax H3: 17k+5 (22,39,...,124); another count moves up to the next."
    )
    parser.add_argument("--steps", type=int, default=None, help="Inference steps.")
    parser.add_argument("--seed", type=int, default=None, help="Random seed (omit for random).")
    parser.add_argument("-o", "--output", type=str, default=".", help="Output directory.")
    parser.add_argument("--format", type=str, default="mp4", choices=["mp4"], help="Output format.")
    parser.add_argument("--low-memory", action=argparse.BooleanOptionalAction, default=True, help="Low-memory mode for LTX (default: enabled).")
    parser.add_argument("--lora", type=str, default=None, help="Comma-separated LoRAs with optional weights: name1:0.8,name2:0.5. Bare names resolve from ~/.ziv/loras/.")
    parser.add_argument("--upscale", type=int, default=None, help="Upscale factor (only 2 accepted).")
    parser.add_argument(
        "--review",
        action="store_true",
        default=False,
        help="Pause once after each clip, extension or part, before its upscale when --upscale is given: press y to keep it, e to keep it and edit the next part's text (a video made in parts, except after its last part), r to make it again with a new seed, n to end the video and keep its earlier parts (a single clip or the first part is discarded instead) or q to quit. Needs a terminal.",
    )
    parser.add_argument("--audio", action=argparse.BooleanOptionalAction, default=True, help="Include audio in output (default: enabled).")
    parser.add_argument(
        "--audio-file",
        dest="audio_file",
        type=str,
        default=None,
        metavar="PATH",
        help="An audio file (or a video file, whose first audio stream is used) the clip follows; its sound is exactly this track. Overrides --no-audio. The clip keeps its length; the sound after the track ends is silence. Works with --image and --extend.",
    )
    parser.add_argument(
        "--audio-start",
        dest="audio_start",
        type=float,
        default=None,
        metavar="SECONDS",
        help="Seconds into --audio-file where the clip's sound starts. Needs --audio-file. Default: 0, or with --extend and the same file the source followed, where the source's sound ended.",
    )
    add_enhance_arguments(parser, mode="video")
    return parser


def _resolve_upscale_steps(args: argparse.Namespace, config: dict[str, Any], model_family: str, *, steps_explicitly_set: bool) -> None:
    """Apply video upscale step defaults and the model family's step rules to parsed args."""
    family = video_family(config, model_family)
    settled = settle_video_steps(
        args.steps if steps_explicitly_set or not args.upscale else None,
        upscale=bool(args.upscale),
        family=family,
        default_upscale_steps=family.default_upscale_steps if family is not None else UNDESCRIBED_UPSCALE_STEPS,
    )
    if settled.note:
        warnings.warn(settled.note, stacklevel=2)
    args.steps = settled.steps
    args.upscale_steps = settled.upscale_steps


def _check_extend_options(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Refuse extend options that cannot be used as given: no capability, options that choose a size, a bad length, a length or point without ``--extend``."""
    if args.extend_path is None:
        for value, flag in ((args.extend_seconds, "--extend-seconds"), (args.extend_frames, "--extend-frames"), (args.extend_from, "--extend-from")):
            if value is not None:
                parser.error(f"{flag} requires --extend")
        return
    if not args.extend_path.strip():
        parser.error("--extend needs a video path")
    if not supports_video_extend():
        parser.error("--extend is not available on this platform.")
    for attribute, flag, reason in _EXTEND_REFUSED_OPTIONS:
        if getattr(args, attribute) is not None:
            parser.error(f"{flag} cannot be used with --extend: {reason}")
    if args.extend_frames is not None and args.extend_frames < EXTEND_FRAME_STEP:
        parser.error(f"--extend-frames must be at least {EXTEND_FRAME_STEP}")
    if args.extend_seconds is not None and (not math.isfinite(args.extend_seconds) or args.extend_seconds <= 0):
        parser.error("--extend-seconds must be a finite number greater than 0")


def _load_extend_source(parser: argparse.ArgumentParser, path: str) -> ExtendSource:
    """Return the checked source clip, or exit with every problem found before any model loads."""
    ensure_ffmpeg()
    try:
        return load_extend_source(path)
    except (FileNotFoundError, ValueError) as e:
        parser.error(str(e))


def _model_available_locally(model: str, config: dict[str, Any], *, references: bool) -> bool:
    """Return whether the model's downloads on this platform are on disk: its own plan, or with *references*, the plan of a job with reference images."""
    aliases = alias_map(config)
    name = canonical_model_name(model, aliases=aliases, platform_key=sys.platform)
    try:
        resolved = resolve_model_path(name, aliases=aliases, platform_key=sys.platform)
        family = detect_video_model(resolved).family
        if family == "unknown":
            return False
        plans = (False, True) if references else (False,)
        return any(video_model_downloaded(resolved, family=family, config=config, model_name=name, platform_key=sys.platform, references=plan) for plan in plans)
    except ValueError:
        return False


def _extend_model(model: str | None, source: ExtendSource, config: dict[str, Any], *, references: bool) -> str:
    """Return the model for an extension: the one given, else the source's when available locally, else the configured default.

    The source's model counts as available when its own files are on disk or, with *references*, when its reference files are; a download still missing is fetched when the job runs.

    Raises:
        ValueError: If no model is given and neither the source nor the config names one.
    """
    if model is not None:
        return model
    if source.model and _model_available_locally(source.model, config, references=references):
        return source.model
    if source.model:
        warnings.warn(f"The model this video was made with ({source.model}) is not available locally; using the configured default model.", stacklevel=2)
    default = ((config.get("ui") or {}).get("default_models") or {}).get("video")
    if not default:
        raise ValueError("--model is required: the source video records no model available locally and no default video model is configured.")
    return default


def _extend_lora(lora: str | None, source: ExtendSource) -> str | None:
    """Return the ``--lora`` value for an extension: the one given, else the source's LoRAs that still exist (others are dropped with a warning)."""
    if lora is not None or not source.lora:
        return lora
    try:
        recorded = parse_lora_arg(source.lora)
    except ValueError:
        warnings.warn(f"The LoRAs recorded in the source video could not be read ({source.lora}); using none.", stacklevel=2)
        return None
    kept: list[str] = []
    for name, weight in recorded:
        if os.path.exists(resolve_lora_path(name)):
            kept.append(f"{name}:{weight:g}")
        else:
            warnings.warn(f"The LoRA {name} used by the source video was not found; skipping it.", stacklevel=2)
    return ",".join(kept) or None


def _extend_prompt(prompt: str | None, source: ExtendSource) -> str | None:
    """Return the inline prompt for an extension: the one given, else a legacy source's recorded prompt, else ``None`` (an empty prompt).

    A source with a recorded scene or no recorded prompt continues from its scene alone. A legacy source has only its
    prompt, so omitting ``--prompt`` keeps it; the run then strips quoted sentences and continues naturally.
    """
    if prompt is None and source.legacy:
        return source.prompt
    return prompt


def _warn_if_still_original_prompt(prompt: str | None, source: ExtendSource) -> None:
    """Warn when the prompt for a source without a recorded scene is still that source's own prompt (it would repeat its action)."""
    if source.legacy and prompt is not None and source.prompt is not None and is_original_prompt(prompt, source.prompt):
        warnings.warn("Still the original prompt. Change it to what happens next.", stacklevel=2)


def _fit_frames(args: argparse.Namespace) -> int:
    """Return the frames the memory estimate covers: the clip, or an extension's window (``num_frames`` holds either)."""
    return args.num_frames


def _clip_job(args: argparse.Namespace) -> tuple[MemoryJob, MemoryWeights] | None:
    """Return the run's clip as a memory job with the weights it is judged on, or ``None`` when the family has no estimate or the model's weights cannot be sized."""
    family = getattr(args, "model_family", "ltx")
    weights = video_weights(family, args.model_name, args.model)
    return None if weights is None else (args_memory_job(args, family), weights)


def _print_estimated_time(args: argparse.Namespace, verdict: MemoryVerdict) -> None:
    """Print the estimated time of an H3 run, when the verdict carries one."""
    seconds = verdict.expected_seconds
    if seconds is None:
        return
    print(f"MiniMax H3 at {args.width}x{args.height}, {_fit_frames(args)} frames: estimated {max(1, round(seconds / 60))} min (excludes the one-time weight preparation).")


def _memory_heading(args: argparse.Namespace, *, extending: bool) -> str:
    """Return what the memory warning judged: the clip or the extension window, its length and size, and the choices that change its placement."""
    ltx = getattr(args, "model_family", "ltx") == "ltx"
    return judged_heading(
        "extension" if extending else "clip",
        width=args.width,
        height=args.height,
        seconds=_fit_frames(args) / (getattr(args, "fps", None) or 24),
        low_memory=args.low_memory if ltx else None,
        references=len(getattr(args, "reference_paths", None) or ()),
        loras=len(getattr(args, "lora_paths", None) or ()),
    )


def _warn_if_memory_tight(args: argparse.Namespace, *, extending: bool, config: dict[str, Any]) -> None:
    """Print an H3 run's estimated time, and warn once when the clip, or the window of an extension, is Tight or Too large for this machine; the run continues either way.

    An LTX clip's warning also says how the clip fits with Low memory the other way round. A Too large run names ``--auto-chain``
    when the flag is not already on and Auto chain would make it in parts; the same plan the Web UI offers. A run already in parts judges
    its first part and has no estimated time.
    """
    machine = accelerator_memory_budget_or_none()
    if machine is None or not machine.gpu_bytes:
        return
    setup = _clip_job(args)
    if setup is None:
        return
    job, weights = setup
    try:
        verdict = judge(job, machine, weights)
    except ValueError:
        return
    in_parts = bool(getattr(args, "video_parts", None))
    if not in_parts:
        _print_estimated_time(args, verdict)
    other_choices = _other_low_memory(job, weights, machine)
    text = memory_warning(_memory_heading(args, extending=extending), verdict, machine, other_choices=other_choices)
    if text and verdict.status == TOO_LARGE and not in_parts and not args.auto_chain and decide_auto_chain(args, config, args.model_family, weights, machine).parts is not None:
        text = f"{text} Try --auto-chain to make it in parts."
    if text:
        warnings.warn(text, stacklevel=2)


def _auto_chain(args: argparse.Namespace, config: dict[str, Any]) -> None:
    """Apply Auto chain to the job as set, as the Web UI does, and print what it did.

    Only a job that grades Too large once room for other programs is left free, or runs longer than the Longest part, changes; every other job is made as one clip, as without the flag. Such a job is made in the
    parts of the Web UI's plan, which sets ``args.video_parts``, at the Low memory level the run has. A job that cannot be judged or split prints why and runs as one clip. See
    :func:`~zvisiongenerator.utils.auto_chain.auto_chain`.
    """
    decision = auto_chain(args, config, args.model_family, args.model_name, args.model, accelerator_memory_budget_or_none())
    if decision.parts is not None:
        print(f"Auto chain: {len(decision.parts)} parts, each continuing the last.")
    elif decision.reason is not None:
        print(f"Auto chain: {_one_clip_reason(decision)}")


def _lone_action_note(args: argparse.Namespace, *, prompts_file: bool = False) -> str | None:
    """Return the line that says a chained job's later parts have no action of their own, or ``None`` when they do.

    That is the Lone Action reading without ``--enhance``: a typed ``--prompt`` (or the prompts file, whose every entry reads the same way), every
    ``--next-part`` blank, and a job made in two or more parts. The later parts get the scene when there is one, else they continue from the last
    frames of the part before.

    Args:
        args: The parsed command line, with ``video_parts`` set when the job is made in parts.
        prompts_file: Whether the prompts come from the prompts file; the note is then about each entry and says nothing of one scene.
    """
    parts = getattr(args, "video_parts", None) or ()
    if len(parts) < 2 or args.idea or args.enhance is not None or args.next_parts:
        return None
    if prompts_file:
        return (
            f"Parts 2-{len(parts)} have no action: each prompt in the prompts file goes to part 1 only, and the later parts get the scene only or continue "
            "from the last frames. Use --enhance to spread each prompt over all parts."
        )
    if not (args.prompt or "").strip():
        return None
    has_scene = bool((args.scene or "").strip())
    if len(parts) == 2:
        gets = "it gets the scene only" if has_scene else "it continues from the last frames"
        return f"Part 2 has no action: --prompt goes to part 1 only and {gets}. Use --enhance to spread it over both parts, or add a --next-part."
    gets = "they get the scene only" if has_scene else "they continue from the last frames"
    return f"Parts 2-{len(parts)} have no action: --prompt goes to part 1 only and {gets}. Use --enhance to spread it over all parts, or add --next-part for each."


def _one_clip_reason(decision: AutoChainDecision) -> str:
    """Return the sentence, in command-line terms (flags), that says why a job runs as one clip although ``--auto-chain`` is on."""
    reasons = {
        NO_ESTIMATE: "No memory estimate for this job, so this runs as one clip.",
        END_IMAGE: "--end-image can't be made in parts, so this runs as one clip.",
        REFUSED: f"{decision.detail} This runs as one clip.",
        LOW_MEMORY: "use --low-memory to make it fit; this runs as one clip.",
        NO_PART_FITS: "Even the shortest part is too large for this computer, so this runs as one clip.",
    }
    return reasons[decision.reason]


def _other_low_memory(job: MemoryJob, weights: MemoryWeights, machine: MemoryBudget) -> str | None:
    """Return the line saying how the clip fits with Low memory the other way round, or ``None`` for a family without the setting (MiniMax H3) or a clip the engine cannot judge both ways."""
    if job.family != "ltx":
        return None
    rows = judge_rows(low_memory_rows(job), machine, weights)
    return None if rows is None else memory_rows_line("low_memory", rows, low_memory_key(job.low_memory), machine)


def _apply_ratio_size_defaults(parser: argparse.ArgumentParser, args: argparse.Namespace, config: dict[str, Any]) -> None:
    """Fill ``--ratio`` and ``--size`` from the config defaults and refuse values the size table does not have."""
    vgen_cfg = config.get("video_generation", {})
    vsizes = config.get("video_sizes", {})
    default_ratio, default_size = select_ratio_size_defaults(
        vgen_cfg.get("default_ratio"),
        tuple(vsizes.keys()),
        {ratio: tuple(size_map.keys()) for ratio, size_map in vsizes.items()},
        vgen_cfg.get("default_size"),
        fallback_ratio="16:9",
        fallback_size="s",
    )
    if args.ratio is None:
        args.ratio = default_ratio
    if args.size is None:
        args.size = default_size

    # Validate ratio/size from flat video size config. Model family remains authoritative for presets/backend behavior.
    try:
        validate_video_size_choice(config, args.ratio, args.size)
    except ValueError as e:
        parser.error(str(e))


def _unknown_video_model_guidance() -> str:
    """Return guidance for unknown video model selections."""

    return "Use a supported video model: 'h3' (MiniMax H3), or an LTX model: 'ltx-4' or 'ltx-8' (or 'ltx25-4'), a converted LTX model (ziv model model --model-type ltx-2.3), known LTX repo prefixes, supported/configured HuggingFace LTX repo IDs, or a local path containing 'ltx'."


def main(*, prog: str = "ziv-video") -> None:
    """Entry point for ziv-video CLI."""
    parser = _build_video_parser(prog=prog)
    args = parser.parse_args()
    setup_logging("video")

    # Validation (matching image CLI pattern)
    if args.model is None and args.extend_path is None:
        parser.error("--model is required. Provide a model alias, local path, or supported/configured HuggingFace repo ID.")
    if args.runs < 1:
        parser.error("--runs must be at least 1")
    if args.steps is not None and args.steps < 1:
        parser.error("--steps must be at least 1")
    if args.upscale is not None and args.upscale != 2:
        parser.error("--upscale only supports factor 2")
    if args.end_image_path is not None and args.image_path is None:
        parser.error("--end-image needs --image: a last frame needs a first frame.")
    if args.audio_start is not None and args.audio_file is None:
        parser.error("--audio-start needs --audio-file.")
    if args.audio_start is not None and (not math.isfinite(args.audio_start) or args.audio_start < 0):
        parser.error("--audio-start must be a finite number of seconds, 0 or more.")
    if args.audio_file is not None and not args.audio_file.strip():
        parser.error("--audio-file needs a path.")
    if args.longest_part is not None and not args.auto_chain:
        parser.error("--longest-part needs --auto-chain.")
    if args.longest_part is not None and (not math.isfinite(args.longest_part) or args.longest_part <= 0):
        parser.error("--longest-part must be a finite number of seconds greater than 0.")
    if args.review and not stdin_is_interactive():
        parser.error("--review needs an interactive terminal to ask for each decision.")
    parse_enhance_args(parser, args, mode="video")
    parse_idea_args(parser, args, mode="video")
    _check_extend_options(parser, args)

    # Expand ~ in filesystem-only path arguments. Model/LoRA tokens are resolved by shared helpers.
    if args.image_path:
        args.image_path = str(Path(args.image_path).expanduser())
    if args.end_image_path:
        args.end_image_path = str(Path(args.end_image_path).expanduser())
    if args.extend_path is not None:
        args.extend_path = str(Path(args.extend_path).expanduser())
    args.audio_track = AudioTrack(str(Path(args.audio_file).expanduser()), args.audio_start or 0.0) if args.audio_file is not None else None
    args.output = str(Path(args.output).expanduser())
    scene_given = args.scene is not None
    args.scene = (args.scene or "").strip() or None
    args.scene_input = args.prompt_input = None
    args.extend_source = None
    args.extend_cut = None
    # One inline iteration: no prompt source was given, and there is a scene or a clip to continue (the prompt is then empty).
    inline_run = args.prompt is None and not args.idea and args.prompts_file is None and (args.scene is not None or args.extend_path is not None)
    args.prompts_file = str(Path(args.prompts_file or _DEFAULT_PROMPTS_FILE).expanduser())

    # Load config early so aliases are available for model resolution
    try:
        config = load_config()
    except ValueError as e:
        parser.error(str(e))

    # An extension takes its scene, model and LoRAs from the source clip unless the options say otherwise.
    source = _load_extend_source(parser, args.extend_path) if args.extend_path is not None else None
    if source is not None and args.extend_from is not None:
        try:
            args.extend_cut = extend_cut_point(source, args.extend_from)
        except ValueError as e:
            parser.error(str(e))
    if source is not None:
        if not scene_given:
            args.scene = source.scene
        _warn_if_still_original_prompt(args.prompt, source)
        if inline_run:
            args.prompt = _extend_prompt(args.prompt, source)
        try:
            args.model = _extend_model(args.model, source, config, references=bool(args.reference_paths))
        except ValueError as e:
            parser.error(str(e))
        args.lora = _extend_lora(args.lora, source)
        # Without --audio-start, a track the source followed continues from where its sound ended; for a cut, that is where the kept part's sound ends.
        if args.audio_track is not None and args.audio_start is None:
            kept = source if args.extend_cut is None else replace(source, audio_track_end=moved_track_end(source, args.extend_cut))
            args.audio_track = continue_track(args.audio_track, kept)

    # Resolve friendly model names (e.g. "ltx-2-mlx" → ~/.ziv/models/...); the picked name chooses the quantize level
    # and is what the video records, as the Web UI does: on Windows/Linux ltx-4 and ltx-8 resolve to the same repo.
    # A typed repo id that is an alias's repo runs as that alias, with its pin, version and recorded name.
    model_name = canonical_model_name(args.model, aliases=alias_map(config), platform_key=sys.platform)
    args.model_name = model_name
    try:
        args.model = resolve_model_path(model_name, aliases=alias_map(config), platform_key=sys.platform)
    except ValueError as e:
        parser.error(str(e))

    # Validate prompt source BEFORE heavy operations (model loading, ffmpeg check)
    if args.prompt is not None and not args.prompt.strip() and args.scene is None and source is None:
        parser.error("--prompt must not be empty")
    prompt_file = args.prompt is None and not args.idea and not inline_run
    if prompt_file and args.next_parts:
        parser.error("--next-part can't be used with a prompts file; --enhance writes the later parts of each prompt.")
    if prompt_file:
        prompts_path = Path(args.prompts_file)
        if not prompts_path.is_file():
            parser.error(f"Prompts file not found: {args.prompts_file}. Provide --prompt or a valid --prompts-file.")

    # Check ffmpeg is available (required by video backends)
    ensure_ffmpeg()

    # Detect video model family
    try:
        model_info = detect_video_model(args.model)
    except Exception as e:
        logger.exception("Could not detect model type for %s", args.model)
        parser.error(f"Could not detect model type: {describe_refusal(e) or e}")
    if model_info.family == "unknown":
        parser.error(f"Could not detect video model family for '{args.model}'. {_unknown_video_model_guidance()}")

    args.model_family = model_info.family
    try:
        refusal = unsupported_video_request(
            config,
            model_info.family,
            image=args.image_path is not None,
            extend=source is not None,
            end_image=args.end_image_path is not None,
            upscale=bool(args.upscale),
            audio_track=args.audio_track is not None,
            references=len(args.reference_paths),
        )
    except ValueError as e:
        parser.error(str(e))
    if refusal is not None:
        parser.error(refusal)
    if source is not None:
        try:
            require_extend_family(source, video_family(config, model_info.family), upscale=bool(args.upscale))
        except ValueError as e:
            parser.error(str(e))
    # Validate --image file exists
    if args.image_path and not os.path.isfile(args.image_path):
        parser.error(f"First frame not found: {args.image_path}")
    if args.end_image_path and not os.path.isfile(args.end_image_path):
        parser.error(f"Last frame not found: {args.end_image_path}")
    if args.audio_track is not None and not os.path.isfile(args.audio_track.path):
        parser.error(f"Audio track not found: {args.audio_track.path}")
    if args.audio_track is not None:
        # An unreadable track fails here, before the model loads. A short track, or a Start at past its end, is allowed: the rest of the clip is silence.
        try:
            require_readable_track(args.audio_track)
        except ValueError as e:
            parser.error(str(e))

    try:
        check_reference_files(args.reference_paths)
    except ValueError as e:
        parser.error(str(e))

    # Validate T2V-only model with --image
    if args.image_path and not model_info.supports_i2v:
        parser.error(f"Model '{args.model}' does not support image-to-video.")

    # An extension keeps the source's size, so it has no ratio or size.
    if source is None:
        _apply_ratio_size_defaults(parser, args, config)

    # Parse LoRA args (matching image CLI pattern)
    lora_paths, lora_weights = None, None
    if args.lora is not None:
        try:
            # The diffusers backend also accepts a LoRA directory, so require existence rather than a file.
            lora_paths, lora_weights = resolve_lora_references(args.lora, require_file=False)
        except ValueError as e:
            parser.error(str(e))
    args.lora_paths = lora_paths
    args.lora_weights = lora_weights

    # Resolve defaults (CLI > preset > global)
    cli_overrides: dict[str, Any] = {}
    if args.ratio is not None:
        cli_overrides["ratio"] = args.ratio
    if args.size is not None:
        cli_overrides["size"] = args.size
    if args.steps is not None:
        cli_overrides["steps"] = args.steps
    if args.width is not None:
        cli_overrides["width"] = args.width
    if args.height is not None:
        cli_overrides["height"] = args.height
    if args.frames is not None:
        cli_overrides["num_frames"] = args.frames

    defaults = resolve_video_defaults(model_info.family, config, cli_overrides)

    # Apply resolved defaults to args
    args.steps = defaults["steps"]

    steps_explicitly_set = "steps" in cli_overrides
    _resolve_upscale_steps(args, config, model_info.family, steps_explicitly_set=steps_explicitly_set)

    # Audio flag normalization; a backend without an audio track records and rewrites for silent video.
    # A track is the clip's sound, so it overrides --no-audio.
    args.no_audio = (not getattr(args, "audio", True) or not supports_video_audio()) and args.audio_track is None

    if source is not None:
        # The source decides size and frame rate; its length was checked on load, so there is no resolution or frame alignment.
        extend_frames, note = resolve_extend_frames(
            frames=args.extend_frames,
            seconds=args.extend_seconds,
            fps=source.fps,
            strict=False,
            frames_name="--extend-frames",
            seconds_name="--extend-seconds",
            step=extend_step(video_family(config, model_info.family)),
        )
        if note:
            warnings.warn(note, stacklevel=2)
        apply_extend_args(args, source, extend_frames, video_family(config, model_info.family))
    else:
        args.width = defaults["width"]
        args.height = defaults["height"]
        args.num_frames = defaults["num_frames"]
        args.fps = model_info.default_fps

        # Alignment corrections using model metadata (an upscaled clip uses 64-alignment so its half-size stage stays 32-aligned)
        family = video_family(config, model_info.family)
        args.width, args.height, args.num_frames = aligned_video_dims(
            args.width,
            args.height,
            args.num_frames,
            upscale=bool(args.upscale),
            resolution_alignment=model_info.resolution_alignment,
            frame_rule=family.frame_rule if family is not None else ANY_FRAMES,
            family=model_info.family.upper(),
        )

        if args.width < 64 or args.height < 64:
            parser.error(f"Resolved dimensions {args.width}x{args.height} are too small (minimum 64x64)")

    # Create output directory
    os.makedirs(args.output, exist_ok=True)

    # Select backend
    try:
        backend = get_video_backend(model_info.backend)
    except RuntimeError as e:
        parser.error(str(e))

    if args.auto_chain:
        _auto_chain(args, config)
    args.next_parts = clean_part_lines(args.next_parts or ())
    if (note := _lone_action_note(args, prompts_file=prompt_file)) is not None:
        print(note)
    _warn_if_memory_tight(args, extending=source is not None, config=config)

    # Determine mode hint
    mode = "extend" if source is not None else "i2v" if args.image_path else "t2v"

    # Prepare LoRA tuples for backend
    loras: list[tuple[str, float]] | None = None
    if lora_paths:
        loras = list(zip(lora_paths, lora_weights, strict=False))

    # Load prompts and run preflight before the model: prompt-file and enhancer errors fail fast, and the enhancer is unloaded first
    enhance_by_set = scene_by_set = None
    if args.idea:
        prompts_data: dict[str, list[tuple[str, str | None]]] = {"prompt": [(args.idea_text, None)]}
    elif args.prompt is not None or inline_run:
        prompts_data = {"prompt": [(args.prompt or "", None)]}
    else:
        try:
            inspection = inspect_prompts_file(args.prompts_file)
        except (FileNotFoundError, ValueError) as e:
            parser.error(str(e))
        scene_by_set = inspection.scene_by_set
        prompts_data = inspection.prompts_data
        enhance_by_set = inspection.enhance_by_set
    # The terms of a model that has them are named before anything downloads, the preflight's enhancer included.
    try:
        print_licence_notice(
            model_name,
            lambda: video_plan(
                args.model, family=model_info.family, config=config, model_name=model_name, platform_key=sys.platform, upscale=bool(args.upscale), references=bool(args.reference_paths)
            ),
        )
    except ValueError as e:
        parser.error(str(e))
    # The key listener starts after ensure_ffmpeg, whose input() prompt it would compete with, and covers the preflight and
    # model load too, so the keys work while prompts are enhanced.
    skip = SkipSignal()
    skip.start()
    if stdin_is_interactive():
        print("Commands: [n] skip  [q] quit  [p] pause  [r] repeat\n")
    try:
        try:
            plan = run_preflight(
                prompts_data,
                config,
                args,
                mode="video",
                model_family=model_info.family,
                enhance_by_set=enhance_by_set,
                scene=args.scene,
                scene_by_set=scene_by_set,
                control=skip,
            )
        except (ValueError, RuntimeError) as e:
            logger.exception("Prompt preflight failed")
            parser.error(str(e))
        if plan.cancelled:
            return

        # An extension from a point cuts its source once, before the model loads, and removes the cut when the run ends.
        # Only making the cut is a usage error; a RuntimeError from the run itself is not caught here.
        with contextlib.ExitStack() as cut:
            try:
                cut.enter_context(applied_extend_cut(args))
            except RuntimeError as e:
                logger.exception("Could not cut the extend source")
                parser.error(str(e))
            # Load model
            print(f"Loading {model_info.family.upper()} video model: {args.model}")
            try:
                model, model_info = backend.load_model(
                    args.model,
                    mode=mode,
                    end_image=args.end_image_path is not None,
                    low_memory=args.low_memory,
                    loras=loras,
                    also_extend=is_new_chain(args),
                    **video_load_options(model_info.family, config, model_name, platform_key=sys.platform, upscale=bool(args.upscale), references=bool(args.reference_paths)),
                )
            except (RuntimeError, ValueError, OSError, ImportError) as e:
                logger.exception("Failed to load video model %s", args.model)
                parser.error(describe_refusal(e) or str(e))

            # Build workflow
            workflow = build_video_workflow(args, enhance=plan.has_rewrites)

            failure = run_video_batch(
                backend=backend,
                model=model,
                model_info=model_info,
                workflow=workflow,
                prompts_data=prompts_data,
                config=config,
                args=args,
                plan=plan,
                skip_signal=skip,
            )
            if failure is not None:
                # Every clip failed (a runner reports a failure through its progress events, not by raising): exit as the
                # audio CLI does for a failed generation, so a script or a bench sees the failure. A chain that failed
                # after its first part still saved the newest part (the runner printed where).
                parser.error(failure)
    finally:
        skip.stop()


if __name__ == "__main__":
    main()
