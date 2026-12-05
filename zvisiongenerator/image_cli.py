"""Image CLI — entry point for the ziv-image command."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import warnings
from dataclasses import replace
from pathlib import Path
from typing import Any

from zvisiongenerator.backends import accelerator_memory_budget_or_none, get_backend, release_accelerator_memory
from zvisiongenerator.built_models import ensure_built_model
from zvisiongenerator.edit_cli import add_edit_arguments, check_edit_source, edit_output_folder, refuse_edit_options
from zvisiongenerator.enhance_cli import add_enhance_arguments, add_idea_argument, defer_format_to_entries, parse_enhance_args, parse_idea_args
from zvisiongenerator.preflight import run_preflight
from zvisiongenerator.utils.model_metadata import alias_map, model_display_name
from zvisiongenerator.utils.app_log import setup_logging
from zvisiongenerator.utils.built_model import BUILDING_PHASE
from zvisiongenerator.image_model_loader import SAVING_QUANT_PHASE, load_image_model
from zvisiongenerator.image_runner import run_batch
from zvisiongenerator.utils.hf_snapshot import snapshot_download, snapshot_with
from zvisiongenerator.utils.matte import matte_pins
from zvisiongenerator.utils.memory_rows import judge_rows, level_key, quantize_choices, quantize_rows
from zvisiongenerator.utils.memory_verdict import MemoryJob, judge
from zvisiongenerator.utils.memory_wording import judged_heading, memory_rows_line, memory_warning
from zvisiongenerator.utils.model_memory import MemoryBudget
from zvisiongenerator.utils.model_files import cached_snapshot_dirs
from zvisiongenerator.utils.config import MAX_SHARPEN_AMOUNT, load_config, resolve_defaults, resolve_upscale_steps, select_ratio_size_defaults, validate_scheduler
from zvisiongenerator.utils.image_memory_job import run_memory_job
from zvisiongenerator.utils.image_model_detect import detect_image_model
from zvisiongenerator.utils.interactive import SkipSignal, stdin_is_interactive
from zvisiongenerator.utils.licences import MATTE_LICENCE_MODEL
from zvisiongenerator.utils.lora import resolve_lora_references
from zvisiongenerator.downloads import describe_refusal
from zvisiongenerator.downloads.plans import image_plan, matte_plan
from zvisiongenerator.licence_cli import print_licence_notice
from zvisiongenerator.utils.paths import canonical_model_name, get_ziv_data_dir, resolve_model_path
from zvisiongenerator.utils.prompts import inspect_prompts_file
from zvisiongenerator.utils.prompt_enhance import image_enhance_entries
from zvisiongenerator.utils.references import check_reference_count, check_reference_files, parse_reference_paths
from zvisiongenerator.utils.weight_totals import ResolvedWeights, resolve_image_weights

logger = logging.getLogger(__name__)

_QUANTIZE_LEVELS = (4, 8)  # the levels --quantize takes


def _build_parser(*, prog: str = "ziv-image") -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=prog,
        description="Batch image generator with configurable settings.",
        epilog=f"Example usage: {prog} -m models/my-model -p prompts.yaml -r 3 --ratio 16:9 --size l --steps 20",
    )
    parser.add_argument("-m", "--model", type=str, default=None, help="Path to the base model (Hugging Face format).")
    parser.add_argument("-q", "--quantize", type=int, default=None, help="Quantization level (4 or 8) for faster generation at the cost of quality.")
    parser.add_argument("-p", "--prompts-file", type=str, default="prompts.yaml", help="Path to the YAML file containing prompts. Ignored when --prompt or --idea is set.")
    parser.add_argument("-r", "--runs", type=int, default=1, help="Number of runs to execute (each run will generate images for all prompts).")
    parser.add_argument("--ratio", type=str, default=None, choices=["1:1", "16:9", "9:16", "3:2", "2:3"], help="Aspect ratio for generated images (default: 2:3).")
    parser.add_argument("-s", "--size", type=str, default=None, choices=["xs", "s", "m", "l", "xl"], help="Resolution scale: xs, s, m, l, xl. Default: m.")
    parser.add_argument("-W", "--width", type=int, default=None, help="Override image width (integer). If omitted, uses size preset.")
    parser.add_argument("-H", "--height", type=int, default=None, help="Override image height (integer). If omitted, uses size preset.")
    parser.add_argument("-o", "--output", type=str, default=None, help="Output directory for generated images (default: current directory; with --edit, the edited picture's folder).")
    prompt_group = parser.add_mutually_exclusive_group()
    prompt_group.add_argument("--prompt", type=str, default=None, help="Inline prompt string for quick one-off generation. Overrides --prompts-file when set.")
    prompt_group.add_argument(
        "--json-prompt",
        type=str,
        default=None,
        metavar="JSON",
        help="Inline structured JSON caption for a one-off generation (mutually exclusive with --prompt). Skips random-choice {a|b|c} expansion and is passed verbatim; must be a valid JSON object. Overrides --prompts-file.",
    )
    add_idea_argument(parser, mode="image")
    parser.add_argument("--lora", type=str, default=None, help="Comma-separated LoRAs with optional weights: name1:0.8,name2:0.5. Bare names resolve from ~/.ziv/loras/.")
    parser.add_argument("--steps", type=int, default=None, help="Number of steps for image generation (e.g., 10, 20).")
    parser.add_argument("--guidance", type=float, default=None, help="Guidance scale for image generation (float).")
    parser.add_argument("--scheduler", type=str, default=None, help="Scheduler: 'beta' or 'simple' (evenly spaced). Default: per model.")
    parser.add_argument(
        "--first-sigma",
        dest="first_sigma",
        type=float,
        default=None,
        metavar="SIGMA",
        help="Override Ideogram 4's first-step sigma for this run (default 1.004; valid range (0.0, 2.0]). Higher values (e.g. 1.005-1.006) more reliably avoid the safety-filter grey frame; Ideogram 4 only.",
    )
    parser.add_argument("--upscale", type=int, default=None, help="Upscale factor (2 or 4). Default: disabled.")
    parser.add_argument("--upscale-denoise", type=float, default=None, help="Denoising strength for upscaling (float). Defaults to config value based on upscale factor.")
    parser.add_argument("--upscale-steps", type=int, default=None, help="Number of steps for upscaling (integer).")
    parser.add_argument("--upscale-save-pre", action=argparse.BooleanOptionalAction, default=False, help="Save the image before upscaling (with '_pre' suffix).")
    parser.add_argument("--upscale-guidance", type=float, default=None, help="Override guidance scale for the upscale refinement step (float). Falls back to --guidance when not set.")
    parser.add_argument(
        "--upscale-sharpen", action=argparse.BooleanOptionalAction, default=None, help="Apply contrast-adaptive sharpening before upscale refinement. Default: per model (on, except Krea 2)."
    )
    parser.add_argument(
        "--review",
        action="store_true",
        default=False,
        help="Pause after each small render, before the upscale: press y to upscale it, r to make it again with a new seed, n to discard it or q to quit. Needs --upscale and a terminal.",
    )
    parser.add_argument("--sharpen", nargs="?", const=True, type=float, default=True, help="Apply CAS sharpening. Optional amount overrides config (default: enabled).")
    parser.add_argument("--no-sharpen", dest="sharpen", action="store_const", const=False, help="Disable CAS sharpening.")
    parser.add_argument("--contrast", nargs="?", const=True, type=float, default=False, help="Apply contrast adjustment. Optional amount (1.0 = no change). Default: disabled.")
    parser.add_argument("--no-contrast", dest="contrast", action="store_const", const=False, help="Disable contrast adjustment.")
    parser.add_argument("--saturation", nargs="?", const=True, type=float, default=False, help="Apply saturation adjustment. Optional amount (1.0 = no change). Default: disabled.")
    parser.add_argument("--no-saturation", dest="saturation", action="store_const", const=False, help="Disable saturation adjustment.")
    parser.add_argument(
        "--transparent",
        action="store_true",
        default=False,
        help="Cut the subject out and save a PNG with transparency. Non-commercial: the cut-out models were trained on research-only datasets, so commercial use is not cleared.",
    )
    parser.add_argument("--image", dest="image_path", type=str, default=None, help="Path to a start image for img2img.")
    parser.add_argument("--image-strength", dest="image_strength", type=float, default=0.5, help="Denoising strength for the start image (0.0–1.0). Default: 0.5.")
    parser.add_argument(
        "--reference",
        dest="reference_paths",
        type=parse_reference_paths,
        default=[],
        metavar="PATH[,PATH...]",
        help="Comma-separated reference images whose content the result reuses, in prompt order (image 1, image 2, ...). Klein models take up to 4. Can be combined with --image.",
    )
    parser.add_argument("--seed", type=int, default=None, help="Seed for reproducible image generation. If not set, a random seed is used each run.")
    add_edit_arguments(parser)
    add_enhance_arguments(parser, mode="image")
    return parser


def _fetch_matte_models() -> None:
    """Download the pinned background removal files that are missing, so a failed download never costs a render.

    Raises:
        OSError: When the Hub cannot be reached or a download fails.
    """
    pins = matte_pins()
    missing = any(not any(all((snapshot / name).is_file() for name in pin.files) for snapshot in cached_snapshot_dirs(pin.repo_id, pin.revision)) for pin in pins)
    if missing:
        print("Downloading the background removal models (first use only)...", flush=True)
    for pin in pins:
        snapshot_with(pin, snapshot_download)


def _warn_if_memory_tight(args: argparse.Namespace, memory_job: MemoryJob) -> None:
    """Warn once when the job is Tight or Too large for this machine's memory; the run continues either way.

    Silent when the machine has no memory budget, the model's weights cannot be sized (from its files, the shipped table or
    the Hugging Face header of a repo typed in) or the engine cannot judge the job. An edit is judged at the canvas the
    model draws, with its picture as the one reference.
    """
    machine = accelerator_memory_budget_or_none()
    if machine is None or not machine.gpu_bytes:
        return
    resolved = resolve_image_weights(args.model_name, args.model, platform_key=sys.platform, hub=True)
    if resolved is None:
        return
    job = replace(memory_job, family=resolved.family, model_size=resolved.model_size, quantize=args.quantize)
    try:
        verdict = judge(job, machine, resolved.weights)
    except ValueError:
        return
    editing = args.edit_source is not None
    heading = judged_heading(
        "edit" if editing else "image",
        width=memory_job.width,
        height=memory_job.height,
        quantize=resolved.stored_bits or args.quantize,
        references=0 if editing else len(args.reference_paths or ()),
        loras=len(getattr(args, "lora_paths", None) or ()),
    )
    text = memory_warning(heading, verdict, machine, other_choices=_other_quants(job, resolved, machine, args.quantize))
    if text:
        warnings.warn(text, stacklevel=2)


def _other_quants(job: MemoryJob, resolved: ResolvedWeights, machine: MemoryBudget, quantize: int | None) -> str | None:
    """Return the line naming the job's other ``--quantize`` levels and how each fits, or ``None`` for a model stored at one level, one that cannot be quantized, or a job the engine cannot judge at them."""
    choices = quantize_choices(resolved.stored_bits, resolved.family, _QUANTIZE_LEVELS)
    if len(choices) < 2:
        return None
    rows = judge_rows(quantize_rows(job, choices), machine, resolved.weights)
    return None if rows is None else memory_rows_line("quantize", rows, level_key(quantize), machine)


def _image_memory_job(args: argparse.Namespace, sizes: dict[str, Any], lora_paths: list[str] | None) -> MemoryJob:
    """Return the job the model loads for: the size the run draws (an upscale's final size is its largest), its reference pictures and LoRAs.

    An edit draws the canvas of :func:`edit_model_size` and holds its picture as the one reference.
    """

    def drawn_size() -> tuple[int, int]:
        dims = sizes[args.ratio][args.size]
        return args.width or dims["width"], args.height or dims["height"]

    return run_memory_job(args, size=drawn_size, reference_paths=args.reference_paths, lora_paths=lora_paths)


def main(*, prog: str = "ziv-image") -> None:
    parser = _build_parser(prog=prog)
    args = parser.parse_args()
    setup_logging("image")

    refuse_edit_options(parser, args)
    if args.runs is not None and args.runs < 1:
        parser.error("--runs must be at least 1")
    if args.quantize is not None and args.quantize not in _QUANTIZE_LEVELS:
        parser.error("--quantize must be 4 or 8")
    if args.width is not None and args.width <= 0:
        parser.error("--width must be positive")
    if args.height is not None and args.height <= 0:
        parser.error("--height must be positive")
    if args.width is not None and args.width % 16 != 0:
        parser.error(f"--width must be a multiple of 16 (got {args.width})")
    if args.height is not None and args.height % 16 != 0:
        parser.error(f"--height must be a multiple of 16 (got {args.height})")
    if args.upscale is not None and args.upscale not in (2, 4):
        parser.error("--upscale must be 2 or 4")
    if args.review and args.upscale is None:
        parser.error("--review needs --upscale: without an upscale there is no small render to review.")
    if args.review and not stdin_is_interactive():
        parser.error("--review needs an interactive terminal to ask for each decision.")
    if args.upscale_denoise is not None and not (0.0 <= args.upscale_denoise <= 1.0):
        parser.error("--upscale-denoise must be between 0.0 and 1.0")
    if args.steps is not None and args.steps < 1:
        parser.error("--steps must be at least 1")
    if args.upscale_steps is not None and args.upscale_steps < 1:
        parser.error("--upscale-steps must be at least 1")
    if args.guidance is not None and args.guidance < 0:
        parser.error("--guidance must be non-negative")
    if args.first_sigma is not None and not (0.0 < args.first_sigma <= 2.0):
        parser.error("--first-sigma must be a positive float in (0.0, 2.0]")
    if args.upscale_guidance is not None and args.upscale_guidance < 0:
        parser.error("--upscale-guidance must be non-negative")
    if isinstance(args.sharpen, float) and not 0 <= args.sharpen <= MAX_SHARPEN_AMOUNT:
        parser.error(f"--sharpen amount must be between 0 and {MAX_SHARPEN_AMOUNT:g}")
    if isinstance(args.contrast, float) and args.contrast < 0:
        parser.error("--contrast amount must be non-negative")
    if isinstance(args.saturation, float) and args.saturation < 0:
        parser.error("--saturation amount must be non-negative")
    parse_enhance_args(parser, args, mode="image")
    parse_idea_args(parser, args, mode="image")

    # Validate that explicit dimensions survive the upscale round-trip
    if args.upscale is not None:

        def _round16(n: int) -> int:
            return ((n + 15) // 16) * 16

        for dim_name, dim_val in [("--width", args.width), ("--height", args.height)]:
            if dim_val is not None:
                base = dim_val // args.upscale
                final = _round16(base) * args.upscale
                if final != dim_val:
                    parser.error(
                        f"{dim_name} {dim_val} is not compatible with --upscale {args.upscale}: "
                        f"base size {base} rounds to {_round16(base)}, giving final size {final} instead of {dim_val}. "
                        f"Choose a {dim_name} where value // {args.upscale} is already a multiple of 16."
                    )

    try:
        config = load_config()
    except ValueError as e:
        parser.error(str(e))

    gen_cfg = config.get("generation", {})
    sizes = config.get("sizes", {})
    default_ratio, default_size = select_ratio_size_defaults(
        gen_cfg.get("default_ratio"),
        tuple(sizes.keys()),
        {ratio: tuple(size_map.keys()) for ratio, size_map in sizes.items()},
        gen_cfg.get("default_size"),
        fallback_ratio="2:3",
        fallback_size="m",
    )
    if args.ratio is None:
        args.ratio = default_ratio
    if args.size is None:
        args.size = default_size

    if args.ratio not in sizes:
        parser.error(f"Unknown ratio '{args.ratio}'. Valid: {list(sizes.keys())}")
    if args.size not in sizes[args.ratio]:
        parser.error(f"Unknown size '{args.size}'. Valid: {list(sizes[args.ratio].keys())}")

    # Expand ~ in filesystem-only path arguments; the edit's picture and mask are made absolute, since the saved file records the source's path. Model/LoRA tokens are resolved by shared helpers.
    if args.image_path:
        args.image_path = str(Path(args.image_path).expanduser())
    for edit_option in ("edit_source", "edit_mask"):
        if getattr(args, edit_option):
            setattr(args, edit_option, str(Path(getattr(args, edit_option)).expanduser().absolute()))
    if args.output:
        args.output = str(Path(args.output).expanduser())
    args.output = edit_output_folder(args)
    if args.prompts_file:
        args.prompts_file = str(Path(args.prompts_file).expanduser())

    if args.model is None:
        parser.error("--model is required. Provide a model name, path, or HuggingFace repo ID.")
    # A repo id that is an alias's repo runs as that alias: it gets the alias's licence notice and is recorded under its name.
    picked_model = canonical_model_name(args.model, aliases=alias_map(config), platform_key=sys.platform)
    args.model_name = picked_model
    args.model = resolve_model_path(picked_model, aliases=alias_map(config), platform_key=sys.platform)

    lora_paths, lora_weights = None, None
    if args.lora is not None:
        try:
            lora_paths, lora_weights = resolve_lora_references(args.lora, require_file=True)
        except ValueError as e:
            parser.error(str(e))

    # Validate the prompt source before the slow steps (model detection, backend import).
    args.json_prompt_enabled = args.json_prompt is not None
    enhance_by_set = None
    if args.json_prompt_enabled:
        if not args.json_prompt.strip():
            parser.error("--json-prompt must not be empty")
        try:
            parsed_json_prompt = json.loads(args.json_prompt)
        except json.JSONDecodeError as e:
            parser.error(f'--json-prompt must be a JSON object, e.g. \'{{"high_level_description": "..."}}\': {e}')
        if not isinstance(parsed_json_prompt, dict):
            parser.error(f'--json-prompt must be a JSON object, e.g. \'{{"high_level_description": "..."}}\', got {type(parsed_json_prompt).__name__}')
        prompts_data = {"prompt": [(args.json_prompt, None)]}
    elif args.idea:
        prompts_data = {"prompt": [(args.idea_text, None)]}
    elif args.prompt is not None:
        if not args.prompt.strip():
            parser.error("--prompt must not be empty")
        prompts_data = {"prompt": [(args.prompt, None)]}
    else:
        try:
            inspection = inspect_prompts_file(args.prompts_file)
        except FileNotFoundError:
            parser.error(f"Prompts file not found: {args.prompts_file}. Provide --prompt or a valid --prompts-file.")
        except ValueError as e:
            parser.error(str(e))
        prompts_data, enhance_by_set = inspection.prompts_data, image_enhance_entries(inspection.enhance_by_set, caption=args.enhance_format == "json")
        defer_format_to_entries(args, enhance_by_set)

    try:
        model_info = detect_image_model(args.model)
    except Exception as e:
        logger.exception("Could not detect model type for %s", args.model)
        parser.error(f"Could not detect model type: {describe_refusal(e) or e}")
    try:
        backend = get_backend()
    except (RuntimeError, ImportError) as e:
        parser.error(str(e))
    cli_overrides = {
        k: v
        for k, v in {
            "steps": args.steps,
            "guidance": args.guidance,
            "scheduler": args.scheduler,
        }.items()
        if v is not None
    }
    args.steps_explicit = "steps" in cli_overrides
    args.guidance_explicit = "guidance" in cli_overrides
    defaults = resolve_defaults(
        model_info,
        config,
        cli_overrides,
        backend.name,
    )
    args.steps, args.guidance, args.scheduler = defaults["steps"], defaults["guidance"], defaults["scheduler"]
    if args.quantize is not None and not defaults.get("supports_quantize", True):
        parser.error(f"The '{model_info.family}' model family does not support quantization; drop --quantize.")
    if "scheduler" in cli_overrides and not defaults.get("supports_scheduler", True):
        parser.error(f"The '{model_info.family}' model family uses its own sampler; drop --scheduler.")
    try:
        validate_scheduler(args.scheduler)
    except ValueError as e:
        parser.error(str(e))
    if args.upscale and args.upscale_steps is None:
        args.upscale_steps = resolve_upscale_steps(defaults, args.steps)
    if args.upscale_sharpen is None:
        args.upscale_sharpen = defaults.get("upscale_sharpen", True)
    if args.image_path is not None and not os.path.isfile(args.image_path):
        parser.error(f"Start image not found: {args.image_path}")
    if not (0.0 <= args.image_strength <= 1.0):
        parser.error(f"--image-strength must be between 0.0 and 1.0, got {args.image_strength}")
    try:
        check_reference_count(model_info.family, len(args.reference_paths), defaults.get("max_reference_images", 0))
        check_reference_files(args.reference_paths)
    except ValueError as e:
        parser.error(str(e))

    if args.edit_source is not None:
        check_edit_source(parser, args, defaults)

    model_suffix = f" ({model_info.size or 'unknown size'})" if model_info.family == "flux2_klein" else ""
    print(f"Model type: {model_info.family}{model_suffix}")

    if model_info.family == "ideogram4":
        if args.image_path is not None:
            parser.error("img2img is not supported for Ideogram 4.")
        if args.upscale is not None:
            parser.error("Upscaling requires img2img, which is not supported for Ideogram 4.")
        dims = sizes[args.ratio][args.size]
        eff_w = args.width if args.width is not None else dims["width"]
        eff_h = args.height if args.height is not None else dims["height"]
        for eff in (eff_w, eff_h):
            if eff < 256 or eff > 2048 or eff % 16 != 0:
                parser.error(f"Ideogram 4 requires width/height between 256 and 2048 (multiple of 16), got {eff_w}x{eff_h} for --size {args.size} --ratio {args.ratio}")
    else:
        if args.first_sigma is not None:
            warnings.warn(f"--first-sigma only affects Ideogram 4 and is ignored for the '{model_info.family}' family.", stacklevel=2)
        if args.json_prompt is not None:
            warnings.warn(
                f"--json-prompt is intended for Ideogram 4 structured captions; for the '{model_info.family}' family it is passed as a literal prompt and skips {{a|b|c}} random-choice expansion.",
                stacklevel=2,
            )

    if args.enhance_format == "json" and not defaults.get("supports_json_prompt", False):
        parser.error(f"--enhance-format json needs a model that takes JSON captions (such as ideo); '{model_info.family}' does not.")

    if args.json_prompt_enabled and args.enhance is not None:
        warnings.warn("--enhance does not apply to --json-prompt structured captions; ignoring.", stacklevel=2)
        args.enhance = None

    args.lora_paths, args.lora_weights = lora_paths, lora_weights
    # Before anything downloads, the prompt enhancer's model included: a card that is too small should be known before any files are fetched.
    memory_job = _image_memory_job(args, sizes, lora_paths)
    _warn_if_memory_tight(args, memory_job)
    # The key listener covers preflight and model load too, so [n]/[p]/[q] work while prompts are enhanced.
    skip = SkipSignal()
    skip.start()
    try:
        # Preflight rewrites prompts and unloads the enhancer before the image model loads.
        try:
            plan = run_preflight(prompts_data, config, args, mode="image", model_family=model_info.family, enhance_by_set=enhance_by_set, control=skip)
        except (ValueError, RuntimeError) as e:
            logger.exception("Prompt preflight failed")
            parser.error(str(e))
        if plan.cancelled:
            return
        label = model_display_name(picked_model)
        try:
            print_licence_notice(picked_model, lambda: image_plan(args.model, family=model_info.family, platform_key=sys.platform))
            built = ensure_built_model(
                args.model,
                platform_key=sys.platform,
                on_phase=lambda phase: print(f"Preparing {label} (first use only)...", flush=True) if phase == BUILDING_PHASE else None,
                cancelled=lambda: skip.pending() == "quit",
            )
        except (RuntimeError, OSError, ValueError) as e:
            logger.exception("Failed to prepare model %s", args.model)
            parser.error(f"Failed to prepare {label}: {e}")
        if not built:
            return
        if args.transparent:
            try:
                print_licence_notice(MATTE_LICENCE_MODEL, matte_plan)
                _fetch_matte_models()
            except Exception as e:  # noqa: BLE001 - the Hub client raises its own error types; any failure stops the run before a model loads
                logger.exception("Failed to download the background removal models")
                parser.error(f"Failed to download the background removal models: {e}")

        def load_model() -> tuple[Any, Any]:
            return load_image_model(
                backend,
                args.model,
                quantize=args.quantize,
                models_dir=get_ziv_data_dir() / "models",
                model_name=picked_model,
                lora_paths=lora_paths,
                lora_weights=lora_weights,
                on_phase=lambda phase: print(f"Saving a q{args.quantize} copy of the model for faster loading (first use only)...", flush=True) if phase == SAVING_QUANT_PHASE else None,
                cancelled=lambda: skip.pending() == "quit",
                release_memory=release_accelerator_memory,
                memory_job=memory_job,
            )

        try:
            loaded_model, loaded_model_info = load_model()
        except (RuntimeError, ImportError, OSError, ValueError) as e:
            logger.exception("Failed to load model %s", args.model)
            parser.error(f"Failed to load model: {describe_refusal(e) or e}")
        run_batch(backend, loaded_model, prompts_data, config, args, model_info=loaded_model_info, plan=plan, skip_signal=skip, reload_model=lambda: load_model()[0])
    finally:
        skip.stop()
