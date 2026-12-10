"""Preflight phase — plan and enhance every prompt of a job before the generation model loads.

Preflight owns the prompt enhancer for the whole job: it loads the enhancer, rewrites every
prompt that asks for it, unloads the enhancer and frees accelerator memory. Only then does the
entry point load the generation model, so the two models are never resident together.
"""

from __future__ import annotations

import argparse
import random
import sys
import warnings
from collections.abc import Callable
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from zvisiongenerator.backends import prompt_enhancer_session, release_accelerator_memory
from zvisiongenerator.core.job_plan import EnhancerUsed, EnhanceStatus, IterationPlan, JobPlan
from zvisiongenerator.core.progress_events import ProgressCallback, emit_progress
from zvisiongenerator.downloads.plans import enhancer_plan
from zvisiongenerator.job_controls import pause_until_resumed, seed_range
from zvisiongenerator.licence_cli import print_licence_notice
from zvisiongenerator.utils.config import video_family
from zvisiongenerator.utils.image_notes import (
    CANT_SEE_MESSAGE,
    ClipFrame,
    NoteMemory,
    describe_sources,
    job_note_sources,
    load_note_frame,
    load_note_image,
    unseen_message,
)
from zvisiongenerator.utils.prompt_compose import expand_random_choices, is_original_prompt
from zvisiongenerator.utils.paths import join_huggingface_revision
from zvisiongenerator.utils.enhance_record import enhancer_tier
from zvisiongenerator.utils.enhancer_models import ENHANCER_TIERS, enhancer_model_id
from zvisiongenerator.utils.prompt_enhance import (
    EnhanceContext,
    EnhanceSettings,
    enhance_context,
    enhance_options,
    enhance_prompt,
    entry_enhance,
    entry_scene,
    resolve_enhance_ceiling,
    resolve_item_enhance,
)
from zvisiongenerator.utils.prompt_enhance_caption import enhance_caption
from zvisiongenerator.utils.prompt_enhance_video import PAIR_FALLBACK_WARNING, PARTS_FALLBACK_WARNING, enhance_video_prompt
from zvisiongenerator.utils.prompt_parts import enhance_parts
from zvisiongenerator.utils.prompt_idea import IDEA_NONE_WRITTEN_MESSAGE, idea_triggers, with_idea_triggers, write_from_idea
from zvisiongenerator.utils.video_extend import extend_enhance_context
from zvisiongenerator.utils.video_parts import part_texts
from zvisiongenerator.utils.lora_triggers import job_triggers

if TYPE_CHECKING:
    from PIL import Image

    from zvisiongenerator.backends.prompt_enhancer_session import PromptEnhancerSession
    from zvisiongenerator.core.prompt_enhancer import PromptEnhancer
    from zvisiongenerator.core.video_family import VideoFamily
    from zvisiongenerator.utils.image_notes import NoteSources
    from zvisiongenerator.utils.interactive import SkipSignal

__all__ = ["plan_iterations", "print_enhancer_licence", "print_enhancer_phase", "release_enhancer_memory", "run_preflight"]

_MODES = ("image", "video")

_PHASE_MESSAGES = {
    "downloading": "Downloading prompt enhancer model (first use only)...",
    "loading": "Loading prompt enhancer...",
    "cpu": "Prompt enhancer runs on the CPU (no CUDA GPU); each prompt may take a few minutes.",
    "describing": "Looking at the images...",
}


def plan_iterations(
    prompts_data: dict[str, list[tuple[str, str | None]]],
    *,
    runs: int,
    seed: int | None,
    seed_min: int,
    seed_max: int,
    json_prompt: bool,
    disabled: bool,
    override: EnhanceSettings | None,
    enhance_by_set: dict[str, list[EnhanceSettings | None]] | None,
    scene: str | None = None,
    scene_by_set: dict[str, list[str | None]] | None = None,
) -> tuple[IterationPlan, ...]:
    """Enumerate the job's iterations with seeds, resolved prompts and enhancement settings (no model I/O).

    Iterations are ordered runs → sets (in *prompts_data* order) → prompts, the order the runners loop in.

    Args:
        prompts_data: Set name → list of ``(prompt, negative_prompt)`` tuples.
        runs: Number of passes over every prompt.
        seed: Fixed seed for every iteration, or ``None`` to draw one per iteration.
        seed_min: Lower bound for drawn seeds.
        seed_max: Upper bound for drawn seeds.
        json_prompt: Prompts are structured JSON captions: kept verbatim and never enhanced.
        disabled: ``--no-enhance`` was given.
        override: Job-wide enhancement settings (``--enhance``).
        enhance_by_set: Per-entry prompt-file ``enhance:`` settings aligned with *prompts_data*.
        scene: Job-wide video scene, used by entries without a scene of their own.
        scene_by_set: Per-entry prompt-file ``scene:`` texts aligned with *prompts_data*; an entry's scene beats *scene*.
    """
    iterations: list[IterationPlan] = []
    for run_index in range(runs):
        for set_name, prompts in prompts_data.items():
            for prompt_index, (prompt, _negative) in enumerate(prompts):
                enhance = None if json_prompt else resolve_item_enhance(disabled=disabled, override=override, entry=entry_enhance(enhance_by_set, set_name, prompt_index))
                item_scene = None if json_prompt else entry_scene(scene_by_set, set_name, prompt_index, scene)
                iterations.append(
                    IterationPlan(
                        run_index=run_index,
                        set_name=set_name,
                        prompt_index=prompt_index,
                        prompt=prompt,
                        seed=seed if seed is not None else random.randint(seed_min, seed_max),
                        resolved_prompt=prompt if json_prompt else expand_random_choices(prompt),
                        enhance=enhance,
                        scene=item_scene,
                        resolved_scene=expand_random_choices(item_scene) if item_scene else None,
                    )
                )
    return tuple(iterations)


def run_preflight(
    prompts_data: dict[str, list[tuple[str, str | None]]],
    config: dict[str, Any],
    args: argparse.Namespace,
    *,
    mode: str,
    model_family: str | None,
    enhance_by_set: dict[str, list[EnhanceSettings | None]] | None = None,
    scene: str | None = None,
    scene_by_set: dict[str, list[str | None]] | None = None,
    control: SkipSignal | None = None,
    progress_callback: ProgressCallback | None = None,
    session: PromptEnhancerSession | None = None,
    release_memory: Callable[[], None] | None = None,
    ensure_downloads: Callable[[str, str | None], bool] | None = None,
    read_image: Callable[[str], Image.Image] = load_note_image,
    read_frame: Callable[[ClipFrame], Image.Image] = load_note_frame,
    note_memory: Callable[[str, str | None], NoteMemory] | None = None,
) -> JobPlan:
    """Plan every iteration and rewrite its prompt before the generation model loads.

    Args:
        prompts_data: Set name → list of ``(prompt, negative_prompt)`` tuples.
        config: Loaded config dict (seed bounds, enhancer model and options, word ceilings).
        args: Job arguments; reads ``runs``, ``seed``, ``no_enhance``, ``enhance``,
            ``enhance_model`` and ``json_prompt_enabled``, and for the rewrite context ``width``,
            ``height``, ``ratio``, ``num_frames``, ``fps``, ``no_audio`` and ``image_path``, and for the images the enhancer looks at ``end_image_path``, ``reference_paths``, ``extend_source`` and ``extend_cut``.
            When the loaded enhancer can see images, each of those images is described once before the first rewrite and the notes
            are given to every iteration; an enhancer that can't see them, or an image that can't be described, gives one warning
            and the prompts are written without it. A video that extends a clip has the frame it continues from described (the last frame of the clip, or of the part kept at a cut) together with its references; its start and last images are not used.
            ``idea`` makes *prompts_data* hold the idea (one entry); each iteration then gets its own prompt
            written from it, one after the other, and one that cannot be written is marked failed and never made.
            A trigger word of a LoRA in ``lora_paths`` that the idea holds is put back at the start of every written prompt that lacks it.
            An idea video made in two or more ``video_parts`` (Auto chain) also writes each part's own text, sized to
            that part's frames at ``fps``; those of parts 2..N are kept per iteration in ``IterationPlan.enhanced_next_parts``.
            A video made in parts with an ``--enhance`` rewrite writes its scene and one action per part from ``args.next_parts`` (parts 2..N) and the prompt (part 1), read as
            the Scene only, Lone Action and Parts readings say (see ``enhance_parts``); an iteration gets part 1's action as its enhanced prompt and the rest in
            ``IterationPlan.enhanced_next_parts``, and a failed write leaves it as typed.
        mode: ``"image"`` or ``"video"``.
        model_family: Generation model family, for the enhanced-prompt word ceiling.
        enhance_by_set: Per-entry prompt-file ``enhance:`` settings aligned with *prompts_data*.
        scene: Job-wide video scene, used by entries without a scene of their own; ignored for images.
        scene_by_set: Per-entry prompt-file ``scene:`` texts aligned with *prompts_data*; ignored for images.
        control: The job's control signal; Next skips a rewrite, Pause waits, Quit cancels.
        progress_callback: Receives the preflight events.
        session: Enhancer session (defaults to the process-wide one).
        release_memory: Frees accelerator memory after the enhancer closes (defaults to
            ``release_accelerator_memory``, looked up at call time).
        ensure_downloads: Called with the enhancer ``(repo, revision)`` before it loads, to fetch what it lacks.
            Returning ``False`` ends the job without loading the enhancer; the hook reports that cancellation itself.
            ``None`` (the CLI) prints the enhancer tier's licence notice when its files are missing, then loads straight
            away and reports a first-use download as the ``downloading`` load phase.
        read_image: Return the image at a path for the enhancer to describe; tests pass a stub.
        read_frame: Return a frame of a video (the end of the clip an extension continues) for the enhancer to describe; tests pass a stub.
        note_memory: Called with the enhancer ``(repo, revision)`` and returns the store of notes an image seen before is
            described from, and new notes are added to (the Web UI shares it with its Enhance button); ``None`` (the CLI)
            describes every image of every job.

    Returns:
        The job plan; ``cancelled`` is set when the user quit during preflight, the hook ended the job, or (for an idea
        job) the user skipped every write.

    Raises:
        ValueError: For a bad *mode*, no enhancer configured or a malformed ``--enhance-model``.
        RuntimeError: When the enhancer is missing while offline, or fails to load; for an idea job, when at least one
            write failed and none succeeded (raised after the enhancer is closed and its memory released).
    """
    if mode not in _MODES:
        raise ValueError(f"Preflight mode must be one of {', '.join(_MODES)}, got '{mode}'.")
    seed_min, seed_max = seed_range(config)
    disabled = bool(getattr(args, "no_enhance", False))
    override = getattr(args, "enhance", None)
    idea = bool(getattr(args, "idea", False))
    video = mode == "video"
    iterations = plan_iterations(
        prompts_data,
        runs=args.runs,
        seed=args.seed,
        seed_min=seed_min,
        seed_max=seed_max,
        json_prompt=bool(getattr(args, "json_prompt_enabled", False)),
        disabled=disabled,
        override=override,
        enhance_by_set=enhance_by_set,
        scene=scene if video else None,
        scene_by_set=scene_by_set if video else None,
    )
    positions = tuple(index for index, iteration in enumerate(iterations) if iteration.enhance is not None)
    total_iterations = len(iterations)
    emit_progress(progress_callback, "preflight_started", mode=mode, total_iterations=total_iterations, total_rewrites=len(positions))
    if not positions:
        # Nothing to rewrite: free an idle resident enhancer before the generation model loads.
        if session is not None:
            session.release()
        else:
            prompt_enhancer_session.release_resident_enhancer()
        return _finish(JobPlan(iterations, idea=idea), mode=mode, progress_callback=progress_callback)

    cli_model = getattr(args, "enhance_model", None)
    reference = prompt_enhancer_session.plan_job_enhancer(
        config,
        platform_key=sys.platform,
        disabled=disabled,
        override=override,
        enhance_by_set=enhance_by_set,
        cli_model=cli_model,
        budget_bytes=prompt_enhancer_session.smart_budget_bytes(cli_model),
    )
    if reference is None:
        raise RuntimeError("Prompt enhancement was requested but no enhancer model could be planned.")
    if ensure_downloads is None:
        print_enhancer_licence(config, reference)
    elif not ensure_downloads(*reference):
        return JobPlan(iterations, cancelled=True, idea=idea)
    pause = _make_pause(control, mode=mode, total_iterations=total_iterations, progress_callback=progress_callback)
    caption = mode == "image" and getattr(args, "enhance_format", None) == "json"
    family = video_family(config, model_family) if video and model_family else None
    context = _job_context(args, mode=mode, family=family)
    note_sources = job_note_sources(args, mode=mode)

    def _bind_rewrite(job_context: EnhanceContext) -> Callable[[PromptEnhancer, IterationPlan, Callable[[], bool] | None], tuple[IterationPlan, str | None]]:
        """Return the job's single-iteration rewrite (or idea write) for *job_context*."""
        parts = tuple(getattr(args, "video_parts", None) or ()) if video else ()
        seconds = tuple(part.frames / args.fps for part in parts) if len(parts) > 1 else ()
        if idea:
            triggers = job_triggers(tuple(getattr(args, "lora_paths", None) or ()))
            return _make_idea_writer(config, mode=mode, model_family=model_family, context=job_context, part_seconds=seconds, triggers=triggers)
        later = part_texts(tuple(getattr(args, "next_parts", None) or ()), len(seconds) - 1) if seconds else ()
        return _make_rewriter(config, mode=mode, model_family=model_family, context=job_context, caption=caption, part_seconds=seconds, next_parts=later)

    def _on_phase(phase: str) -> None:
        print_enhancer_phase(phase)
        emit_progress(progress_callback, "enhancer_loading", mode=mode, phase=phase)

    with prompt_enhancer_session.job_enhancer(*reference, on_phase=_on_phase, session=session) as enhancer:
        if prompt_enhancer_session.runs_on_cpu(enhancer):
            _on_phase("cpu")
        if not note_sources.empty:
            context = _with_image_notes(
                enhancer, note_sources, context, mode=mode, read_image=read_image, read_frame=read_frame, memory=note_memory(*reference) if note_memory else None, on_phase=_on_phase
            )
        rewrite = _bind_rewrite(context)
        if control is not None:
            print(f"Commands: [n] skip {'prompt' if idea else 'rewrite'}  [q] quit  [p] pause\n")
        planned, cancelled = _rewrite_all(
            enhancer,
            iterations,
            positions,
            rewrite=rewrite,
            control=control,
            pause=pause,
            mode=mode,
            progress_callback=progress_callback,
            idea=idea,
        )
    used = EnhancerUsed(*reference, tier=enhancer_tier(config, platform_key=sys.platform, model=join_huggingface_revision(*reference)), format="json" if caption else "text")
    # Reached only on the normal paths (success or quit); on an exception close() already freed the enhancer.
    (release_memory or release_enhancer_memory)()
    if not cancelled:
        cancelled = _boundary(control, pause) == "quit"
    if not cancelled and idea and _all_skipped(planned):
        cancelled = True  # the user skipped every write: that is a stop, not a failure
    if cancelled:
        print("\n⏹ Quitting batch...")
        emit_progress(progress_callback, "batch_cancelled", mode=mode, completed_iterations=0, total_iterations=total_iterations)
        return JobPlan(planned, cancelled=True, enhancer=used, idea=idea)
    plan = JobPlan(planned, enhancer=used, idea=idea)
    if idea and not plan.has_rewrites:
        raise RuntimeError(IDEA_NONE_WRITTEN_MESSAGE)
    return _finish(plan, mode=mode, progress_callback=progress_callback)


def print_enhancer_licence(config: dict[str, Any], reference: tuple[str, str | None]) -> None:
    """Print the terms of the enhancer tier *reference* names, before its first download; nothing for a custom model or one on disk."""
    tier = enhancer_tier(config, platform_key=sys.platform, model=join_huggingface_revision(*reference))
    if tier in ENHANCER_TIERS:
        print_licence_notice(enhancer_model_id(tier), lambda: enhancer_plan(*reference))


def _rewrite_all(
    enhancer: PromptEnhancer,
    iterations: tuple[IterationPlan, ...],
    positions: tuple[int, ...],
    *,
    rewrite: Callable[[PromptEnhancer, IterationPlan, Callable[[], bool] | None], tuple[IterationPlan, str | None]],
    control: SkipSignal | None,
    pause: Callable[[], str | None],
    mode: str,
    progress_callback: ProgressCallback | None,
    idea: bool = False,
) -> tuple[tuple[IterationPlan, ...], bool]:
    """Rewrite the iterations at *positions*; return the updated iterations and whether the user quit.

    An *idea* job writes each prompt from the idea (it has no prompt to fall back on).
    """
    planned = list(iterations)
    total = len(positions)
    for index, position in enumerate(positions, start=1):
        action = _boundary(control, pause)
        if action == "quit":
            return tuple(planned), True
        emit_progress(progress_callback, "prompts_enhancing", mode=mode, index=index, total=total)
        print(f"{'Writing' if idea else 'Enhancing'} prompt {index}/{total}...")
        if action == "skip":
            planned[position] = replace(planned[position], enhance_status=EnhanceStatus.SKIPPED)
            continue
        cancelled, stopped = _stop_tracker(control)
        result, message = rewrite(enhancer, planned[position], cancelled)
        if message is None:
            planned[position] = result
            continue
        if stopped():
            # The user stopped the LLM (Next, Quit, or Next followed by Pause): never a failure.
            planned[position] = replace(planned[position], enhance_status=EnhanceStatus.SKIPPED)
            if _after_stop(control, pause) == "quit":
                return tuple(planned), True
            continue
        planned[position] = replace(planned[position], enhance_status=EnhanceStatus.FAILED)
        if idea:
            warnings.warn(f"Could not write prompt {index}/{total} ({message}); that item won't be made.", stacklevel=2)
        else:
            warnings.warn(f"Prompt enhancement failed ({message}); using the original prompt.", stacklevel=2)
        emit_progress(progress_callback, "prompt_enhance_failed", mode=mode, index=index, total=total, message=message)
    return tuple(planned), False


def _with_image_notes(
    enhancer: PromptEnhancer,
    sources: NoteSources,
    context: EnhanceContext,
    *,
    mode: str,
    read_image: Callable[[str], Image.Image],
    read_frame: Callable[[ClipFrame], Image.Image],
    memory: NoteMemory | None,
    on_phase: Callable[[str], None],
) -> EnhanceContext:
    """Return *context* with the enhancer's notes on the job's images, describing each image once.

    An enhancer that can't see images, or an image that can't be described, gives one warning; the context then has no
    note (for an enhancer that can't see) or a blank one (for that image) and the prompts are written without it.
    """
    if not enhancer.sees_images:
        warnings.warn(CANT_SEE_MESSAGE, stacklevel=3)
        return context
    on_phase("describing")
    outcome = describe_sources(enhancer, sources, mode=mode, read_image=read_image, read_frame=read_frame, memory=memory)
    message = unseen_message(outcome)
    if message is not None:
        warnings.warn(message, stacklevel=3)
    return replace(context, notes=outcome.notes)


def _job_context(args: argparse.Namespace, *, mode: str, family: VideoFamily | None = None) -> EnhanceContext:
    """Return the rewrite context for a job from its arguments (frame size or ratio, frames, fps, audio, start image, references, last frame).

    A video job that extends a clip (``args.extend_source``) describes the generation window: the source's displayed
    size and frame rate, the carried plus new frames, and the new frames and the source's prompt for the extend modes.
    A chain (``args.video_parts``) is described by its first part: an Extend chain by part 1's frames, a New chain by
    ``args.num_frames``, which is part 1's length. An idea chain gets the length of each part separately (``run_preflight``
    passes them to the writer); this context only sets the rules that hold for the whole video.
    ``prompt_is_original`` depends on each prompt and is set per iteration (see ``_iteration_context``). The family
    sets how many frames an extension carries.
    """
    no_audio = getattr(args, "no_audio", True)
    # A track is the clip's sound, so the model generates none and the rewrite has no Sound rules.
    track = mode == "video" and getattr(args, "audio_track", None) is not None
    source = getattr(args, "extend_source", None) if mode == "video" else None
    references = len(getattr(args, "reference_paths", None) or ())
    if source is not None:
        # A chain's rewrite is planned for part 1, the length every later part has to match in style.
        chain = getattr(args, "video_parts", None)
        frames = chain[0].frames if chain else args.extend_frames
        return extend_enhance_context(source, frames, no_audio=no_audio, family=family, track=track, references=references)
    return enhance_context(
        mode=mode,
        width=getattr(args, "width", None),
        height=getattr(args, "height", None),
        ratio=getattr(args, "ratio", None),
        frames=getattr(args, "num_frames", None),
        fps=getattr(args, "fps", None),
        audio=not no_audio and not track,
        reference_image=bool(getattr(args, "image_path", None)),
        references=references,
        end_image=bool(getattr(args, "end_image_path", None)),
    )


def _iteration_context(context: EnhanceContext, iteration: IterationPlan) -> EnhanceContext:
    """Return *context* for one iteration: when extending a legacy source, whether its prompt template is still the source's."""
    if not context.extends or context.extract_from is None:
        return context
    return replace(context, prompt_is_original=is_original_prompt(iteration.prompt, context.extract_from))


def _make_rewriter(
    config: dict[str, Any],
    *,
    mode: str,
    model_family: str | None,
    context: EnhanceContext,
    caption: bool = False,
    part_seconds: tuple[float, ...] = (),
    next_parts: tuple[str, ...] = (),
) -> Callable[[PromptEnhancer, IterationPlan, Callable[[], bool] | None], tuple[IterationPlan, str | None]]:
    """Bind the job's word ceiling, context and enhancer options into a single-iteration rewrite function.

    Args:
        caption: Image prompts are rewritten as JSON captions (``--enhance-format json``).
        part_seconds: The length in seconds of each part of a video made in parts (two or more); empty for an image and a one-clip video. Each iteration then writes its
            scene and one action per part with ``enhance_parts``, and carries part 1's action as its prompt and the others in ``enhanced_next_parts``.
        next_parts: The typed texts of parts 2..N (``len(part_seconds) - 1`` of them, blank where a box is empty), with their ``{a|b}`` choices still open; they are
            picked afresh for each iteration. Used only with *part_seconds*.
    """
    ceiling = resolve_enhance_ceiling(config, family=model_family, mode=mode)
    options = enhance_options(config)

    def _rewrite(enhancer: PromptEnhancer, iteration: IterationPlan, cancelled: Callable[[], bool] | None) -> tuple[IterationPlan, str | None]:
        """Return the enhanced iteration, or the unchanged one plus the failure message (never the exception)."""
        shared = dict(
            seed=iteration.seed,
            ceiling=ceiling,
            context=_iteration_context(context, iteration),
            length_cfg=options["length"],
            temperature=options["temperature"],
            max_tokens=options["max_new_tokens"],
            cancelled=cancelled,
        )
        try:
            if mode == "video" and part_seconds:
                actions = (iteration.resolved_prompt, *(expand_random_choices(text) for text in next_parts))
                written = enhance_parts(enhancer, iteration.resolved_scene or "", actions, iteration.enhance, part_seconds=part_seconds, **shared)
                return (
                    replace(
                        iteration,
                        enhanced_prompt=written.actions[0],
                        enhanced_scene=written.scene or None,
                        enhanced_next_parts=written.actions[1:],
                        enhance_status=EnhanceStatus.ENHANCED,
                    ),
                    None,
                )
            if mode == "video":
                if iteration.enhance.parts == "action" and not (iteration.resolved_scene or "").strip():
                    warnings.warn(PARTS_FALLBACK_WARNING, stacklevel=2)
                pair = enhance_video_prompt(enhancer, iteration.resolved_scene, iteration.resolved_prompt, iteration.enhance, **shared)
                if pair.format_fallback:
                    warnings.warn(PAIR_FALLBACK_WARNING, stacklevel=2)
                return replace(iteration, enhanced_prompt=pair.prompt, enhanced_scene=pair.scene or None, enhance_status=EnhanceStatus.ENHANCED), None
            if caption:
                result = enhance_caption(enhancer, iteration.resolved_prompt, iteration.enhance, **shared)
            else:
                result = enhance_prompt(enhancer, iteration.resolved_prompt, iteration.enhance, mode=mode, **shared)
        except Exception as exc:  # noqa: BLE001 - enhancement is optional: any adapter/template failure falls back to the prompt
            return iteration, str(exc) or type(exc).__name__
        return replace(iteration, enhanced_prompt=result.prompt, enhance_status=EnhanceStatus.ENHANCED), None

    return _rewrite


def _make_idea_writer(
    config: dict[str, Any], *, mode: str, model_family: str | None, context: EnhanceContext, part_seconds: tuple[float, ...], triggers: tuple[str, ...]
) -> Callable[[PromptEnhancer, IterationPlan, Callable[[], bool] | None], tuple[IterationPlan, str | None]]:
    """Bind the job's word ceiling, context and enhancer options into a single-iteration write from the idea.

    The writer issues no warnings of its own (``write_from_idea`` does) and never falls back to the idea.
    Each iteration writes with its own seed: its drawn seed, spaced by its run index (``write_from_idea`` uses a seed and
    the next one for its two attempts), so a fixed ``--seed`` still gives every iteration a different prompt.
    *part_seconds* is the length in seconds of each part of a video made in parts (two or more); each iteration then carries the scene,
    part 1's action as its prompt and one written action for each later part in ``enhanced_next_parts``. Empty for an image and a one-clip video.
    *triggers* are the trigger words of the job's LoRAs; each one the iteration's idea holds and the written text lacks is put
    at the start of the written prompt (an image) or scene (a video; its action when there is no scene), so every part of a chain has it.
    """
    ceiling = resolve_enhance_ceiling(config, family=model_family, mode=mode)
    options = enhance_options(config)

    def _write(enhancer: PromptEnhancer, iteration: IterationPlan, cancelled: Callable[[], bool] | None) -> tuple[IterationPlan, str | None]:
        """Return the iteration with its written prompt, or the unchanged one plus the failure message (never the exception)."""
        try:
            result = write_from_idea(
                enhancer,
                iteration.resolved_prompt,
                iteration.enhance,
                mode=mode,
                seed=iteration.seed + 2 * iteration.run_index,
                ceiling=ceiling,
                context=context,
                part_seconds=part_seconds,
                length_cfg=options["length"],
                temperature=options["temperature"],
                max_tokens=options["max_new_tokens"],
                cancelled=cancelled,
            )
        except Exception as exc:  # noqa: BLE001 - a failed write is reported per item; the idea is never used as the prompt
            return iteration, str(exc) or type(exc).__name__
        result = with_idea_triggers(result, idea_triggers(iteration.resolved_prompt, triggers))
        return (
            replace(
                iteration,
                enhanced_prompt=result.prompt,
                enhanced_scene=result.scene or None,
                enhanced_next_parts=result.next_parts,
                enhance_status=EnhanceStatus.ENHANCED,
            ),
            None,
        )

    return _write


def _stop_tracker(control: SkipSignal | None) -> tuple[Callable[[], bool] | None, Callable[[], bool]]:
    """Return the LLM ``cancelled`` callback and a reader for whether it ever stopped the rewrite."""
    if control is None:
        return None, lambda: False
    stopped = False

    def _cancelled() -> bool:
        nonlocal stopped
        if control.check():
            stopped = True
        return stopped

    return _cancelled, lambda: stopped


def _boundary(control: SkipSignal | None, pause: Callable[[], str | None]) -> str | None:
    """Consume the pending control action; return ``"quit"``, ``"skip"`` or ``None`` (pause waits here)."""
    if control is None:
        return None
    action = control.consume()
    if action == "pause":
        action = pause()
    return action if action in ("quit", "skip") else None


def _after_stop(control: SkipSignal | None, pause: Callable[[], str | None]) -> str | None:
    """Consume the action that stopped a rewrite; return ``"quit"`` or ``None`` (a pause waits here)."""
    if control is None:
        return None
    action = control.consume()
    if action == "pause":
        action = pause()
    return "quit" if action == "quit" else None


def _make_pause(control: SkipSignal | None, *, mode: str, total_iterations: int, progress_callback: ProgressCallback | None) -> Callable[[], str | None]:
    """Return a function that pauses the job until resumed and returns the action queued meanwhile."""

    def _pause() -> str | None:
        if control is None:
            return None
        return pause_until_resumed(control, progress_callback=progress_callback, mode=mode, completed_iterations=0, total_iterations=total_iterations)

    return _pause


def _all_skipped(iterations: tuple[IterationPlan, ...]) -> bool:
    """Return whether no rewrite was written and none failed, i.e. the user skipped every one."""
    return not any(iteration.enhance_status in (EnhanceStatus.ENHANCED, EnhanceStatus.FAILED) for iteration in iterations)


def _finish(plan: JobPlan, *, mode: str, progress_callback: ProgressCallback | None) -> JobPlan:
    """Report the rewrite summary (worded for an idea job when ``plan.idea``) and emit ``preflight_finished``; return *plan* unchanged."""
    counts = {status: sum(1 for iteration in plan.iterations if iteration.enhance_status is status) for status in EnhanceStatus}
    requested = sum(1 for iteration in plan.iterations if iteration.enhance is not None)
    enhanced, failed, skipped = counts[EnhanceStatus.ENHANCED], counts[EnhanceStatus.FAILED], counts[EnhanceStatus.SKIPPED]
    if requested:
        print(f"{'Wrote' if plan.idea else 'Enhanced'} {enhanced} of {requested} prompts ({failed} failed, {skipped} skipped).")
    emit_progress(progress_callback, "preflight_finished", mode=mode, total_iterations=len(plan.iterations), enhanced=enhanced, failed=failed, skipped=skipped)
    return plan


def print_enhancer_phase(phase: str) -> None:
    """Print a status line while the enhancer downloads or loads."""
    print(_PHASE_MESSAGES.get(phase, phase))


def release_enhancer_memory() -> None:
    """Free the closed enhancer's accelerator memory; a cleanup failure only warns."""
    try:
        release_accelerator_memory()
    except Exception as exc:  # noqa: BLE001
        warnings.warn(f"Could not release accelerator memory after prompt enhancement: {exc}", stacklevel=2)
