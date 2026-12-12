"""Video batch orchestration — runs × sets × prompts loop for video generation."""

from __future__ import annotations

import argparse
import contextlib
import functools
import logging
import os
import shutil
import tempfile
import time
import warnings
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from zvisiongenerator.core.job_plan import IterationPlan, JobPlan
from zvisiongenerator.core.progress_events import ProgressCallback
from zvisiongenerator.core.progress_events import emit_generation_finished as _emit_generation_finished
from zvisiongenerator.core.progress_events import emit_progress as _emit_progress
from zvisiongenerator.core.progress_events import make_prompt_enhanced_callback as _make_prompt_enhanced_callback
from zvisiongenerator.core.progress_events import make_step_progress_callback as _make_step_progress_callback
from zvisiongenerator.core.progress_events import exception_message as _exception_message
from zvisiongenerator.core.progress_events import run_workflow_with_progress as _run_workflow_with_progress
from zvisiongenerator.core.types import StageOutcome
from zvisiongenerator.core.video_types import AudioTrack, ExtendSpec, VideoGenerationRequest, VideoWorkingArtifacts
from zvisiongenerator.core.workflow import GenerationWorkflow
from zvisiongenerator.job_controls import announce_repeat, announce_retake, pause_until_resumed, seed_range, unwritten_outcome
from zvisiongenerator.utils.enhance_record import planned_enhance_record
from zvisiongenerator.utils.filename import generate_filename, unique_output_path
from zvisiongenerator.utils.interactive import SkipSignal
from zvisiongenerator.utils.provenance import build_video_config_payload, chain_config_payload
from zvisiongenerator.utils.video_cut import sweep_stale_folders
from zvisiongenerator.utils.video_extend import load_extend_source
from zvisiongenerator.utils.video_model_detect import VideoModelInfo
from zvisiongenerator.utils.prompt_compose import expand_random_choices
from zvisiongenerator.utils.video_parts import ExtendPart, clean_part_lines, is_new_chain, part_seed, part_texts
from zvisiongenerator.video_review import NextPart, VideoCancelled, VideoDiscarded, VideoRetaken, VideoSkipped, discard_label, make_video_review, review_start, timed_review
from zvisiongenerator.workflows import build_video_workflow

logger = logging.getLogger(__name__)


def _interruptible_step_callback(step_callback: ProgressCallback | None, skip_signal: SkipSignal) -> ProgressCallback:
    """Wrap *step_callback* so a queued Quit or Next stops the denoising loop at its next step.

    The backends call it from every denoising step; the latent upsample between the two passes runs to completion, so a
    Quit or Next during it applies at the first refinement step. Pause and Repeat apply after the video.

    The step that reports the end of the render (``current_step`` reaches ``total_steps``) never raises, so a Quit or
    Next pressed meanwhile lets the clip be written; the runner applies it after the video. A backend that reports
    only the start and the end of a clip is thereby uninterruptible.
    """

    def _callback(payload: dict[str, Any]) -> None:
        if not payload.get("current_step", 0) >= payload.get("total_steps", 0) > 0:
            pending = skip_signal.pending()
            if pending == "quit":
                raise VideoCancelled
            if pending == "skip":
                raise VideoSkipped
        if step_callback is not None:
            step_callback(payload)

    return _callback


def run_video_batch(
    backend: Any,
    model: Any,
    model_info: VideoModelInfo,
    workflow: GenerationWorkflow,
    prompts_data: dict[str, list[tuple[str, str | None]]],
    config: dict[str, Any],
    args: argparse.Namespace,
    *,
    plan: JobPlan,
    progress_callback: ProgressCallback | None = None,
    skip_signal: SkipSignal | None = None,
) -> str | None:
    """Run the video batch generation loop and return why it produced nothing, or ``None``.

    The controls are those of the image batch; Next and Quit stop the running video at its next step. After a failed
    video Pause is honoured and Repeat dropped; after a Next-stopped video both are dropped.

    With ``args.review``, every clip or part pauses once until *skip_signal* carries a decision: after the half-size render when
    there is an upscale (the backend calls the review), else on the finished clip (the runner calls it). Approve goes on (with the
    upscale, or to the next part, or saves the clip). Retake makes the same clip or part again with a new seed, and the edited
    prompt when the decision carries one. The third action and Next end the video (``generation_finished`` with status ``skipped``,
    not a failure), keeping the parts before the one under review; Quit cancels the batch. Without an upscale a single clip and
    part 1 are made in a hidden folder and become visible only on Approve.

    A job whose ``args.video_parts`` holds more than one part makes each video in that many parts: part 1 as the job's
    kind (a New clip or an Extend of the source), every later part an Extend of the file the earlier parts made. The
    parts each write a new file (the earlier parts joined with the new one) in a hidden folder private to the video; at the
    end the newest finished part is copied out as the one video. Quit and Next stop the running part; Pause waits between
    parts; Repeat remakes the whole video after its last part. A part that fails ends the video with ``Part k of N failed: ...``
    and keeps the parts made so far as the video. The events of a part carry ``part`` and ``n_parts``, and ``part_finished``
    (with the private ``part_path``) follows each part.

    Args:
        backend: Video backend instance (satisfies VideoBackend Protocol).
        model: Loaded model handle from backend.load_model().
        model_info: VideoModelInfo from detect_video_model().
        workflow: Built GenerationWorkflow from build_video_workflow() (``enhance=plan.has_rewrites``).
        prompts_data: Dict of set_name -> list of (prompt, negative_prompt) tuples.
        config: Loaded config.yaml dict.
        args: Parsed video CLI arguments.
        plan: Preflight plan with one iteration per run x prompt (seeds, resolved and enhanced prompts).
        progress_callback: Receives structured progress events.
        skip_signal: Control signal of the job; its queued actions and, with a review, its decisions are honoured.

    Returns:
        The last failure's message (or ``"Video generation failed."``) when no video was saved and at least one
        failed, even if other clips were skipped. ``None`` when at least one video was saved, when nothing failed
        (every clip saved or skipped) or when the batch was cancelled.

    Raises:
        ValueError: When *plan* was cancelled or does not match the batch size, or a review is requested without
            *skip_signal*.
        RuntimeError: When *plan*'s iteration order differs from the batch loop.
    """
    extend = _extend_spec(args)
    parts = tuple(getattr(args, "video_parts", None) or ())
    chained = bool(parts)
    # The Extend parts after part 1: an Extend job's own workflow, or for a New chain the Extend workflow built from the same arguments.
    extend_workflow = build_video_workflow(args, enhance=plan.has_rewrites, extend=True) if is_new_chain(args) else workflow
    if chained and extend is not None:
        extend = replace(extend, frames=parts[0].frames)
    total_prompts = sum(len(p) for p in prompts_data.values())
    total_iterations = args.runs * total_prompts
    plan.require_runnable(total_iterations)
    with_review = bool(getattr(args, "review", False))
    if with_review and skip_signal is None:
        raise ValueError("A review needs a skip_signal to carry the decision.")
    if total_iterations == 0:
        print("No active prompt sets found. Exiting.")
        _emit_progress(progress_callback, "batch_completed", mode="video", total_iterations=0, completed_iterations=0)
        return None

    skip = skip_signal or SkipSignal()
    seed_min, seed_max = seed_range(config)
    ran_iterations = 0
    completed_iterations = 0
    batch_start = time.time()
    gen_times: list[float] = []
    successful_generations = 0
    repeats = 0
    failed_generations = 0
    last_failure: str | None = None
    skipped_generations = 0

    print(f"Total video iterations to run: {total_iterations}\n")
    _emit_progress(progress_callback, "batch_started", mode="video", total_iterations=total_iterations, total_runs=args.runs)

    for run_idx in range(args.runs):
        for set_name, prompts in prompts_data.items():
            for prompt_idx, (prompt, _) in enumerate(prompts):
                ran_iterations += 1
                avg = sum(gen_times) / len(gen_times) if gen_times else None
                remaining = total_iterations - ran_iterations + 1
                eta = avg * remaining if avg is not None else None

                planned = plan.iteration_for(ran_iterations, run_index=run_idx, set_name=set_name, prompt_index=prompt_idx)
                seed = planned.seed
                _emit_progress(
                    progress_callback,
                    "prompt_started",
                    mode="video",
                    run_index=run_idx,
                    total_runs=args.runs,
                    ran_iterations=ran_iterations,
                    total_iterations=total_iterations,
                    set_name=set_name,
                    prompt_index=prompt_idx,
                    total_prompts=len(prompts),
                    prompt=prompt,
                    seed=seed,
                    enhance_status=planned.enhance_status.value,
                    elapsed_secs=time.time() - batch_start,
                    avg_secs=avg,
                    eta_secs=eta,
                )

                eta_str = f"  ETA: {eta:.0f}s" if eta is not None else ""
                print(f"\n[{ran_iterations}/{total_iterations}] Run {run_idx + 1}/{args.runs} | Set: {set_name} | Prompt {prompt_idx + 1}/{len(prompts)}{eta_str}")

                if not plan.has_prompt(planned):
                    status, message = unwritten_outcome(planned)
                    _emit_generation_finished(
                        progress_callback,
                        event_context={
                            "mode": "video",
                            "run_index": run_idx,
                            "total_runs": args.runs,
                            "ran_iterations": ran_iterations,
                            "total_iterations": total_iterations,
                            "set_name": set_name,
                            "prompt_index": prompt_idx,
                            "total_prompts": len(prompts),
                            "prompt": prompt,
                            "seed": seed,
                        },
                        status=status,
                        message=message,
                    )
                    print(f"  {message}")
                    if status == "failed":
                        failed_generations += 1
                    else:
                        skipped_generations += 1
                    completed_iterations += 1
                    continue

                attempt = 0
                edit: _EditedPrompt | None = None
                while True:
                    # Honour Pause and Quit queued before this attempt (e.g. during the model load); Next and Repeat
                    # have no video to act on yet and are dropped.
                    pending_action = skip.consume()
                    if pending_action == "pause":
                        pending_action = pause_until_resumed(skip, progress_callback=progress_callback, mode="video", completed_iterations=completed_iterations, total_iterations=total_iterations)
                    if pending_action == "quit":
                        _emit_cancelled(progress_callback, completed_iterations, total_iterations)
                        return None

                    attempt += 1
                    _emit_progress(
                        progress_callback,
                        "generation_started",
                        mode="video",
                        run_index=run_idx,
                        total_runs=args.runs,
                        ran_iterations=ran_iterations,
                        total_iterations=total_iterations,
                        set_name=set_name,
                        prompt_index=prompt_idx,
                        total_prompts=len(prompts),
                        # A single clip made again with an edited prompt shows that text, not the first take's rewrite.
                        **({"prompt": edit.drawn, "enhanced_prompt": ""} if edit is not None and edit.drawn is not None and not chained else {"prompt": prompt}),
                        seed=seed,
                        elapsed_secs=time.time() - batch_start,
                        avg_secs=avg,
                        eta_secs=eta,
                    )

                    if chained:
                        print(f"  {args.width}x{args.height}, {_chain_frames(parts, extend)} frames in {len(parts)} parts, seed={seed}")
                    elif extend is not None:
                        print(f"  {args.width}x{args.height}, +{extend.frames} frames from {extend.original_path.name}, seed={seed}")
                    else:
                        print(f"  {args.width}x{args.height}, {args.num_frames} frames, seed={seed}")
                    if args.upscale:
                        print("  Upscale: 2x" + (" (review)" if with_review else ""))
                    if getattr(args, "no_audio", False):
                        print("  Audio: off")

                    step_context = {
                        "mode": "video",
                        "run_index": run_idx,
                        "total_runs": args.runs,
                        "ran_iterations": ran_iterations,
                        "total_iterations": total_iterations,
                        "set_name": set_name,
                        "prompt_index": prompt_idx,
                        "total_prompts": len(prompts),
                    }
                    next_parts, next_parts_input = _chain_texts(planned, args, chained=chained, idea=plan.idea)
                    request = VideoGenerationRequest(
                        backend=backend,
                        model=model,
                        prompt=prompt,
                        model_name=getattr(args, "model_name", None) or getattr(args, "model", None),
                        filename_base=set_name,
                        model_family=model_info.family,
                        lora_paths=getattr(args, "lora_paths", None) or [],
                        lora_weights=getattr(args, "lora_weights", None) or [],
                        width=args.width,
                        height=args.height,
                        num_frames=args.num_frames,
                        fps=getattr(args, "fps", None),
                        seed=seed,
                        steps=args.steps,
                        step_callback=_interruptible_step_callback(
                            _make_step_progress_callback(progress_callback, **step_context, **({"part": 1, "n_parts": len(parts)} if chained else {})),
                            skip,
                        ),
                        image_path=getattr(args, "image_path", None),
                        end_image_path=getattr(args, "end_image_path", None),
                        reference_paths=tuple(getattr(args, "reference_paths", None) or ()),
                        upscale=getattr(args, "upscale", None),
                        upscale_steps=getattr(args, "upscale_steps", None),
                        no_audio=getattr(args, "no_audio", False),
                        audio_track=getattr(args, "audio_track", None),
                        output_dir=args.output,
                        output_format=getattr(args, "format", "mp4"),
                        resolved_prompt=planned.resolved_prompt,
                        enhanced_prompt=planned.enhanced_prompt,
                        scene=planned.scene,
                        resolved_scene=planned.resolved_scene,
                        enhanced_scene=planned.enhanced_scene,
                        scene_input=getattr(args, "scene_input", None),
                        prompt_input=getattr(args, "prompt_input", None),
                        enhance_record=planned_enhance_record(planned, plan.enhancer, mode="video", idea=plan.idea) or getattr(args, "enhance_record", None),
                        extend=extend,
                        next_parts=next_parts,
                        next_parts_input=next_parts_input,
                        on_prompt_enhanced=None
                        if chained  # its events carry the text of their own part instead
                        else _make_prompt_enhanced_callback(
                            progress_callback,
                            mode="video",
                            run_index=run_idx,
                            ran_iterations=ran_iterations,
                            total_iterations=total_iterations,
                            set_name=set_name,
                            prompt_index=prompt_idx,
                            seed=seed,
                        ),
                    )
                    if edit is not None:
                        request = _with_edited_prompt(request, edit)
                    review_factory = (
                        functools.partial(
                            make_video_review,
                            skip,
                            progress_callback=progress_callback,
                            ran_iterations=ran_iterations,
                            attempt=attempt,
                            completed_iterations=completed_iterations,
                            total_iterations=total_iterations,
                            upscale=bool(request.upscale),
                        )
                        if with_review
                        else None
                    )
                    if review_factory is not None and not chained:
                        review = review_factory(
                            prompt=_sent_action(request),
                            scene=request.sent_scene,
                            start=review_start(extend, num_frames=request.num_frames, upscale=bool(request.upscale)),
                            discard_label=discard_label(1, extend is not None),
                        )
                        request = replace(request, review=review)
                    artifacts = VideoWorkingArtifacts()
                    event_context = {
                        "mode": "video",
                        "run_index": run_idx,
                        "total_runs": args.runs,
                        "ran_iterations": ran_iterations,
                        "total_iterations": total_iterations,
                        "set_name": set_name,
                        "prompt_index": prompt_idx,
                        "total_prompts": len(prompts),
                        # A chained job's events carry the prompt of their own part instead (see ``_run_parts``); a clip made again with an edited
                        # prompt shows that text.
                        **({} if chained else {"prompt": prompt if edit is None else request.shown_prompt}),
                        "seed": seed,
                    }
                    next_stopped = False
                    started = time.monotonic()
                    final_request = request
                    try:
                        if chained:
                            outcome, final_request = _run_parts(
                                parts,
                                request,
                                artifacts,
                                workflow=workflow,
                                extend_workflow=extend_workflow,
                                progress_callback=progress_callback,
                                skip=skip,
                                event_context=event_context,
                                step_context=step_context,
                                seeds=(seed_min, seed_max),
                                completed_iterations=completed_iterations,
                                total_iterations=total_iterations,
                                longest_part=getattr(args, "longest_part", None),
                                review=review_factory,
                            )
                        elif review_factory is not None and not request.upscale:
                            outcome = _run_reviewed_clip(workflow, request, artifacts, progress_callback=progress_callback, event_context=event_context)
                        else:
                            outcome = _run_workflow_with_progress(
                                workflow,
                                request,
                                artifacts,
                                progress_callback=progress_callback,
                                event_context=event_context,
                            )
                    except VideoCancelled:
                        print("\n⏹ Video cancelled.")
                        _print_partial_video(artifacts)
                        if artifacts.video_path is not None:
                            _emit_generation_finished(
                                progress_callback,
                                event_context=event_context,
                                status="skipped",
                                generation_time=artifacts.generation_time,
                                output_path=str(artifacts.video_path),
                            )
                        _emit_cancelled(progress_callback, completed_iterations, total_iterations)
                        return None
                    except VideoRetaken as retaken:
                        # The take is thrown away and the same video is made again: the next attempt, not a finished item. An edited prompt
                        # or scene stays for the attempts after it, with its choices drawn once.
                        seed = announce_retake(seed_min=seed_min, seed_max=seed_max)
                        edit = _merge_edit(edit, retaken)
                        continue
                    except (VideoDiscarded, VideoSkipped) as stop:
                        next_stopped = isinstance(stop, VideoSkipped)
                        # A discard in a later part leaves the finished ones as the video, so only a discard that saved nothing says "discarded".
                        if next_stopped:
                            print("  Video skipped.")
                        elif artifacts.video_path is None:
                            print("  Video discarded.")
                        _print_partial_video(artifacts)
                        outcome = StageOutcome.skipped
                        skipped_generations += 1
                        # A discarded clip took real time, so it counts toward the ETA (without the wait for the
                        # decision); the partial time of a Next-stopped video does not.
                        artifacts.generation_time = time.monotonic() - started - artifacts.review_wait
                    except Exception as exc:
                        logger.exception("Video generation failed")
                        warnings.warn(f"Video generation failed: {exc}", stacklevel=2)
                        artifacts.failure_message = _exception_message(str(exc)) or type(exc).__name__
                        outcome = StageOutcome.failed
                    completed_iterations += 1

                    if outcome is StageOutcome.success:
                        successful_generations += 1
                        gen_times.append(artifacts.generation_time)
                        print(f"  Video saved: {artifacts.video_path}  ({artifacts.generation_time:.1f}s)")
                        if request.audio_track is not None:
                            print(f"  Audio track: {os.path.basename(request.audio_track.path)} {_track_range(request, final_request)}")
                        _emit_generation_finished(
                            progress_callback,
                            event_context={**event_context, "prompt": request.shown_prompt} if chained else event_context,
                            status="success",
                            filename=artifacts.filename,
                            generation_time=artifacts.generation_time,
                            output_path=str(artifacts.video_path) if artifacts.video_path is not None else None,
                        )
                    elif outcome is StageOutcome.skipped:
                        if not next_stopped:
                            gen_times.append(artifacts.generation_time)
                        _emit_generation_finished(
                            progress_callback,
                            event_context=event_context,
                            status="skipped",
                            generation_time=artifacts.generation_time,
                            output_path=str(artifacts.video_path) if artifacts.video_path is not None else None,
                        )
                    elif outcome is StageOutcome.failed:
                        print("  Video generation failed.")
                        _print_partial_video(artifacts)
                        failed_generations += 1
                        last_failure = artifacts.failure_message or "Video generation failed."
                        _emit_generation_finished(
                            progress_callback,
                            event_context=event_context,
                            status="failed",
                            message=last_failure,
                            output_path=str(artifacts.video_path) if artifacts.video_path is not None else None,
                        )

                    # Quit always wins. Pause also follows a failed or discarded video, Repeat a saved or discarded one;
                    # a Next-stopped video drops both.
                    action = skip.consume()
                    if action == "pause" and not next_stopped:
                        action = pause_until_resumed(skip, progress_callback=progress_callback, mode="video", completed_iterations=completed_iterations, total_iterations=total_iterations)
                        if action != "quit":
                            break
                    if action == "quit":
                        _emit_cancelled(progress_callback, completed_iterations, total_iterations)
                        return None
                    if action != "repeat" or next_stopped or outcome is StageOutcome.failed:
                        break
                    repeats += 1
                    edit = None  # a Repeat makes the video again from the prompts as submitted
                    seed = announce_repeat(progress_callback, mode="video", completed_iterations=completed_iterations, total_iterations=total_iterations, seed_min=seed_min, seed_max=seed_max)

    total_time = time.time() - batch_start
    total_attempts = total_iterations + repeats
    notes = f", {skipped_generations} skipped" if skipped_generations else ""
    print(f"\nBatch complete: {successful_generations}/{total_attempts} videos generated{notes} in {total_time:.1f}s")
    batch_failed = successful_generations == 0 and failed_generations > 0
    terminal_extra = {"message": last_failure} if batch_failed and last_failure else {}
    _emit_progress(
        progress_callback,
        "batch_failed" if batch_failed else "batch_completed",
        mode="video",
        completed_iterations=completed_iterations,
        total_iterations=total_attempts,
        total_time=total_time,
        **terminal_extra,
    )
    return (last_failure or "Video generation failed.") if batch_failed else None


_CONTROL_EXCEPTIONS = (VideoCancelled, VideoSkipped, VideoDiscarded, VideoRetaken)

# Builds the review of one clip or part from its ``prompt``, ``scene``, ``start`` and ``discard_label`` (``make_video_review`` with the iteration's own arguments).
ReviewFactory = Callable[..., Callable[[Path], None]]


@dataclass(frozen=True)
class _EditedPrompt:
    """What the retakes of a single clip or part 1 changed: the prompt and the scene, each ``None`` while unchanged.

    ``drawn`` and ``scene`` are the texts with their ``{a|b}`` choices made, once, when the retake happened.
    """

    text: str | None = None
    drawn: str | None = None
    scene: str | None = None


def _merge_edit(edit: _EditedPrompt | None, retaken: VideoRetaken) -> _EditedPrompt | None:
    """Return *edit* with what *retaken* changed; a text the retake leaves out stays as *edit* had it, and a new one has its choices drawn here."""
    if retaken.prompt is None and retaken.scene is None:
        return edit
    earlier = edit or _EditedPrompt()
    text, drawn = (earlier.text, earlier.drawn) if retaken.prompt is None else (retaken.prompt, expand_random_choices(retaken.prompt))
    scene = earlier.scene if retaken.scene is None else expand_random_choices(retaken.scene)
    return _EditedPrompt(text, drawn, scene)


def _with_edited_prompt(request: VideoGenerationRequest, edit: _EditedPrompt) -> VideoGenerationRequest:
    """Return *request* with *edit* applied.

    An edited prompt replaces the planned rewrite and your own text; the scene stays as sent. An edited scene replaces the sent one, rewrite
    included, and the action stays as it is. Your own scene text is the edit when the request keeps your own prompt text (a rewrite made
    before the job), so Reuse puts it in the own Scene box.
    """
    if edit.text is not None:
        request = replace(request, prompt=edit.text, resolved_prompt=edit.drawn, enhanced_prompt=None, prompt_input=None)
    if edit.scene is None:
        return replace(request, resolved_scene=request.sent_scene, enhanced_scene=None)
    return replace(
        request,
        scene=edit.scene,
        resolved_scene=edit.scene,
        enhanced_scene=None,
        scene_input=edit.scene if request.prompt_input is not None else None,
    )


def _sent_action(request: VideoGenerationRequest) -> str:
    """Return the action part 1 of *request* sends: the enhanced one when there is one, else the resolved one."""
    if request.enhanced_prompt is not None:
        return request.enhanced_prompt
    return request.resolved_prompt if request.resolved_prompt is not None else request.prompt


# Hidden (the gallery skips ``.ziv-tmp-`` names) folder in the save folder that holds the parts of one video while it is made; the process id follows the prefix.
_CHAIN_FOLDER_PREFIX = ".ziv-tmp-chain-"


def _print_partial_video(artifacts: VideoWorkingArtifacts) -> None:
    """Print where the video is when a video that stopped or failed was still saved (a chain keeps its newest finished part)."""
    if artifacts.video_path is not None:
        print(f"  Video saved: {artifacts.video_path}")


def _chain_frames(parts: tuple[ExtendPart, ...], extend: ExtendSpec | None) -> str:
    """Return the frames a chain adds, as the job states them: ``+480`` for an Extend chain, ``481`` for a New one."""
    total = sum(part.frames for part in parts)
    return f"+{total}" if extend is not None else str(total)


def _chain_texts(planned: IterationPlan, args: Any, *, chained: bool, idea: bool) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return the texts parts 2..N of a chained iteration send, and your own text for each box when they were enhanced; ``((), ())`` for one clip.

    Texts written for the iteration (an idea's, or Enhance's at job time) are sent in place of the typed ``args.next_parts``, which are then
    the own text, except for an idea, which has none. Otherwise the texts are ``args.next_parts`` with the ``args.next_parts_input`` the form
    sent along with them.
    """
    if not chained:
        return (), ()
    typed = tuple(getattr(args, "next_parts", None) or ())
    if planned.enhanced_next_parts:
        return planned.enhanced_next_parts, () if idea else typed
    return typed, tuple(getattr(args, "next_parts_input", None) or ())


def _run_parts(
    parts: tuple[ExtendPart, ...],
    request: VideoGenerationRequest,
    artifacts: VideoWorkingArtifacts,
    *,
    workflow: GenerationWorkflow,
    extend_workflow: GenerationWorkflow,
    progress_callback: ProgressCallback | None,
    skip: SkipSignal,
    event_context: dict[str, Any],
    step_context: dict[str, Any],
    seeds: tuple[int, int],
    completed_iterations: int,
    total_iterations: int,
    longest_part: float | None = None,
    review: ReviewFactory | None = None,
) -> tuple[StageOutcome, VideoGenerationRequest]:
    """Make one video in parts: part 1 on *workflow*, every later part an Extend of the file the earlier ones made.

    Every part writes ``part-k`` in a hidden folder made inside the save folder; part 1 is *request* as it stands, each later
    part joins the newest part with its new frames, embeds the chain's record once and is the next part's source. The folder
    is private to the video. When the chain ends (it finishes, fails, is stopped or is interrupted) and part 1 finished, the
    newest finished part is copied to a new visible file, which is the video; the folder is then removed. A failure of part 1
    saves nothing. The source an Extend chain started from is never touched.

    Pause waits before a part, Quit and Next stop the video there (``VideoCancelled`` / ``VideoSkipped``), a retake in a part after the first makes that part again with a new seed (``VideoRetaken``) and Repeat stays
    queued for the batch. The control exceptions of a part pass through. A failed stage ends the video as ``failed`` with
    ``Part k of N failed: reason``; any other error is raised as a ``RuntimeError`` with that message for the batch loop's
    handler, which fails the video the same way.

    Raises:
        RuntimeError: ``Part k of N failed: reason`` when a part raises an error that is not a control exception, or the
            newest part could not be saved as the video.

    Args:
        parts: The parts of the video, at least two.
        request: Part 1's request.
        artifacts: Part 1's artifacts; on return they hold the saved video as ``video_path`` and its name (``None`` when part 1
            failed), the summed generation time and, for a failure, the message.
        workflow: Runs part 1.
        extend_workflow: Runs the Extend parts after part 1.
        progress_callback: Receives the events of every part and ``part_finished``.
        skip: The job's control signal.
        event_context: The iteration's event context, without a prompt; each part adds ``part``, ``n_parts`` and its own ``prompt``
            (``shown_prompt`` of its request, so the choices made for it are shown, not its template).
        step_context: The iteration's step-event context (the keys of ``make_step_progress_callback``).
        seeds: The ``(seed_min, seed_max)`` the part seeds wrap in.
        completed_iterations: Finished iterations, for the pause events.
        total_iterations: Iterations in the batch.
        longest_part: The Longest part in seconds the parts were planned under, recorded in the video; ``None`` without one.
        review: Builds the review of a part (``make_video_review`` with the iteration's own arguments); ``None`` for a job
            without Review. It builds every part's review, part 1's included, each with the next part's text when there is one;
            part 1's is set on its request, so the backend finds it as it does every later part's. Without an upscale the runner
            calls each part's review after the part succeeds and before it becomes the newest part; with one the backend calls it.
            The text a part is approved with for the next part replaces that part's text only, and the saved record holds it.
            A scene a part is approved or retaken with replaces the scene of the later parts (from the next one, or from the retaken one); the saved
            record holds the scenes of parts 2..N as ``next_scenes`` once one changed.

    Returns:
        The outcome and the last request that ran (the end of the audio track range).
    """
    count = len(parts)
    texts = list(part_texts(request.next_parts, count - 1))
    # The scene each part after part 1 is sent, drawn; a review changes the ones from its part on.
    scenes = [request.sent_scene] * (count - 1)
    scenes_changed = False
    # Your own text per box, kept in step with *texts* when the record holds one; an edited prompt replaces both entries.
    inputs = list(part_texts(request.next_parts_input, count - 1)) if request.next_parts_input else None
    edited = False
    extends = request.extend is not None
    by_runner = review is not None and not request.upscale
    save_dir = Path(request.output_dir)
    suffix = f".{request.output_format}"
    folder = _make_hidden_folder(save_dir)
    newest: Path | None = None
    try:
        first_next = NextPart(texts[0])
        first_review = (
            None
            if review is None
            else review(
                prompt=_sent_action(request),
                scene=request.sent_scene,
                start=review_start(request.extend, num_frames=request.num_frames, upscale=bool(request.upscale)),
                discard_label=discard_label(1, extends),
                next_part=first_next,
            )
        )
        first_request = replace(request, output_dir=str(folder), filename=f"part-1{suffix}", review=first_review)
        print(_part_line(1, count, parts[0], request.seed, extends=extends))
        with _part_errors(1, count):
            outcome = _run_workflow_with_progress(
                workflow, first_request, artifacts, progress_callback=progress_callback, event_context={**event_context, "prompt": first_request.shown_prompt, "part": 1, "n_parts": count}
            )
        if outcome is not StageOutcome.success:
            _label_failure(artifacts, 1, count, outcome)
            return outcome, request
        if by_runner:
            with _part_errors(1, count):
                timed_review(first_request.review, artifacts)(Path(artifacts.video_path))
        edited = _apply_next_edit(first_next, texts, inputs, 0)
        scenes_changed = _apply_scene_edit(scenes, first_next.edited_scene, 0)
        newest = Path(artifacts.video_path)
        first = build_video_config_payload(first_request, artifacts)
        spent = artifacts.generation_time
        done = parts[0].frames
        last = request
        _emit_part_finished(progress_callback, event_context, 1, count, newest)
        for index, part in enumerate(parts[1:], start=2):
            seed = part_seed(request.seed, index, *seeds)
            # The choices of a text are made once, so a plain retake changes only the seed.
            action = expand_random_choices(texts[index - 2])
            take = 1
            while True:
                next_part = NextPart(texts[index - 1]) if index < count else None
                _between_parts(skip, progress_callback=progress_callback, part=index, count=count, completed_iterations=completed_iterations, total_iterations=total_iterations)
                part_artifacts = VideoWorkingArtifacts()
                try:
                    with _part_errors(index, count):
                        source = replace(load_extend_source(newest), prompt=None)
                        step_callback = _interruptible_step_callback(_make_step_progress_callback(progress_callback, **step_context, part=index, n_parts=count), skip)
                        # Every take has its own file: a browser may still hold the one before it open, and Windows cannot replace that.
                        last = _part_request(
                            request,
                            part,
                            source=source,
                            folder=folder,
                            name=f"part-{index}{suffix}" if take == 1 else f"part-{index}-{take}{suffix}",
                            done=done,
                            seed=seed,
                            action=action,
                            scene=scenes[index - 2],
                            step_callback=step_callback,
                        )
                        record = _chain_record(
                            first,
                            frame_count=source.frame_count + part.frames,
                            audio_track_end=last.audio_track_end,
                            earlier_time=spent,
                            parts=index,
                            extend_frames=done + part.frames if extends else None,
                            longest_part=longest_part,
                            next_parts=clean_part_lines(texts) if edited else None,
                            next_parts_input=clean_part_lines(inputs) if edited and inputs is not None else None,
                            next_scenes=tuple(scenes) if scenes_changed else None,
                        )
                        part_review = (
                            None
                            if review is None
                            else review(
                                prompt=action,
                                scene=scenes[index - 2],
                                start=review_start(last.extend, num_frames=last.num_frames, upscale=bool(last.upscale)),
                                discard_label=discard_label(index, extends),
                                next_part=next_part,
                            )
                        )
                        last = replace(last, record=record, review=part_review)
                        print(_part_line(index, count, part, last.seed, extends=True))
                        outcome = _run_workflow_with_progress(
                            extend_workflow, last, part_artifacts, progress_callback=progress_callback, event_context={**event_context, "prompt": last.shown_prompt, "part": index, "n_parts": count}
                        )
                        if outcome is StageOutcome.success and by_runner:
                            timed_review(part_review, part_artifacts)(folder / last.filename)
                except VideoRetaken as retaken:
                    # Only this part is made again, with a new seed and the edited prompt, if any; the finished parts and the later texts stay.
                    # An edited scene goes to this part and every later one.
                    seed = announce_retake(seed_min=seeds[0], seed_max=seeds[1])
                    scenes_changed = _apply_scene_edit(scenes, retaken.scene, index - 2) or scenes_changed
                    if retaken.prompt is not None:
                        texts[index - 2] = retaken.prompt
                        if inputs is not None:
                            inputs[index - 2] = retaken.prompt
                        action = expand_random_choices(retaken.prompt)
                        edited = True
                    take += 1
                    continue
                finally:
                    # The wait of every take, also one that ends in a retake or a stop, stays out of the video's time.
                    artifacts.review_wait += part_artifacts.review_wait
                break
            if outcome is not StageOutcome.success:
                artifacts.failure_message = part_artifacts.failure_message
                artifacts.generation_time = spent
                _label_failure(artifacts, index, count, outcome)
                return outcome, last
            edited = _apply_next_edit(next_part, texts, inputs, index - 1) or edited
            scenes_changed = _apply_scene_edit(scenes, next_part.edited_scene if next_part is not None else None, index - 1) or scenes_changed
            newest = folder / last.filename
            spent += part_artifacts.generation_time
            done += part.frames
            _emit_part_finished(progress_callback, event_context, index, count, newest)
        artifacts.generation_time = spent
        return StageOutcome.success, last
    finally:
        try:
            _save_newest(newest, artifacts, request, save_dir=save_dir, suffix=suffix)
        finally:
            shutil.rmtree(folder, ignore_errors=True)


def _apply_next_edit(next_part: NextPart | None, texts: list[str], inputs: list[str] | None, slot: int) -> bool:
    """Put the text a part was approved with for the next part at *slot* of *texts* (and of *inputs*); return whether there was one.

    The review leaves the text in *next_part* because a backend calls the review in the middle of its workflow and ignores what
    it returns.
    """
    if next_part is None or next_part.edited is None:
        return False
    texts[slot] = next_part.edited
    if inputs is not None:
        inputs[slot] = next_part.edited
    return True


def _apply_scene_edit(scenes: list[str], scene: str | None, start: int) -> bool:
    """Set *scene*, its ``{a|b}`` choices drawn once, on every entry of *scenes* from *start*; return whether there was one.

    The review leaves the scene in ``NextPart.edited_scene`` or ``VideoRetaken.scene`` (``None`` keeps the scenes), and a blank scene is a change too.
    """
    if scene is None:
        return False
    scenes[start:] = [expand_random_choices(scene)] * len(scenes[start:])
    return True


def _make_hidden_folder(save_dir: Path) -> Path:
    """Return a new hidden folder in *save_dir* (made when it does not exist yet) that holds the files of one video until one of them is saved."""
    save_dir.mkdir(parents=True, exist_ok=True)
    # A process makes one video at a time, so an earlier folder of this process is a leftover (a file still locked when it was removed); so is a killed process's.
    sweep_stale_folders(save_dir, _CHAIN_FOLDER_PREFIX, own=True)
    return Path(tempfile.mkdtemp(dir=save_dir, prefix=f"{_CHAIN_FOLDER_PREFIX}{os.getpid()}-"))


def _save_newest(newest: Path | None, artifacts: VideoWorkingArtifacts, request: VideoGenerationRequest, *, save_dir: Path, suffix: str) -> None:
    """Copy *newest*, the file in the hidden folder that is the video, to a new visible name and make it the video of *artifacts*.

    The copy is a byte copy, so everything the file carries (its record, the data of an Extend) stays. With no *newest* the video
    has no file, and nothing names the hidden folder.

    Raises:
        RuntimeError: If the copy fails.
    """
    if newest is None:
        artifacts.video_path = artifacts.filename = None
        return
    video = unique_output_path(save_dir, generate_filename(request.filename_base), suffix)
    try:
        shutil.copyfile(newest, video)
    except OSError as exc:
        raise RuntimeError(f"the video could not be saved as {video.name} ({exc})") from exc
    artifacts.video_path, artifacts.filename = video, video.name


def _run_reviewed_clip(
    workflow: GenerationWorkflow,
    request: VideoGenerationRequest,
    artifacts: VideoWorkingArtifacts,
    *,
    progress_callback: ProgressCallback | None,
    event_context: dict[str, Any],
) -> StageOutcome:
    """Make one clip without an upscale, review it, and save it only on Approve.

    The clip is made in a hidden folder in the save folder and reviewed there. On Approve it is copied to a new visible file, which is
    the video; with any other decision, or a failure, nothing is saved and ``artifacts.video_path`` is ``None``. The folder is removed
    at the end. The control exceptions of the review pass through.
    """
    save_dir = Path(request.output_dir)
    suffix = f".{request.output_format}"
    folder = _make_hidden_folder(save_dir)
    approved: Path | None = None
    try:
        outcome = _run_workflow_with_progress(workflow, replace(request, output_dir=str(folder), filename=f"clip{suffix}"), artifacts, progress_callback=progress_callback, event_context=event_context)
        if outcome is StageOutcome.success:
            clip = Path(artifacts.video_path)
            timed_review(request.review, artifacts)(clip)
            approved = clip
        return outcome
    finally:
        try:
            _save_newest(approved, artifacts, request, save_dir=save_dir, suffix=suffix)
        finally:
            shutil.rmtree(folder, ignore_errors=True)


def _part_line(index: int, count: int, part: ExtendPart, seed: int, *, extends: bool) -> str:
    """Return the line printed when part *index* of *count* starts."""
    return f"  Part {index} of {count}: {'+' if extends else ''}{part.frames} frames, seed={seed}"


@contextlib.contextmanager
def _part_errors(index: int, count: int) -> Iterator[None]:
    """Name part *index* of *count* in an error raised while it is made; the control exceptions pass through unchanged.

    The batch loop handles the renamed error as it handles any failed video: it logs it, warns and fails the video.
    """
    try:
        yield
    except _CONTROL_EXCEPTIONS:
        raise
    except Exception as exc:
        raise RuntimeError(f"Part {index} of {count} failed: {exc}") from exc


def _label_failure(artifacts: VideoWorkingArtifacts, index: int, count: int, outcome: StageOutcome) -> None:
    """Name the part in the message of a failed *outcome*; a skipped one has none."""
    if outcome is StageOutcome.failed:
        artifacts.failure_message = f"Part {index} of {count} failed: {artifacts.failure_message or 'no video was made'}"


def _between_parts(skip: SkipSignal, *, progress_callback: ProgressCallback | None, part: int, count: int, completed_iterations: int, total_iterations: int) -> None:
    """Act on a control queued before part *part* starts.

    Pause waits for a resume, Quit raises ``VideoCancelled`` and Next ``VideoSkipped``. Repeat is left queued for the
    batch, which acts on it after the last part.
    """
    if skip.pending() not in {"pause", "quit", "skip"}:
        return
    action = skip.consume()
    if action == "pause":
        print(f"  Resumes with part {part} of {count}")
        action = pause_until_resumed(skip, progress_callback=progress_callback, mode="video", completed_iterations=completed_iterations, total_iterations=total_iterations)
    if action == "quit":
        raise VideoCancelled
    if action == "skip":
        raise VideoSkipped
    if action == "repeat":
        skip.queue_action("repeat")


def _part_request(
    request: VideoGenerationRequest, part: ExtendPart, *, source: Any, folder: Path, name: str, done: int, seed: int, action: str, scene: str, step_callback: ProgressCallback
) -> VideoGenerationRequest:
    """Return the request of an Extend part after part 1: it continues *source* and writes *name* in *folder*.

    The part sends its own *scene* (part 1's, unless a review changed it from some part on) and *action*, its own text with ``{a|b}`` choices made; an empty
    *action* sends the scene alone. The references and LoRAs stay; the start and last images belong to part 1, and the audio track
    starts where the *done* frames so far end. Nothing is enhanced again, so part 1's enhanced texts are not applied to it.
    """
    track = request.audio_track
    return replace(
        request,
        seed=seed,
        num_frames=part.window,
        extend=ExtendSpec(source, part.frames),
        image_path=None,
        end_image_path=None,
        audio_track=AudioTrack(track.path, round(track.start + done / source.fps, 6)) if track is not None else None,
        resolved_prompt=action,
        enhanced_prompt=None,
        resolved_scene=scene,
        enhanced_scene=None,
        output_dir=str(folder),
        filename=name,
        step_callback=step_callback,
    )


def _chain_record(
    first: dict[str, Any],
    *,
    frame_count: int,
    audio_track_end: float | None,
    earlier_time: float,
    parts: int,
    extend_frames: int | None,
    longest_part: float | None,
    next_parts: tuple[str, ...] | None = None,
    next_parts_input: tuple[str, ...] | None = None,
    next_scenes: tuple[str, ...] | None = None,
) -> Callable[[VideoWorkingArtifacts], dict[str, Any]]:
    """Return the builder of the payload a chain's file carries after part *parts* (part 1's payload brought up to date).

    *next_parts* and *next_parts_input* replace the texts part 1's payload holds, when a part was retaken with an edited prompt; *next_scenes*
    records the scenes of parts 2..N once a review changed one.
    """

    def _record(artifacts: VideoWorkingArtifacts) -> dict[str, Any]:
        return chain_config_payload(
            first,
            frame_count=frame_count,
            audio_track_end=audio_track_end,
            generation_time=earlier_time + artifacts.generation_time,
            parts=parts,
            extend_frames=extend_frames,
            longest_part=longest_part,
            next_parts=next_parts,
            next_parts_input=next_parts_input,
            next_scenes=next_scenes,
        )

    return _record


def _emit_part_finished(progress_callback: ProgressCallback | None, event_context: dict[str, Any], part: int, count: int, path: Path) -> None:
    """Report that part *part* of *count* is finished and saved as the private file *path*."""
    _emit_progress(progress_callback, "part_finished", **event_context, part=part, n_parts=count, part_path=str(path))


def _clock(seconds: float) -> str:
    """Return *seconds* as ``m:ss.s``."""
    minutes, tenths = divmod(round(seconds * 10), 600)
    return f"{minutes}:{tenths / 10:04.1f}"


def _track_range(request: VideoGenerationRequest, last: VideoGenerationRequest) -> str:
    """Return the stretch of the track a finished clip used, such as ``1:30.0-1:34.0``; only the start when the end is unknown.

    A video made in parts ends where its *last* part's sound ends.
    """
    assert request.audio_track is not None
    end = last.audio_track_end
    start = _clock(request.audio_track.start)
    return start if end is None else f"{start}\u2013{_clock(end)}"


def _extend_spec(args: argparse.Namespace) -> ExtendSpec | None:
    """Return what to append to the source clip when the job extends one (``extend_source`` set), else ``None``."""
    source = getattr(args, "extend_source", None)
    if source is None:
        return None
    return ExtendSpec(source, args.extend_frames, getattr(args, "extend_cut", None))


def _emit_cancelled(progress_callback: ProgressCallback | None, completed: int, total: int) -> None:
    """Report that the batch stopped on Quit after *completed* of *total* videos."""
    print("\n⏹ Quitting batch...")
    _emit_progress(progress_callback, "batch_cancelled", mode="video", completed_iterations=completed, total_iterations=total)
