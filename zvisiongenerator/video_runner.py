"""Video batch orchestration — runs × sets × prompts loop for video generation."""

from __future__ import annotations

import argparse
import contextlib
import logging
import os
import shutil
import tempfile
import time
import warnings
from collections.abc import Callable, Iterator
from dataclasses import replace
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
from zvisiongenerator.review import REVIEW_PROMPT, await_review_decision, review_enabled
from zvisiongenerator.utils.enhance_record import planned_enhance_record
from zvisiongenerator.utils.filename import generate_filename, unique_output_path
from zvisiongenerator.utils.interactive import SkipSignal
from zvisiongenerator.utils.provenance import build_video_config_payload, chain_config_payload
from zvisiongenerator.utils.video_cut import sweep_stale_folders
from zvisiongenerator.utils.video_extend import load_extend_source
from zvisiongenerator.utils.video_model_detect import VideoModelInfo
from zvisiongenerator.utils.prompt_compose import expand_random_choices
from zvisiongenerator.utils.video_parts import ExtendPart, is_new_chain, part_seed, part_texts
from zvisiongenerator.workflows import build_video_workflow

logger = logging.getLogger(__name__)


class _VideoCancelled(Exception):
    """Raised from a step callback to stop a running video when Quit is queued."""


class _VideoSkipped(Exception):
    """Raised from a step callback or the review callable to stop a running video when Next is queued."""


class _VideoDiscarded(Exception):
    """Raised from the review callable when the user discards the small render, so the upscale is skipped."""


class _VideoRetaken(Exception):
    """Raised from the review callable when the user retakes the small render, so the same step is made again with a new seed."""


def _make_video_review(
    skip_signal: SkipSignal,
    *,
    progress_callback: ProgressCallback | None,
    ran_iterations: int,
    attempt: int,
    completed_iterations: int,
    total_iterations: int,
) -> Callable[[Path], None]:
    """Build the ``review`` callable of one video generation.

    The callable is called with the path of the decoded half-size render, shows it and waits for the decision. It
    returns on approve only: it raises ``_VideoDiscarded`` on discard, ``_VideoRetaken`` on retake, ``_VideoSkipped`` on Next
    (which declines the upscale) and ``_VideoCancelled`` on Quit (which stays queued).

    Args:
        skip_signal: The job's control signal; its review state carries the decision.
        progress_callback: Receives ``job_paused`` (with ``review`` and, under the private key ``review_path``, the file
            for the web runner to serve) and ``job_resumed``. Without one the job runs in a terminal: the path is printed.
        ran_iterations: The 1-based iteration under review.
        attempt: The 1-based attempt within that iteration (a Repeat starts the next one).
        completed_iterations: Finished iterations when the review starts.
        total_iterations: Iterations in the batch.
    """

    def _review(path: Path) -> None:
        if progress_callback is None:
            print(f"\nSmall render: {path}", flush=True)
            print(REVIEW_PROMPT, flush=True)
        decision = await_review_decision(
            skip_signal,
            progress_callback=progress_callback,
            mode="video",
            completed_iterations=completed_iterations,
            total_iterations=total_iterations,
            review={"iteration": ran_iterations, "attempt": attempt},
            **({} if progress_callback is None else {"review_path": str(path)}),
        )
        if decision == "quit":
            raise _VideoCancelled
        if decision == "discard":
            raise _VideoDiscarded
        if decision == "retake":
            raise _VideoRetaken
        if decision == "skip":
            raise _VideoSkipped

    return _review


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
                raise _VideoCancelled
            if pending == "skip":
                raise _VideoSkipped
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

    With ``args.review`` and an upscale, every video pauses after its half-size render until *skip_signal* carries a
    decision. Approve continues with the upscale. Discard and Next skip the video (``generation_finished`` with status
    ``skipped``, not a failure) without the upscale. Quit cancels the batch.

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
    with_review = review_enabled(args)
    if with_review and skip_signal is None:
        raise ValueError("A review before upscaling needs a skip_signal to carry the decision.")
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
                        prompt=prompt,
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
                        review=(
                            _make_video_review(
                                skip,
                                progress_callback=progress_callback,
                                ran_iterations=ran_iterations,
                                attempt=attempt,
                                completed_iterations=completed_iterations,
                                total_iterations=total_iterations,
                            )
                            if with_review
                            else None
                        ),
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
                        # A chained job's events carry the prompt of their own part instead (see ``_run_parts``).
                        **({} if chained else {"prompt": prompt}),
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
                            )
                        else:
                            outcome = _run_workflow_with_progress(
                                workflow,
                                request,
                                artifacts,
                                progress_callback=progress_callback,
                                event_context=event_context,
                            )
                    except _VideoCancelled:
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
                    except _VideoRetaken:
                        # The small render is thrown away and the same video is made again: the next attempt, not a finished item.
                        seed = announce_retake(seed_min=seed_min, seed_max=seed_max)
                        continue
                    except (_VideoDiscarded, _VideoSkipped) as stop:
                        next_stopped = isinstance(stop, _VideoSkipped)
                        print("  Video skipped." if next_stopped else "  Small render discarded; skipping the upscale.")
                        # A discard in part 1 saved nothing, so this prints nothing then; later parts leave the finished ones as the video.
                        _print_partial_video(artifacts)
                        outcome = StageOutcome.skipped
                        skipped_generations += 1
                        # A discarded small render took real time, so it counts toward the ETA (without the wait for the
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


_CONTROL_EXCEPTIONS = (_VideoCancelled, _VideoSkipped, _VideoDiscarded, _VideoRetaken)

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
) -> tuple[StageOutcome, VideoGenerationRequest]:
    """Make one video in parts: part 1 on *workflow*, every later part an Extend of the file the earlier ones made.

    Every part writes ``part-k`` in a hidden folder made inside the save folder; part 1 is *request* as it stands, each later
    part joins the newest part with its new frames, embeds the chain's record once and is the next part's source. The folder
    is private to the video. When the chain ends (it finishes, fails, is stopped or is interrupted) and part 1 finished, the
    newest finished part is copied to a new visible file, which is the video; the folder is then removed. A failure of part 1
    saves nothing. The source an Extend chain started from is never touched.

    Pause waits before a part, Quit and Next stop the video there (``_VideoCancelled`` / ``_VideoSkipped``), a retake in a part after the first makes that part again with a new seed (``_VideoRetaken``) and Repeat stays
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

    Returns:
        The outcome and the last request that ran (the end of the audio track range).
    """
    count = len(parts)
    texts = part_texts(request.next_parts, count - 1)
    extends = request.extend is not None
    save_dir = Path(request.output_dir)
    suffix = f".{request.output_format}"
    # A process makes one video at a time, so an earlier chain folder of this process is a leftover (a part still locked when it was removed); so is a killed process's.
    sweep_stale_folders(save_dir, _CHAIN_FOLDER_PREFIX, own=True)
    folder = Path(tempfile.mkdtemp(dir=save_dir, prefix=f"{_CHAIN_FOLDER_PREFIX}{os.getpid()}-"))
    newest: Path | None = None
    try:
        first_request = replace(request, output_dir=str(folder), filename=f"part-1{suffix}")
        print(_part_line(1, count, parts[0], request.seed, extends=extends))
        with _part_errors(1, count):
            outcome = _run_workflow_with_progress(
                workflow, first_request, artifacts, progress_callback=progress_callback, event_context={**event_context, "prompt": first_request.shown_prompt, "part": 1, "n_parts": count}
            )
        if outcome is not StageOutcome.success:
            _label_failure(artifacts, 1, count, outcome)
            return outcome, request
        newest = Path(artifacts.video_path)
        first = build_video_config_payload(first_request, artifacts)
        spent = artifacts.generation_time
        done = parts[0].frames
        last = request
        _emit_part_finished(progress_callback, event_context, 1, count, newest)
        for index, part in enumerate(parts[1:], start=2):
            seed = part_seed(request.seed, index, *seeds)
            while True:
                _between_parts(skip, progress_callback=progress_callback, part=index, count=count, completed_iterations=completed_iterations, total_iterations=total_iterations)
                part_artifacts = VideoWorkingArtifacts()
                try:
                    with _part_errors(index, count):
                        source = replace(load_extend_source(newest), prompt=None)
                        step_callback = _interruptible_step_callback(_make_step_progress_callback(progress_callback, **step_context, part=index, n_parts=count), skip)
                        last = _part_request(
                            request,
                            part,
                            source=source,
                            folder=folder,
                            name=f"part-{index}{suffix}",
                            done=done,
                            seed=seed,
                            action=expand_random_choices(texts[index - 2]),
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
                        )
                        last = replace(last, record=record)
                        print(_part_line(index, count, part, last.seed, extends=True))
                        outcome = _run_workflow_with_progress(
                            extend_workflow, last, part_artifacts, progress_callback=progress_callback, event_context={**event_context, "prompt": last.shown_prompt, "part": index, "n_parts": count}
                        )
                except _VideoRetaken:
                    # Only this part is made again, with a new seed; the finished parts stay.
                    seed = announce_retake(seed_min=seeds[0], seed_max=seeds[1])
                    continue
                break
            if outcome is not StageOutcome.success:
                artifacts.failure_message = part_artifacts.failure_message
                artifacts.generation_time = spent
                _label_failure(artifacts, index, count, outcome)
                return outcome, last
            newest = folder / last.filename
            spent += part_artifacts.generation_time
            done += part.frames
            _emit_part_finished(progress_callback, event_context, index, count, newest)
        artifacts.generation_time = spent
        return StageOutcome.success, last
    finally:
        try:
            if newest is None:
                artifacts.video_path = artifacts.filename = None
            else:
                video = unique_output_path(save_dir, generate_filename(request.filename_base), suffix)
                try:
                    shutil.copyfile(newest, video)
                except OSError as exc:
                    raise RuntimeError(f"the video could not be saved as {video.name} ({exc})") from exc
                artifacts.video_path, artifacts.filename = video, video.name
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

    Pause waits for a resume, Quit raises ``_VideoCancelled`` and Next ``_VideoSkipped``. Repeat is left queued for the
    batch, which acts on it after the last part.
    """
    if skip.pending() not in {"pause", "quit", "skip"}:
        return
    action = skip.consume()
    if action == "pause":
        print(f"  Resumes with part {part} of {count}")
        action = pause_until_resumed(skip, progress_callback=progress_callback, mode="video", completed_iterations=completed_iterations, total_iterations=total_iterations)
    if action == "quit":
        raise _VideoCancelled
    if action == "skip":
        raise _VideoSkipped
    if action == "repeat":
        skip.queue_action("repeat")


def _part_request(
    request: VideoGenerationRequest, part: ExtendPart, *, source: Any, folder: Path, name: str, done: int, seed: int, action: str, step_callback: ProgressCallback
) -> VideoGenerationRequest:
    """Return the request of an Extend part after part 1: it continues *source* and writes *name* in *folder*.

    The part sends the one scene part 1 used (``VideoGenerationRequest.sent_scene``) and *action*, its own text with ``{a|b}`` choices made; an empty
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
        resolved_scene=request.sent_scene,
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
) -> Callable[[VideoWorkingArtifacts], dict[str, Any]]:
    """Return the builder of the payload a chain's file carries after part *parts* (part 1's payload brought up to date)."""

    def _record(artifacts: VideoWorkingArtifacts) -> dict[str, Any]:
        return chain_config_payload(
            first,
            frame_count=frame_count,
            audio_track_end=audio_track_end,
            generation_time=earlier_time + artifacts.generation_time,
            parts=parts,
            extend_frames=extend_frames,
            longest_part=longest_part,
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
