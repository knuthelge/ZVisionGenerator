"""Shared steps of the runners' job controls: the pause, the repeat and the retake."""

from __future__ import annotations

import random
from typing import Any

from zvisiongenerator.core.job_plan import EnhanceStatus, IterationPlan
from zvisiongenerator.core.progress_events import ProgressCallback, emit_progress
from zvisiongenerator.utils.interactive import SkipSignal
from zvisiongenerator.utils.prompt_idea import IDEA_FAILED_ITEM, IDEA_SKIPPED_ITEM

__all__ = ["announce_repeat", "announce_retake", "pause_until_resumed", "seed_range", "unwritten_outcome"]


def seed_range(config: dict[str, Any]) -> tuple[int, int]:
    """Return the ``(seed_min, seed_max)`` new seeds are drawn from, as set under ``generation`` in *config*."""
    generation = config.get("generation", {})
    return generation.get("seed_min", 4), generation.get("seed_max", 2**32 - 1)


def pause_until_resumed(
    control: SkipSignal,
    *,
    progress_callback: ProgressCallback | None,
    mode: str,
    completed_iterations: int,
    total_iterations: int,
) -> str | None:
    """Wait for a key press or Resume, emitting ``job_paused`` and ``job_resumed``; return the action queued meanwhile."""
    emit_progress(progress_callback, "job_paused", mode=mode, completed_iterations=completed_iterations, total_iterations=total_iterations)
    print("\n⏸ Paused. Press any key to continue...")
    control.wait_for_key()
    resume_action = control.consume()
    emit_progress(progress_callback, "job_resumed", mode=mode, completed_iterations=completed_iterations, total_iterations=total_iterations)
    print("▶ Resumed.\n")
    return resume_action


def announce_repeat(
    progress_callback: ProgressCallback | None,
    *,
    mode: str,
    completed_iterations: int,
    total_iterations: int,
    seed_min: int,
    seed_max: int,
) -> int:
    """Emit ``generation_repeat`` and return the new seed to draw the repeated prompt with."""
    seed = random.randint(seed_min, seed_max)
    emit_progress(progress_callback, "generation_repeat", mode=mode, completed_iterations=completed_iterations, total_iterations=total_iterations)
    print("\n🔁 Repeating prompt with new seed...\n")
    return seed


def announce_retake(*, seed_min: int, seed_max: int) -> int:
    """Print the retake notice and return the new seed to render the reviewed step again with."""
    print("\n🔁 Retaking with a new seed...\n")
    return random.randint(seed_min, seed_max)


def unwritten_outcome(iteration: IterationPlan) -> tuple[str, str]:
    """Return the ``generation_finished`` status and message of an idea iteration that has no prompt: ``failed`` for a failed rewrite, else ``skipped``."""
    if iteration.enhance_status is EnhanceStatus.FAILED:
        return "failed", IDEA_FAILED_ITEM
    return "skipped", IDEA_SKIPPED_ITEM
