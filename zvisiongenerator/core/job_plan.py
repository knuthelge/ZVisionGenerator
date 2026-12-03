"""Job plan value types — the per-iteration text and seeds that preflight hands to generation."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from zvisiongenerator.utils.prompt_enhance import EnhanceSettings


class EnhanceStatus(StrEnum):
    """Outcome of auto prompt enhancement for one iteration."""

    OFF = "off"
    ENHANCED = "enhanced"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass(frozen=True)
class IterationPlan:
    """Planned inputs for one generation iteration (one run × set × prompt).

    Attributes:
        run_index: Zero-based run number.
        set_name: Prompt set the iteration belongs to.
        prompt_index: Zero-based index of the prompt within its set.
        prompt: The prompt template as written (event payloads keep using it).
        seed: Seed for the first attempt.
        resolved_prompt: The prompt with ``{a|b}`` choices expanded; verbatim for JSON captions.
        enhance: Enhancement settings that applied, or ``None`` when not requested.
        enhanced_prompt: The rewrite, set only when ``enhance_status`` is ``enhanced``.
        enhance_status: Outcome of the rewrite.
        scene: The video scene template as written (entry scene, else the job scene); ``None`` for images and unscened videos.
        resolved_scene: The scene with ``{a|b}`` choices expanded.
        enhanced_scene: The rewritten scene of a video, set only when ``enhance_status`` is ``enhanced``.
        enhanced_next_parts: The texts written for parts 2..N of a video made in parts (Auto chain), one per part, so N-1 of them; empty
            otherwise. Set only when ``enhance_status`` is ``enhanced``. The video runner sends them as the parts' texts in place of typed ones.
    """

    run_index: int
    set_name: str
    prompt_index: int
    prompt: str
    seed: int
    resolved_prompt: str
    enhance: EnhanceSettings | None
    enhanced_prompt: str | None = None
    enhance_status: EnhanceStatus = EnhanceStatus.OFF
    scene: str | None = None
    resolved_scene: str | None = None
    enhanced_scene: str | None = None
    enhanced_next_parts: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Reject a status that contradicts the stored rewrite or settings."""
        if (self.enhanced_prompt is not None) != (self.enhance_status is EnhanceStatus.ENHANCED):
            raise ValueError(f"IterationPlan: enhanced_prompt must be set exactly when enhance_status is 'enhanced' (got status '{self.enhance_status}').")
        if self.enhanced_scene is not None and self.enhance_status is not EnhanceStatus.ENHANCED:
            raise ValueError(f"IterationPlan: enhanced_scene must be set only when enhance_status is 'enhanced' (got status '{self.enhance_status}').")
        if self.enhanced_next_parts and self.enhance_status is not EnhanceStatus.ENHANCED:
            raise ValueError(f"IterationPlan: enhanced_next_parts must be set only when enhance_status is 'enhanced' (got status '{self.enhance_status}').")
        if self.enhance is None and self.enhance_status is not EnhanceStatus.OFF:
            raise ValueError(f"IterationPlan: enhance_status must be 'off' when no enhancement was requested (got '{self.enhance_status}').")


@dataclass(frozen=True)
class EnhancerUsed:
    """The enhancer model a job's rewrites came from, its tier (``fast``, ``smart`` or ``custom``) and output format (``text`` or ``json``)."""

    repo: str
    revision: str | None
    tier: str
    format: str


@dataclass(frozen=True)
class JobPlan:
    """Every planned iteration of a job, in run → set → prompt order.

    Attributes:
        iterations: One plan per iteration.
        cancelled: The user quit during preflight; generation must not run.
        enhancer: The enhancer that rewrote the job's prompts, or None when none ran.
        idea: The job's prompts were written from an idea; an iteration without a written prompt has nothing to generate.
    """

    iterations: tuple[IterationPlan, ...]
    cancelled: bool = False
    enhancer: EnhancerUsed | None = None
    idea: bool = False

    @property
    def has_rewrites(self) -> bool:
        """Return whether any iteration carries an enhanced prompt."""
        return any(iteration.enhance_status is EnhanceStatus.ENHANCED for iteration in self.iterations)

    def has_prompt(self, iteration: IterationPlan) -> bool:
        """Return whether *iteration* has a prompt to generate: always, except in an idea job whose rewrite failed or was skipped."""
        return not self.idea or iteration.enhance_status is EnhanceStatus.ENHANCED

    def require_runnable(self, total_iterations: int) -> None:
        """Raise ``ValueError`` unless generation may run *total_iterations* iterations from this plan."""
        if self.cancelled:
            raise ValueError("The job plan was cancelled during preflight; generation must not run.")
        if len(self.iterations) != total_iterations:
            raise ValueError(f"The job plan has {len(self.iterations)} iterations, but the batch has {total_iterations}.")

    def iteration_for(self, ran_iterations: int, *, run_index: int, set_name: str, prompt_index: int) -> IterationPlan:
        """Return the plan of the *ran_iterations*-th (1-based) iteration, checking it is the one being run.

        Raises:
            RuntimeError: When the plan's iteration order differs from the batch loop.
        """
        iteration = self.iterations[ran_iterations - 1]
        if (iteration.run_index, iteration.set_name, iteration.prompt_index) != (run_index, set_name, prompt_index):
            raise RuntimeError(
                f"Job plan out of order at iteration {ran_iterations}: planned run {iteration.run_index}, set '{iteration.set_name}', "
                f"prompt {iteration.prompt_index}; running run {run_index}, set '{set_name}', prompt {prompt_index}."
            )
        return iteration
