"""Tests for the memory job of a video clip or an extension window."""

from __future__ import annotations

import pytest

from tests._memory_limits import MemoryLimits
from zvisiongenerator.utils.config import load_config, video_family
from zvisiongenerator.utils.memory_verdict import MemoryWeights
from zvisiongenerator.utils.model_memory import GIB, MemoryBudget
from zvisiongenerator.utils.video_extend import window_frames
from zvisiongenerator.utils import video_memory_job
from zvisiongenerator.utils.video_memory_job import clip_memory_job, plan_extend_chain, plan_new_chain


class TestClipMemoryJob:
    def test_it_carries_the_size_frames_mode_and_the_counts_of_the_clip(self):
        job = clip_memory_job("h3", width=768, height=448, frames=124, low_memory=True, mode="i2v", references=2, lora_bytes=64)

        assert (job.media, job.family, job.width, job.height, job.frames) == ("video", "h3", 768, 448, 124)
        assert (job.low_memory, job.mode, job.references, job.lora_bytes) == (True, "i2v", 2, 64)

    def test_a_clip_without_steps_runs_the_default_forwards(self):
        assert clip_memory_job("h3", width=768, height=448, frames=124).forwards == 8
        assert clip_memory_job("h3", width=768, height=448, frames=124, steps=12).forwards == 12

    def test_only_an_upscaled_clip_is_reviewed(self):
        assert clip_memory_job("h3", width=768, height=448, frames=124, upscale=True, review=True).review is True
        assert clip_memory_job("h3", width=768, height=448, frames=124, upscale=False, review=True).review is False


FAMILIES = {"ltx": video_family(load_config(), "ltx"), "h3": video_family(load_config(), "h3")}
MACHINE = MemoryBudget(10 * GIB, 30 * GIB)
WEIGHTS = MemoryWeights()


def _job(family: str, frames: int, *, mode: str = "t2v", low_memory: bool = True):
    return clip_memory_job(family, width=768, height=448, frames=frames, mode=mode, low_memory=low_memory)


class TestPlanNewChain:
    def test_it_splits_a_new_clip_into_the_longest_clip_that_is_not_too_large_then_the_fewest_extends(self, monkeypatch):
        limits = MemoryLimits(new=161, extend=97).install(monkeypatch)

        plan = plan_new_chain(_job("ltx", 481), FAMILIES["ltx"], MACHINE, WEIGHTS)

        assert [part.frames for part in plan.parts] == [177, 80, 80, 80, 64]
        assert [part.window for part in plan.parts] == [177, 105, 105, 105, 89]
        assert {mode for mode, _, _ in limits.calls} == {"t2v", "extend"}

    def test_part_one_is_judged_in_its_own_mode_and_the_extends_as_extends(self, monkeypatch):
        limits = MemoryLimits(new=161, extend=97).install(monkeypatch)

        plan_new_chain(_job("h3", 481, mode="i2v"), FAMILIES["h3"], MACHINE, WEIGHTS)

        assert {mode for mode, _, _ in limits.calls} == {"i2v", "extend"}
        assert all(frames <= 481 for mode, frames, _ in limits.calls if mode == "i2v")

    def test_an_extend_tighter_than_the_clip_gives_a_long_first_part_and_more_extends(self, monkeypatch):
        MemoryLimits(new=161, extend=57).install(monkeypatch)

        plan = plan_new_chain(_job("ltx", 481), FAMILIES["ltx"], MACHINE, WEIGHTS)

        assert plan.parts[0].frames == 177
        assert len(plan.parts) == 1 + 10  # 304 frames = 38 steps, 4 steps (a 57-frame window) at most

    def test_the_verdict_is_the_largest_part_judged_at_that_parts_frames(self, monkeypatch):
        MemoryLimits(new=161, extend=97).install(monkeypatch)

        plan = plan_new_chain(_job("ltx", 481), FAMILIES["ltx"], MACHINE, WEIGHTS)

        assert (plan.verdict.status, plan.frames, plan.verdict.gpu_bytes) == ("tight", 177, 177 * GIB // 100)

    def test_a_part_that_grades_tight_is_accepted_and_one_that_is_too_large_is_not(self, monkeypatch):
        limits = MemoryLimits(new=161, extend=97).install(monkeypatch)

        plan = plan_new_chain(_job("ltx", 481), FAMILIES["ltx"], MACHINE, WEIGHTS)

        first = plan.parts[0].frames
        assert limits.judge(_job("ltx", first), MACHINE, WEIGHTS).status == "tight"
        assert limits.judge(_job("ltx", first + 8), MACHINE, WEIGHTS).status == "too_large"
        longest_extend = max(part.window for part in plan.parts[1:])
        assert limits.judge(_job("ltx", longest_extend, mode="extend"), MACHINE, WEIGHTS).status == "tight"
        assert limits.judge(_job("ltx", longest_extend + 8, mode="extend"), MACHINE, WEIGHTS).status == "too_large"

    def test_a_larger_extend_window_can_be_the_worst_part(self, monkeypatch):
        MemoryLimits(new=41, extend=161).install(monkeypatch)

        plan = plan_new_chain(_job("ltx", 481), FAMILIES["ltx"], MACHINE, WEIGHTS)

        assert plan.parts[0].frames == 41
        assert plan.frames == max(part.window for part in plan.parts[1:])

    @pytest.mark.parametrize("limits", [(10, 97), (161, 20)])
    def test_a_job_with_no_part_that_fits_has_no_plan(self, monkeypatch, limits):
        MemoryLimits(new=limits[0], extend=limits[1]).install(monkeypatch)

        assert plan_new_chain(_job("ltx", 481), FAMILIES["ltx"], MACHINE, WEIGHTS) is None

    def test_a_frame_count_the_engine_cannot_judge_does_not_fit(self, monkeypatch):
        def refuse(job, machine, weights, **kwargs):
            raise ValueError("no estimate")

        monkeypatch.setattr(video_memory_job, "judge", refuse)

        assert plan_new_chain(_job("ltx", 481), FAMILIES["ltx"], MACHINE, WEIGHTS) is None


class TestPlanNewChainWithLongestPart:
    def test_a_clip_that_fits_is_cut_at_the_cap_and_the_verdict_is_that_of_its_largest_part(self, monkeypatch):
        MemoryLimits(new=1000, extend=1000).install(monkeypatch)

        plan = plan_new_chain(_job("ltx", 481), FAMILIES["ltx"], MACHINE, WEIGHTS, longest=241)

        assert [part.frames for part in plan.parts] == [241, 240]
        assert plan.verdict.status == "fits"
        assert plan.frames == 265  # the Extend window, the 240 new frames and the 25 carried

    def test_memory_still_shortens_the_parts_under_the_cap(self, monkeypatch):
        MemoryLimits(new=161, extend=97).install(monkeypatch)

        plan = plan_new_chain(_job("ltx", 481), FAMILIES["ltx"], MACHINE, WEIGHTS, longest=241)

        assert plan.parts[0].frames == 177
        assert all(part.frames <= 240 for part in plan.parts[1:])
        assert sum(part.frames for part in plan.parts) == 481

    def test_a_cap_looser_than_memory_changes_nothing(self, monkeypatch):
        MemoryLimits(new=161, extend=97).install(monkeypatch)

        assert plan_new_chain(_job("ltx", 481), FAMILIES["ltx"], MACHINE, WEIGHTS, longest=481 - 8) == plan_new_chain(_job("ltx", 481), FAMILIES["ltx"], MACHINE, WEIGHTS)


class TestPlanExtendChainWithLongestPart:
    def test_an_extension_that_fits_is_cut_at_the_cap(self, monkeypatch):
        MemoryLimits(new=0, extend=1000).install(monkeypatch)
        job = _job("h3", window_frames(476, FAMILIES["h3"]), mode="extend")

        plan = plan_extend_chain(job, 476, FAMILIES["h3"], MACHINE, WEIGHTS, longest=255)

        assert [part.frames for part in plan.parts] == [255, 221]
        assert plan.frames == plan.parts[0].window

    def test_memory_still_shortens_the_parts_under_the_cap(self, monkeypatch):
        MemoryLimits(new=0, extend=124).install(monkeypatch)
        job = _job("h3", window_frames(476, FAMILIES["h3"]), mode="extend")

        plan = plan_extend_chain(job, 476, FAMILIES["h3"], MACHINE, WEIGHTS, longest=255)

        assert [part.frames for part in plan.parts] == [102, 102, 102, 102, 68]


class TestPlanExtendChain:
    @pytest.mark.parametrize(("family", "new_frames", "extend_limit", "first", "count"), [("ltx", 480, 97, 80, 6), ("h3", 476, 124, 102, 5)])
    def test_it_makes_the_fewest_extends_that_fit(self, monkeypatch, family, new_frames, extend_limit, first, count):
        MemoryLimits(new=0, extend=extend_limit).install(monkeypatch)
        job = _job(family, window_frames(new_frames, FAMILIES[family]), mode="extend")

        plan = plan_extend_chain(job, new_frames, FAMILIES[family], MACHINE, WEIGHTS)

        assert (plan.parts[0].frames, len(plan.parts)) == (first, count)
        assert sum(part.frames for part in plan.parts) == new_frames
        assert plan.frames == plan.parts[0].window
        assert plan.verdict.status != "too_large"

    def test_it_has_no_plan_when_not_even_one_step_fits(self, monkeypatch):
        MemoryLimits(new=0, extend=20).install(monkeypatch)

        assert plan_extend_chain(_job("ltx", 505, mode="extend"), 480, FAMILIES["ltx"], MACHINE, WEIGHTS) is None


class TestPlanCost:
    """The answer is asked on every settings change, so a plan judges a logarithmic number of times, never one per frame count."""

    def test_a_very_long_new_clip_is_planned_with_a_few_dozen_judgements(self, monkeypatch):
        limits = MemoryLimits(new=161, extend=97).install(monkeypatch)

        plan = plan_new_chain(_job("ltx", 12001), FAMILIES["ltx"], MACHINE, WEIGHTS)

        assert len(plan.parts) > 100
        assert len(limits.calls) <= 30

    def test_a_very_long_extension_is_planned_with_a_few_dozen_judgements(self, monkeypatch):
        limits = MemoryLimits(new=0, extend=97).install(monkeypatch)

        plan = plan_extend_chain(_job("ltx", 12001, mode="extend"), 12000, FAMILIES["ltx"], MACHINE, WEIGHTS)

        assert len(plan.parts) > 100
        assert len(limits.calls) <= 30
