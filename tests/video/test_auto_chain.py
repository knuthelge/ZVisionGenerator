"""Tests for what Auto chain decides about a video job, and how the decision is applied to a run's arguments."""

from __future__ import annotations

import argparse
from dataclasses import replace

import pytest

import zvisiongenerator.backends as backends_module
from tests._factories import make_extend_source, video_config
from tests._memory_limits import MemoryLimits
from zvisiongenerator.utils import auto_chain as auto_chain_module
from zvisiongenerator.utils import video_memory_job as video_memory_job_module
from zvisiongenerator.utils.auto_chain import END_IMAGE, PROMPT_FILE, AutoChainDecision, auto_chain, decide_auto_chain, needs_parts, plan_chain, unsplittable
from zvisiongenerator.utils.config import video_family
from zvisiongenerator.utils.memory_grade import FITS, TIGHT, TOO_LARGE
from zvisiongenerator.utils.memory_verdict import MemoryWeights, judge
from zvisiongenerator.utils.model_memory import GIB, MemoryBudget
from zvisiongenerator.utils.video_memory_job import args_memory_job, leave_room, plan_new_chain
from zvisiongenerator.utils.video_parts import is_new_chain

CONFIG = video_config()
MACHINE = MemoryBudget(16 * GIB)
WEIGHTS = MemoryWeights()


def _args(
    frames: int = 481, *, extend: bool = False, low_memory: bool = True, upscale: bool = False, end_image: bool = False, new_frames: int = 48, longest_part: float | None = None
) -> argparse.Namespace:
    """Return the arguments of a New clip of *frames*, or of an extension of *new_frames* whose window is *frames*, at 24 fps."""
    return argparse.Namespace(
        width=704, height=448, num_frames=frames, low_memory=low_memory, upscale=2 if upscale else None, steps=None,
        extend_source=make_extend_source() if extend else None, extend_frames=new_frames if extend else None,
        end_image_path="end.png" if end_image else None, image_path=None, reference_paths=None, lora_paths=None,
        fps=24, longest_part=longest_part,
    )  # fmt: skip


def _decide(args, *, machine=MACHINE, weights=WEIGHTS, prompt_file=False, family="ltx"):
    return decide_auto_chain(args, CONFIG, family, weights, machine, prompt_file=prompt_file)


class TestRealPlannerOnACudaCard:
    """The real estimators, graded against the 10 GB card's budget: Auto chain leaves 0.5 GiB of it free for other programs, and nothing else does."""

    CARD_TOTAL = 10_737_418_240
    DRIVER_RESERVE = 386_531_328
    ROOM = 512 * 1024**2

    def _machine(self) -> MemoryBudget:
        return MemoryBudget(self.CARD_TOTAL - self.DRIVER_RESERVE, 30 * GIB, gpu_total_bytes=self.CARD_TOTAL)

    def _h3_args(self, frames: int) -> argparse.Namespace:
        args = _args(frames, upscale=True)
        args.width, args.height = 1920, 1088
        return args

    def test_an_upscaled_h3_clip_at_1920x1088_is_planned_in_328_frame_windows(self):
        decision = _decide(self._h3_args(685), machine=self._machine(), weights=MemoryWeights(), family="h3")

        assert [part.frames for part in decision.parts] == [328, 306, 51]  # 345-frame windows without the room, which ran out of memory

    def test_the_room_is_taken_from_the_card_only_where_parts_are_sized(self):
        machine = self._machine()

        assert leave_room(machine).gpu_bytes == machine.gpu_bytes - self.ROOM
        assert leave_room(machine).system_bytes == machine.system_bytes

    def test_a_clip_that_is_tight_but_would_be_too_large_with_the_room_is_split_when_auto_chain_is_on(self):
        args = self._h3_args(345)
        job = args_memory_job(args, "h3")

        assert judge(job, self._machine(), MemoryWeights()).status == TIGHT  # the label of the clip itself, as without Auto chain
        assert judge(job, leave_room(self._machine()), MemoryWeights()).status == TOO_LARGE
        decision = _decide(args, machine=self._machine(), weights=MemoryWeights(), family="h3")
        assert decision.parts is not None and max(part.window for part in decision.parts) < 345

    def test_a_clip_that_is_tight_with_the_room_left_free_is_one_clip(self):
        decision = _decide(self._h3_args(328), machine=self._machine(), weights=MemoryWeights(), family="h3")

        assert decision == AutoChainDecision()

    def test_the_parts_of_a_chain_are_graded_against_the_whole_budget(self):
        machine = self._machine()
        job = args_memory_job(self._h3_args(685), "h3")
        family = video_family(CONFIG, "h3")

        plan = plan_new_chain(job, family, machine, MemoryWeights())

        assert plan.verdict in {judge(replace(job, frames=plan.frames, mode=mode), machine, MemoryWeights()) for mode in ("t2v", "extend")}
        assert plan.verdict.status in {FITS, TIGHT}

    def test_the_same_clip_without_auto_chain_keeps_its_own_label_on_the_whole_budget(self):
        machine = self._machine()

        for frames, status in ((328, TIGHT), (345, TIGHT), (362, TOO_LARGE)):
            assert judge(args_memory_job(self._h3_args(frames), "h3"), machine, MemoryWeights()).status == status

    def test_a_mac_plans_exactly_as_before(self):
        mac = MemoryBudget(24 * GIB, unified_bytes=32 * GIB)

        assert leave_room(mac) is mac
        for frames in (124, 243, 481):
            args = self._h3_args(frames)
            args.width, args.height = 1280, 704
            job = args_memory_job(args, "h3")
            assert needs_parts(job, mac, MemoryWeights(), length=frames, longest=None) == (judge(job, mac, MemoryWeights()).status == TOO_LARGE)

    def test_the_decision_and_the_plan_of_the_memory_answer_are_the_same_parts(self):
        args = self._h3_args(685)
        job = args_memory_job(args, "h3")
        family = video_family(CONFIG, "h3")

        plan, why = plan_chain(job, family, self._machine(), MemoryWeights(), new_frames=None)

        assert why is None
        assert plan.parts == _decide(args, machine=self._machine(), weights=MemoryWeights(), family="h3").parts


class TestDecide:
    def test_a_job_that_fits_or_is_tight_changes_nothing(self, monkeypatch):
        MemoryLimits(new=481, extend=121).install(monkeypatch)
        assert _decide(_args()) == AutoChainDecision()
        MemoryLimits(new=450, extend=121).install(monkeypatch)  # 481 is within 10% above: Tight
        assert _decide(_args()) == AutoChainDecision()

    def test_a_too_large_new_clip_is_the_longest_clip_that_is_not_too_large_then_the_fewest_extends(self, monkeypatch):
        MemoryLimits(new=161, extend=121).install(monkeypatch)

        decision = _decide(_args())

        assert [part.frames for part in decision.parts] == [177, 104, 104, 96]
        assert decision.reason is None

    @pytest.mark.parametrize("image_path", [None, "start.png"], ids=["t2v", "i2v"])
    def test_a_too_large_upscaled_clip_is_planned_in_parts_that_are_all_judged_upscaled(self, monkeypatch, image_path):
        limits = MemoryLimits(new=161, extend=121).install(monkeypatch)
        judged = []
        monkeypatch.setattr(auto_chain_module, "judge", lambda job, *rest, **kwargs: (judged.append(job), limits.judge(job, *rest, **kwargs))[1])
        monkeypatch.setattr(video_memory_job_module, "judge", auto_chain_module.judge)
        args = _args(upscale=True)
        args.image_path = image_path

        decision = _decide(args)

        assert [part.frames for part in decision.parts] == [177, 104, 104, 96]
        assert decision.reason is None
        assert {job.mode for job in judged} == {"t2v" if image_path is None else "i2v", "extend"}
        assert all(job.upscale for job in judged)

    @pytest.mark.parametrize(("upscale", "reviewed"), [(True, True), (False, False)], ids=["with-upscale", "without-upscale"])
    def test_a_review_is_judged_only_with_an_upscale(self, monkeypatch, upscale, reviewed):
        limits = MemoryLimits(new=161, extend=121).install(monkeypatch)
        judged = []
        monkeypatch.setattr(auto_chain_module, "judge", lambda job, *rest, **kwargs: (judged.append(job), limits.judge(job, *rest, **kwargs))[1])
        monkeypatch.setattr(video_memory_job_module, "judge", auto_chain_module.judge)
        args = _args(upscale=upscale)
        args.review = True

        decision = _decide(args)

        assert [part.frames for part in decision.parts] == [177, 104, 104, 96]
        assert judged and {job.review for job in judged} == {reviewed}

    @pytest.mark.parametrize("platform", ["darwin", "linux", "win32"])
    def test_an_h3_extension_is_planned_on_the_same_22_frame_carry_on_every_platform(self, monkeypatch, platform):
        monkeypatch.setattr(backends_module.sys, "platform", platform)
        MemoryLimits(new=1000, extend=1000).install(monkeypatch)

        decision = _decide(_args(22 + 476, extend=True, new_frames=476, longest_part=10), family="h3")

        assert [part.frames for part in decision.parts] == [255, 221]

    def test_a_too_large_extension_is_the_fewest_extends_that_fit(self, monkeypatch):
        MemoryLimits(new=1000, extend=41).install(monkeypatch)

        decision = _decide(_args(73, extend=True))

        assert [part.frames for part in decision.parts] == [16, 16, 16]

    def test_low_memory_is_left_alone_when_parts_fit_at_the_jobs_own_setting(self, monkeypatch):
        MemoryLimits(new={True: 481, False: 161}, extend=121).install(monkeypatch)

        decision = _decide(_args(low_memory=False))

        assert [part.frames for part in decision.parts] == [177, 104, 104, 96]

    @pytest.mark.parametrize("on", [pytest.param({"new": 481}, id="one-clip-fits"), pytest.param({"new": 161, "extend": 121}, id="parts-fit")])
    def test_an_ltx_job_with_low_memory_off_that_has_no_part_but_would_with_it_on_says_to_turn_it_on(self, monkeypatch, on):
        MemoryLimits(new={True: on["new"], False: 17}, extend={True: on.get("extend", 121), False: 17}).install(monkeypatch)

        decision = _decide(_args(low_memory=False))

        assert decision == AutoChainDecision(reason="low_memory")

    @pytest.mark.parametrize("low_memory", [True, False])
    def test_low_memory_that_does_not_help_leaves_no_part_fits(self, monkeypatch, low_memory):
        MemoryLimits(new=17, extend=17).install(monkeypatch)

        decision = _decide(_args(low_memory=low_memory))

        assert decision.parts is None and decision.reason == "too_large"

    def test_a_job_with_low_memory_on_never_says_to_turn_it_on(self, monkeypatch):
        MemoryLimits(new={True: 17, False: 481}, extend=17).install(monkeypatch)

        assert _decide(_args(low_memory=True)).reason == "too_large"

    @pytest.mark.parametrize(
        ("case", "code"),
        [
            pytest.param({"args": {"end_image": True}}, "end_image", id="end_image"),
            pytest.param({"weights": None}, "no_estimate", id="no-weights"),
            pytest.param({"machine": None}, "no_estimate", id="no-machine"),
            pytest.param({"machine": MemoryBudget(0)}, "no_estimate", id="no-gpu"),
        ],
    )
    def test_a_job_that_cannot_be_judged_or_split_is_one_clip_with_a_reason_code(self, monkeypatch, case, code):
        MemoryLimits(new=161, extend=121).install(monkeypatch)
        args = _args(**case.pop("args", {}))

        decision = _decide(args, **case)

        assert decision.parts is None
        assert decision.reason == code

    @pytest.mark.parametrize("extend", [False, True])
    def test_a_too_large_prompts_file_job_is_one_clip_with_the_prompt_file_reason(self, monkeypatch, extend):
        MemoryLimits(new=161, extend=41).install(monkeypatch)

        decision = _decide(_args(73 if extend else 481, extend=extend), prompt_file=True)

        assert decision == AutoChainDecision(reason="prompt_file")

    def test_a_prompts_file_job_that_is_not_too_large_has_no_reason(self, monkeypatch):
        MemoryLimits(new=481, extend=121).install(monkeypatch)

        assert _decide(_args(), prompt_file=True) == AutoChainDecision()

    def test_a_family_the_config_says_cannot_extend_is_one_clip_with_a_reason(self, monkeypatch):
        MemoryLimits(new=161, extend=121).install(monkeypatch)
        monkeypatch.setattr(auto_chain_module, "unsupported_video_request", lambda *_args, extend, **_kwargs: "LTX can't extend a clip." if extend else None)

        decision = _decide(_args())

        assert decision.parts is None and decision.reason == "refused" and decision.detail == "LTX can't extend a clip."

    @pytest.mark.parametrize(("new", "extend", "extending"), [(17, 17, False), (1000, 17, True), (161, 20, False), (1000, 20, True)])
    def test_a_job_whose_shortest_part_does_not_fit_is_one_clip_with_a_reason(self, monkeypatch, new, extend, extending):
        MemoryLimits(new=new, extend=extend).install(monkeypatch)

        decision = _decide(_args(73 if extending else 481, extend=extending))

        assert decision.parts is None and decision.reason == "too_large"

    def test_a_job_the_engine_cannot_judge_is_one_clip_with_a_reason(self, monkeypatch):
        def refuse(*_args, **_kwargs):
            raise ValueError("no weights")

        monkeypatch.setattr(auto_chain_module, "judge", refuse)

        decision = _decide(_args())

        assert decision.parts is None and decision.reason == "no_estimate"


class TestLongestPart:
    """A job longer than its Longest part is made in parts even when it fits; every part obeys the cap."""

    @pytest.mark.parametrize("longest_part", [None, 30, 100])
    def test_a_job_that_fits_and_is_within_the_cap_changes_nothing(self, monkeypatch, longest_part):
        MemoryLimits(new=1000, extend=1000).install(monkeypatch)

        assert _decide(_args(481, longest_part=longest_part)) == AutoChainDecision()

    @pytest.mark.parametrize(("frames", "expected"), [(481, [241, 240]), (721, [241, 240, 240])])
    def test_a_new_clip_that_fits_but_is_longer_than_the_cap_is_made_in_parts(self, monkeypatch, frames, expected):
        MemoryLimits(new=1000, extend=1000).install(monkeypatch)

        decision = _decide(_args(frames, longest_part=10))

        assert [part.frames for part in decision.parts] == expected
        assert decision.reason is None

    def test_an_h3_extension_that_fits_but_adds_more_than_the_cap_is_made_in_parts(self, monkeypatch):
        MemoryLimits(new=1000, extend=1000).install(monkeypatch)
        args = _args(22 + 476, extend=True, new_frames=476, longest_part=10)

        decision = _decide(args, family="h3")

        assert [part.frames for part in decision.parts] == [255, 221]

    def test_an_extension_that_adds_no_more_than_the_cap_is_one_clip(self, monkeypatch):
        MemoryLimits(new=1000, extend=1000).install(monkeypatch)

        assert _decide(_args(25 + 240, extend=True, new_frames=240, longest_part=10)) == AutoChainDecision()
        assert [part.frames for part in _decide(_args(25 + 248, extend=True, new_frames=248, longest_part=10)).parts] == [240, 8]

    def test_a_too_large_job_with_a_cap_keeps_every_part_within_both_limits(self, monkeypatch):
        MemoryLimits(new=161, extend=121).install(monkeypatch)
        without = [part.frames for part in _decide(_args()).parts]

        with_cap = [part.frames for part in _decide(_args(longest_part=3)).parts]

        assert max(with_cap[1:]) <= 72
        assert with_cap[0] <= 73
        assert sum(with_cap) == 481
        assert max(with_cap) <= max(without)

    def test_a_cap_longer_than_memory_allows_changes_nothing_about_a_too_large_job(self, monkeypatch):
        MemoryLimits(new=161, extend=121).install(monkeypatch)

        assert _decide(_args(longest_part=60)) == _decide(_args())

    @pytest.mark.parametrize(
        ("case", "reason"),
        [pytest.param({"args": {"end_image": True}}, END_IMAGE, id="end-image"), pytest.param({"prompt_file": True}, PROMPT_FILE, id="prompt-file")],
    )
    def test_a_job_over_the_cap_that_cannot_be_split_is_one_clip_with_the_reason(self, monkeypatch, case, reason):
        MemoryLimits(new=1000, extend=1000).install(monkeypatch)
        args = _args(481, longest_part=10, **case.get("args", {}))

        decision = _decide(args, prompt_file=case.get("prompt_file", False))

        assert decision == AutoChainDecision(reason=reason)

    def test_a_job_with_no_estimate_ignores_the_cap(self, monkeypatch):
        MemoryLimits(new=1000, extend=1000).install(monkeypatch)

        assert _decide(_args(481, longest_part=10), machine=None) == AutoChainDecision(reason="no_estimate")

    def test_applying_the_decision_sets_the_parts_of_a_job_that_fits(self, monkeypatch):
        monkeypatch.setattr(auto_chain_module, "video_weights", lambda *_args, **_kwargs: WEIGHTS)
        MemoryLimits(new=1000, extend=1000).install(monkeypatch)
        args = _args(481, longest_part=10)

        decision = auto_chain(args, CONFIG, "ltx", "ltx-8", "ltx-8", MACHINE)

        assert [part.frames for part in args.video_parts] == [241, 240]
        assert args.num_frames == 241
        assert decision.parts == args.video_parts


def _unsplittable(*, extending=False, upscale=False, end_image=False, prompt_file=False):
    return unsplittable(CONFIG, "ltx", extending=extending, upscale=upscale, end_image=end_image, prompt_file=prompt_file)


class TestUnsplittable:
    def test_a_job_nothing_blocks_has_no_reason(self):
        assert _unsplittable() is None
        assert _unsplittable(extending=True) is None

    def test_a_last_frame_blocks_a_new_clip_only(self):
        assert _unsplittable(end_image=True).code == END_IMAGE
        assert _unsplittable(extending=True, end_image=True) is None

    @pytest.mark.parametrize("family", ["ltx", "h3"])
    @pytest.mark.parametrize("extending", [False, True])
    def test_an_upscale_blocks_nothing_where_the_family_can_upscale_an_extension(self, monkeypatch, family, extending):
        monkeypatch.setattr(backends_module.sys, "platform", "linux")

        assert unsplittable(video_config(), family, extending=extending, upscale=True, end_image=False) is None

    def test_an_upscale_h3_cannot_make_on_a_mac_is_refused(self, monkeypatch):
        monkeypatch.setattr(backends_module.sys, "platform", "darwin")

        reason = unsplittable(video_config(), "h3", extending=False, upscale=True, end_image=False)

        assert reason is not None and reason.code == "refused" and reason.detail

    def test_an_upscale_the_family_cannot_make_on_an_extension_is_refused_with_its_own_reason(self, monkeypatch):
        asked = []

        def refuse(*_args, upscale, **_kwargs):
            asked.append(upscale)
            return "H3 can't upscale a clip on this platform." if upscale else None

        monkeypatch.setattr(auto_chain_module, "unsupported_video_request", refuse)

        assert _unsplittable() is None
        reason = _unsplittable(upscale=True)

        assert (reason.code, reason.detail) == ("refused", "H3 can't upscale a clip on this platform.")
        assert asked == [False, True]

    def test_a_prompts_file_blocks_a_new_clip_and_an_extension_before_any_other_reason(self, monkeypatch):
        assert _unsplittable(prompt_file=True).code == PROMPT_FILE
        assert _unsplittable(extending=True, prompt_file=True).code == PROMPT_FILE
        assert _unsplittable(upscale=True, end_image=True, prompt_file=True).code == PROMPT_FILE
        monkeypatch.setattr(auto_chain_module, "unsupported_video_request", lambda *_args, **_kwargs: "LTX can't extend a clip.")
        assert _unsplittable(prompt_file=True).code == PROMPT_FILE

    def test_a_family_that_cannot_extend_carries_its_own_refusal(self, monkeypatch):
        monkeypatch.setattr(auto_chain_module, "unsupported_video_request", lambda *_args, **_kwargs: "LTX can't extend a clip.")

        reason = _unsplittable(upscale=True)

        assert (reason.code, reason.detail) == ("refused", "LTX can't extend a clip.")


class TestAutoChain:
    @staticmethod
    def _run(args):
        return auto_chain(args, CONFIG, "ltx", "ltx-8", "ltx-8", MACHINE)

    @pytest.fixture(autouse=True)
    def _weights(self, monkeypatch):
        monkeypatch.setattr(auto_chain_module, "video_weights", lambda *_args, **_kwargs: WEIGHTS)

    def test_a_job_that_stays_one_clip_leaves_the_args_alone_and_returns_why(self, monkeypatch):
        MemoryLimits(new=161, extend=121).install(monkeypatch)
        args = _args(end_image=True)

        decision = self._run(args)

        assert decision.reason == "end_image"
        assert args.num_frames == 481
        assert not hasattr(args, "video_parts")

    def test_a_prompts_file_job_stays_one_clip_and_leaves_the_args_alone(self, monkeypatch):
        MemoryLimits(new=161, extend=121).install(monkeypatch)
        args = _args()

        decision = auto_chain(args, CONFIG, "ltx", "ltx-8", "ltx-8", MACHINE, prompt_file=True)

        assert decision.reason == "prompt_file"
        assert args.num_frames == 481
        assert not hasattr(args, "video_parts")

    def test_the_parts_of_a_new_clip_become_the_args_and_part_ones_length(self, monkeypatch):
        MemoryLimits(new=161, extend=121).install(monkeypatch)
        args = _args()

        decision = self._run(args)

        assert args.video_parts == decision.parts
        assert [part.frames for part in args.video_parts] == [177, 104, 104, 96]
        assert args.num_frames == 177
        assert is_new_chain(args)

    def test_the_parts_of_an_extension_size_part_ones_window_and_keep_the_new_frames(self, monkeypatch):
        MemoryLimits(new=1000, extend=41).install(monkeypatch)
        args = _args(73, extend=True)

        self._run(args)

        assert [part.frames for part in args.video_parts] == [16, 16, 16]
        assert (args.extend_frames, args.num_frames) == (48, 41)
        assert not is_new_chain(args)
