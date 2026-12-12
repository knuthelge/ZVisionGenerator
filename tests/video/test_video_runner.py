"""Tests for video batch orchestration (run_video_batch)."""

from __future__ import annotations


import os
import threading
import time
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from tests._factories import _make_plan, make_extend_source
from tests._factories import make_idea_plan
from tests._factories import _make_mock_video_backend, _make_video_args
from tests.video._helpers import make_ltx_info, make_video_request

from zvisiongenerator.core.job_plan import EnhanceStatus, JobPlan
from zvisiongenerator.core.types import StageOutcome
from zvisiongenerator.core.video_types import AudioTrack, ExtendCut, ExtendSpec, VideoWorkingArtifacts
from zvisiongenerator.utils.interactive import SkipSignal
from zvisiongenerator.utils.prompt_enhance import EnhanceSettings
from zvisiongenerator.utils.prompt_idea import IDEA_FAILED_ITEM, IDEA_SKIPPED_ITEM
from zvisiongenerator.utils.video_parts import ExtendPart, part_seed
from zvisiongenerator import video_runner as _video_runner
from zvisiongenerator.video_runner import run_video_batch


@pytest.mark.parametrize(
    ("resolved", "enhanced", "expected"),
    [("A harbour.", "A written harbour.", "A written harbour."), ("A harbour.", None, "A harbour."), ("A harbour.", "  ", "A harbour."), (None, None, "")],
)
def test_the_scene_a_later_part_sends_is_the_enhanced_one_else_the_resolved_one(resolved, enhanced, expected):
    assert make_video_request(resolved_scene=resolved, enhanced_scene=enhanced).sent_scene == expected


class TestRunVideoBatch:
    """Verify run_video_batch() loop execution and edge cases."""

    @pytest.mark.parametrize(
        ("runs", "prompts", "expected"),
        [
            (1, {"default": [("a sunset", None)]}, 1),
            (2, {"set1": [("prompt A", None), ("prompt B", None)]}, 4),
            (1, {"set_a": [("p1", None)], "set_b": [("p2", None), ("p3", None)]}, 3),
        ],
    )
    def test_every_prompt_of_every_set_runs_once_per_run(self, runs, prompts, expected):
        workflow = MagicMock()
        workflow.run.return_value = StageOutcome.success
        args = _make_video_args(runs=runs)
        config: dict = {"generation": {"seed_min": 4, "seed_max": 100}}

        run_video_batch(_make_mock_video_backend(), MagicMock(), make_ltx_info(), workflow, prompts, config, args, plan=_make_plan(prompts, args, config=config))

        assert workflow.run.call_count == expected

    @pytest.mark.parametrize(
        ("overrides", "expected"),
        [
            ({"upscale": 2, "upscale_steps": 30, "no_audio": True}, (2, 30, True)),
            ({"upscale": None, "upscale_steps": None, "no_audio": False}, (None, None, False)),
        ],
    )
    def test_the_upscale_and_audio_settings_reach_the_request(self, overrides, expected):
        workflow = MagicMock()
        workflow.run.return_value = StageOutcome.success
        args = _make_video_args(**overrides)
        prompts = {"default": [("a sunset", None)]}
        config: dict = {"generation": {"seed_min": 4, "seed_max": 100}}

        run_video_batch(_make_mock_video_backend(), MagicMock(), make_ltx_info(), workflow, prompts, config, args, plan=_make_plan(prompts, args, config=config))

        request = workflow.run.call_args.args[0]
        assert (request.upscale, request.upscale_steps, request.no_audio) == expected

    def test_zero_prompts_early_return(self):
        backend = _make_mock_video_backend()
        model = MagicMock()
        workflow = MagicMock()
        events: list[dict[str, object]] = []
        args = _make_video_args(runs=1)
        prompts: dict = {}
        config: dict = {}

        run_video_batch(backend, model, make_ltx_info(), workflow, prompts, config, args, progress_callback=events.append, plan=_make_plan(prompts, args, config=config))
        workflow.run.assert_not_called()

        assert events == [
            {
                "type": "batch_completed",
                "mode": "video",
                "total_iterations": 0,
                "completed_iterations": 0,
            }
        ]

    def test_failed_generation_emits_failed_terminal_batch_event(self):
        backend = _make_mock_video_backend()
        model = MagicMock()
        workflow = MagicMock()
        workflow.run.return_value = StageOutcome.failed
        events: list[dict[str, object]] = []
        args = _make_video_args(runs=1)
        prompts = {"default": [("fail prompt", None)]}
        config: dict = {}

        run_video_batch(backend, model, make_ltx_info(), workflow, prompts, config, args, progress_callback=events.append, plan=_make_plan(prompts, args, config=config))

        request = workflow.run.call_args.args[0]

        finished_events = [event for event in events if event["type"] == "generation_finished"]
        batch_events = [event for event in events if event["type"] == "batch_failed"]

        assert request.backend is backend
        assert request.model is model
        assert request.prompt == "fail prompt"
        assert request.seed == args.seed

        assert finished_events == [
            {
                "type": "generation_finished",
                "mode": "video",
                "run_index": 0,
                "total_runs": 1,
                "ran_iterations": 1,
                "total_iterations": 1,
                "set_name": "default",
                "prompt_index": 0,
                "total_prompts": 1,
                "prompt": "fail prompt",
                "seed": args.seed,
                "status": "failed",
                "message": "Video generation failed.",
            }
        ]
        assert len(batch_events) == 1
        assert batch_events[0]["message"] == "Video generation failed."
        assert not [event for event in events if event["type"] == "batch_completed"]
        assert batch_events[0]["mode"] == "video"
        assert batch_events[0]["completed_iterations"] == 1
        assert batch_events[0]["total_iterations"] == 1
        assert isinstance(batch_events[0]["total_time"], float)

    def test_step_progress_includes_video_generation_context(self):
        backend = _make_mock_video_backend()
        model = MagicMock()
        events: list[dict[str, object]] = []
        captured_requests = []

        def _emit_step_then_succeed(request, artifacts):
            captured_requests.append(request)
            assert request.step_callback is not None
            request.step_callback({"current_step": 3, "total_steps": request.steps, "phase": "video_generate"})
            artifacts.generation_time = 0.25
            artifacts.filename = "clip.mp4"
            return StageOutcome.success

        workflow = MagicMock()
        workflow.run.side_effect = _emit_step_then_succeed
        args = _make_video_args(runs=1, steps=8)
        prompts = {"default": [("a sunset", None)]}
        config: dict = {"generation": {"seed_min": 4, "seed_max": 100}}

        run_video_batch(backend, model, make_ltx_info(), workflow, prompts, config, args, progress_callback=events.append, plan=_make_plan(prompts, args, config=config))

        step_events = [event for event in events if event["type"] == "step_progress"]

        assert len(captured_requests) == 1
        assert captured_requests[0].backend is backend
        assert captured_requests[0].model is model
        assert captured_requests[0].prompt == "a sunset"
        assert captured_requests[0].seed == args.seed

        assert len(step_events) == 1
        assert step_events[0]["mode"] == "video"
        assert step_events[0]["phase"] == "video_generate"
        assert step_events[0]["current_step"] == 3
        assert step_events[0]["total_steps"] == 8
        assert step_events[0]["run_index"] == 0
        assert step_events[0]["total_runs"] == 1
        assert step_events[0]["ran_iterations"] == 1
        assert step_events[0]["total_iterations"] == 1
        assert step_events[0]["set_name"] == "default"
        assert step_events[0]["prompt_index"] == 0
        assert step_events[0]["total_prompts"] == 1

    def test_success_emits_generation_finished_with_shared_payload(self):
        backend = _make_mock_video_backend()
        model = MagicMock()
        events: list[dict[str, object]] = []
        captured_requests = []

        def _succeed_with_artifacts(request, artifacts):
            captured_requests.append(request)
            artifacts.generation_time = 0.25
            artifacts.filename = "clip.mp4"
            artifacts.video_path = "/tmp/clip.mp4"
            return StageOutcome.success

        workflow = MagicMock()
        workflow.run.side_effect = _succeed_with_artifacts
        args = _make_video_args(runs=1, steps=8, seed=77)
        prompts = {"default": [("a sunset", None)]}
        config: dict = {"generation": {"seed_min": 4, "seed_max": 100}}

        run_video_batch(backend, model, make_ltx_info(), workflow, prompts, config, args, progress_callback=events.append, plan=_make_plan(prompts, args, config=config))

        finished_events = [event for event in events if event["type"] == "generation_finished"]

        assert len(captured_requests) == 1
        assert captured_requests[0].backend is backend
        assert captured_requests[0].model is model
        assert captured_requests[0].prompt == "a sunset"
        assert captured_requests[0].seed == 77

        assert len(finished_events) == 1
        assert finished_events[0]["mode"] == "video"
        assert finished_events[0]["status"] == "success"
        assert finished_events[0]["run_index"] == 0
        assert finished_events[0]["total_runs"] == 1
        assert finished_events[0]["ran_iterations"] == 1
        assert finished_events[0]["total_iterations"] == 1
        assert finished_events[0]["set_name"] == "default"
        assert finished_events[0]["prompt_index"] == 0
        assert finished_events[0]["total_prompts"] == 1
        assert finished_events[0]["prompt"] == "a sunset"
        assert finished_events[0]["seed"] == 77
        assert captured_requests[0].prompt == finished_events[0]["prompt"]
        assert captured_requests[0].seed == finished_events[0]["seed"]
        assert finished_events[0]["filename"] == "clip.mp4"
        assert finished_events[0]["output_path"] == "/tmp/clip.mp4"
        assert finished_events[0]["generation_time"] == 0.25


@pytest.mark.filterwarnings("ignore:Video generation failed")
class TestVideoFailureMessages:
    """Failed generations and a failed batch carry a one-line reason."""

    @staticmethod
    def _run(workflow, *, runs=1, prompts=None):
        events: list[dict[str, object]] = []
        args = _make_video_args(runs=runs)
        prompts = prompts or {"default": [("p", None)]}
        config: dict = {}
        run_video_batch(
            _make_mock_video_backend(),
            MagicMock(),
            make_ltx_info(),
            workflow,
            prompts,
            config,
            args,
            progress_callback=events.append,
            plan=_make_plan(prompts, args, config=config),
        )
        return events

    def test_exception_message_is_one_line_on_finished_and_batch_failed(self):
        workflow = MagicMock()
        workflow.run.side_effect = RuntimeError("CUDA out of memory\n  while allocating\ttensor")

        events = self._run(workflow)

        (finished,) = [e for e in events if e["type"] == "generation_finished"]
        (batch,) = [e for e in events if e["type"] == "batch_failed"]
        assert finished["status"] == "failed"
        assert finished["message"] == "CUDA out of memory while allocating tensor"
        assert batch["message"] == finished["message"]

    def test_exception_without_text_falls_back_to_its_type_name(self):
        workflow = MagicMock()
        workflow.run.side_effect = ValueError()

        events = self._run(workflow)

        (finished,) = [e for e in events if e["type"] == "generation_finished"]
        assert finished["message"] == "ValueError"

    def test_stage_failure_uses_the_message_the_stage_set(self):
        def _fail(request, artifacts):
            artifacts.failure_message = "Extend produced no video segment."
            return StageOutcome.failed

        workflow = MagicMock()
        workflow.run.side_effect = _fail

        events = self._run(workflow)

        (finished,) = [e for e in events if e["type"] == "generation_finished"]
        (batch,) = [e for e in events if e["type"] == "batch_failed"]
        assert finished["message"] == "Extend produced no video segment."
        assert batch["message"] == "Extend produced no video segment."

    def test_the_batch_returns_the_last_failure_only_when_no_video_succeeded(self):
        outcomes = iter([StageOutcome.success, StageOutcome.failed])

        def _run(request, artifacts):
            outcome = next(outcomes)
            artifacts.failure_message = "boom" if outcome is StageOutcome.failed else None
            return outcome

        workflow = MagicMock()
        workflow.run.side_effect = _run
        args = _make_video_args(runs=2)
        prompts = {"default": [("a prompt", None)]}
        config: dict = {}
        partial = run_video_batch(_make_mock_video_backend(), MagicMock(), make_ltx_info(), workflow, prompts, config, args, plan=_make_plan(prompts, args, config=config))

        workflow.run.side_effect = None
        workflow.run.return_value = StageOutcome.failed
        args = _make_video_args(runs=1)
        total = run_video_batch(_make_mock_video_backend(), MagicMock(), make_ltx_info(), workflow, prompts, config, args, plan=_make_plan(prompts, args, config=config))

        assert partial is None
        assert total == "Video generation failed."

    def test_batch_failed_carries_the_last_failed_generations_message(self):
        messages = iter(["first reason", "second reason"])

        def _fail(request, artifacts):
            artifacts.failure_message = next(messages)
            return StageOutcome.failed

        workflow = MagicMock()
        workflow.run.side_effect = _fail

        events = self._run(workflow, runs=2)

        finished = [e for e in events if e["type"] == "generation_finished"]
        (batch,) = [e for e in events if e["type"] == "batch_failed"]
        assert [e["message"] for e in finished] == ["first reason", "second reason"]
        assert batch["message"] == "second reason"

    def test_success_and_completed_batch_have_no_message(self):
        def _succeed(request, artifacts):
            artifacts.filename = "clip.mp4"
            return StageOutcome.success

        workflow = MagicMock()
        workflow.run.side_effect = _succeed

        events = self._run(workflow)

        for event in events:
            if event["type"] in {"generation_finished", "batch_completed"}:
                assert "message" not in event


class TestVideoSceneRequests:
    """The runner hands each iteration's planned scene (and the job's recorded inputs) to its request."""

    def _requests(self, prompts, *, plan_scene=None, scene_by_set=None, plan_transform=None, **arg_overrides):
        captured: list = []
        workflow = MagicMock()
        workflow.run.side_effect = lambda request, artifacts: captured.append(request) or StageOutcome.success
        args = _make_video_args(runs=1, **arg_overrides)
        plan = _make_plan(prompts, args, config={}, scene=plan_scene, scene_by_set=scene_by_set)
        if plan_transform is not None:
            plan = plan_transform(plan)
        run_video_batch(_make_mock_video_backend(), MagicMock(), make_ltx_info(), workflow, prompts, {}, args, plan=plan)
        return captured

    def test_plain_job_has_no_scene_fields(self):
        (request,) = self._requests({"s": [("a sunset", None)]})
        assert (request.scene, request.resolved_scene, request.enhanced_scene, request.scene_input, request.prompt_input) == (None,) * 5

    def test_job_scene_reaches_every_request(self):
        requests = self._requests({"s": [("a", None), ("b", None)]}, plan_scene="A {castle|castle}.")
        assert [(r.scene, r.resolved_scene) for r in requests] == [("A {castle|castle}.", "A castle.")] * 2

    def test_entry_scene_beats_the_job_scene(self):
        requests = self._requests({"s": [("a", None), ("b", None)]}, plan_scene="Job.", scene_by_set={"s": ["Entry.", None]})
        assert [r.scene for r in requests] == ["Entry.", "Job."]

    def test_scene_only_job_runs_with_an_empty_prompt(self):
        (request,) = self._requests({"prompt": [("", None)]}, plan_scene="A castle at dusk.")
        assert request.prompt == "" and request.resolved_prompt == "" and request.resolved_scene == "A castle at dusk."

    def test_enhanced_pair_reaches_the_request(self):
        def _enhance(plan):
            return JobPlan(
                iterations=tuple(
                    replace(it, enhance=EnhanceSettings(), enhanced_prompt="A knight rides in.", enhanced_scene="A grey castle.", enhance_status=EnhanceStatus.ENHANCED) for it in plan.iterations
                )
            )

        (request,) = self._requests({"s": [("a knight", None)]}, plan_scene="A castle.", plan_transform=_enhance)
        assert (request.enhanced_prompt, request.enhanced_scene) == ("A knight rides in.", "A grey castle.")
        assert request.scene == "A castle." and request.prompt == "a knight"

    def test_recorded_inputs_come_from_args(self):
        (request,) = self._requests({"s": [("A knight rides in.", None)]}, scene_input="A castle.", prompt_input="a knight rides in")
        assert request.scene_input == "A castle." and request.prompt_input == "a knight rides in"


class TestVideoSceneEndToEnd:
    """Run the real stages behind ``run_video_batch`` and check the one composed prompt sent and the config recorded."""

    def _run(self, tmp_path, prompts, *, enhance=False, plan_transform=None, scene=None, scene_by_set=None):
        from argparse import Namespace
        from unittest.mock import patch

        from zvisiongenerator.workflows import build_video_workflow

        backend = _make_mock_video_backend()
        backend.text_to_video.return_value = tmp_path / "out.mp4"
        args = _make_video_args(runs=1, output=str(tmp_path))
        plan = _make_plan(prompts, args, config={}, scene=scene, scene_by_set=scene_by_set)
        if plan_transform is not None:
            plan = plan_transform(plan)
        workflow = build_video_workflow(Namespace(image_path=None, no_audio=False), enhance=enhance)
        with patch("zvisiongenerator.workflows.video_stages.embed_mp4_config") as embed:
            run_video_batch(backend, MagicMock(), make_ltx_info(), workflow, prompts, {}, args, plan=plan)
        sent = [call.kwargs["prompt"] for call in backend.text_to_video.call_args_list]
        return sent, [call.args[1] for call in embed.call_args_list]

    def test_entry_scene_beats_job_scene_and_is_sent_once(self, tmp_path):
        sent, payloads = self._run(tmp_path, {"s": [("a knight rides in", None), ("a dog runs", None)]}, scene="Job.", scene_by_set={"s": ["Entry.", None]})
        assert sent == ["Entry. a knight rides in", "Job. a dog runs"]
        assert [p["scene"] for p in payloads] == ["Entry.", "Job."]
        assert [p["prompt"] for p in payloads] == ["a knight rides in", "a dog runs"]

    def test_enhanced_pair_is_sent_once_and_recorded_apart(self, tmp_path):
        def _enhance(plan):
            return JobPlan(
                iterations=tuple(
                    replace(it, enhance=EnhanceSettings(), enhanced_prompt="A knight gallops in.", enhanced_scene="A grey castle.", enhance_status=EnhanceStatus.ENHANCED) for it in plan.iterations
                )
            )

        sent, (payload,) = self._run(tmp_path, {"s": [("a knight", None)]}, enhance=True, plan_transform=_enhance, scene="A castle.")
        assert sent == ["A grey castle. A knight gallops in."]
        assert sent[0].count("A grey castle.") == 1 and "A castle." not in sent[0]
        assert (payload["scene"], payload["prompt"]) == ("A grey castle.", "A knight gallops in.")
        assert (payload["scene_input"], payload["prompt_input"]) == ("A castle.", "a knight")

    def test_plain_run_records_no_scene_keys(self, tmp_path):
        sent, (payload,) = self._run(tmp_path, {"s": [("a sunset", None)]})
        assert sent == ["a sunset"]
        assert not {"scene", "scene_input", "prompt_input"} & payload.keys()


class TestVideoControls:
    """Verify the queued controls (Next, Pause, Repeat, Quit) act on a video batch as they do on an image batch."""

    @staticmethod
    def _run(workflow, *, runs: int, skip_signal, on_event=None, **arg_overrides):
        events: list[dict[str, object]] = []

        def _record(event):
            events.append(event)
            if on_event is not None:
                on_event(event)

        args = _make_video_args(runs=runs, steps=8, **arg_overrides)
        prompts = {"default": [("a sunset", None)]}
        config: dict = {"generation": {"seed_min": 4, "seed_max": 100}}
        run_video_batch(
            _make_mock_video_backend(),
            MagicMock(),
            make_ltx_info(),
            workflow,
            prompts,
            config,
            args,
            progress_callback=_record,
            plan=_make_plan(prompts, args, config=config),
            skip_signal=skip_signal,
        )
        return events

    @staticmethod
    def _resume_once_waiting(skip_signal) -> None:
        """Resume *skip_signal* from a thread as soon as it waits for a key."""

        def _resume():
            while not skip_signal.is_waiting_for_resume():
                time.sleep(0.001)
            skip_signal.resume()

        threading.Thread(target=_resume, daemon=True).start()

    def test_quit_queued_before_a_video_stops_the_batch_without_running_it(self):
        skip_signal = SkipSignal()
        skip_signal.queue_action("quit")
        workflow = MagicMock()

        events = self._run(workflow, runs=2, skip_signal=skip_signal)

        workflow.run.assert_not_called()
        assert events[-1] == {"type": "batch_cancelled", "mode": "video", "completed_iterations": 0, "total_iterations": 2}

    def test_quit_stops_the_running_video_at_its_next_step_and_skips_the_rest(self):
        skip_signal = SkipSignal()
        steps_seen: list[int] = []

        def _denoise(request, artifacts):
            for step in range(1, 9):
                if step == 3:
                    skip_signal.queue_action("quit")
                request.step_callback({"current_step": step, "total_steps": 8})
                steps_seen.append(step)
            return StageOutcome.success

        workflow = MagicMock()
        workflow.run.side_effect = _denoise

        events = self._run(workflow, runs=3, skip_signal=skip_signal)

        assert steps_seen == [1, 2]
        assert workflow.run.call_count == 1
        assert not [event for event in events if event["type"] == "generation_finished"]
        assert events[-1]["type"] == "batch_cancelled"
        assert events[-1]["completed_iterations"] == 0

    def test_quit_after_a_finished_video_cancels_with_it_counted(self):
        skip_signal = SkipSignal()
        workflow = MagicMock()
        workflow.run.side_effect = lambda request, artifacts: skip_signal.queue_action("quit") or StageOutcome.success

        events = self._run(workflow, runs=2, skip_signal=skip_signal)

        assert workflow.run.call_count == 1
        assert [e["status"] for e in events if e["type"] == "generation_finished"] == ["success"]
        assert events[-1] == {"type": "batch_cancelled", "mode": "video", "completed_iterations": 1, "total_iterations": 2}

    def test_next_stops_the_running_video_and_the_batch_goes_on(self):
        skip_signal = SkipSignal()
        calls = 0

        def _denoise(request, artifacts):
            nonlocal calls
            calls += 1
            for step in range(1, 5):
                if calls == 1 and step == 2:
                    skip_signal.queue_action("skip")
                    time.sleep(0.01)
                request.step_callback({"current_step": step, "total_steps": 4})
            artifacts.video_path = "/out/clip.mp4"
            return StageOutcome.success

        workflow = MagicMock()
        workflow.run.side_effect = _denoise

        events = self._run(workflow, runs=2, skip_signal=skip_signal)

        finished = [e for e in events if e["type"] == "generation_finished"]
        assert [e["status"] for e in finished] == ["skipped", "success"]
        assert finished[0]["generation_time"] > 0
        assert not finished[0].get("output_path")
        assert finished[1]["output_path"] == "/out/clip.mp4"
        assert events[-1]["type"] == "batch_completed"
        assert events[-1]["completed_iterations"] == 2
        assert "batch_cancelled" not in [e["type"] for e in events]

    def test_a_next_before_a_video_or_on_its_last_step_is_dropped_and_the_video_stays_saved(self):
        skip_signal = SkipSignal()
        skip_signal.queue_action("skip")

        def _denoise(request, artifacts):
            request.step_callback({"current_step": 1, "total_steps": 2})
            skip_signal.queue_action("skip")
            request.step_callback({"current_step": 2, "total_steps": 2})
            return StageOutcome.success

        workflow = MagicMock()
        workflow.run.side_effect = _denoise

        events = self._run(workflow, runs=2, skip_signal=skip_signal)

        assert [e["status"] for e in events if e["type"] == "generation_finished"] == ["success", "success"]
        assert events[-1]["type"] == "batch_completed"

    def test_a_quit_on_the_last_step_saves_the_video_and_then_cancels(self):
        skip_signal = SkipSignal()

        def _denoise(request, artifacts):
            request.step_callback({"current_step": 0, "total_steps": 1})
            skip_signal.queue_action("quit")
            request.step_callback({"current_step": 1, "total_steps": 1})
            artifacts.video_path = "/out/clip.mp4"
            return StageOutcome.success

        workflow = MagicMock()
        workflow.run.side_effect = _denoise

        events = self._run(workflow, runs=2, skip_signal=skip_signal)

        assert [e["status"] for e in events if e["type"] == "generation_finished"] == ["success"]
        assert workflow.run.call_count == 1
        assert events[-1] == {"type": "batch_cancelled", "mode": "video", "completed_iterations": 1, "total_iterations": 2}

    def test_a_next_at_the_end_of_the_first_stage_of_a_two_stage_render_still_stops_it(self):
        skip_signal = SkipSignal()
        steps_seen: list[int] = []

        def _denoise(request, artifacts):
            # Two stages report summed totals (4 + 3), so the end of stage 1 is not the end of the render.
            for step in range(1, 8):
                if step == 4:
                    skip_signal.queue_action("skip")
                request.step_callback({"current_step": step, "total_steps": 7})
                steps_seen.append(step)
            return StageOutcome.success

        workflow = MagicMock()
        workflow.run.side_effect = _denoise

        events = self._run(workflow, runs=1, skip_signal=skip_signal)

        assert steps_seen == [1, 2, 3]
        assert [e["status"] for e in events if e["type"] == "generation_finished"] == ["skipped"]

    def test_pause_queued_before_and_during_a_video_waits_before_and_after_it(self):
        skip_signal = SkipSignal()
        skip_signal.queue_action("pause")
        workflow = MagicMock()
        workflow.run.side_effect = lambda request, artifacts: skip_signal.queue_action("pause") or StageOutcome.success

        def _on_event(event):
            if event["type"] == "job_paused":
                self._resume_once_waiting(skip_signal)

        events = self._run(workflow, runs=1, skip_signal=skip_signal, on_event=_on_event)

        types = [e["type"] for e in events]
        assert types.count("job_paused") == types.count("job_resumed") == 2
        assert {e["mode"] for e in events if e["type"] in ("job_paused", "job_resumed")} == {"video"}
        assert types.index("job_paused") < types.index("job_resumed") < types.index("generation_started")
        assert types.index("generation_finished") < len(types) - 1 - types[::-1].index("job_paused")
        assert workflow.run.call_count == 1
        assert types[-1] == "batch_completed"

    def test_quit_while_paused_cancels_and_no_second_video_starts(self):
        skip_signal = SkipSignal()
        workflow = MagicMock()
        workflow.run.side_effect = lambda request, artifacts: skip_signal.queue_action("pause") or StageOutcome.success

        def _on_event(event):
            if event["type"] == "job_paused":
                skip_signal.queue_action("quit")
                skip_signal.resume()

        events = self._run(workflow, runs=2, skip_signal=skip_signal, on_event=_on_event)

        assert workflow.run.call_count == 1
        assert events[-1] == {"type": "batch_cancelled", "mode": "video", "completed_iterations": 1, "total_iterations": 2}

    def test_repeat_after_a_video_renders_the_same_prompt_again_with_a_new_seed(self):
        skip_signal = SkipSignal()
        requests = []

        def _generate(request, artifacts):
            requests.append(request)
            if len(requests) == 1:
                skip_signal.queue_action("repeat")
            return StageOutcome.success

        workflow = MagicMock()
        workflow.run.side_effect = _generate

        with patch("zvisiongenerator.job_controls.random.randint", return_value=77):
            events = self._run(workflow, runs=2, skip_signal=skip_signal)

        types = [e["type"] for e in events]
        assert len(requests) == 3
        assert [r.prompt for r in requests] == ["a sunset"] * 3
        assert requests[1].seed == 77
        assert requests[1].resolved_prompt == requests[0].resolved_prompt
        assert types.count("prompt_started") == 2
        assert types.count("generation_started") == 3
        repeat = types.index("generation_repeat")
        assert [e["seed"] for e in events if e["type"] == "generation_started"][1] == 77
        assert [e["seed"] for e in events if e["type"] == "generation_finished"][1] == 77
        assert types.index("generation_finished") < repeat < types.index("generation_started", repeat)
        assert events[-1]["type"] == "batch_completed"
        assert events[-1]["completed_iterations"] == 3

    def test_pause_after_a_failed_video_is_honoured_and_repeat_is_dropped(self):
        for action, paused in (("pause", True), ("repeat", False)):
            skip_signal = SkipSignal()
            workflow = MagicMock()
            workflow.run.side_effect = lambda request, artifacts, action=action, skip_signal=skip_signal: skip_signal.queue_action(action) or StageOutcome.failed

            def _on_event(event, skip_signal=skip_signal):
                if event["type"] == "job_paused":
                    self._resume_once_waiting(skip_signal)

            events = self._run(workflow, runs=2, skip_signal=skip_signal, on_event=_on_event)

            types = [e["type"] for e in events]
            assert workflow.run.call_count == 2
            assert ("job_paused" in types) is paused
            assert "generation_repeat" not in types

    def test_a_next_stopped_video_stays_out_of_the_eta_and_a_batch_with_no_success_and_a_failure_fails(self):
        skip_signal = SkipSignal()
        calls = 0

        def _denoise(request, artifacts):
            nonlocal calls
            calls += 1
            if calls == 1:
                skip_signal.queue_action("skip")
                time.sleep(0.01)
                request.step_callback({"current_step": 1, "total_steps": 4})
            return StageOutcome.failed

        workflow = MagicMock()
        workflow.run.side_effect = _denoise

        events = self._run(workflow, runs=2, skip_signal=skip_signal)

        assert [e["status"] for e in events if e["type"] == "generation_finished"] == ["skipped", "failed"]
        assert [e["avg_secs"] for e in events if e["type"] == "prompt_started"] == [None, None]
        assert events[-1]["type"] == "batch_failed"

    def test_repeats_keep_the_eta_positive_and_the_final_counts_within_the_total(self):
        skip_signal = SkipSignal()
        calls = 0

        def _generate(request, artifacts):
            nonlocal calls
            calls += 1
            time.sleep(0.001)
            if calls <= 2:
                skip_signal.queue_action("repeat")
            return StageOutcome.success

        workflow = MagicMock()
        workflow.run.side_effect = _generate

        events = self._run(workflow, runs=2, skip_signal=skip_signal)

        second = [e for e in events if e["type"] == "prompt_started"][1]
        assert second["eta_secs"] == pytest.approx(second["avg_secs"])
        assert {key: events[-1][key] for key in ("type", "completed_iterations", "total_iterations")} == {"type": "batch_completed", "completed_iterations": 4, "total_iterations": 4}

    def test_a_repeat_after_a_discarded_review_is_a_new_attempt_of_the_same_iteration(self):
        skip_signal = SkipSignal()
        decisions = iter(["discard", "approve"])

        def _render(request, artifacts):
            request.review(Path("small.mp4"))
            return StageOutcome.success

        def _on_event(event):
            if event["type"] == "job_paused" and "review" in event:
                decision = next(decisions)
                if decision == "discard":
                    skip_signal.queue_action("repeat")
                skip_signal.set_review_decision(decision)

        workflow = MagicMock()
        workflow.run.side_effect = _render

        events = self._run(workflow, runs=1, skip_signal=skip_signal, on_event=_on_event, upscale=2, review=True)

        assert [(e["review"]["iteration"], e["review"]["attempt"]) for e in events if e["type"] == "job_paused"] == [(1, 1), (1, 2)]

    def test_a_retake_makes_the_clip_again_with_a_new_seed_and_saves_one_video(self):
        skip_signal = SkipSignal()
        decisions = iter(["retake", "approve"])
        seeds: list[int] = []

        def _render(request, artifacts):
            seeds.append(request.seed)
            request.review(Path("small.mp4"))
            return StageOutcome.success

        def _on_event(event):
            if event["type"] == "job_paused" and "review" in event:
                skip_signal.set_review_decision(next(decisions))

        workflow = MagicMock()
        workflow.run.side_effect = _render

        with patch("zvisiongenerator.job_controls.random.randint", return_value=55):
            events = self._run(workflow, runs=1, skip_signal=skip_signal, on_event=_on_event, upscale=2, review=True, seed=7)

        assert seeds == [7, 55]
        assert [(e["review"]["iteration"], e["review"]["attempt"]) for e in events if e["type"] == "job_paused"] == [(1, 1), (1, 2)]
        assert [e["status"] for e in events if e["type"] == "generation_finished"] == ["success"]
        assert len([e for e in events if e["type"] == "generation_started"]) == 2
        assert {key: events[-1][key] for key in ("type", "completed_iterations", "total_iterations")} == {"type": "batch_completed", "completed_iterations": 1, "total_iterations": 1}

    def test_the_events_of_a_clip_made_again_with_an_edited_prompt_show_that_prompt(self):
        skip_signal = SkipSignal()
        answers = iter([("retake", "She {x|y}."), ("approve", None)])

        def _render(request, artifacts):
            request.review(Path("small.mp4"))
            return StageOutcome.success

        def _on_event(event):
            if event["type"] == "job_paused" and "review" in event:
                decision, prompt = next(answers)
                skip_signal.set_review_decision(decision, prompt=prompt)

        workflow = MagicMock()
        workflow.run.side_effect = _render

        events = self._run(workflow, runs=1, skip_signal=skip_signal, on_event=_on_event, upscale=2, review=True, seed=7)

        starts = [e["prompt"] for e in events if e["type"] == "workflow_started"]
        assert starts[0] == "a sunset" and starts[1] in ("She x.", "She y.")
        assert [e["prompt"] for e in events if e["type"] == "generation_finished"] == [starts[1]]


class TestEndImageBatch:
    """An end image in the arguments reaches each run's request."""

    @pytest.mark.parametrize(("end_image", "expected"), [("/tmp/last.png", "/tmp/last.png"), (None, None)])
    def test_request_carries_the_end_image(self, end_image, expected):
        requests = []
        workflow = MagicMock()
        workflow.run.side_effect = lambda request, artifacts: requests.append(request) or StageOutcome.success
        args = _make_video_args(image_path="/tmp/first.png", end_image_path=end_image)
        prompts = {"default": [("a dog", None)]}
        config: dict = {"generation": {"seed_min": 4, "seed_max": 10**9}}

        run_video_batch(_make_mock_video_backend(), MagicMock(), make_ltx_info(), workflow, prompts, config, args, plan=_make_plan(prompts, args, config=config))

        (request,) = requests
        assert (request.image_path, request.end_image_path) == ("/tmp/first.png", expected)


class TestReferenceBatch:
    """The reference paths in the arguments reach each run's request."""

    @pytest.mark.parametrize(("paths", "expected"), [(["/tmp/a.png", "/tmp/b.png"], ("/tmp/a.png", "/tmp/b.png")), ([], ()), (None, ())])
    def test_request_carries_the_reference_paths(self, paths, expected):
        requests = []
        workflow = MagicMock()
        workflow.run.side_effect = lambda request, artifacts: requests.append(request) or StageOutcome.success
        args = _make_video_args(reference_paths=paths)
        prompts = {"default": [("a dog", None)]}
        config: dict = {"generation": {"seed_min": 4, "seed_max": 10**9}}

        run_video_batch(_make_mock_video_backend(), MagicMock(), make_ltx_info(), workflow, prompts, config, args, plan=_make_plan(prompts, args, config=config))

        (request,) = requests
        assert request.reference_paths == expected
        assert request.prompt == "a dog"


class TestAudioTrackBatch:
    """A track in the arguments reaches every run's request."""

    def test_every_run_follows_the_same_track(self):
        requests = []
        workflow = MagicMock()
        workflow.run.side_effect = lambda request, artifacts: requests.append(request) or StageOutcome.success
        track = AudioTrack("/in/voice.mp3", 1.5)
        args = _make_video_args(runs=3, audio_track=track, fps=24.0)
        prompts = {"default": [("a dog", None)]}
        config: dict = {"generation": {"seed_min": 4, "seed_max": 10**9}}

        run_video_batch(_make_mock_video_backend(), MagicMock(), make_ltx_info(), workflow, prompts, config, args, plan=_make_plan(prompts, args, config=config))

        assert [request.audio_track for request in requests] == [track, track, track]
        assert {request.fps for request in requests} == {24.0}

    def test_each_finished_clip_prints_the_stretch_of_the_track_it_used(self, capsys):
        workflow = MagicMock()
        workflow.run.return_value = StageOutcome.success
        args = _make_video_args(audio_track=AudioTrack("/in/music/song.mp3", 90.0), fps=24.0, num_frames=97)
        prompts = {"default": [("a dog", None)]}
        config: dict = {"generation": {"seed_min": 4, "seed_max": 10**9}}

        run_video_batch(_make_mock_video_backend(), MagicMock(), make_ltx_info(), workflow, prompts, config, args, plan=_make_plan(prompts, args, config=config))

        assert "Audio track: song.mp3 1:30.0\u20131:34.0" in capsys.readouterr().out


class TestExtendBatch:
    """Verify an extension job builds its request from the extend arguments and plans each run with its own seed."""

    def _source(self):
        return make_extend_source(scene="A street at night.", prompt="She walks away.")

    def _run(self, *, runs=1, prompts=None, **arg_overrides):
        requests = []
        workflow = MagicMock()
        workflow.run.side_effect = lambda request, artifacts: requests.append(request) or StageOutcome.success
        source = self._source()
        args = _make_video_args(runs=runs, width=512, height=256, num_frames=25 + 48, extend_source=source, extend_frames=48, **arg_overrides)
        prompts = prompts or {"default": [("", None)]}
        config: dict = {"generation": {"seed_min": 4, "seed_max": 10**9}}
        run_video_batch(_make_mock_video_backend(), MagicMock(), make_ltx_info(), workflow, prompts, config, args, plan=_make_plan(prompts, args, config=config, scene=source.scene))
        return requests, source

    def test_request_carries_the_extend_spec_and_the_window_size(self):
        (request,), source = self._run()
        assert request.extend == ExtendSpec(source, 48)
        assert (request.width, request.height, request.num_frames) == (512, 256, 73)
        assert request.image_path is None and request.upscale is None

    def test_a_cut_reaches_the_extend_spec(self):
        cut = ExtendCut(keep_frames=61, seconds=2.5, original=Path("/videos/walk.mp4"))

        (request,), source = self._run(extend_cut=cut)

        assert request.extend == ExtendSpec(source, 48, cut)

    def test_planned_scene_reaches_the_request_and_an_empty_prompt_is_accepted(self):
        (request,), _ = self._run()
        assert request.prompt == "" and request.scene == "A street at night." and request.resolved_scene == "A street at night."

    def test_sibling_runs_get_different_seeds(self):
        with patch("zvisiongenerator.preflight.random.randint", side_effect=[1111, 2222]):
            requests, _ = self._run(runs=2, seed=None)
        assert [r.seed for r in requests] == [1111, 2222]
        assert all(r.extend is not None and r.extend.frames == 48 for r in requests)

    def test_fixed_seed_repeats_across_runs(self):
        requests, _ = self._run(runs=2, seed=9)
        assert [r.seed for r in requests] == [9, 9]

    def test_the_request_records_the_picked_model_name_over_the_resolved_model(self):
        (request,), _ = self._run(model="org/resolved-repo", model_name="ltx-4")
        assert request.model_name == "ltx-4"

    def test_other_jobs_have_no_extend(self):
        workflow = MagicMock()
        workflow.run.return_value = StageOutcome.success
        args = _make_video_args()
        prompts = {"default": [("a sunset", None)]}
        run_video_batch(_make_mock_video_backend(), MagicMock(), make_ltx_info(), workflow, prompts, {}, args, plan=_make_plan(prompts, args))
        assert workflow.run.call_args.args[0].extend is None


class _ChainWorkflow:
    """A fake workflow: each run is recorded, writes its output file under the request's name and acts as *script* says.

    A run that carries ``request.filename`` (every part of a chain) writes that name in ``request.output_dir``; one without
    writes ``clip.mp4`` in the workflow's own folder. The file holds the text ``part <n>``.
    """

    def __init__(self, label: str, runs: list, output_dir: Path, *, script=None):
        self.name = label
        self.label = label
        self.runs = runs
        self.output_dir = output_dir
        self.script = script or (lambda number, request, artifacts: None)
        self.records: list[dict] = []

    def run(self, request, artifacts):
        self.runs.append((self.label, request))
        number = len(self.runs)
        request.step_callback({"current_step": 1, "total_steps": 2})
        name = request.filename or "clip.mp4"
        path = Path(request.output_dir if request.filename else self.output_dir) / name
        path.write_text(f"part {number}")
        artifacts.filename = name
        artifacts.video_path = path
        artifacts.generation_time = 10.0
        outcome = self.script(number, request, artifacts)
        request.step_callback({"current_step": 2, "total_steps": 2})
        if outcome is None and request.record is not None:
            self.records.append(request.record(artifacts))
        return StageOutcome.success if outcome is None else outcome


class TestVideoChains:
    """Verify a job with ``args.video_parts`` makes each video in parts, each part a file in a hidden folder; when the chain ends the newest part is the one video."""

    PARTS = (ExtendPart(frames=65, window=65), ExtendPart(frames=64, window=89), ExtendPart(frames=40, window=65))

    @staticmethod
    def _source_at(_path: Path):
        """Return a ``load_extend_source`` fake: the source of a chain's file, which grows by 64 frames each time it is read."""
        frames = {"count": 65}

        def _load(file):
            assert Path(file).read_text().startswith("part ")
            source = make_extend_source(path=Path(file), frame_count=frames["count"], scene="A woman on a street.", prompt="She walks.")
            frames["count"] += 64
            return source

        return _load

    def _run(self, tmp_path, *, parts=None, new=True, script_new=None, script_extend=None, runs=1, skip_signal=None, on_event=None, prompts=None, scene=None, plan_transform=None, **arg_overrides):
        parts = parts or self.PARTS
        main_runs: list = []
        first = _ChainWorkflow("new" if new else "extend", main_runs, tmp_path, script=script_new)
        later = _ChainWorkflow("extend", main_runs, tmp_path, script=script_extend) if new else None
        events: list[dict] = []

        def _record(event):
            events.append(event)
            if on_event is not None:
                on_event(event, tmp_path)

        base = dict(runs=runs, steps=8, output=str(tmp_path), video_parts=parts, num_frames=parts[0].window, seed=100)
        if new:
            base.update(image_path="start.png", end_image_path="end.png", reference_paths=["ref.png"])
        else:
            base.update(extend_source=make_extend_source(path=tmp_path / "original.mp4"), extend_frames=sum(p.frames for p in parts), fps=24.0)
        base.update(arg_overrides)
        args = _make_video_args(**base)
        prompts = prompts or {"default": [('She says "hello" loudly. She walks away.', None)]}
        config: dict = {"generation": {"seed_min": 4, "seed_max": 100}}
        plan = _make_plan(prompts, args, config=config, scene=scene)
        if plan_transform is not None:
            plan = plan_transform(plan)
        with (
            patch("zvisiongenerator.video_runner.build_video_workflow", return_value=later) as self.built,
            patch("zvisiongenerator.video_runner.load_extend_source", side_effect=self._source_at(tmp_path / "clip.mp4")),
            patch("zvisiongenerator.video_runner.generate_filename", return_value="chain"),  # a part's file is chain.mp4, then chain_2.mp4 and on
        ):
            failure = run_video_batch(
                _make_mock_video_backend(),
                MagicMock(),
                make_ltx_info(),
                first,
                prompts,
                config,
                args,
                progress_callback=_record,
                plan=plan,
                skip_signal=skip_signal,
            )
        return main_runs, events, failure, (first, later)

    # -- the parts -----------------------------------------------------------

    def test_a_new_chain_runs_part_one_as_the_job_and_the_rest_as_extends_of_its_file(self, tmp_path):
        runs, events, failure, (first, later) = self._run(tmp_path, audio_track=AudioTrack("song.mp3", 10.0), fps=24.0)

        assert failure is None
        assert [label for label, _ in runs] == ["new", "extend", "extend"]
        one, two, three = (request for _, request in runs)
        assert (one.num_frames, one.extend, one.image_path, one.end_image_path, one.reference_paths) == (65, None, "start.png", "end.png", ("ref.png",))
        folder = Path(one.output_dir)
        assert folder.parent == tmp_path and folder.name.startswith(".ziv-tmp-chain-") and not folder.exists()
        assert (two.extend.source.path, two.extend.frames, two.num_frames) == (folder / "part-1.mp4", 64, 89)
        assert (three.extend.source.path, three.extend.frames, three.num_frames) == (folder / "part-2.mp4", 40, 65)  # part 3 continues the file part 2 made
        assert two.extend.source.prompt is None and two.extend.cut is None
        assert [r.image_path for r in (two, three)] == [None, None] and [r.end_image_path for r in (two, three)] == [None, None]
        assert two.reference_paths == three.reference_paths == ("ref.png",)
        assert [r.seed for r in (one, two, three)] == [100, 4, 5]
        assert [r.audio_track.start for r in (one, two, three)] == [10.0, pytest.approx(10.0 + 65 / 24), pytest.approx(10.0 + 129 / 24)]
        assert [r.filename for r in (one, two, three)] == ["part-1.mp4", "part-2.mp4", "part-3.mp4"]
        assert {r.output_dir for r in (one, two, three)} == {str(folder)}

    @pytest.mark.parametrize("new", [True, False], ids=["new-chain", "extend-chain"])
    def test_an_upscaled_chain_upscales_every_part(self, tmp_path, new):
        runs, _, failure, _ = self._run(tmp_path, new=new, upscale=2, upscale_steps=6)

        assert failure is None
        assert len(runs) == 3
        assert [(request.upscale, request.upscale_steps) for _, request in runs] == [(2, 6)] * 3

    def test_the_extend_workflow_of_the_later_parts_is_built_from_the_args_for_a_new_chain_only(self, tmp_path):
        self._run(tmp_path)
        new_chain_builds = self.built.call_args_list
        self._run(tmp_path, new=False)

        assert [(call.kwargs["extend"], call.kwargs["enhance"]) for call in new_chain_builds] == [(True, False)]
        assert self.built.call_count == 0

    def test_an_extend_chain_extends_the_source_in_part_one_and_its_own_file_after(self, tmp_path):
        cut = ExtendCut(keep_frames=61, seconds=2.5, original=tmp_path / "original.mp4")
        original = tmp_path / "original.mp4"
        original.write_text("the user's clip")
        runs, _, failure, (first, later) = self._run(tmp_path, new=False, extend_cut=cut)

        assert failure is None and later is None
        assert [label for label, _ in runs] == ["extend"] * 3
        one, two, three = (request for _, request in runs)
        assert one.extend.source is not None and one.extend.frames == 65 and one.extend.cut == cut and one.num_frames == 65
        assert (two.extend.source.path, two.extend.frames, two.extend.cut) == (Path(one.output_dir) / "part-1.mp4", 64, None)
        assert (three.extend.frames, three.num_frames) == (40, 65)
        assert original.read_text() == "the user's clip"
        assert sorted(p.name for p in tmp_path.iterdir()) == ["chain.mp4", "original.mp4"]

    def test_part_one_sends_the_scene_and_action_and_a_later_part_with_no_text_sends_the_scene_alone(self, tmp_path):
        runs, *_ = self._run(tmp_path, scene="A street at night.")

        assert [(request.resolved_scene, request.resolved_prompt) for _, request in runs] == [
            ("A street at night.", 'She says "hello" loudly. She walks away.'),
            ("A street at night.", ""),
            ("A street at night.", ""),
        ]

    def test_each_later_part_gets_its_own_text_and_the_texts_are_recorded(self, tmp_path):
        runs, _, _, (_, later) = self._run(tmp_path, next_parts=("one", ""))

        assert [request.resolved_prompt for _, request in runs[1:]] == ["one", ""]
        assert {request.next_parts for _, request in runs} == {("one", "")}
        assert all(payload["next_parts"] == ["one", ""] and "next_parts_input" not in payload for payload in later.records)

    def test_texts_beyond_the_parts_join_the_last_part_and_missing_ones_are_blank(self, tmp_path):
        runs, *_ = self._run(tmp_path, next_parts=("one", "two", "three", "", "five"))
        short, *_ = self._run(tmp_path, next_parts=("one",))

        assert [request.resolved_prompt for _, request in runs[1:]] == ["one", "two three five"]
        assert [request.resolved_prompt for _, request in short[1:]] == ["one", ""]

    def test_the_own_text_of_each_box_sent_with_the_texts_is_recorded_beside_them(self, tmp_path):
        runs, _, _, (_, later) = self._run(tmp_path, next_parts=("one", "two"), next_parts_input=("mine", ""))

        assert {request.next_parts_input for _, request in runs} == {("mine", "")}
        assert all(payload["next_parts_input"] == ["mine", ""] for payload in later.records)

    def test_a_job_that_is_not_chained_ignores_the_texts(self, tmp_path):
        args = _make_video_args(num_frames=65, output=str(tmp_path), steps=8, next_parts=("one", "two"), next_parts_input=("a", "b"))
        prompts = {"default": [("A prompt.", None)]}
        config: dict = {}
        workflow = MagicMock()
        workflow.run.return_value = StageOutcome.success

        run_video_batch(_make_mock_video_backend(), MagicMock(), make_ltx_info(), workflow, prompts, config, args, plan=_make_plan(prompts, args, config=config))

        request = workflow.run.call_args.args[0]
        assert (request.next_parts, request.next_parts_input) == ((), ())

    def test_choices_in_a_text_are_made_for_each_part(self, tmp_path):
        made: list[str] = []

        def _make(text):
            made.append(text)
            return text.replace("{a|b}", "a")

        with patch("zvisiongenerator.video_runner.expand_random_choices", side_effect=_make):
            runs, *_ = self._run(tmp_path, next_parts=("go {a|b}", "stay {a|b}"))

        assert made == ["go {a|b}", "stay {a|b}"]
        assert [request.resolved_prompt for _, request in runs[1:]] == ["go a", "stay a"]
        assert {request.next_parts for _, request in runs} == {("go {a|b}", "stay {a|b}")}

    def test_the_enhanced_rewrite_of_part_one_is_not_applied_to_a_later_part_which_sends_the_one_scene_part_one_used(self, tmp_path):
        prompts = {"default": [("A prompt.", None)]}
        args = _make_video_args(video_parts=self.PARTS, num_frames=65, output=str(tmp_path), steps=8)
        config: dict = {"generation": {"seed_min": 4, "seed_max": 100}}
        plan = _make_plan(prompts, args, config=config)
        plan = JobPlan(
            iterations=tuple(
                replace(it, enhance=EnhanceSettings(), enhance_status=EnhanceStatus.ENHANCED, enhanced_scene="A written scene.", enhanced_prompt='He says "hi". The camera follows.')
                for it in plan.iterations
            )
        )
        runs: list = []
        events: list = []
        with (
            patch("zvisiongenerator.video_runner.build_video_workflow", return_value=_ChainWorkflow("extend", runs, tmp_path)),
            patch("zvisiongenerator.video_runner.load_extend_source", side_effect=self._source_at(tmp_path / "clip.mp4")),
        ):
            run_video_batch(
                _make_mock_video_backend(),
                MagicMock(),
                make_ltx_info(),
                _ChainWorkflow("new", runs, tmp_path),
                prompts,
                config,
                args,
                progress_callback=events.append,
                plan=plan,
            )

        one, two, three = (request for _, request in runs)
        assert (one.enhanced_scene, one.enhanced_prompt) == ("A written scene.", 'He says "hi". The camera follows.') and one.on_prompt_enhanced is None
        for later in (two, three):
            assert (later.enhanced_scene, later.enhanced_prompt, later.on_prompt_enhanced) == (None, None, None)
            assert (later.resolved_scene, later.resolved_prompt) == ("A written scene.", "")

    def test_an_idea_chain_sends_each_later_part_its_own_written_beat_per_iteration_and_records_them(self, tmp_path):
        prompts = {"default": [("A busker plays.", None)]}
        args = _make_video_args(video_parts=self.PARTS, num_frames=65, output=str(tmp_path), steps=8, runs=2, seed=100, idea=True)
        config: dict = {"generation": {"seed_min": 4, "seed_max": 100}}
        beats = {0: ("beat 0.2", "beat 0.3"), 1: ("beat 1.2", "beat 1.3")}
        plan = _make_plan(prompts, args, config=config)
        plan = JobPlan(
            iterations=tuple(
                replace(
                    it,
                    enhance=EnhanceSettings(),
                    enhance_status=EnhanceStatus.ENHANCED,
                    enhanced_scene=f"scene {it.run_index}",
                    enhanced_prompt=f"action {it.run_index}",
                    enhanced_next_parts=beats[it.run_index],
                )
                for it in plan.iterations
            ),
            idea=True,
        )
        runs: list = []
        later = _ChainWorkflow("extend", runs, tmp_path)
        with (
            patch("zvisiongenerator.video_runner.build_video_workflow", return_value=later),
            patch("zvisiongenerator.video_runner.load_extend_source", side_effect=self._source_at(tmp_path / "clip.mp4")),
        ):
            run_video_batch(_make_mock_video_backend(), MagicMock(), make_ltx_info(), _ChainWorkflow("new", runs, tmp_path), prompts, config, args, plan=plan)

        requests = [request for _, request in runs]
        assert len(requests) == 6
        for iteration, chunk in ((0, requests[:3]), (1, requests[3:])):
            assert [request.resolved_prompt for request in chunk[1:]] == list(beats[iteration])
            assert [request.resolved_scene for request in chunk[1:]] == [f"scene {iteration}"] * 2
            assert [(request.enhanced_scene, request.enhanced_prompt) for request in chunk] == [(f"scene {iteration}", f"action {iteration}"), (None, None), (None, None)]
            assert {(request.next_parts, request.next_parts_input) for request in chunk} == {(beats[iteration], ())}
        assert beats[0] != beats[1]
        assert [payload["next_parts"] for payload in later.records] == [list(beats[0])] * 2 + [list(beats[1])] * 2
        assert all("next_parts_input" not in payload for payload in later.records)

    def _run_file_chain(self, tmp_path, *, enhanced):
        prompts = {"shots": [("A busker plays.", None), ("A dog runs.", None)]}
        args = _make_video_args(video_parts=self.PARTS, num_frames=65, output=str(tmp_path), steps=8, seed=100)
        config: dict = {"generation": {"seed_min": 4, "seed_max": 100}}
        plan = _make_plan(prompts, args, config=config, scene_by_set={"shots": ["A square.", "A park."]})
        if enhanced:
            beats = {0: ("busker 2", "busker 3"), 1: ("dog 2", "dog 3")}
            plan = JobPlan(
                iterations=tuple(
                    replace(it, enhance=EnhanceSettings(), enhance_status=EnhanceStatus.ENHANCED, enhanced_prompt=f"action {it.prompt_index}", enhanced_next_parts=beats[it.prompt_index])
                    for it in plan.iterations
                )
            )
        runs: list = []
        with (
            patch("zvisiongenerator.video_runner.build_video_workflow", return_value=_ChainWorkflow("extend", runs, tmp_path)),
            patch("zvisiongenerator.video_runner.load_extend_source", side_effect=self._source_at(tmp_path / "clip.mp4")),
        ):
            run_video_batch(_make_mock_video_backend(), MagicMock(), make_ltx_info(), _ChainWorkflow("new", runs, tmp_path), prompts, config, args, plan=plan)
        requests = [request for _, request in runs]
        return requests[:3], requests[3:]

    def test_a_prompts_file_chain_sends_each_entry_its_own_scene_and_written_parts(self, tmp_path):
        first, second = self._run_file_chain(tmp_path, enhanced=True)

        assert [request.resolved_scene for request in first] == ["A square."] * 3
        assert [request.resolved_scene for request in second] == ["A park."] * 3
        assert [request.resolved_prompt for request in first[1:]] == ["busker 2", "busker 3"]
        assert [request.resolved_prompt for request in second[1:]] == ["dog 2", "dog 3"]

    def test_a_prompts_file_chain_without_the_enhancer_sends_later_parts_the_entry_scene_alone(self, tmp_path):
        first, second = self._run_file_chain(tmp_path, enhanced=False)

        assert [request.resolved_prompt for request in first] == ["A busker plays.", "", ""]
        assert [request.resolved_prompt for request in second] == ["A dog runs.", "", ""]
        assert [request.resolved_scene for request in first[1:]] == ["A square."] * 2
        assert [request.resolved_scene for request in second[1:]] == ["A park."] * 2

    def test_texts_written_at_job_time_are_sent_in_place_of_typed_ones_and_the_typed_are_recorded_as_input(self, tmp_path):
        prompts = {"default": [("A busker plays.", None)]}
        args = _make_video_args(video_parts=self.PARTS, num_frames=65, output=str(tmp_path), steps=8, seed=100, next_parts=("mine", ""))
        config: dict = {"generation": {"seed_min": 4, "seed_max": 100}}
        plan = _make_plan(prompts, args, config=config)
        plan = JobPlan(
            iterations=tuple(
                replace(it, enhance=EnhanceSettings(), enhance_status=EnhanceStatus.ENHANCED, enhanced_prompt="action", enhanced_next_parts=("written 2", "written 3")) for it in plan.iterations
            )
        )
        runs: list = []
        later = _ChainWorkflow("extend", runs, tmp_path)
        with (
            patch("zvisiongenerator.video_runner.build_video_workflow", return_value=later),
            patch("zvisiongenerator.video_runner.load_extend_source", side_effect=self._source_at(tmp_path / "clip.mp4")),
        ):
            run_video_batch(_make_mock_video_backend(), MagicMock(), make_ltx_info(), _ChainWorkflow("new", runs, tmp_path), prompts, config, args, plan=plan)

        assert [request.resolved_prompt for _, request in runs[1:]] == ["written 2", "written 3"]
        assert {(request.next_parts, request.next_parts_input) for _, request in runs} == {(("written 2", "written 3"), ("mine", ""))}
        assert all(payload["next_parts"] == ["written 2", "written 3"] and payload["next_parts_input"] == ["mine", ""] for payload in later.records)

    def test_seeds_wrap_past_the_top_of_the_range(self, tmp_path):
        runs, *_ = self._run(tmp_path, seed=99)

        assert [request.seed for _, request in runs] == [99, 100, 4]

    # -- the one file --------------------------------------------------------

    def test_the_parts_are_private_and_the_newest_becomes_the_one_video(self, tmp_path):
        seen: list[tuple[int, str, str]] = []

        def _on_event(event, directory):
            if event["type"] == "part_finished":
                part = Path(event["part_path"])
                seen.append((event["part"], part.read_text(), part.parent.name[:15]))
                assert part.parent.parent == directory and not [p for p in directory.iterdir() if not p.name.startswith(".")]

        runs, events, _, _ = self._run(tmp_path, on_event=_on_event)

        assert seen == [(1, "part 1", ".ziv-tmp-chain-"), (2, "part 2", ".ziv-tmp-chain-"), (3, "part 3", ".ziv-tmp-chain-")]
        assert [p.name for p in tmp_path.iterdir()] == ["chain.mp4"]
        assert (tmp_path / "chain.mp4").read_text() == "part 3"
        assert [request.record is None for _, request in runs] == [True, False, False]

    def test_the_video_never_lands_on_an_existing_file(self, tmp_path):
        (tmp_path / "chain.mp4").write_text("somebody else's clip")

        _, events, failure, _ = self._run(tmp_path)

        assert failure is None
        assert (tmp_path / "chain.mp4").read_text() == "somebody else's clip"
        assert (tmp_path / "chain_2.mp4").read_text() == "part 3"
        assert [Path(e["output_path"]).name for e in events if e["type"] == "generation_finished"] == ["chain_2.mp4"]

    def test_an_extend_chain_keeps_the_source_and_makes_one_video(self, tmp_path):
        (tmp_path / "original.mp4").write_text("the user's clip")

        self._run(tmp_path, new=False)

        assert sorted(p.name for p in tmp_path.iterdir()) == ["chain.mp4", "original.mp4"]
        assert (tmp_path / "original.mp4").read_text() == "the user's clip"

    def test_the_chain_record_is_embedded_once_per_part_from_part_ones_payload(self, tmp_path):
        _, _, _, (first, later) = self._run(tmp_path)

        payloads = later.records
        assert [p["parts"] for p in payloads] == [2, 3]
        assert [p["frame_count"] for p in payloads] == [65 + 64, 65 + 64 + 40]
        assert [p["generation"]["time"] for p in payloads] == [20.0, 30.0]
        assert all(p["workflow"] == "img2vid" for p in payloads)
        assert all("extend_frames" not in p for p in payloads)

    @pytest.mark.parametrize("new", [True, False], ids=["new", "extend"])
    def test_a_chain_made_under_a_longest_part_records_it_from_part_two(self, tmp_path, new):
        _, _, _, workflows = self._run(tmp_path, new=new, longest_part=15.58)

        records = workflows[1].records if new else workflows[0].records
        assert [p["longest_part"] for p in records] == [15.58, 15.58]

    def test_a_chain_without_a_longest_part_records_none(self, tmp_path):
        _, _, _, (_, later) = self._run(tmp_path)

        assert all("longest_part" not in p for p in later.records)

    def test_an_extend_chain_records_the_new_frames_so_far(self, tmp_path):
        _, _, _, (first, _) = self._run(tmp_path, new=False)

        payloads = first.records
        assert [p["parts"] for p in payloads] == [2, 3]
        assert [p["extend_frames"] for p in payloads] == [65 + 64, 65 + 64 + 40]
        assert all(p["workflow"] == "extend" for p in payloads)

    def test_the_track_end_in_the_record_follows_each_part(self, tmp_path):
        _, _, _, (_, later) = self._run(tmp_path, audio_track=AudioTrack("song.mp3", 10.0), fps=24.0)

        assert [p["audio_track_end"] for p in later.records] == [pytest.approx(10.0 + 129 / 24), pytest.approx(10.0 + 169 / 24)]

    # -- the events ----------------------------------------------------------

    def test_a_chain_emits_part_events_and_one_generation_finished(self, tmp_path):
        _, events, _, _ = self._run(tmp_path)

        finished = [e for e in events if e["type"] == "part_finished"]
        assert [(e["part"], e["n_parts"], Path(e["part_path"]).name, e["seed"], e["ran_iterations"]) for e in finished] == [
            (1, 3, "part-1.mp4", 100, 1),
            (2, 3, "part-2.mp4", 100, 1),
            (3, 3, "part-3.mp4", 100, 1),
        ]
        assert not [e for e in finished if "output_path" in e]
        done = [e for e in events if e["type"] == "generation_finished"]
        assert len(done) == 1 and done[0]["status"] == "success" and done[0]["output_path"] == str(tmp_path / "chain.mp4") and done[0]["generation_time"] == 30.0
        assert "part" not in done[0] and "n_parts" not in done[0]
        assert [e["part"] for e in events if e["type"] == "workflow_started"] == [1, 2, 3]
        assert [(e["part"], e["n_parts"]) for e in events if e["type"] == "step_progress"] == [(1, 3), (1, 3), (2, 3), (2, 3), (3, 3), (3, 3)]
        kinds = [e["type"] for e in events]
        assert [k for k in kinds if k in {"part_finished", "workflow_started", "generation_finished", "batch_completed"}] == [
            "workflow_started",
            "part_finished",
            "workflow_started",
            "part_finished",
            "workflow_started",
            "part_finished",
            "generation_finished",
            "batch_completed",
        ]

    @staticmethod
    def _enhanced(plan):
        """Return *plan* with each iteration enhanced: a written scene and action, and written texts for parts 2 and 3 (the last one blank)."""
        return JobPlan(
            iterations=tuple(
                replace(
                    it,
                    enhance=EnhanceSettings(),
                    enhance_status=EnhanceStatus.ENHANCED,
                    enhanced_scene="A written scene.",
                    enhanced_prompt="A written action.",
                    enhanced_next_parts=("written 2", ""),
                )
                for it in plan.iterations
            )
        )

    @staticmethod
    def _shown(events):
        return [e["prompt"] for e in events if e["type"] == "workflow_started"]

    def test_each_part_starts_with_its_own_prompt_typed_enhanced_or_the_scene_when_blank(self, tmp_path):
        _, typed, *_ = self._run(tmp_path, scene="A street at night.", next_parts=("one", ""))
        _, enhanced, *_ = self._run(tmp_path, scene="A street.", next_parts=("typed 2", "typed 3"), plan_transform=self._enhanced)

        assert self._shown(typed) == ['She says "hello" loudly. She walks away.', "one", "A street at night."]
        assert self._shown(enhanced) == ["A written action.", "written 2", "A written scene."]

    def test_the_prompt_of_a_part_is_the_text_with_its_choices_made(self, tmp_path):
        with patch("zvisiongenerator.video_runner.expand_random_choices", side_effect=lambda text: text.replace("{a|b}", "a")):
            runs, events, *_ = self._run(tmp_path, next_parts=("go {a|b}", "stay {a|b}"))

        assert self._shown(events)[1:] == [request.resolved_prompt for _, request in runs[1:]] == ["go a", "stay a"]

    def test_a_chain_emits_no_prompt_enhanced_and_a_clip_of_one_part_still_does(self, tmp_path):
        def _enhance(number, request, artifacts):
            if request.on_prompt_enhanced is not None:
                request.on_prompt_enhanced("A written action.")

        _, chain, *_ = self._run(tmp_path, script_new=_enhance, script_extend=_enhance, plan_transform=self._enhanced)
        clip: list = []
        args = _make_video_args(output=str(tmp_path), steps=8)
        prompts = {"default": [("a sunset", None)]}
        run_video_batch(
            _make_mock_video_backend(),
            MagicMock(),
            make_ltx_info(),
            _ChainWorkflow("new", [], tmp_path, script=_enhance),
            prompts,
            {},
            args,
            progress_callback=clip.append,
            plan=self._enhanced(_make_plan(prompts, args)),
        )

        assert not [e for e in chain if e["type"] == "prompt_enhanced"]
        (enhanced,) = [e for e in clip if e["type"] == "prompt_enhanced"]
        assert enhanced["enhanced_prompt"] == "A written action."
        assert self._shown(clip) == ["a sunset"]

    def test_a_saved_chain_finishes_with_the_text_of_part_one(self, tmp_path):
        _, events, *_ = self._run(tmp_path, next_parts=("one", "two"), plan_transform=self._enhanced)

        (done,) = [e for e in events if e["type"] == "generation_finished"]
        assert done["status"] == "success" and done["prompt"] == "A written action."

    def test_a_chain_that_failed_in_a_later_part_finishes_without_a_prompt_of_its_own(self, tmp_path):
        def _fail(number, request, artifacts):
            return StageOutcome.failed if number == 3 else None

        _, events, *_ = self._run(tmp_path, next_parts=("one", "two"), script_extend=_fail)
        (done,) = [e for e in events if e["type"] == "generation_finished"]
        assert done["status"] == "failed" and "prompt" not in done

    def test_a_single_clip_has_no_part_events(self, tmp_path):
        workflow = _ChainWorkflow("new", [], tmp_path)
        events: list = []
        args = _make_video_args(output=str(tmp_path), steps=8)
        prompts = {"default": [("a sunset", None)]}
        run_video_batch(_make_mock_video_backend(), MagicMock(), make_ltx_info(), workflow, prompts, {}, args, progress_callback=events.append, plan=_make_plan(prompts, args))

        assert not [e for e in events if e["type"] == "part_finished" or "part" in e or "n_parts" in e]

    def test_two_runs_make_two_chains_with_two_files(self, tmp_path):
        runs, events, _, _ = self._run(tmp_path, runs=2)

        assert len(runs) == 6
        assert sorted(p.name for p in tmp_path.iterdir()) == ["chain.mp4", "chain_2.mp4"]
        done = [e for e in events if e["type"] == "generation_finished"]
        assert [(e["status"], Path(e["output_path"]).name) for e in done] == [("success", "chain.mp4"), ("success", "chain_2.mp4")]

    def test_the_console_names_the_final_file_of_each_video_once(self, tmp_path, capsys):
        self._run(tmp_path, runs=2)

        saved = [line.split("Video saved: ")[1].split("  (")[0] for line in capsys.readouterr().out.splitlines() if "Video saved:" in line]
        assert saved == [str(tmp_path / "chain.mp4"), str(tmp_path / "chain_2.mp4")]

    def test_a_single_clip_names_its_file_once(self, tmp_path, capsys):
        workflow = _ChainWorkflow("new", [], tmp_path)
        args = _make_video_args(output=str(tmp_path), steps=8)
        prompts = {"default": [("a sunset", None)]}
        run_video_batch(_make_mock_video_backend(), MagicMock(), make_ltx_info(), workflow, prompts, {}, args, progress_callback=lambda _event: None, plan=_make_plan(prompts, args))

        assert [line for line in capsys.readouterr().out.splitlines() if "Video saved:" in line] == [f"  Video saved: {tmp_path / 'clip.mp4'}  (10.0s)"]


class TestVideoChainControls:
    """Verify the controls and failures of a video made in parts."""

    PARTS = TestVideoChains.PARTS

    _run = TestVideoChains._run
    _source_at = staticmethod(TestVideoChains._source_at)

    @staticmethod
    def _visible(directory: Path) -> list[Path]:
        """Return every file in *directory*, hidden folders included: a chain leaves exactly its video."""
        return sorted(directory.iterdir())

    @pytest.mark.filterwarnings("ignore::UserWarning")
    @pytest.mark.parametrize(
        ("how", "status", "content"),
        [("success", "success", "part 3"), ("next", "skipped", "part 2"), ("quit", "skipped", "part 2"), ("failure", "failed", "part 1")],
    )
    def test_a_chain_ends_as_one_visible_video_however_it_ends(self, tmp_path, how, status, content):
        skip_signal = SkipSignal()

        def _end_in_part_two(number, request, artifacts):
            if number != 2:
                return None
            if how == "failure":
                raise RuntimeError("out of memory")
            if how != "success":
                skip_signal.queue_action("skip" if how == "next" else "quit")
            return None

        _, events, _, _ = self._run(tmp_path, script_extend=_end_in_part_two, skip_signal=skip_signal)

        assert self._visible(tmp_path) == [tmp_path / "chain.mp4"]
        assert (tmp_path / "chain.mp4").read_text() == content
        done = [e for e in events if e["type"] == "generation_finished"]
        assert [(e["status"], e["output_path"]) for e in done] == [(status, str(tmp_path / "chain.mp4"))]
        if how == "quit":
            assert [e["type"] for e in events][-2:] == ["generation_finished", "batch_cancelled"]

    @pytest.mark.filterwarnings("ignore::UserWarning")
    @pytest.mark.parametrize("how", ["next", "quit"])
    def test_a_chain_stopped_in_part_two_prints_the_video_it_saved(self, tmp_path, capsys, how):
        skip_signal = SkipSignal()

        def _stop_in_part_two(number, request, artifacts):
            if number == 2:
                skip_signal.queue_action("skip" if how == "next" else "quit")

        self._run(tmp_path, script_extend=_stop_in_part_two, skip_signal=skip_signal)

        assert f"Video saved: {tmp_path / 'chain.mp4'}" in capsys.readouterr().out

    def test_a_failed_part_one_saves_nothing_and_removes_the_folder(self, tmp_path):
        def _fail(number, request, artifacts):
            artifacts.failure_message = "no model"
            return StageOutcome.failed

        _, events, failure, _ = self._run(tmp_path, script_new=_fail)

        assert failure == "Part 1 of 3 failed: no model"
        assert self._visible(tmp_path) == []
        assert [e["output_path"] for e in events if e["type"] == "generation_finished" and "output_path" in e] == []

    def test_pause_queued_in_a_part_waits_before_the_next_one(self, tmp_path):
        skip_signal = SkipSignal()
        order: list[str] = []

        def _pause_in_part_one(number, request, artifacts):
            if number == 1:
                skip_signal.queue_action("pause")

        def _on_event(event, _):
            if event["type"] in {"job_paused", "job_resumed"}:
                order.append(event["type"])
            if event["type"] == "workflow_started":
                order.append(f"part {event['part']}")

        TestVideoControls._resume_once_waiting(skip_signal)
        runs, events, failure, _ = self._run(tmp_path, script_new=_pause_in_part_one, skip_signal=skip_signal, on_event=_on_event)

        assert failure is None and len(runs) == 3
        assert order == ["part 1", "job_paused", "job_resumed", "part 2", "part 3"]
        assert [e["type"] for e in events].count("job_paused") == 1

    def test_quit_at_a_step_of_part_two_cancels_and_keeps_part_one_as_the_video(self, tmp_path):
        skip_signal = SkipSignal()

        class _QuitAtStep(_ChainWorkflow):
            def run(self, request, artifacts):
                self.runs.append((self.label, request))
                path = Path(request.output_dir) / request.filename
                path.write_text("half done")
                skip_signal.queue_action("quit")
                request.step_callback({"current_step": 1, "total_steps": 4})
                raise AssertionError("the step should have stopped the part")

        runs: list = []
        first = _ChainWorkflow("new", runs, tmp_path)
        later = _QuitAtStep("extend", runs, tmp_path)
        events: list = []
        args = _make_video_args(video_parts=self.PARTS, num_frames=65, output=str(tmp_path), steps=8)
        prompts = {"default": [("a walk", None)]}
        config: dict = {"generation": {"seed_min": 4, "seed_max": 100}}
        with (
            patch("zvisiongenerator.video_runner.build_video_workflow", return_value=later),
            patch("zvisiongenerator.video_runner.load_extend_source", side_effect=self._source_at(tmp_path / "clip.mp4")),
        ):
            failure = run_video_batch(
                _make_mock_video_backend(),
                MagicMock(),
                make_ltx_info(),
                first,
                prompts,
                config,
                args,
                progress_callback=events.append,
                plan=_make_plan(prompts, args, config=config),
                skip_signal=skip_signal,
            )

        assert failure is None
        assert [e["type"] for e in events][-2:] == ["generation_finished", "batch_cancelled"]
        (video,) = self._visible(tmp_path)
        assert video.read_text() == "part 1"

    def test_ctrl_c_still_saves_the_newest_part(self, tmp_path):
        def _interrupt(number, request, artifacts):
            if number == 3:
                raise KeyboardInterrupt

        with pytest.raises(KeyboardInterrupt):
            self._run(tmp_path, script_extend=_interrupt)

        assert self._visible(tmp_path) == [tmp_path / "chain.mp4"]
        assert (tmp_path / "chain.mp4").read_text() == "part 2"

    def test_repeat_queued_in_part_two_remakes_the_whole_chain_after_part_three(self, tmp_path):
        skip_signal = SkipSignal()
        queued = []

        def _repeat_in_part_two(number, request, artifacts):
            if number == 2 and not queued:
                queued.append(True)
                skip_signal.queue_action("repeat")

        with patch("zvisiongenerator.job_controls.random.randint", return_value=50):
            runs, events, failure, _ = self._run(tmp_path, script_extend=_repeat_in_part_two, skip_signal=skip_signal)

        assert failure is None
        assert [(label, request.seed) for label, request in runs] == [("new", 100), ("extend", 4), ("extend", 5), ("new", 50), ("extend", 51), ("extend", 52)]
        assert [e["status"] for e in events if e["type"] == "generation_finished"] == ["success", "success"]

    def test_a_real_error_in_part_two_names_the_part(self, tmp_path):
        def _fail(number, request, artifacts):
            if number == 2:
                raise RuntimeError("out of memory")

        with pytest.warns(UserWarning, match="out of memory"):
            runs, events, failure, _ = self._run(tmp_path, script_extend=_fail)

        assert len(runs) == 2
        assert failure == "Part 2 of 3 failed: out of memory"
        done = [e for e in events if e["type"] == "generation_finished"]
        assert [(e["status"], e["message"]) for e in done] == [("failed", "Part 2 of 3 failed: out of memory")]
        assert events[-1]["type"] == "batch_failed" and events[-1]["message"] == "Part 2 of 3 failed: out of memory"

    def test_a_stage_failure_in_part_three_uses_the_stage_message(self, tmp_path):
        def _fail(number, request, artifacts):
            if number == 3:
                artifacts.failure_message = "Joining the clips failed"
                return StageOutcome.failed

        _, _, failure, _ = self._run(tmp_path, script_extend=_fail)

        assert failure == "Part 3 of 3 failed: Joining the clips failed"

    def test_a_chain_that_failed_after_part_one_names_the_video_it_saved_and_one_that_failed_in_part_one_names_none(self, tmp_path, capsys):
        def _fail_in_part_two(number, request, artifacts):
            return StageOutcome.failed if number == 2 else None

        self._run(tmp_path, script_extend=_fail_in_part_two)
        assert f"Video saved: {tmp_path / 'chain.mp4'}" in capsys.readouterr().out

        self._run(tmp_path, script_new=lambda number, request, artifacts: StageOutcome.failed)
        assert "Video saved:" not in capsys.readouterr().out

    @staticmethod
    def _review_part(number, request, artifacts):
        request.review(Path(f"small-{number}.mp4"))

    def _run_reviewed(self, tmp_path, decisions, **kwargs):
        """Run an upscaled chain with Review on; the nth review pause is decided as ``decisions[n]`` says."""
        skip_signal = SkipSignal()
        pending = iter(decisions)

        def _decide(event, _folder):
            if event["type"] == "job_paused" and "review" in event:
                skip_signal.set_review_decision(next(pending))

        return self._run(tmp_path, upscale=2, review=True, skip_signal=skip_signal, on_event=_decide, script_new=self._review_part, script_extend=self._review_part, **kwargs)

    def test_every_part_of_a_reviewed_chain_pauses_for_review(self, tmp_path):
        runs, events, failure, _ = self._run_reviewed(tmp_path, ["approve"] * 3)

        assert failure is None
        assert all(request.review is not None for _, request in runs)
        assert [(e["review"]["iteration"], e["review"]["attempt"]) for e in events if e["type"] == "job_paused"] == [(1, 1)] * 3

    def test_a_discard_in_part_two_saves_part_one_as_the_video(self, tmp_path, capsys):
        runs, events, failure, _ = self._run_reviewed(tmp_path, ["approve", "discard"])

        assert failure is None
        assert len(runs) == 2
        (done,) = [e for e in events if e["type"] == "generation_finished"]
        assert done["status"] == "skipped" and done["output_path"] == str(tmp_path / "chain.mp4")
        assert (tmp_path / "chain.mp4").read_text() == "part 1"
        assert f"Video saved: {tmp_path / 'chain.mp4'}" in capsys.readouterr().out

    def test_a_retake_in_part_two_keeps_part_one_and_remakes_only_part_two_with_a_new_seed(self, tmp_path):
        with patch("zvisiongenerator.job_controls.random.randint", return_value=55):
            runs, events, failure, _ = self._run_reviewed(tmp_path, ["approve", "retake", "approve", "approve"])

        assert failure is None
        assert [label for label, _ in runs] == ["new", "extend", "extend", "extend"]
        one, two, two_again, three = (request for _, request in runs)
        assert (one.seed, two.seed) == (100, 4)
        assert two_again.seed == 55 and (two.filename, two_again.filename) == ("part-2.mp4", "part-2-2.mp4")  # every take has its own file
        assert two_again.extend.source.path == two.extend.source.path
        assert three.extend.source.path.name == "part-2-2.mp4" and three.seed == 5
        (done,) = [e for e in events if e["type"] == "generation_finished"]
        assert done["status"] == "success"
        assert len([e for e in events if e["type"] == "generation_started"]) == 1
        assert (tmp_path / "chain.mp4").read_text() == "part 4"
        assert sorted(path.name for path in tmp_path.iterdir()) == ["chain.mp4"]

    def test_a_retake_in_part_one_remakes_part_one_and_the_later_parts_follow_its_new_seed(self, tmp_path):
        with patch("zvisiongenerator.job_controls.random.randint", return_value=55):
            runs, events, failure, _ = self._run_reviewed(tmp_path, ["retake", "approve", "approve", "approve"])

        assert failure is None
        assert [label for label, _ in runs] == ["new", "new", "extend", "extend"]
        first, again, two, three = (request for _, request in runs)
        assert (first.seed, again.seed) == (100, 55)
        assert [r.seed for r in (two, three)] == [part_seed(again.seed, 2, 4, 100), part_seed(again.seed, 3, 4, 100)]
        assert [e["status"] for e in events if e["type"] == "generation_finished"] == ["success"]
        assert [e["review"]["attempt"] for e in events if e["type"] == "job_paused"] == [1, 2, 2, 2]
        assert three.record(VideoWorkingArtifacts())["seed"] == again.seed  # the chain's file records the seed of the part 1 that was kept
        assert sorted(path.name for path in tmp_path.iterdir()) == ["chain.mp4"]

    def test_a_discard_in_part_one_saves_nothing(self, tmp_path, capsys):
        runs, events, failure, _ = self._run_reviewed(tmp_path, ["discard"])

        assert failure is None
        assert len(runs) == 1
        (done,) = [e for e in events if e["type"] == "generation_finished"]
        assert done["status"] == "skipped" and done.get("output_path") is None
        assert not (tmp_path / "chain.mp4").exists()
        assert "Video saved:" not in capsys.readouterr().out

    def test_a_chain_folder_left_by_this_process_is_removed_when_the_next_chain_starts(self, tmp_path):
        leftover = tmp_path / f".ziv-tmp-chain-{os.getpid()}-old"
        leftover.mkdir()
        (leftover / "part-1.mp4").write_bytes(b"locked")

        self._run(tmp_path)

        assert not leftover.exists()

    def test_a_failed_chain_is_not_a_cancelled_batch_and_the_next_video_still_runs(self, tmp_path):
        def _fail(number, request, artifacts):
            if number == 2:
                raise RuntimeError("boom")

        with pytest.warns(UserWarning):
            runs, events, failure, _ = self._run(tmp_path, script_extend=_fail, runs=2)

        assert failure is None
        assert len(runs) == 5
        assert [e["status"] for e in events if e["type"] == "generation_finished"] == ["failed", "success"]
        assert "batch_cancelled" not in [e["type"] for e in events]

    def test_next_at_a_step_of_part_two_skips_the_video_and_keeps_part_one_as_the_video(self, tmp_path):
        skip_signal = SkipSignal()

        class _NextAtStep(_ChainWorkflow):
            def run(self, request, artifacts):
                self.runs.append((self.label, request))
                (Path(request.output_dir) / request.filename).write_text("half done")
                skip_signal.queue_action("skip")
                request.step_callback({"current_step": 1, "total_steps": 4})
                raise AssertionError("the step should have stopped the part")

        runs: list = []
        events: list = []
        args = _make_video_args(video_parts=self.PARTS, num_frames=65, output=str(tmp_path), steps=8)
        prompts = {"default": [("a walk", None)]}
        config: dict = {"generation": {"seed_min": 4, "seed_max": 100}}
        with (
            patch("zvisiongenerator.video_runner.build_video_workflow", return_value=_NextAtStep("extend", runs, tmp_path)),
            patch("zvisiongenerator.video_runner.load_extend_source", side_effect=self._source_at(tmp_path / "clip.mp4")),
        ):
            failure = run_video_batch(
                _make_mock_video_backend(),
                MagicMock(),
                make_ltx_info(),
                _ChainWorkflow("new", runs, tmp_path),
                prompts,
                config,
                args,
                progress_callback=events.append,
                plan=_make_plan(prompts, args, config=config),
                skip_signal=skip_signal,
            )

        assert failure is None and len(runs) == 2
        assert [e["status"] for e in events if e["type"] == "generation_finished"] == ["skipped"]
        assert events[-1]["type"] == "batch_completed" and "batch_failed" not in [e["type"] for e in events]
        (video,) = self._visible(tmp_path)
        assert video.read_text() == "part 1"

    def test_a_repeat_queued_while_paused_between_parts_is_kept_for_after_the_last_part(self, tmp_path):
        skip_signal = SkipSignal()
        queued = []

        def _pause_in_part_one(number, request, artifacts):
            if number == 1 and not queued:
                queued.append(True)
                skip_signal.queue_action("pause")

        def _on_event(event, _):
            if event["type"] == "job_paused":
                skip_signal.queue_action("repeat")
                skip_signal.resume()

        TestVideoControls._resume_once_waiting(skip_signal)
        with patch("zvisiongenerator.job_controls.random.randint", return_value=50):
            runs, events, failure, _ = self._run(tmp_path, script_new=_pause_in_part_one, skip_signal=skip_signal, on_event=_on_event)

        assert failure is None
        assert [(label, request.seed) for label, request in runs] == [("new", 100), ("extend", 4), ("extend", 5), ("new", 50), ("extend", 51), ("extend", 52)]
        assert [e["type"] for e in events].count("job_paused") == 1

    def test_quit_while_paused_between_parts_cancels_and_keeps_part_one_as_the_video(self, tmp_path):
        skip_signal = SkipSignal()

        def _pause_in_part_one(number, request, artifacts):
            if number == 1:
                skip_signal.queue_action("pause")

        def _on_event(event, _):
            if event["type"] == "job_paused":
                skip_signal.queue_action("quit")
                skip_signal.resume()

        runs, events, failure, _ = self._run(tmp_path, script_new=_pause_in_part_one, skip_signal=skip_signal, on_event=_on_event)

        assert failure is None and len(runs) == 1
        assert [e["type"] for e in events][-2:] == ["generation_finished", "batch_cancelled"]
        assert (tmp_path / "chain.mp4").read_text() == "part 1"


class _WaitClock:
    """A fake ``time.monotonic`` that only moves when a review waits."""

    def __init__(self):
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


class TestVideoChainReviewWithoutUpscale:
    """A review without an upscale pauses every part once, on the finished part, before it becomes the newest one."""

    PARTS = TestVideoChains.PARTS
    TEXTS = ("She turns.", "She leaves.")

    _run = TestVideoChains._run
    _source_at = staticmethod(TestVideoChains._source_at)

    def _run_reviewed(self, tmp_path, answers, *, on_pause=None, wait: float | None = None, monkeypatch=None, **kwargs):
        """Run a chain with Review on and no upscale; the nth pause is answered ``answers[n]``, a decision or ``(decision, edited prompt)``."""
        skip_signal = SkipSignal()
        pending = iter(answers)
        pauses: list[dict] = []
        clock = _WaitClock()
        if wait is not None:
            monkeypatch.setattr(time, "monotonic", clock)
            original = skip_signal.wait_for_review

            def _wait() -> str:
                clock.now += wait
                return original()

            skip_signal.wait_for_review = _wait  # type: ignore[method-assign]

        def _decide(event, folder):
            if event["type"] != "job_paused" or "review" not in event:
                return
            pauses.append({**event, "visible": sorted(p.name for p in folder.iterdir() if not p.name.startswith(".ziv-tmp-")), "exists": Path(event["review_path"]).exists()})
            if on_pause is not None:
                on_pause(event, skip_signal)
            answer = next(pending)
            decision, prompt = (answer, None) if isinstance(answer, str) else answer
            if decision in ("skip", "quit"):
                skip_signal.queue_action(decision)
            else:
                skip_signal.set_review_decision(decision, prompt=prompt)

        kwargs.setdefault("next_parts", self.TEXTS)
        result = self._run(tmp_path, review=True, skip_signal=skip_signal, on_event=_decide, **kwargs)
        return (*result, pauses)

    # -- one pause per part ------------------------------------------------------

    @pytest.mark.parametrize("new", [True, False], ids=["new-chain", "extend-chain"])
    def test_every_part_pauses_once_and_is_reviewed_before_it_is_announced(self, tmp_path, new):
        original = tmp_path / "original.mp4"
        original.write_text("the user's clip")
        runs, events, failure, _, pauses = self._run_reviewed(tmp_path, ["approve"] * 3, new=new)

        assert failure is None and len(runs) == 3
        assert [e["type"] for e in events if e["type"] in ("job_paused", "part_finished")] == ["job_paused", "part_finished"] * 3
        assert [p["review"]["prompt"] for p in pauses] == ['She says "hello" loudly. She walks away.', *self.TEXTS]
        first_start = 0.0 if new else 49 / 24
        assert [p["review"]["start"] for p in pauses] == pytest.approx([first_start, 65 / 24, 129 / 24], abs=1e-3)
        assert [p["review"]["discard_label"] for p in pauses] == ["Discard video" if new else "Discard extension", "Keep only part 1", "Keep only parts 1–2"]
        assert [Path(p["review_path"]).name for p in pauses] == ["part-1.mp4", "part-2.mp4", "part-3.mp4"]
        assert [p["exists"] for p in pauses] == [True] * 3
        assert [p["visible"] for p in pauses] == [["original.mp4"]] * 3  # the hidden folder holds every part until the end
        assert sorted(path.name for path in tmp_path.iterdir()) == ["chain.mp4", "original.mp4"]
        assert (tmp_path / "chain.mp4").read_text() == "part 3" and original.read_text() == "the user's clip"
        assert [e["status"] for e in events if e["type"] == "generation_finished"] == ["success"]

    @pytest.mark.parametrize(("pause", "saved"), [(1, None), (2, "part 1"), (3, "part 2")])
    def test_the_third_action_keeps_the_parts_before_the_one_under_review(self, tmp_path, capsys, pause, saved):
        _, events, failure, _, _ = self._run_reviewed(tmp_path, ["approve"] * (pause - 1) + ["discard"])

        assert failure is None
        (done,) = [e for e in events if e["type"] == "generation_finished"]
        if saved is None:
            assert done["status"] == "skipped" and done.get("output_path") is None
            assert list(tmp_path.iterdir()) == []
            assert "Video saved:" not in capsys.readouterr().out
        else:
            assert (done["status"], done["output_path"]) == ("skipped", str(tmp_path / "chain.mp4"))
            assert (tmp_path / "chain.mp4").read_text() == saved
            assert sorted(path.name for path in tmp_path.iterdir()) == ["chain.mp4"]

    @pytest.mark.parametrize("how", ["skip", "quit"])
    def test_next_and_quit_at_a_review_keep_the_earlier_parts_as_the_video(self, tmp_path, how):
        _, events, _, _, _ = self._run_reviewed(tmp_path, ["approve", how])

        assert [e["type"] for e in events if e["type"] == "part_finished"] == ["part_finished"]
        (done,) = [e for e in events if e["type"] == "generation_finished"]
        assert (done["status"], done["output_path"]) == ("skipped", str(tmp_path / "chain.mp4"))
        assert (tmp_path / "chain.mp4").read_text() == "part 1"
        assert sorted(path.name for path in tmp_path.iterdir()) == ["chain.mp4"]
        assert (events[-1]["type"] == "batch_cancelled") is (how == "quit")

    # -- retakes -----------------------------------------------------------------

    def test_a_plain_retake_of_a_later_part_has_its_own_file_and_the_chain_goes_on_from_it(self, tmp_path):
        with patch("zvisiongenerator.job_controls.random.randint", return_value=55):
            runs, events, failure, _, pauses = self._run_reviewed(tmp_path, ["approve", "retake", "approve", "approve"])

        assert failure is None
        one, two, two_again, three = (request for _, request in runs)
        assert (two.filename, two_again.filename) == ("part-2.mp4", "part-2-2.mp4") and two_again.seed == 55
        assert two_again.resolved_prompt == two.resolved_prompt == self.TEXTS[0]
        assert three.extend.source.path.name == "part-2-2.mp4" and three.resolved_prompt == self.TEXTS[1]
        assert [Path(p["review_path"]).name for p in pauses] == ["part-1.mp4", "part-2.mp4", "part-2-2.mp4", "part-3.mp4"]
        assert [p["review"]["prompt"] for p in pauses] == ['She says "hello" loudly. She walks away.', self.TEXTS[0], self.TEXTS[0], self.TEXTS[1]]
        assert [e["status"] for e in events if e["type"] == "generation_finished"] == ["success"]
        assert (tmp_path / "chain.mp4").read_text() == "part 4"
        assert three.record(VideoWorkingArtifacts())["next_parts"] == list(self.TEXTS)  # a plain retake leaves the texts as submitted
        assert sorted(path.name for path in tmp_path.iterdir()) == ["chain.mp4"]

    def test_an_edited_retake_of_a_later_part_replaces_that_part_s_text_and_is_recorded(self, tmp_path):
        runs, events, failure, _, pauses = self._run_reviewed(tmp_path, ["approve", ("retake", "She jumps."), "approve", "approve"], next_parts_input=("in one", "in two"))

        assert failure is None
        _, two, two_again, three = (request for _, request in runs)
        assert (two.resolved_prompt, two_again.resolved_prompt, three.resolved_prompt) == (self.TEXTS[0], "She jumps.", self.TEXTS[1])
        assert [p["review"]["prompt"] for p in pauses][1:3] == [self.TEXTS[0], "She jumps."]
        assert [e["prompt"] for e in events if e["type"] == "workflow_started"][1:3] == [self.TEXTS[0], "She jumps."]
        record = three.record(VideoWorkingArtifacts())
        assert (record["next_parts"], record["next_parts_input"]) == (["She jumps.", self.TEXTS[1]], ["She jumps.", "in two"])
        assert record["prompt"] == 'She says "hello" loudly. She walks away.'

    def test_texts_beyond_the_last_part_are_recorded_as_the_last_part_sent_them(self, tmp_path):
        runs, _, _, _, _ = self._run_reviewed(tmp_path, ["approve", ("retake", "She jumps."), "approve", "approve"], next_parts=("one", "two", "three"))

        three = runs[-1][1]
        assert three.resolved_prompt == "two three"
        assert three.record(VideoWorkingArtifacts())["next_parts"] == ["She jumps.", "two three"]

    def test_the_choices_of_a_part_are_drawn_once_and_those_of_an_edit_once(self, tmp_path):
        with patch.object(_video_runner, "expand_random_choices", side_effect=lambda text: f"<{text}>") as draw:
            runs, _, _, _, _ = self._run_reviewed(tmp_path, ["approve", "retake", ("retake", "She {a|b}."), "approve", "approve"])

        _, two, plain, edited, three = (request for _, request in runs)
        assert two.resolved_prompt == plain.resolved_prompt == "<She turns.>"
        assert edited.resolved_prompt == "<She {a|b}.>" and three.resolved_prompt == "<She leaves.>"
        assert draw.call_count == 3

    def test_a_plain_retake_of_part_one_keeps_its_text_and_the_chain_follows_the_new_seed(self, tmp_path):
        with patch("zvisiongenerator.job_controls.random.randint", return_value=55):
            runs, _, failure, _, pauses = self._run_reviewed(tmp_path, ["retake", "approve", "approve", "approve"])

        assert failure is None
        first, again, two, three = (request for _, request in runs)
        assert (first.seed, again.seed) == (100, 55) and first.prompt == again.prompt
        assert Path(first.output_dir) != Path(again.output_dir)  # a new folder for each take of part 1
        assert three.record(VideoWorkingArtifacts())["seed"] == 55
        assert [p["review"]["discard_label"] for p in pauses] == ["Discard video", "Discard video", "Keep only part 1", "Keep only parts 1–2"]
        assert sorted(path.name for path in tmp_path.iterdir()) == ["chain.mp4"]

    def test_an_edited_retake_of_part_one_is_what_the_file_records_as_its_prompt(self, tmp_path):
        runs, events, failure, _, pauses = self._run_reviewed(tmp_path, [("retake", "She dances."), "approve", "approve", "approve"], scene="A street at night.")

        assert failure is None
        first, again, two, three = (request for _, request in runs)
        assert (again.prompt, again.resolved_prompt, again.enhanced_prompt) == ("She dances.", "She dances.", None)
        assert again.resolved_scene == "A street at night." and two.resolved_scene == three.resolved_scene == "A street at night."
        assert (two.resolved_prompt, three.resolved_prompt) == self.TEXTS
        record = three.record(VideoWorkingArtifacts())
        assert (record["prompt"], record["next_parts"]) == ("She dances.", list(self.TEXTS))
        assert [p["review"]["prompt"] for p in pauses][:2] == ['She says "hello" loudly. She walks away.', "She dances."]
        assert [e["prompt"] for e in events if e["type"] == "workflow_started"][:2] == ['She says "hello" loudly. She walks away.', "She dances."]

    def test_a_repeat_after_edited_retakes_goes_back_to_the_prompts_as_submitted_for_every_part(self, tmp_path):
        def _repeat_after_the_last_part(event, skip_signal):
            if event["review"]["discard_label"] == "Keep only parts 1–2" and not getattr(_repeat_after_the_last_part, "done", False):
                _repeat_after_the_last_part.done = True
                skip_signal.queue_action("repeat")

        answers = [("retake", "She dances."), "approve", ("retake", "She jumps."), "approve", "approve", "approve", "approve", "approve"]
        runs, events, failure, _, _ = self._run_reviewed(tmp_path, answers, on_pause=_repeat_after_the_last_part)

        assert failure is None and len(runs) == 8
        repeated = [request for _, request in runs[5:]]
        assert [request.prompt for request in repeated][:1] == ['She says "hello" loudly. She walks away.']
        assert [request.resolved_prompt for request in repeated][1:] == list(self.TEXTS)
        assert repeated[-1].record(VideoWorkingArtifacts())["next_parts"] == list(self.TEXTS)
        assert [e["status"] for e in events if e["type"] == "generation_finished"] == ["success", "success"]
        assert sorted(path.name for path in tmp_path.iterdir()) == ["chain.mp4", "chain_2.mp4"]

    # -- time and failures --------------------------------------------------------

    @pytest.mark.parametrize("answers", [["approve", "approve", "discard"], ["approve", "retake", "discard"], ["approve", "retake", "approve", "discard"]])
    def test_no_wait_is_counted_in_the_time_of_a_video_that_ends_at_a_review(self, tmp_path, monkeypatch, answers):
        _, events, _, _, _ = self._run_reviewed(tmp_path, answers, wait=100.0, monkeypatch=monkeypatch)

        (done,) = [e for e in events if e["type"] == "generation_finished"]
        assert done["status"] == "skipped" and done["generation_time"] == pytest.approx(0.0)

    def test_the_waits_of_a_saved_chain_stay_out_of_its_time_and_the_eta(self, tmp_path, monkeypatch):
        _, events, _, _, _ = self._run_reviewed(tmp_path, ["approve", "retake", "approve", "approve"] * 2, wait=100.0, monkeypatch=monkeypatch, runs=2)

        finished = [e for e in events if e["type"] == "generation_finished"]
        assert [e["generation_time"] for e in finished] == [pytest.approx(30.0)] * 2
        assert [e for e in events if e["type"] == "generation_started"][1]["avg_secs"] == pytest.approx(30.0)

    @pytest.mark.filterwarnings("ignore::UserWarning")
    def test_a_part_one_that_fails_is_not_reviewed_and_saves_nothing(self, tmp_path, capsys):
        def _fail(number, request, artifacts):
            artifacts.failure_message = "no model"
            return StageOutcome.failed

        _, events, failure, _, pauses = self._run_reviewed(tmp_path, [], script_new=_fail)

        assert failure is not None and "no model" in failure and pauses == []
        assert list(tmp_path.iterdir()) == []
        assert ".ziv-tmp-" not in capsys.readouterr().out

    @pytest.mark.filterwarnings("ignore::UserWarning")
    def test_a_later_part_that_fails_is_not_reviewed_and_the_parts_before_it_are_kept(self, tmp_path):
        def _fail(number, request, artifacts):
            if number == 3:
                artifacts.failure_message = "out of memory"
                return StageOutcome.failed

        _, events, failure, _, pauses = self._run_reviewed(tmp_path, ["approve", "approve"], script_extend=_fail)

        assert failure is not None and "out of memory" in failure and len(pauses) == 2
        assert (tmp_path / "chain.mp4").read_text() == "part 2"
        assert sorted(path.name for path in tmp_path.iterdir()) == ["chain.mp4"]

    def test_a_job_without_review_runs_its_parts_with_no_pause_and_one_name_each(self, tmp_path):
        runs, events, failure, _ = self._run(tmp_path)

        assert failure is None and "job_paused" not in [e["type"] for e in events]
        assert [request.review for _, request in runs] == [None, None, None]
        assert [request.filename for _, request in runs] == ["part-1.mp4", "part-2.mp4", "part-3.mp4"]
        assert "next_parts" not in runs[2][1].record(VideoWorkingArtifacts())

    def test_an_upscaled_chain_leaves_each_review_to_its_backend_which_reviews_the_window(self, tmp_path):
        def _review_like_a_backend(number, request, artifacts):
            request.review(Path(f"small-{number}.mp4"))

        runs, events, failure, _, pauses = self._run_reviewed(tmp_path, ["approve"] * 3, upscale=2, upscale_steps=6, script_new=_review_like_a_backend, script_extend=_review_like_a_backend)

        assert failure is None
        assert [Path(p["review_path"]).name for p in pauses] == ["small-1.mp4", "small-2.mp4", "small-3.mp4"]
        assert [p["review"]["start"] for p in pauses] == pytest.approx([0.0, 25 / 24, 25 / 24], abs=1e-3)  # a window starts with the 25 frames it carries
        assert [p["review"]["discard_label"] for p in pauses] == ["Discard video", "Keep only part 1", "Keep only parts 1\u20132"]
        assert [request.filename for _, request in runs] == ["part-1.mp4", "part-2.mp4", "part-3.mp4"]
        assert [e["type"] for e in events if e["type"] in ("job_paused", "part_finished")] == ["job_paused", "part_finished"] * 3


def test_an_edit_replaces_the_prompt_and_the_rewrite_and_keeps_the_scene_as_sent():
    request = make_video_request(prompt="{a|b} walks", resolved_prompt="a walks", enhanced_prompt="A woman walks.", prompt_input="mine", resolved_scene="Plain.", enhanced_scene="Written scene.")

    edited = _video_runner._with_edited_prompt(request, _video_runner._EditedPrompt("She {x|y}.", "She x."))

    assert (edited.prompt, edited.resolved_prompt, edited.enhanced_prompt, edited.prompt_input) == ("She {x|y}.", "She x.", None, None)
    assert (edited.resolved_scene, edited.enhanced_scene) == ("Written scene.", None)
    assert _video_runner._sent_action(request) == "A woman walks." and _video_runner._sent_action(edited) == "She x."


class TestVideoChainNextPartEdit:
    """A part approved with a text for the next part sends that part the text; the video's other parts and the saved record follow it."""

    PARTS = TestVideoChains.PARTS
    TEXTS = ("She turns.", "She leaves.")

    _run = TestVideoChains._run
    _source_at = staticmethod(TestVideoChains._source_at)

    @staticmethod
    def _review_like_a_backend(number, request, artifacts):
        request.review(Path(f"small-{number}.mp4"))

    @pytest.fixture(params=["runner", "backend"])
    def reviewed(self, request, tmp_path):
        """Return ``run(answers, **kwargs)``: a reviewed chain whose review the runner calls or, with an upscale, the backend does.

        The nth pause is answered ``answers[n]``: a decision or ``(decision, text)``. It returns ``(runs, events, failure, pauses)``,
        the pauses being the ``review`` payloads. ``on_pause(event, skip_signal)`` runs before each answer.
        """

        def _run(answers, *, on_pause=None, **kwargs):
            skip_signal = SkipSignal()
            pending = iter(answers)
            pauses: list[dict] = []

            def _decide(event, _folder):
                if event["type"] != "job_paused" or "review" not in event:
                    return
                pauses.append(event["review"])
                if on_pause is not None:
                    on_pause(event, skip_signal)
                answer = next(pending)
                decision, text = (answer, None) if isinstance(answer, str) else answer
                skip_signal.set_review_decision(decision, prompt=text)

            if request.param == "backend":
                kwargs.update(upscale=2, upscale_steps=6, script_new=self._review_like_a_backend, script_extend=self._review_like_a_backend)
            kwargs.setdefault("next_parts", self.TEXTS)
            runs, events, failure, _ = self._run(tmp_path, review=True, skip_signal=skip_signal, on_event=_decide, **kwargs)
            return runs, events, failure, pauses

        return _run

    @staticmethod
    def _record(runs):
        return runs[-1][1].record(VideoWorkingArtifacts())

    # -- the review offers the next part's text ------------------------------------

    def test_each_review_offers_the_text_the_next_part_would_be_sent_and_the_last_offers_none(self, reviewed):
        _, _, failure, pauses = reviewed(["approve"] * 3)

        assert failure is None
        assert [p.get("next_prompt") for p in pauses] == [self.TEXTS[0], self.TEXTS[1], None]
        assert "next_prompt" not in pauses[2]

    def test_every_part_has_its_review_on_its_request_part_one_included(self, reviewed):
        runs, *_ = reviewed(["approve"] * 3)

        assert all(request.review is not None for _, request in runs)

    def test_an_enhanced_chain_offers_the_written_text_not_the_typed_one(self, reviewed):
        _, _, _, pauses = reviewed(["approve"] * 3, next_parts=("typed 2", "typed 3"), plan_transform=TestVideoChains._enhanced)

        assert [p.get("next_prompt") for p in pauses] == ["written 2", "", None]

    def test_a_next_text_keeps_its_choices_undrawn(self, reviewed):
        _, _, _, pauses = reviewed(["approve"] * 3, next_parts=("She turns {left|right}.", "She leaves."))

        assert pauses[0]["next_prompt"] == "She turns {left|right}."

    def test_a_single_clip_offers_no_next_text(self, tmp_path):
        events: list[dict] = []
        skip_signal = SkipSignal()

        def _approve(event):
            events.append(event)
            if event["type"] == "job_paused" and "review" in event:
                skip_signal.set_review_decision("approve")

        args = _make_video_args(output=str(tmp_path), steps=8, review=True)
        prompts = {"default": [("a sunset", None)]}
        plan = _make_plan(prompts, args)
        run_video_batch(
            _make_mock_video_backend(), MagicMock(), make_ltx_info(), _ChainWorkflow("new", [], tmp_path), prompts, {}, args, progress_callback=_approve, plan=plan, skip_signal=skip_signal
        )

        (paused,) = [e for e in events if e["type"] == "job_paused"]
        assert "next_prompt" not in paused["review"]

    # -- an approved text replaces the next part's text -----------------------------

    def test_an_approved_text_is_what_the_next_part_sends_with_its_choices_drawn_when_it_starts(self, reviewed):
        with patch.object(_video_runner, "expand_random_choices", side_effect=lambda text: f"<{text}>"):
            runs, _, failure, pauses = reviewed([("approve", "She turns {left|right}."), "approve", "approve"])

        assert failure is None
        _, two, three = (request for _, request in runs)
        assert two.resolved_prompt == "<She turns {left|right}.>"
        assert three.resolved_prompt == "<She leaves.>"  # the part after it keeps its own text
        assert pauses[1]["prompt"] == "<She turns {left|right}.>"  # its own review shows the text it was sent
        assert pauses[1]["next_prompt"] == self.TEXTS[1]

    def test_a_blank_text_sends_the_next_part_the_scene_alone(self, reviewed):
        runs, _, failure, _ = reviewed([("approve", ""), "approve", "approve"], scene="A street at night.")

        assert failure is None
        _, two, three = (request for _, request in runs)
        assert two.resolved_prompt == "" and two.sent_scene == "A street at night."
        assert three.resolved_prompt == self.TEXTS[1]

    def test_the_text_of_the_last_part_is_replaced_by_the_review_before_it(self, reviewed):
        runs, _, _, pauses = reviewed(["approve", ("approve", "She runs."), "approve"])

        assert [request.resolved_prompt for _, request in runs][1:] == [self.TEXTS[0], "She runs."]
        assert pauses[2]["prompt"] == "She runs."

    def test_the_saved_record_holds_the_approved_text_in_its_slot(self, reviewed):
        runs, *_ = reviewed([("approve", "She runs."), "approve", "approve"], next_parts_input=("in one", "in two"))

        record = self._record(runs)
        assert (record["next_parts"], record["next_parts_input"]) == (["She runs.", self.TEXTS[1]], ["She runs.", "in two"])

    def test_without_your_own_texts_the_record_holds_only_the_edited_ones(self, reviewed):
        runs, *_ = reviewed([("approve", "She runs."), "approve", "approve"])

        record = self._record(runs)
        assert record["next_parts"] == ["She runs.", self.TEXTS[1]] and "next_parts_input" not in record

    def test_an_enhanced_chain_sends_and_records_the_edited_text_in_place_of_the_written_one(self, reviewed):
        runs, _, failure, pauses = reviewed(
            [("approve", "My own words."), "approve", "approve"], next_parts=("typed 2", "typed 3"), next_parts_input=("typed 2", "typed 3"), plan_transform=TestVideoChains._enhanced
        )

        assert failure is None
        _, two, three = (request for _, request in runs)
        assert (two.resolved_prompt, three.resolved_prompt) == ("My own words.", "")  # the part after it keeps its written (blank) text
        assert pauses[1]["prompt"] == "My own words."
        record = self._record(runs)
        # Trailing blank texts are not recorded; your own text of the part after it stays as you typed it.
        assert (record["next_parts"], record["next_parts_input"]) == (["My own words."], ["My own words.", "typed 3"])

    def test_an_enhanced_idea_chain_records_the_edited_text_and_no_texts_of_its_own(self, reviewed):
        runs, *_ = reviewed([("approve", "My own words."), "approve", "approve"], next_parts=(), plan_transform=TestVideoChains._enhanced)

        record = self._record(runs)
        assert record["next_parts"][0] == "My own words." and "next_parts_input" not in record

    def test_an_approve_without_a_text_changes_nothing_and_leaves_the_record_unedited(self, reviewed):
        runs, _, failure, _ = reviewed(["approve"] * 3)

        assert failure is None
        assert [request.resolved_prompt for _, request in runs][1:] == list(self.TEXTS)
        assert self._record(runs)["next_parts"] == list(self.TEXTS)

    def test_a_plain_retake_of_the_edited_part_keeps_the_text_and_the_draw(self, reviewed):
        with patch.object(_video_runner, "expand_random_choices", side_effect=lambda text: f"<{text}>") as draw:
            runs, _, failure, _ = reviewed([("approve", "She {a|b}."), "retake", "approve", "approve"])

        assert failure is None
        _, two, two_again, three = (request for _, request in runs)
        assert two.resolved_prompt == two_again.resolved_prompt == "<She {a|b}.>"
        assert three.resolved_prompt == "<She leaves.>"
        assert draw.call_count == 2

    def test_an_edited_retake_of_the_edited_part_replaces_the_text_again(self, reviewed):
        runs, *_ = reviewed([("approve", "She runs."), ("retake", "She jumps."), "approve", "approve"])

        _, two, two_again, three = (request for _, request in runs)
        assert (two.resolved_prompt, two_again.resolved_prompt, three.resolved_prompt) == ("She runs.", "She jumps.", self.TEXTS[1])
        assert self._record(runs)["next_parts"] == ["She jumps.", self.TEXTS[1]]

    def test_a_retake_of_part_one_makes_it_again_and_the_text_is_taken_from_the_approved_take(self, reviewed):
        runs, _, failure, pauses = reviewed(["retake", ("approve", "She runs."), "approve", "approve"])

        assert failure is None
        _, _, two, three = (request for _, request in runs)
        assert (two.resolved_prompt, three.resolved_prompt) == ("She runs.", self.TEXTS[1])
        assert [p.get("next_prompt") for p in pauses] == [self.TEXTS[0], self.TEXTS[0], self.TEXTS[1], None]

    def test_a_repeat_after_the_video_starts_again_from_the_texts_as_submitted(self, reviewed):
        def _repeat_after_the_last_part(event, skip_signal):
            if "next_prompt" not in event["review"] and not getattr(_repeat_after_the_last_part, "done", False):
                _repeat_after_the_last_part.done = True
                skip_signal.queue_action("repeat")

        answers = [("approve", "She runs."), "approve", "approve", "approve", "approve", "approve"]
        runs, events, failure, pauses = reviewed(answers, on_pause=_repeat_after_the_last_part)

        assert failure is None and len(runs) == 6
        assert [p.get("next_prompt") for p in pauses[3:]] == [self.TEXTS[0], self.TEXTS[1], None]
        assert [request.resolved_prompt for _, request in runs][4:] == list(self.TEXTS)
        assert self._record(runs)["next_parts"] == list(self.TEXTS)

    # -- failures and stops --------------------------------------------------------

    @pytest.mark.filterwarnings("ignore::UserWarning")
    def test_an_edit_is_not_applied_when_the_part_it_came_with_fails_afterwards(self, tmp_path):
        skip_signal = SkipSignal()

        def _approve_then_fail(number, request, artifacts):
            request.review(Path("small-1.mp4"))
            artifacts.failure_message = "upscale failed"
            return StageOutcome.failed

        def _decide(event, _folder):
            if event["type"] == "job_paused" and "review" in event:
                skip_signal.set_review_decision("approve", prompt="She runs.")

        runs, _, failure, _ = self._run(tmp_path, review=True, upscale=2, upscale_steps=6, skip_signal=skip_signal, on_event=_decide, next_parts=self.TEXTS, script_new=_approve_then_fail)

        assert failure is not None and "upscale failed" in failure
        assert len(runs) == 1

    @pytest.mark.parametrize("stop", ["quit", "skip"])
    def test_a_stop_queued_with_an_approved_text_ends_the_video_before_the_next_part(self, tmp_path, stop):
        skip_signal = SkipSignal()

        def _decide(event, _folder):
            if event["type"] == "job_paused" and "review" in event:
                skip_signal.set_review_decision("approve", prompt="She runs.")
                skip_signal.queue_action(stop)

        runs, *_ = self._run(tmp_path, review=True, skip_signal=skip_signal, on_event=_decide, next_parts=self.TEXTS)

        assert len(runs) == 1


class TestPartErrors:
    """``_part_errors`` names the part in an ordinary error and leaves the control exceptions of a run untouched."""

    @pytest.mark.parametrize("control", [_video_runner.VideoCancelled, _video_runner.VideoSkipped, _video_runner.VideoDiscarded])
    def test_a_control_exception_passes_through_unchanged(self, control):
        raised = control()

        with pytest.raises(control) as caught, _video_runner._part_errors(2, 3):
            raise raised

        assert caught.value is raised

    def test_any_other_error_is_named_by_its_part_and_keeps_its_cause(self):
        cause = ValueError("out of memory")

        with pytest.raises(RuntimeError) as caught, _video_runner._part_errors(2, 3):
            raise cause

        assert str(caught.value) == "Part 2 of 3 failed: out of memory"
        assert caught.value.__cause__ is cause


class TestIdeaJobItemsWithoutAPrompt:
    """An Idea job makes no clip for an iteration whose prompt failed or was skipped, and reports it."""

    _CONTEXT_KEYS = {"type", "mode", "run_index", "total_runs", "ran_iterations", "total_iterations", "set_name", "prompt_index", "total_prompts", "prompt", "seed"}

    @staticmethod
    def _run_idea(statuses, *, idea=True):
        workflow = MagicMock()
        workflow.run.return_value = StageOutcome.success
        args = _make_video_args(runs=1)
        prompts = {"set1": [("an idea", None)] * len(statuses)}
        config: dict = {"generation": {"seed_min": 4, "seed_max": 100}}
        events: list[dict[str, object]] = []
        plan = replace(make_idea_plan(prompts, args, statuses, config=config, scene="A grey castle."), idea=idea)
        failure = run_video_batch(_make_mock_video_backend(), MagicMock(), make_ltx_info(), workflow, prompts, config, args, progress_callback=events.append, plan=plan)
        return workflow, events, failure

    def test_only_the_written_iteration_is_generated(self):
        workflow, events, _failure = self._run_idea([EnhanceStatus.ENHANCED, EnhanceStatus.FAILED, EnhanceStatus.SKIPPED])
        assert workflow.run.call_count == 1
        request = workflow.run.call_args.args[0]
        assert (request.enhanced_prompt, request.enhanced_scene) == ("Written 1", "A grey castle.")
        finished = [event for event in events if event["type"] == "generation_finished"]
        assert [event["status"] for event in finished] == ["success", "failed", "skipped"]
        assert [event.get("message") for event in finished[1:]] == [IDEA_FAILED_ITEM, IDEA_SKIPPED_ITEM]

    def test_an_item_without_a_prompt_carries_only_the_iteration_context(self):
        _workflow, events, _failure = self._run_idea([EnhanceStatus.FAILED, EnhanceStatus.SKIPPED])
        finished = [event for event in events if event["type"] == "generation_finished"]
        assert [set(event) - {"status", "message"} for event in finished] == [self._CONTEXT_KEYS] * 2
        assert [event["ran_iterations"] for event in finished] == [1, 2]

    def test_the_batch_moves_on_and_counts_the_items(self):
        _workflow, events, failure = self._run_idea([EnhanceStatus.FAILED, EnhanceStatus.ENHANCED, EnhanceStatus.SKIPPED])
        assert failure is None
        assert events[-1]["type"] == "batch_completed" and events[-1]["completed_iterations"] == 3

    def test_a_job_where_every_item_failed_is_a_failed_batch(self):
        workflow, events, failure = self._run_idea([EnhanceStatus.FAILED, EnhanceStatus.FAILED])
        workflow.run.assert_not_called()
        assert events[-1]["type"] == "batch_failed"
        assert failure is not None

    def test_the_saved_clip_records_the_idea_task(self):
        workflow, _events, _failure = self._run_idea([EnhanceStatus.ENHANCED])
        assert workflow.run.call_args.args[0].enhance_record["task"] == "idea"

    def test_a_job_that_is_not_an_idea_generates_every_iteration(self):
        workflow, _events, _failure = self._run_idea([EnhanceStatus.ENHANCED, EnhanceStatus.FAILED], idea=False)
        assert workflow.run.call_count == 2


class TestEditedPromptHelpers:
    """The pure helpers behind a scene edit: the merge of retakes, the request they make and the suffix of the scene list."""

    @staticmethod
    def _retaken(prompt=None, scene=None):
        from zvisiongenerator.video_review import VideoRetaken

        return VideoRetaken(prompt, scene)

    def test_a_retake_that_changes_nothing_keeps_the_edit_as_it_was(self):
        assert _video_runner._merge_edit(None, self._retaken()) is None
        edit = _video_runner._EditedPrompt("She waves.", "She waves.", "B")
        assert _video_runner._merge_edit(edit, self._retaken()) is edit

    def test_a_text_the_retake_leaves_out_stays_as_the_edit_had_it_and_choices_are_drawn_once(self):
        with patch.object(_video_runner, "expand_random_choices", side_effect=lambda text: f"<{text}>") as draw:
            first = _video_runner._merge_edit(None, self._retaken(prompt="She {a|b}."))
            both = _video_runner._merge_edit(first, self._retaken(scene="{x|y}"))
            again = _video_runner._merge_edit(both, self._retaken(prompt="Again."))

        assert first == _video_runner._EditedPrompt("She {a|b}.", "<She {a|b}.>", None)
        assert both == _video_runner._EditedPrompt("She {a|b}.", "<She {a|b}.>", "<{x|y}>")
        assert again == _video_runner._EditedPrompt("Again.", "<Again.>", "<{x|y}>")
        assert draw.call_count == 3

    def test_a_blank_scene_is_an_edit_too(self):
        assert _video_runner._merge_edit(None, self._retaken(scene="")) == _video_runner._EditedPrompt(None, None, "")

    def test_a_scene_edit_replaces_the_sent_scene_and_keeps_the_action_and_its_rewrite(self):
        request = make_video_request(
            prompt="{a|b} walks", resolved_prompt="a walks", enhanced_prompt="A woman walks.", scene="Mine.", resolved_scene="Plain.", enhanced_scene="Written scene.", prompt_input=None
        )

        edited = _video_runner._with_edited_prompt(request, _video_runner._EditedPrompt(scene="A beach."))

        assert (edited.prompt, edited.resolved_prompt, edited.enhanced_prompt) == (request.prompt, request.resolved_prompt, request.enhanced_prompt)
        assert (edited.scene, edited.resolved_scene, edited.enhanced_scene, edited.sent_scene) == ("A beach.", "A beach.", None, "A beach.")
        assert edited.scene_input is None

    def test_a_scene_edit_of_a_job_that_arrived_enhanced_keeps_your_own_scene_text_in_step(self):
        request = make_video_request(prompt="Written.", prompt_input="mine", scene="Written scene.", scene_input="my scene")

        edited = _video_runner._with_edited_prompt(request, _video_runner._EditedPrompt(scene="A beach."))

        assert (edited.prompt_input, edited.scene_input) == ("mine", "A beach.")

    def test_a_scene_edit_recorded_after_a_prompt_edit_drops_your_own_texts(self):
        request = make_video_request(prompt="Written.", prompt_input="mine", scene="Written scene.", scene_input="my scene")

        edited = _video_runner._with_edited_prompt(request, _video_runner._EditedPrompt("She waves.", "She waves.", "A beach."))

        assert (edited.prompt_input, edited.scene_input, edited.resolved_prompt, edited.sent_scene) == (None, None, "She waves.", "A beach.")

    @pytest.mark.parametrize(
        ("scene", "start", "expected", "changed"),
        [
            ("B", 0, ["B", "B", "B"], True),
            ("B", 1, ["A", "B", "B"], True),
            ("", 2, ["A", "A", ""], True),
            (None, 0, ["A", "A", "A"], False),
        ],
    )
    def test_a_scene_goes_on_every_entry_from_its_slot(self, scene, start, expected, changed):
        scenes = ["A", "A", "A"]

        assert _video_runner._apply_scene_edit(scenes, scene, start) is changed
        assert scenes == expected

    def test_a_scene_of_choices_is_drawn_once_for_every_entry(self):
        scenes = ["A", "A", "A"]

        with patch.object(_video_runner, "expand_random_choices", side_effect=["x", "y"]) as draw:
            _video_runner._apply_scene_edit(scenes, "{x|y}", 0)

        assert scenes == ["x", "x", "x"] and draw.call_count == 1

    def test_the_record_of_a_scene_edit_survives_the_provenance_round_trip_of_a_pre_enhanced_clip(self):
        from zvisiongenerator.utils.provenance import build_video_config_payload

        request = make_video_request(prompt="Written.", enhanced_prompt=None, prompt_input="mine", scene="Written scene.", scene_input="my scene")
        edited = _video_runner._with_edited_prompt(request, _video_runner._EditedPrompt(scene="A beach."))
        artifacts = VideoWorkingArtifacts()
        artifacts.metadata["scene"] = "A beach."

        payload = build_video_config_payload(edited, artifacts)

        assert payload["scene"] == "A beach." and payload["scene_input"] == "A beach."


class TestVideoChainSceneEdit:
    """A scene that comes with a decision goes to its part and every later part, and the saved record says where it changed."""

    PARTS = TestVideoChains.PARTS
    TEXTS = ("She turns.", "She leaves.")
    OLD = "A street at night."

    _run = TestVideoChains._run
    _source_at = staticmethod(TestVideoChains._source_at)

    @staticmethod
    def _review_like_a_backend(number, request, artifacts):
        request.review(Path(f"small-{number}.mp4"))

    @pytest.fixture(params=["runner", "backend"])
    def reviewed(self, request, tmp_path):
        """Return ``run(answers, **kwargs)`` as the next-part edit tests do, with answers of ``(decision, text, scene)`` too."""

        def _run(answers, *, on_pause=None, **kwargs):
            skip_signal = SkipSignal()
            pending = iter(answers)
            pauses: list[dict] = []

            def _decide(event, _folder):
                if event["type"] != "job_paused" or "review" not in event:
                    return
                pauses.append(event["review"])
                if on_pause is not None:
                    on_pause(event, skip_signal)
                answer = next(pending)
                decision, text, scene = (answer, None, None) if isinstance(answer, str) else (*answer, *([None] * (3 - len(answer))))
                skip_signal.set_review_decision(decision, prompt=text, scene=scene)

            if request.param == "backend":
                kwargs.update(upscale=2, upscale_steps=6, script_new=self._review_like_a_backend, script_extend=self._review_like_a_backend)
            kwargs.setdefault("next_parts", self.TEXTS)
            kwargs.setdefault("scene", self.OLD)
            runs, events, failure, _ = self._run(tmp_path, review=True, skip_signal=skip_signal, on_event=_decide, **kwargs)
            return runs, events, failure, pauses

        return _run

    @staticmethod
    def _record(request):
        return request.record(VideoWorkingArtifacts())

    @staticmethod
    def _scenes(runs):
        return [request.sent_scene for _, request in runs]

    # -- the review offers the scene -----------------------------------------------

    def test_every_review_of_a_plain_chain_offers_the_scene_part_one_was_sent(self, reviewed):
        _, _, failure, pauses = reviewed(["approve"] * 3)

        assert failure is None
        assert [p["scene"] for p in pauses] == [self.OLD] * 3

    def test_an_enhanced_chain_offers_the_written_scene(self, reviewed):
        _, _, _, pauses = reviewed(["approve"] * 3, plan_transform=TestVideoChains._enhanced)

        assert [p["scene"] for p in pauses] == ["A written scene."] * 3

    def test_a_chain_without_a_scene_offers_a_blank_one(self, reviewed):
        _, _, _, pauses = reviewed(["approve"] * 3, scene=None)

        assert [p["scene"] for p in pauses] == [""] * 3

    def test_a_single_clip_offers_its_scene(self, tmp_path):
        events: list[dict] = []
        skip_signal = SkipSignal()

        def _approve(event):
            events.append(event)
            if event["type"] == "job_paused" and "review" in event:
                skip_signal.set_review_decision("approve")

        args = _make_video_args(output=str(tmp_path), steps=8, review=True)
        prompts = {"default": [("a sunset", None)]}
        plan = _make_plan(prompts, args, scene=self.OLD)
        run_video_batch(
            _make_mock_video_backend(), MagicMock(), make_ltx_info(), _ChainWorkflow("new", [], tmp_path), prompts, {}, args, progress_callback=_approve, plan=plan, skip_signal=skip_signal
        )

        (paused,) = [e for e in events if e["type"] == "job_paused"]
        assert paused["review"]["scene"] == self.OLD

    # -- an approval with a scene --------------------------------------------------

    def test_a_scene_approved_at_part_one_is_what_parts_two_and_three_send_and_part_two_s_review_shows(self, reviewed):
        runs, _, failure, pauses = reviewed([("approve", None, "A beach."), "approve", "approve"])

        assert failure is None
        assert self._scenes(runs) == [self.OLD, "A beach.", "A beach."]
        assert [p["scene"] for p in pauses] == [self.OLD, "A beach.", "A beach."]
        assert self._record(runs[-1][1])["next_scenes"] == ["A beach.", "A beach."]
        assert self._record(runs[1][1])["next_scenes"] == ["A beach.", "A beach."]  # part 2's own file already says it

    def test_a_scene_approved_at_part_two_changes_part_three_only(self, reviewed):
        runs, _, _, pauses = reviewed(["approve", ("approve", None, "A beach."), "approve"])

        assert self._scenes(runs) == [self.OLD, self.OLD, "A beach."]
        assert [p["scene"] for p in pauses] == [self.OLD, self.OLD, "A beach."]
        assert self._record(runs[-1][1])["next_scenes"] == [self.OLD, "A beach."]
        assert "next_scenes" not in self._record(runs[1][1])  # part 2's file was made before the approval

    def test_a_scene_and_a_next_text_apply_together(self, reviewed):
        runs, *_ = reviewed([("approve", "She runs.", "A beach."), "approve", "approve"])

        _, two, three = (request for _, request in runs)
        assert (two.resolved_prompt, two.sent_scene, three.resolved_prompt, three.sent_scene) == ("She runs.", "A beach.", self.TEXTS[1], "A beach.")
        record = self._record(runs[-1][1])
        assert record["next_parts"] == ["She runs.", self.TEXTS[1]] and record["next_scenes"] == ["A beach.", "A beach."]

    def test_a_blank_scene_sends_the_action_alone_and_is_recorded_blank(self, reviewed):
        runs, _, failure, pauses = reviewed([("approve", None, ""), "approve", "approve"])

        assert failure is None
        assert [(request.resolved_scene, request.resolved_prompt) for _, request in runs][1:] == [("", self.TEXTS[0]), ("", self.TEXTS[1])]
        assert [p["scene"] for p in pauses] == [self.OLD, "", ""]
        assert self._record(runs[-1][1])["next_scenes"] == ["", ""]

    def test_an_approve_without_a_scene_changes_nothing_and_writes_no_next_scenes(self, reviewed):
        runs, *_ = reviewed(["approve"] * 3)

        assert self._scenes(runs) == [self.OLD] * 3
        assert all("next_scenes" not in self._record(request) for _, request in runs[1:])

    def test_choices_in_a_scene_are_drawn_once_for_every_part_and_the_record(self, reviewed):
        draws = iter(["She x.", "She y."])

        def _draw(text):
            return next(draws) if "{" in text else text

        with patch.object(_video_runner, "expand_random_choices", side_effect=_draw):
            runs, _, _, pauses = reviewed([("approve", None, "{x|y}"), "approve", "approve"])

        assert self._scenes(runs)[1:] == ["She x."] * 2
        assert [p["scene"] for p in pauses][1:] == ["She x."] * 2
        assert self._record(runs[-1][1])["next_scenes"] == ["She x."] * 2

    # -- a retake with a scene -----------------------------------------------------

    def test_a_retake_of_part_two_with_a_scene_changes_that_part_and_the_ones_after_it(self, reviewed):
        with patch("zvisiongenerator.job_controls.random.randint", return_value=55):
            runs, _, failure, pauses = reviewed(["approve", ("retake", None, "A beach."), "approve", "approve"])

        assert failure is None
        assert self._scenes(runs) == [self.OLD, self.OLD, "A beach.", "A beach."]
        assert [p["scene"] for p in pauses] == [self.OLD, self.OLD, "A beach.", "A beach."]
        _, two, two_again, three = (request for _, request in runs)
        assert two_again.resolved_prompt == two.resolved_prompt == self.TEXTS[0]  # the action stays
        assert two_again.seed == 55
        assert "next_scenes" not in self._record(two)
        assert self._record(two_again)["next_scenes"] == ["A beach.", "A beach."]
        assert self._record(three)["next_scenes"] == ["A beach.", "A beach."]

    def test_a_retake_of_the_last_part_with_a_scene_changes_that_part_only(self, reviewed):
        runs, *_ = reviewed(["approve", "approve", ("retake", None, "A beach."), "approve"])

        assert self._scenes(runs) == [self.OLD, self.OLD, self.OLD, "A beach."]
        assert self._record(runs[-1][1])["next_scenes"] == [self.OLD, "A beach."]

    def test_a_retake_with_a_scene_and_a_prompt_changes_both(self, reviewed):
        runs, *_ = reviewed(["approve", ("retake", "She jumps.", "A beach."), "approve", "approve"])

        _, _, two_again, three = (request for _, request in runs)
        assert (two_again.resolved_prompt, two_again.sent_scene, three.sent_scene) == ("She jumps.", "A beach.", "A beach.")

    def test_a_plain_retake_after_a_scene_edit_keeps_the_scene_and_its_draw(self, reviewed):
        draws = iter(["She x.", "She y."])

        def _draw(text):
            return next(draws) if "{" in text else text

        with patch.object(_video_runner, "expand_random_choices", side_effect=_draw):
            runs, *_ = reviewed(["approve", ("retake", None, "{x|y}"), "retake", "approve", "approve"])

        assert self._scenes(runs)[2:] == ["She x."] * 3

    def test_a_retake_of_part_one_with_a_scene_makes_the_whole_video_again_from_it(self, reviewed):
        runs, _, failure, pauses = reviewed([("retake", None, "A beach."), "approve", "approve", "approve"])

        assert failure is None
        assert self._scenes(runs) == [self.OLD, "A beach.", "A beach.", "A beach."]
        assert [p["scene"] for p in pauses] == [self.OLD, "A beach.", "A beach.", "A beach."]
        assert all("next_scenes" not in self._record(request) for _, request in runs[2:])  # the scene is part 1's now, not a change from some part on

    def test_a_scene_approved_after_a_part_one_retake_replaces_the_retake_s_for_the_later_parts(self, reviewed):
        runs, *_ = reviewed([("retake", None, "A beach."), ("approve", None, "A cave."), "approve", "approve"])

        assert self._scenes(runs) == [self.OLD, "A beach.", "A cave.", "A cave."]

    # -- stops, failures, repeat ---------------------------------------------------

    @pytest.mark.filterwarnings("ignore::UserWarning")
    def test_a_scene_is_not_applied_when_the_part_it_came_with_fails_afterwards(self, tmp_path):
        skip_signal = SkipSignal()

        def _approve_then_fail(number, request, artifacts):
            request.review(Path("small-1.mp4"))
            artifacts.failure_message = "upscale failed"
            return StageOutcome.failed

        def _decide(event, _folder):
            if event["type"] == "job_paused" and "review" in event:
                skip_signal.set_review_decision("approve", scene="A beach.")

        runs, _, failure, _ = self._run(tmp_path, review=True, upscale=2, upscale_steps=6, skip_signal=skip_signal, on_event=_decide, next_parts=self.TEXTS, script_new=_approve_then_fail)

        assert failure is not None and "upscale failed" in failure
        assert len(runs) == 1

    @pytest.mark.parametrize("stop", ["quit", "skip"])
    def test_a_stop_queued_with_an_approved_scene_ends_the_video_before_the_next_part(self, reviewed, stop):
        def _stop(event, skip_signal):
            skip_signal.queue_action(stop)

        runs, *_ = reviewed([("approve", None, "A beach.")], on_pause=_stop)

        assert len(runs) == 1

    @pytest.mark.parametrize(("stop", "kept"), [("quit", "part 1"), ("skip", "part 2")])
    def test_a_stop_after_a_scene_edit_saves_the_part_it_leaves_and_that_file_says_where_the_scene_changed(self, reviewed, tmp_path, stop, kept):
        pauses = []

        def _stop_at_part_two(event, skip_signal):
            pauses.append(event)
            if len(pauses) == 2:
                skip_signal.queue_action(stop)

        runs, *_ = reviewed([("approve", None, "A beach."), "approve"], on_pause=_stop_at_part_two)

        assert len(runs) == 2
        assert (tmp_path / "chain.mp4").read_text() == kept
        if kept == "part 2":  # the file made after the edit carries it; one made before it does not need to
            assert self._record(runs[1][1])["next_scenes"] == ["A beach.", "A beach."]

    def test_a_repeat_remakes_the_video_from_the_scene_as_submitted(self, reviewed):
        def _repeat_after_the_last_part(event, skip_signal):
            if "next_prompt" not in event["review"] and not getattr(_repeat_after_the_last_part, "done", False):
                _repeat_after_the_last_part.done = True
                skip_signal.queue_action("repeat")

        answers = [("approve", None, "A beach."), "approve", "approve", "approve", "approve", "approve"]
        runs, _, failure, pauses = reviewed(answers, on_pause=_repeat_after_the_last_part)

        assert failure is None and len(runs) == 6
        assert self._scenes(runs)[3:] == [self.OLD] * 3
        assert [p["scene"] for p in pauses[3:]] == [self.OLD] * 3
        assert "next_scenes" not in self._record(runs[-1][1])

    def test_a_repeat_after_a_part_one_retake_with_a_scene_goes_back_to_the_submitted_scene(self, reviewed):
        def _repeat_after_the_last_part(event, skip_signal):
            if "next_prompt" not in event["review"] and not getattr(_repeat_after_the_last_part, "done", False):
                _repeat_after_the_last_part.done = True
                skip_signal.queue_action("repeat")

        answers = [("retake", None, "A beach."), "approve", "approve", "approve", "approve", "approve", "approve"]
        runs, *_ = reviewed(answers, on_pause=_repeat_after_the_last_part)

        assert self._scenes(runs) == [self.OLD, "A beach.", "A beach.", "A beach.", self.OLD, self.OLD, self.OLD]
