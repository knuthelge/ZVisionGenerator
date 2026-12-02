"""Tests for web jobs running the download ensure step and publishing ``model_downloading``."""

from __future__ import annotations

import asyncio
import functools
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from tests._factories import _make_args, _make_plan, _make_video_args, use_enhancer_models
from tests._fake_process import FakeProcess, Launcher
from tests.web._helpers import sse_payload, stub_request_job, wait_for_status

from zvisiongenerator.backends.prompt_enhancer_session import PromptEnhancerSession
from zvisiongenerator.core.image_types import ImageGenerationRequest
from zvisiongenerator.core.video_types import VideoGenerationRequest
from zvisiongenerator.downloads import DETACHED, READY, STOPPED, UNCHECKED, DownloadFlights, DownloadProgress, DownloadReport, DownloadTarget, TargetCheck, ensure_downloaded, require_checked
from zvisiongenerator.downloads.child import ChildResult, run_in_child
from zvisiongenerator.preflight import run_preflight as _real_run_preflight
from zvisiongenerator.utils.interactive import SkipSignal
from zvisiongenerator.utils.prompt_enhance import EnhanceSettings
from zvisiongenerator.utils.seedvr2 import FP8_WEIGHTS
from zvisiongenerator.web import job_downloads as job_downloads_module
from zvisiongenerator.web.job_downloads import JobDownloadPart
from zvisiongenerator.web import web_runner as web_runner_module
from zvisiongenerator.web.job_contract import DOWNLOADING_EVENT

_REAL_ENSURE = ensure_downloaded
_TARGET = DownloadTarget("owner/repo", allow_patterns=("*.safetensors",))
_PROMPTS = {"default": [("prompt", None)]}


@pytest.fixture(autouse=True)
def _no_real_downloads(monkeypatch):
    """Never start a download; conftest plans none, and tests install the planners and the ensure step they need."""
    monkeypatch.setattr(web_runner_module, "release_accelerator_memory", lambda: None)
    monkeypatch.setattr(web_runner_module, "ensure_downloaded", MagicMock(side_effect=AssertionError("unexpected ensure step")))


def _fake_ensure(monkeypatch, *, check=lambda _t: TargetCheck(1, 1000), run, present=lambda _t: False) -> None:
    """Run the real ensure step with a fake dry-run, child runner and presence test, reporting without throttling."""
    monkeypatch.setattr(web_runner_module, "ensure_downloaded", functools.partial(_REAL_ENSURE, present=present, check=check, run=run, interval_secs=0.0, wait_secs=0.01))


def _child_that_reports(steps: int):
    """Return a child runner that reports *steps* byte counts of a 1000-byte download and finishes."""

    def run(_target, *, on_counts, cancelled):
        for step in range(1, steps + 1):
            on_counts(step * 1000 // steps, 0)
        return ChildResult("done")

    return run


def _runner(**kwargs) -> web_runner_module.WebRunner:
    return web_runner_module.WebRunner(max_workers=1, heartbeat_seconds=0.01, **kwargs)


def _image_request(**overrides) -> ImageGenerationRequest:
    return ImageGenerationRequest(backend=None, model=None, prompt="prompt", model_family="zimage", **overrides)


def _submit_image(monkeypatch, runner, *, request=None, config=None, run_batch=None) -> str:
    stub_request_job(monkeypatch)
    monkeypatch.setattr(web_runner_module, "load_image_model", lambda *_a, **_kw: (MagicMock(name="model"), MagicMock(name="info")))
    monkeypatch.setattr(web_runner_module, "run_batch", run_batch or _batch_that_completes)
    return runner.submit_image_request_job(request=request or _image_request(model_name="atlas"), prompts_data=_PROMPTS, config=config or {}, args=_make_args(), model_ref="owner/atlas")


def _batch_that_completes(backend, model, prompts_data, config, args, model_info, *, plan, progress_callback, skip_signal, **_kw):
    progress_callback({"type": "batch_completed", "mode": "image", "completed_iterations": 1, "total_iterations": 1})


def _history(runner, job_id) -> list[dict]:
    with runner._jobs_lock:
        record = runner._jobs[job_id]
    with record.lock:
        return [dict(event) for event in record.history]


def _types(runner, job_id) -> list[str]:
    return [event["type"] for event in _history(runner, job_id)]


def _wait_for_event(runner, job_id, event_type, *, timeout=2.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if event_type in _types(runner, job_id):
            return
        time.sleep(0.01)
    raise AssertionError(f"{event_type} was not published")


def _downloading(index: int) -> dict:
    return {
        "type": DOWNLOADING_EVENT,
        "mode": "image",
        "role": "model",
        "model": "m",
        "repo": "o/r",
        "part": 1,
        "parts": 1,
        "bytes_done": index,
        "bytes_total": 100,
        "bytes_per_sec": None,
        "download_eta_secs": 9.0,
        "shared": False,
    }


class TestCommittedTargets:
    def test_queued_and_running_jobs_hold_their_planned_targets_until_they_end(self, monkeypatch):
        gate = threading.Event()
        first_target, second_target = DownloadTarget("owner/first"), DownloadTarget("owner/second")

        def held(prompts_data, config, args, **_kw):
            gate.wait(5.0)
            return _make_plan(prompts_data, args, config=config)

        runner = _runner()
        try:
            stub_request_job(monkeypatch, run_preflight=held)
            monkeypatch.setattr(web_runner_module, "load_image_model", lambda *_a, **_kw: (MagicMock(name="model"), MagicMock(name="info")))
            monkeypatch.setattr(web_runner_module, "run_batch", _batch_that_completes)
            submit = lambda target: runner.submit_image_request_job(  # noqa: E731
                request=_image_request(model_name="atlas"), prompts_data=_PROMPTS, config={}, args=_make_args(), model_ref="owner/atlas", planned_targets=(target,)
            )
            first, second = submit(first_target), submit(second_target)

            assert set(runner.committed_targets()) == {first_target, second_target}  # one is running, one is queued
            gate.set()
            wait_for_status(runner, first, "completed")
            wait_for_status(runner, second, "completed")

            assert runner.committed_targets() == ()
        finally:
            gate.set()
            runner.shutdown()


class TestJobFlow:
    def test_an_image_job_downloads_before_it_loads_and_history_keeps_the_latest_progress(self, monkeypatch):
        """SC-2: model_downloading comes before model_loading, and the history keeps only the latest, in event_id order."""
        monkeypatch.setattr(job_downloads_module, "image_plan", lambda *_a, **_kw: (_TARGET,))
        _fake_ensure(monkeypatch, run=_child_that_reports(3))
        runner = _runner()
        try:
            job_id = _submit_image(monkeypatch, runner)
            assert wait_for_status(runner, job_id, "completed")["status"] == "completed"
            history = _history(runner, job_id)
        finally:
            runner.shutdown()

        types = [event["type"] for event in history]
        assert types.count(DOWNLOADING_EVENT) == 1
        assert types.index(DOWNLOADING_EVENT) < types.index("model_loading")
        ids = [event["event_id"] for event in history]
        assert ids == sorted(ids)
        latest = history[types.index(DOWNLOADING_EVENT)]
        assert latest["bytes_done"] == latest["bytes_total"] == 1000  # the owned part's final report is the one kept

    def test_a_job_submitted_with_its_model_part_downloads_that_part_without_planning_again(self, monkeypatch):
        planned: list = []
        monkeypatch.setattr(job_downloads_module, "image_plan", lambda *a, **kw: planned.append(a) or (DownloadTarget("owner/replanned"),))
        ensured: list = []

        def ensure(targets, **_kw):
            ensured.append(tuple(targets))
            return READY

        monkeypatch.setattr(web_runner_module, "ensure_downloaded", ensure)
        runner = _runner()
        try:
            stub_request_job(monkeypatch)
            monkeypatch.setattr(web_runner_module, "load_image_model", lambda *_a, **_kw: (MagicMock(name="model"), MagicMock(name="info")))
            monkeypatch.setattr(web_runner_module, "run_batch", _batch_that_completes)
            part = JobDownloadPart("atlas", "atlas", "model", (_TARGET,))
            job_id = runner.submit_image_request_job(
                request=_image_request(model_name="atlas"), prompts_data=_PROMPTS, config={}, args=_make_args(), model_ref="owner/atlas", planned_targets=(_TARGET,), model_part=part
            )
            wait_for_status(runner, job_id, "completed")
        finally:
            runner.shutdown()

        assert planned == [] and ensured == [(_TARGET,)]

    def test_a_job_submitted_without_a_model_part_plans_it_when_it_runs(self, monkeypatch):
        monkeypatch.setattr(job_downloads_module, "image_plan", lambda *_a, **_kw: (DownloadTarget("owner/replanned"),))
        ensured: list = []
        monkeypatch.setattr(web_runner_module, "ensure_downloaded", lambda targets, **_kw: ensured.append(tuple(targets)) or READY)
        runner = _runner()
        try:
            wait_for_status(runner, _submit_image(monkeypatch, runner), "completed")
        finally:
            runner.shutdown()

        assert ensured == [(DownloadTarget("owner/replanned"),)]

    def test_a_video_job_submitted_with_its_model_part_downloads_that_part_without_planning_again(self, monkeypatch):
        planned: list = []
        monkeypatch.setattr(job_downloads_module, "video_plan", lambda *a, **kw: planned.append(a) or (DownloadTarget("owner/replanned"),))
        ensured: list = []
        monkeypatch.setattr(web_runner_module, "ensure_downloaded", lambda targets, **_kw: ensured.append(tuple(targets)) or READY)
        stub_request_job(monkeypatch)
        monkeypatch.setattr(
            web_runner_module, "run_video_batch", lambda *, progress_callback, **_kw: progress_callback({"type": "batch_completed", "mode": "video", "completed_iterations": 1, "total_iterations": 1})
        )
        runner = _runner()
        try:
            request = VideoGenerationRequest(backend=None, model=None, prompt="prompt", model_family="ltx", model_name="ltx-q4")
            part = JobDownloadPart("ltx-q4", "ltx-q4", "model", (_TARGET,))
            job_id = runner.submit_video_request_job(request=request, prompts_data=_PROMPTS, config={}, args=_make_video_args(), model_ref="owner/ltx", model_part=part)
            wait_for_status(runner, job_id, "completed")
        finally:
            runner.shutdown()

        assert planned == [] and ensured == [(_TARGET,)]

    def test_the_download_events_carry_the_contract_fields_and_no_generation_eta(self, monkeypatch):
        monkeypatch.setattr(job_downloads_module, "image_plan", lambda *_a, **_kw: (_TARGET,))
        seen: list[dict] = []
        _fake_ensure(monkeypatch, run=_child_that_reports(2))
        runner = _runner()
        original = runner._publish_event
        runner._publish_event = lambda job_id, event: (seen.append(event) if event["type"] == DOWNLOADING_EVENT else None, original(job_id, event))[1]
        try:
            job_id = _submit_image(monkeypatch, runner)
            wait_for_status(runner, job_id, "completed")
            kept = [event for event in _history(runner, job_id) if event["type"] == DOWNLOADING_EVENT]
        finally:
            runner.shutdown()

        assert len(seen) >= 2
        assert set(seen[0]) == {"type", "mode", "role", "model", "repo", "part", "parts", "bytes_done", "bytes_total", "bytes_per_sec", "download_eta_secs", "shared"}
        assert seen[0]["mode"] == "image"
        assert seen[0]["role"] == "model"
        assert seen[0]["model"] == "atlas"
        assert seen[0]["repo"] == "owner/repo"
        assert (seen[0]["part"], seen[0]["parts"]) == (1, 1)
        assert seen[0]["shared"] is False
        assert "eta_secs" not in kept[0]
        assert "eta_secs" not in next(event for event in _history(runner, job_id) if event["type"] == "model_loading")

    def test_a_video_job_downloads_before_model_loading(self, monkeypatch):
        calls: list = []
        monkeypatch.setattr(job_downloads_module, "video_plan", lambda *a, **kw: (calls.append((a, kw)), (_TARGET,))[1])
        _fake_ensure(monkeypatch, run=_child_that_reports(1))
        stub_request_job(monkeypatch)
        monkeypatch.setattr(
            web_runner_module, "run_video_batch", lambda *, progress_callback, **_kw: progress_callback({"type": "batch_completed", "mode": "video", "completed_iterations": 1, "total_iterations": 1})
        )
        runner = _runner()
        try:
            request = VideoGenerationRequest(backend=None, model=None, prompt="prompt", model_family="ltx", model_name="ltx-q4", upscale="x2")
            job_id = runner.submit_video_request_job(request=request, prompts_data=_PROMPTS, config={"k": 1}, args=_make_video_args(), model_ref="owner/ltx")
            wait_for_status(runner, job_id, "completed")
            types = _types(runner, job_id)
            first = next(event for event in _history(runner, job_id) if event["type"] == DOWNLOADING_EVENT)
        finally:
            runner.shutdown()

        assert types.index(DOWNLOADING_EVENT) < types.index("model_loading")
        assert first["mode"] == "video"
        assert first["model"] == "ltx-q4"
        assert calls == [(("owner/ltx",), {"family": "ltx", "config": {"k": 1}, "model_name": "ltx-q4", "platform_key": sys.platform, "upscale": True, "references": False})]

    @pytest.mark.parametrize(("reference_paths", "references"), [(("/in/a.png",), True), ((), False)])
    def test_a_video_job_plans_and_loads_for_its_references_only_when_it_has_them(self, monkeypatch, reference_paths, references):
        planned: list = []
        loaded: list = []
        monkeypatch.setattr(job_downloads_module, "video_plan", lambda *_a, **kw: (planned.append(kw), (_TARGET,))[1])
        monkeypatch.setattr(web_runner_module, "video_load_options", lambda *_a, **kw: (loaded.append(kw), {})[1])
        _fake_ensure(monkeypatch, run=_child_that_reports(1))
        stub_request_job(monkeypatch)
        monkeypatch.setattr(
            web_runner_module, "run_video_batch", lambda *, progress_callback, **_kw: progress_callback({"type": "batch_completed", "mode": "video", "completed_iterations": 1, "total_iterations": 1})
        )
        runner = _runner()
        try:
            request = VideoGenerationRequest(backend=None, model=None, prompt="prompt", model_family="h3", model_name="h3", reference_paths=reference_paths)
            job_id = runner.submit_video_request_job(request=request, prompts_data=_PROMPTS, config={"k": 1}, args=_make_video_args(), model_ref="owner/h3")
            assert wait_for_status(runner, job_id, "completed")["status"] == "completed"
        finally:
            runner.shutdown()

        assert [kw["references"] for kw in planned] == [references]
        assert [kw["references"] for kw in loaded] == [references]

    def test_a_plan_that_cannot_be_made_skips_the_ensure_step(self, monkeypatch):
        """``None`` means the plan is unknown (offline): the ensure step is not called and the model loads as before."""
        runner = _runner()
        try:
            job_id = _submit_image(monkeypatch, runner)  # the autouse ensure raises when called
            assert wait_for_status(runner, job_id, "completed")["status"] == "completed"
            types = _types(runner, job_id)
        finally:
            runner.shutdown()

        assert DOWNLOADING_EVENT not in types
        assert "model_loading" in types

    def test_a_failed_download_fails_the_job_with_the_repo_in_the_message(self, monkeypatch):
        monkeypatch.setattr(job_downloads_module, "image_plan", lambda *_a, **_kw: (_TARGET,))
        _fake_ensure(monkeypatch, run=lambda _target, **_kw: ChildResult("failed", "disk full"))
        runner = _runner()
        try:
            job_id = _submit_image(monkeypatch, runner)
            snapshot = wait_for_status(runner, job_id, "failed")
            events = _history(runner, job_id)
        finally:
            runner.shutdown()

        assert snapshot["status"] == "failed"
        failure = events[-1]
        assert failure["type"] == "job_failed"
        assert "owner/repo" in failure["message"]
        assert "model_loading" not in [event["type"] for event in events]


_ENHANCER_TARGET = DownloadTarget("a/enhancer", allow_patterns=("*.safetensors",))
_ENHANCER_CONFIG = {"generation": {}}


@pytest.fixture(autouse=True)
def _fast_enhancer(monkeypatch, tmp_path):
    """Declare the Fast enhancer as ``a/enhancer`` on every platform."""
    use_enhancer_models(monkeypatch, tmp_path, fast="a/enhancer")


class _EnhancerHarness:
    """Run the real preflight with a fake enhancer session whose cache state the download changes."""

    def __init__(self, monkeypatch, *, cached: bool = False):
        self.cached = cached
        self.loaded: list[tuple[str, str | None]] = []
        self.planned: list[tuple[str, str | None]] = []
        enhancer = MagicMock(name="enhancer")
        enhancer.generate.side_effect = lambda *_a, **_kw: iter(["A vivid rewrite with soft light."])
        session = PromptEnhancerSession(
            lambda repo, revision: (self.loaded.append((repo, revision)), enhancer)[1],
            scheduler=lambda delay, callback: None,
            downloaded=lambda repo, revision: self.cached,
        )
        monkeypatch.setattr("zvisiongenerator.backends.prompt_enhancer_session.ensure_available", lambda repo, revision: True)
        monkeypatch.setattr(job_downloads_module, "enhancer_plan", lambda repo, revision: (self.planned.append((repo, revision)), (_ENHANCER_TARGET,))[1])
        monkeypatch.setattr(web_runner_module, "run_preflight", lambda *a, **kw: _real_run_preflight(*a, session=session, release_memory=lambda: None, **kw))

    def child(self, steps: int = 2):
        """Return a child runner that finishes the download and fills the cache."""
        report = _child_that_reports(steps)

        def run(target, **kwargs):
            result = report(target, **kwargs)
            self.cached = True
            return result

        return run


def _submit_enhanced_image(monkeypatch, runner) -> str:
    stub_request_job(monkeypatch, run_preflight=web_runner_module.run_preflight)
    monkeypatch.setattr(web_runner_module, "load_image_model", lambda *_a, **_kw: (MagicMock(name="model"), MagicMock(name="info")))
    monkeypatch.setattr(web_runner_module, "run_batch", _batch_that_completes)
    request = _image_request(model_name="atlas")
    return runner.submit_image_request_job(
        request=request, prompts_data=_PROMPTS, config=_ENHANCER_CONFIG, args=_make_args(enhance=EnhanceSettings(), no_enhance=False, enhance_model=None), model_ref="owner/atlas"
    )


class TestEnhancerDownload:
    def test_the_enhancer_downloads_in_preflight_before_it_loads_and_then_reports_loading(self, monkeypatch):
        harness = _EnhancerHarness(monkeypatch)
        _fake_ensure(monkeypatch, run=harness.child(3))
        runner = _runner()
        try:
            job_id = _submit_enhanced_image(monkeypatch, runner)
            assert wait_for_status(runner, job_id, "completed", timeout=3.0)["status"] == "completed"
            history = _history(runner, job_id)
        finally:
            runner.shutdown()

        types = [event["type"] for event in history]
        download = history[types.index(DOWNLOADING_EVENT)]
        assert download["role"] == "enhancer"
        assert download["model"] == "Fast enhancer model"
        assert download["repo"] == "a/enhancer"
        assert download["bytes_done"] == download["bytes_total"] == 1000
        assert types.count(DOWNLOADING_EVENT) == 1
        # The card clears the enhancer download on enhancer_loading, which therefore follows it.
        assert types.index("preflight_started") < types.index(DOWNLOADING_EVENT) < types.index("enhancer_loading") < types.index("prompts_enhancing") < types.index("preflight_finished")
        assert [event["phase"] for event in history if event["type"] == "enhancer_loading"] == ["loading"]
        assert harness.planned == [("a/enhancer", None)]
        assert harness.loaded == [("a/enhancer", None)]

    def test_stopping_the_enhancer_download_ends_the_job_once_without_loading_anything(self, monkeypatch):
        harness = _EnhancerHarness(monkeypatch)
        process = FakeProcess(running_polls=None, wait_timeouts=1)
        cleanup = MagicMock()
        _fake_ensure(monkeypatch, run=functools.partial(run_in_child, popen=Launcher(process), poll_secs=0.01, grace_secs=0.01, cleanup=cleanup))
        flights = DownloadFlights()
        runner = _runner(download_flights=flights)
        try:
            job_id = _submit_enhanced_image(monkeypatch, runner)
            _wait_for_event(runner, job_id, DOWNLOADING_EVENT)
            runner.queue_job_control(job_id, "quit")
            snapshot = wait_for_status(runner, job_id, "cancelled", timeout=3.0)
            events = _history(runner, job_id)
        finally:
            runner.shutdown()

        types = [event["type"] for event in events]
        assert snapshot["status"] == "cancelled"
        assert types.count("job_cancelled") == 1
        assert events[-1]["download"] == "stopped"
        assert events[-1]["total_iterations"] == 1
        assert events[next(i for i, t in enumerate(types) if t == DOWNLOADING_EVENT)]["role"] == "enhancer"
        cleanup.assert_called_once_with(_ENHANCER_TARGET)
        assert harness.loaded == []
        assert not {"enhancer_loading", "prompts_enhancing", "preflight_finished", "model_loading"} & set(types)

    def test_a_job_waiting_on_a_lane_download_of_the_enhancer_mirrors_it_and_detaches_on_stop(self, monkeypatch):
        harness = _EnhancerHarness(monkeypatch)
        _fake_ensure(monkeypatch, run=MagicMock(side_effect=AssertionError("the waiter must not download")))
        flights = DownloadFlights()
        owner_flight, owner = flights.claim(_ENHANCER_TARGET)
        assert owner
        owner_flight.update(DownloadProgress(bytes_done=300, bytes_total=1000, bytes_per_sec=50.0, eta_secs=14.0))
        runner = _runner(download_flights=flights)
        try:
            job_id = _submit_enhanced_image(monkeypatch, runner)
            _wait_for_event(runner, job_id, DOWNLOADING_EVENT)
            mirrored = next(event for event in _history(runner, job_id) if event["type"] == DOWNLOADING_EVENT)
            runner.queue_job_control(job_id, "quit")
            wait_for_status(runner, job_id, "cancelled", timeout=3.0)
            events = _history(runner, job_id)
            still_active = flights.active()
        finally:
            flights.finish(owner_flight, "stopped")
            runner.shutdown()

        assert (mirrored["role"], mirrored["shared"], mirrored["bytes_done"]) == ("enhancer", True, 300)
        assert events[-1]["type"] == "job_cancelled"
        assert events[-1]["download"] == "detached"
        assert still_active == (_ENHANCER_TARGET,)
        assert harness.loaded == []

    def test_an_unchecked_download_keeps_the_text_downloading_phase(self, monkeypatch):
        harness = _EnhancerHarness(monkeypatch)
        _fake_ensure(monkeypatch, check=lambda _t: None, run=MagicMock(side_effect=AssertionError("no download")))
        runner = _runner()
        try:
            job_id = _submit_enhanced_image(monkeypatch, runner)
            assert wait_for_status(runner, job_id, "completed", timeout=3.0)["status"] == "completed"
            history = _history(runner, job_id)
        finally:
            runner.shutdown()

        assert DOWNLOADING_EVENT not in [event["type"] for event in history]
        assert [event["phase"] for event in history if event["type"] == "enhancer_loading"] == ["downloading"]
        assert harness.loaded == [("a/enhancer", None)]

    def test_a_job_without_enhancement_never_plans_an_enhancer_download(self, monkeypatch):
        harness = _EnhancerHarness(monkeypatch)
        runner = _runner()
        try:
            stub_request_job(monkeypatch, run_preflight=web_runner_module.run_preflight)
            monkeypatch.setattr(web_runner_module, "load_image_model", lambda *_a, **_kw: (MagicMock(), MagicMock()))
            monkeypatch.setattr(web_runner_module, "run_batch", _batch_that_completes)
            job_id = runner.submit_image_request_job(
                request=_image_request(model_name="atlas"), prompts_data=_PROMPTS, config=_ENHANCER_CONFIG, args=_make_args(enhance=None, no_enhance=True, enhance_model=None), model_ref="owner/atlas"
            )
            assert wait_for_status(runner, job_id, "completed", timeout=3.0)["status"] == "completed"
        finally:
            runner.shutdown()

        assert harness.planned == []


class TestStop:
    def test_stopping_the_owning_job_terminates_then_kills_the_child_cleans_up_and_cancels(self, monkeypatch):
        """SC-3: the owner's Stop ends the child (kill after the grace period), cleans up and reports download "stopped"."""
        monkeypatch.setattr(job_downloads_module, "image_plan", lambda *_a, **_kw: (_TARGET,))
        process = FakeProcess(running_polls=None, wait_timeouts=1)
        cleanup = MagicMock()
        run = functools.partial(run_in_child, popen=Launcher(process), poll_secs=0.01, grace_secs=0.01, cleanup=cleanup)
        _fake_ensure(monkeypatch, run=run)
        flights = DownloadFlights()
        runner = _runner(download_flights=flights)
        try:
            job_id = _submit_image(monkeypatch, runner)
            _wait_for_event(runner, job_id, DOWNLOADING_EVENT)
            runner.queue_job_control(job_id, "quit")
            snapshot = wait_for_status(runner, job_id, "cancelled")
            events = _history(runner, job_id)
        finally:
            runner.shutdown()

        assert snapshot["status"] == "cancelled"
        assert events[-1]["type"] == "job_cancelled"
        assert events[-1]["download"] == "stopped"
        assert events[-1]["completed_iterations"] == 0
        assert "terminate" in process.calls and process.calls.index("terminate") < process.calls.index("kill")
        cleanup.assert_called_once_with(_TARGET)
        assert flights.active() == ()
        assert "model_loading" not in [event["type"] for event in events]

    def test_stopping_a_job_that_waits_on_another_download_detaches_and_leaves_that_download_running(self, monkeypatch):
        monkeypatch.setattr(job_downloads_module, "image_plan", lambda *_a, **_kw: (_TARGET,))
        _fake_ensure(monkeypatch, run=MagicMock(side_effect=AssertionError("the waiter must not download")))
        flights = DownloadFlights()
        owner_flight, owner = flights.claim(_TARGET)
        assert owner
        owner_flight.update(DownloadProgress(bytes_done=400, bytes_total=1000, bytes_per_sec=50.0, eta_secs=12.0))
        runner = _runner(download_flights=flights)
        try:
            job_id = _submit_image(monkeypatch, runner)
            _wait_for_event(runner, job_id, DOWNLOADING_EVENT)
            mirrored = next(event for event in _history(runner, job_id) if event["type"] == DOWNLOADING_EVENT)
            runner.queue_job_control(job_id, "quit")
            wait_for_status(runner, job_id, "cancelled")
            events = _history(runner, job_id)
            still_active = flights.active()
        finally:
            flights.finish(owner_flight, "stopped")
            runner.shutdown()

        assert mirrored["shared"] is True
        assert (mirrored["bytes_done"], mirrored["bytes_total"], mirrored["download_eta_secs"]) == (400, 1000, 12.0)
        assert events[-1]["type"] == "job_cancelled"
        assert events[-1]["download"] == "detached"
        assert still_active == (_TARGET,)
        assert owner_flight.status == "stopped"  # only the test's own finish ended it

    def test_the_quit_is_polled_without_being_consumed(self, monkeypatch):
        runner = _runner()
        signal = SkipSignal()
        polled: list[bool] = []

        def ensure(targets, *, flights, report, cancelled):
            signal.queue_action("quit")
            polled.append(cancelled())
            polled.append(cancelled())
            return STOPPED

        events: list[dict] = []
        monkeypatch.setattr(web_runner_module, "ensure_downloaded", ensure)
        try:
            result = runner._ensure_downloads(JobDownloadPart("m", "m", "model", (_TARGET,)), mode="image", total_iterations=3, progress_callback=events.append, control_signal=signal)
        finally:
            runner.shutdown()

        assert result is False
        assert polled == [True, True]
        assert signal.pending() == "quit"
        assert events == [{"type": "batch_cancelled", "mode": "image", "completed_iterations": 0, "total_iterations": 3, "download": "stopped"}]


class TestEnsureDownloads:
    def test_no_targets_skip_the_ensure_step(self):
        runner = _runner()
        try:
            for targets in (None, ()):
                assert runner._ensure_downloads(JobDownloadPart("m", "m", "model", targets), mode="image", total_iterations=1, progress_callback=MagicMock(), control_signal=SkipSignal()) is True
        finally:
            runner.shutdown()

    def test_an_unreachable_hub_ends_a_job_that_needs_the_files_on_disk(self, monkeypatch):
        monkeypatch.setattr(web_runner_module, "ensure_downloaded", lambda *_a, **_kw: UNCHECKED)
        monkeypatch.setattr(web_runner_module, "require_checked", functools.partial(require_checked, present=lambda target: False))
        runner = _runner()
        try:
            with pytest.raises(RuntimeError, match="Could not reach Hugging Face to download m"):
                runner._ensure_downloads(
                    JobDownloadPart("m", "m", "model", (_TARGET,)), mode="audio", total_iterations=1, progress_callback=MagicMock(), control_signal=SkipSignal(), files_required=True
                )
        finally:
            runner.shutdown()

    @pytest.mark.parametrize(("outcome", "ok", "download"), [(READY, True, None), (UNCHECKED, True, None), (STOPPED, False, "stopped"), (DETACHED, False, "detached")])
    def test_the_outcome_decides_whether_the_job_goes_on(self, monkeypatch, outcome, ok, download):
        monkeypatch.setattr(web_runner_module, "ensure_downloaded", lambda *_a, **_kw: outcome)
        events: list[dict] = []
        runner = _runner()
        try:
            result = runner._ensure_downloads(JobDownloadPart("m", "m", "model", (_TARGET,)), mode="video", total_iterations=4, progress_callback=events.append, control_signal=SkipSignal())
        finally:
            runner.shutdown()

        assert result is ok
        assert [event.get("download") for event in events] == ([] if ok else [download])
        if not ok:
            assert events[0]["type"] == "batch_cancelled"
            assert events[0]["mode"] == "video"
            assert events[0]["total_iterations"] == 4

    def test_a_report_becomes_a_model_downloading_event(self, monkeypatch):
        def ensure(targets, *, flights, report, cancelled):
            report(DownloadReport("o/r", 2, 3, DownloadProgress(10, 100, 5.0, 18.0), shared=True))
            return READY

        monkeypatch.setattr(web_runner_module, "ensure_downloaded", ensure)
        events: list[dict] = []
        runner = _runner()
        try:
            runner._ensure_downloads(JobDownloadPart("label", "label", "enhancer", (_TARGET,)), mode="video", total_iterations=1, progress_callback=events.append, control_signal=SkipSignal())
        finally:
            runner.shutdown()

        assert events == [
            {
                "type": DOWNLOADING_EVENT,
                "mode": "video",
                "role": "enhancer",
                "model": "label",
                "repo": "o/r",
                "part": 2,
                "parts": 3,
                "bytes_done": 10,
                "bytes_total": 100,
                "bytes_per_sec": 5.0,
                "download_eta_secs": 18.0,
                "shared": True,
            }
        ]

    def test_the_runner_shares_the_flights_it_is_given(self, monkeypatch):
        flights = DownloadFlights()
        seen: list = []
        monkeypatch.setattr(web_runner_module, "ensure_downloaded", lambda *_a, flights, **_kw: (seen.append(flights), READY)[1])
        runner = _runner(download_flights=flights)
        try:
            runner._ensure_downloads(JobDownloadPart("m", "m", "model", (_TARGET,)), mode="image", total_iterations=1, progress_callback=MagicMock(), control_signal=SkipSignal())
            assert runner.download_flights is flights
            assert isinstance(_runner().download_flights, DownloadFlights)
        finally:
            runner.shutdown()

        assert seen == [flights]


class TestPlannerArguments:
    def test_the_image_job_plans_with_its_family_and_platform(self, monkeypatch):
        plan = MagicMock(return_value=None)
        monkeypatch.setattr(job_downloads_module, "image_plan", plan)
        runner = _runner()
        try:
            job_id = _submit_image(monkeypatch, runner, config={"generation": {}})
            wait_for_status(runner, job_id, "completed")
        finally:
            runner.shutdown()

        plan.assert_called_once_with("owner/atlas", family="zimage", platform_key=sys.platform)

    def test_the_creative_upscale_plans_the_image_model_with_its_family_and_platform(self, monkeypatch, tmp_path):
        plan = MagicMock(return_value=None)
        monkeypatch.setattr(job_downloads_module, "image_plan", plan)
        stub_request_job(monkeypatch)
        monkeypatch.setattr(web_runner_module, "load_image_model", lambda *_a, **_kw: (MagicMock(), MagicMock()))
        monkeypatch.setattr(
            web_runner_module, "run_upscale", lambda *_a, progress_callback, **_kw: progress_callback({"type": "batch_completed", "mode": "image", "completed_iterations": 1, "total_iterations": 1})
        )
        runner = _runner()
        try:
            request = ImageGenerationRequest(backend=None, model=None, prompt="p", model_family="flux2_klein", model_name="atlas", upscale_factor=2, upscale_source="/out/a.png")
            job_id = runner.submit_upscale_job(request=request, workflow=MagicMock(), model_ref="/models/atlas", config={"generation": {}}, context={"output_dir": str(tmp_path)})
            wait_for_status(runner, job_id, "completed")
        finally:
            runner.shutdown()

        plan.assert_called_once_with("/models/atlas", family="flux2_klein", platform_key=sys.platform)

    def test_the_creative_upscale_builds_the_model_before_loading_it(self, monkeypatch, tmp_path):
        """A model built on first use (MOSS-Image, Ideogram 4 Instant) is built on the upscale path too."""
        calls: list = []
        config = {"generation": {}}
        monkeypatch.setattr(job_downloads_module, "image_plan", lambda *_a, **_kw: None)
        monkeypatch.setattr(web_runner_module, "ensure_built_model", lambda model_ref, **_kw: calls.append(("built", model_ref)) or True)
        stub_request_job(monkeypatch)
        monkeypatch.setattr(web_runner_module, "load_image_model", lambda *_a, **_kw: calls.append(("load",)) or (MagicMock(), MagicMock()))
        monkeypatch.setattr(
            web_runner_module, "run_upscale", lambda *_a, progress_callback, **_kw: progress_callback({"type": "batch_completed", "mode": "image", "completed_iterations": 1, "total_iterations": 1})
        )
        runner = _runner()
        try:
            request = ImageGenerationRequest(backend=None, model=None, prompt="p", model_family="zimage", model_name="moss", upscale_factor=2, upscale_source="/out/a.png")
            job_id = runner.submit_upscale_job(request=request, workflow=MagicMock(), model_ref="/models/moss", config=config, context={"output_dir": str(tmp_path)})
            wait_for_status(runner, job_id, "completed")
        finally:
            runner.shutdown()

        assert calls == [("built", "/models/moss"), ("load",)]

    def test_the_seedvr2_upscale_plans_its_tier_files_and_labels_the_download_with_the_tier(self, monkeypatch, tmp_path):
        upscaler = SimpleNamespace(weights=FP8_WEIGHTS)
        plan = MagicMock(return_value=(_TARGET,))
        monkeypatch.setattr(job_downloads_module, "seedvr2_plan", plan)
        monkeypatch.setattr(web_runner_module, "get_seedvr2_upscaler", lambda: upscaler)
        monkeypatch.setattr(job_downloads_module, "get_seedvr2_upscaler", lambda: upscaler)
        monkeypatch.setattr(web_runner_module, "get_ziv_data_dir", lambda: tmp_path)
        monkeypatch.setattr(job_downloads_module, "get_ziv_data_dir", lambda: tmp_path)
        _fake_ensure(monkeypatch, run=_child_that_reports(1))
        stub_request_job(monkeypatch)
        monkeypatch.setattr(web_runner_module, "load_seedvr2", lambda _engine, _name, *, on_phase, **_kw: (on_phase("loading"), MagicMock())[1])
        monkeypatch.setattr(
            web_runner_module, "run_upscale", lambda *_a, progress_callback, **_kw: progress_callback({"type": "batch_completed", "mode": "image", "completed_iterations": 1, "total_iterations": 1})
        )
        runner = _runner()
        try:
            request = ImageGenerationRequest(backend=None, model=None, prompt="p", upscale_factor=2, upscale_source="/out/a.png", upscale_method="seedvr2", upscale_model="seedvr2-7b")
            job_id = runner.submit_upscale_job(request=request, workflow=MagicMock(), model_ref="numz/SeedVR2_comfyUI", config={}, context={"output_dir": str(tmp_path)})
            wait_for_status(runner, job_id, "completed")
            events = _history(runner, job_id)
        finally:
            runner.shutdown()

        plan.assert_called_once_with("seedvr2-7b", platform_key=sys.platform, models_dir=tmp_path / "models", weights=FP8_WEIGHTS)
        downloading = next(event for event in events if event["type"] == DOWNLOADING_EVENT)
        assert downloading["model"] == "SeedVR2 7B fp8"
        assert [event["type"] for event in events].index(DOWNLOADING_EVENT) < [event["type"] for event in events].index("model_loading")

    def test_an_upscale_stopped_while_downloading_reports_one_iteration(self, monkeypatch, tmp_path):
        monkeypatch.setattr(job_downloads_module, "image_plan", lambda *_a, **_kw: (_TARGET,))
        monkeypatch.setattr(web_runner_module, "ensure_downloaded", lambda *_a, **_kw: STOPPED)
        stub_request_job(monkeypatch)
        monkeypatch.setattr(web_runner_module, "load_image_model", MagicMock(side_effect=AssertionError("no load after a stopped download")))
        runner = _runner()
        try:
            request = ImageGenerationRequest(backend=None, model=None, prompt="p", model_family="zimage", upscale_factor=2, upscale_source="/out/a.png")
            job_id = runner.submit_upscale_job(request=request, workflow=MagicMock(), model_ref="/models/atlas", config={}, context={"output_dir": str(tmp_path)})
            wait_for_status(runner, job_id, "cancelled")
            last = _history(runner, job_id)[-1]
        finally:
            runner.shutdown()

        assert last["type"] == "job_cancelled"
        assert (last["total_iterations"], last["download"]) == (1, "stopped")


class TestMatteDownloads:
    _MATTE_TARGET = DownloadTarget("owner/matte", allow_patterns=("*.safetensors",))

    @staticmethod
    def _roles(events) -> list[tuple[str, str]]:
        return [(event["role"], event["model"]) for event in events if event["type"] == DOWNLOADING_EVENT]

    @staticmethod
    def _record_published(runner) -> list[dict]:
        """Return a list that collects every published event; the job history keeps only the latest download event."""
        published: list[dict] = []
        publish = runner._publish_event
        runner._publish_event = lambda job_id, event: (published.append(dict(event)), publish(job_id, event))[1]
        return published

    def _upscale(self, monkeypatch, tmp_path, request, *, planned=True):
        matte = MagicMock(return_value=(self._MATTE_TARGET,) if planned else None)
        monkeypatch.setattr(job_downloads_module, "matte_plan", matte)
        monkeypatch.setattr(job_downloads_module, "image_plan", lambda *_a, **_kw: (_TARGET,))
        monkeypatch.setattr(job_downloads_module, "seedvr2_plan", lambda *_a, **_kw: (_TARGET,))
        monkeypatch.setattr(web_runner_module, "get_seedvr2_upscaler", lambda: SimpleNamespace(weights=FP8_WEIGHTS))
        monkeypatch.setattr(job_downloads_module, "get_seedvr2_upscaler", lambda: SimpleNamespace(weights=FP8_WEIGHTS))
        monkeypatch.setattr(web_runner_module, "get_ziv_data_dir", lambda: tmp_path)
        monkeypatch.setattr(job_downloads_module, "get_ziv_data_dir", lambda: tmp_path)
        _fake_ensure(monkeypatch, run=_child_that_reports(1))
        stub_request_job(monkeypatch)
        monkeypatch.setattr(web_runner_module, "load_image_model", lambda *_a, **_kw: (MagicMock(), MagicMock()))
        monkeypatch.setattr(web_runner_module, "load_seedvr2", lambda _engine, _name, *, on_phase, **_kw: (on_phase("loading"), MagicMock())[1])
        monkeypatch.setattr(
            web_runner_module, "run_upscale", lambda *_a, progress_callback, **_kw: progress_callback({"type": "batch_completed", "mode": "image", "completed_iterations": 1, "total_iterations": 1})
        )
        runner = _runner()
        events = self._record_published(runner)
        try:
            job_id = runner.submit_upscale_job(request=request, workflow=MagicMock(), model_ref="/models/atlas", config={}, context={"output_dir": str(tmp_path)})
            wait_for_status(runner, job_id, "completed")
            return events, matte
        finally:
            runner.shutdown()

    def test_a_transparent_image_job_downloads_the_matte_models_after_the_model(self, monkeypatch):
        monkeypatch.setattr(job_downloads_module, "image_plan", lambda *_a, **_kw: (_TARGET,))
        monkeypatch.setattr(job_downloads_module, "matte_plan", lambda: (self._MATTE_TARGET,))
        _fake_ensure(monkeypatch, run=_child_that_reports(1))
        runner = _runner()
        events = self._record_published(runner)
        try:
            job_id = _submit_image(monkeypatch, runner, request=_image_request(model_name="atlas", transparent=True))
            wait_for_status(runner, job_id, "completed")
        finally:
            runner.shutdown()

        assert self._roles(events)[0] == ("model", "atlas")
        assert self._roles(events)[-1] == ("matte", "Background removal")
        matte_event = next(event for event in events if event.get("role") == "matte")
        assert (matte_event["mode"], matte_event["repo"]) == ("image", "owner/matte")

    def test_an_image_job_without_transparent_plans_no_matte_download(self, monkeypatch):
        matte = MagicMock(side_effect=AssertionError("no matte plan without transparent"))
        monkeypatch.setattr(job_downloads_module, "matte_plan", matte)
        monkeypatch.setattr(job_downloads_module, "image_plan", lambda *_a, **_kw: (_TARGET,))
        _fake_ensure(monkeypatch, run=_child_that_reports(1))
        runner = _runner()
        try:
            job_id = _submit_image(monkeypatch, runner)
            wait_for_status(runner, job_id, "completed")
            events = _history(runner, job_id)
        finally:
            runner.shutdown()

        assert {role for role, _ in self._roles(events)} == {"model"}

    def test_a_transparent_image_job_with_the_models_present_publishes_no_matte_event(self, monkeypatch):
        monkeypatch.setattr(job_downloads_module, "image_plan", lambda *_a, **_kw: None)
        monkeypatch.setattr(job_downloads_module, "matte_plan", lambda: (self._MATTE_TARGET,))
        _fake_ensure(monkeypatch, run=_child_that_reports(1), present=lambda _t: True)
        runner = _runner()
        try:
            job_id = _submit_image(monkeypatch, runner, request=_image_request(model_name="atlas", transparent=True))
            wait_for_status(runner, job_id, "completed")
            events = _history(runner, job_id)
        finally:
            runner.shutdown()

        assert self._roles(events) == []

    def test_a_transparent_image_job_goes_on_when_the_matte_plan_is_unavailable_offline(self, monkeypatch):
        monkeypatch.setattr(job_downloads_module, "image_plan", lambda *_a, **_kw: None)
        monkeypatch.setattr(job_downloads_module, "matte_plan", lambda: None)
        runner = _runner()
        try:
            job_id = _submit_image(monkeypatch, runner, request=_image_request(model_name="atlas", transparent=True))
            wait_for_status(runner, job_id, "completed")
        finally:
            runner.shutdown()

    @pytest.mark.parametrize("method", ["creative", "seedvr2"])
    def test_a_transparent_upscale_downloads_the_matte_models_after_the_model(self, monkeypatch, tmp_path, method):
        extra = {"upscale_method": "seedvr2", "upscale_model": "seedvr2-7b"} if method == "seedvr2" else {}
        request = ImageGenerationRequest(backend=None, model=None, prompt="p", model_family="zimage", model_name="atlas", upscale_factor=2, upscale_source="/out/a.png", transparent=True, **extra)
        events, _ = self._upscale(monkeypatch, tmp_path, request)

        roles = [role for role, _ in self._roles(events)]
        assert roles[0] == "model"
        assert roles[-1] == "matte"
        assert ("matte", "Background removal") in self._roles(events)

    @pytest.mark.parametrize("method", ["creative", "seedvr2"])
    def test_an_opaque_upscale_downloads_no_matte_models(self, monkeypatch, tmp_path, method):
        extra = {"upscale_method": "seedvr2", "upscale_model": "seedvr2-7b"} if method == "seedvr2" else {}
        request = ImageGenerationRequest(backend=None, model=None, prompt="p", model_family="zimage", model_name="atlas", upscale_factor=2, upscale_source="/out/a.png", **extra)
        events, matte = self._upscale(monkeypatch, tmp_path, request)

        assert {role for role, _ in self._roles(events)} == {"model"}
        matte.assert_not_called()

    def test_a_stop_during_the_matte_download_ends_the_job_with_download_stopped(self, monkeypatch):
        monkeypatch.setattr(job_downloads_module, "image_plan", lambda *_a, **_kw: None)
        monkeypatch.setattr(job_downloads_module, "matte_plan", lambda: (self._MATTE_TARGET,))
        monkeypatch.setattr(web_runner_module, "ensure_downloaded", lambda *_a, **_kw: STOPPED)
        run_batch = MagicMock(side_effect=AssertionError("no batch after a stopped download"))
        runner = _runner()
        try:
            job_id = _submit_image(monkeypatch, runner, request=_image_request(model_name="atlas", transparent=True), run_batch=run_batch)
            wait_for_status(runner, job_id, "cancelled")
            last = _history(runner, job_id)[-1]
        finally:
            runner.shutdown()

        assert last["type"] == "job_cancelled"
        assert last["download"] == "stopped"

    def test_a_transparent_image_job_hands_the_batch_a_reload_that_loads_the_same_model_again(self, monkeypatch):
        """The matte room frees the model before matting and reloads it afterwards; without ``reload_model`` that guard is silently off."""
        monkeypatch.setattr(job_downloads_module, "image_plan", lambda *_a, **_kw: None)
        monkeypatch.setattr(job_downloads_module, "matte_plan", lambda: None)
        first, reloaded = MagicMock(name="first model"), MagicMock(name="reloaded model")
        load = MagicMock(side_effect=[(MagicMock(name="backend"), first, MagicMock(name="info")), (MagicMock(name="backend"), reloaded, MagicMock(name="info"))])
        monkeypatch.setattr(web_runner_module, "_load_image_model_with_progress", load)
        seen: dict = {}

        def run_batch(backend, model, prompts_data, config, args, model_info, *, plan, progress_callback, skip_signal, **kwargs):
            seen.update(kwargs)
            progress_callback({"type": "batch_completed", "mode": "image", "completed_iterations": 1, "total_iterations": 1})

        request = _image_request(model_name="atlas", transparent=True, lora_paths=["owner/style"], lora_weights=[0.5])
        config = {"marker": "config"}
        stub_request_job(monkeypatch)
        monkeypatch.setattr(web_runner_module, "run_batch", run_batch)
        runner = _runner()
        try:
            job_id = runner.submit_image_request_job(request=request, prompts_data=_PROMPTS, config=config, args=_make_args(), model_ref="owner/atlas", quantize=8)
            wait_for_status(runner, job_id, "completed")
        finally:
            runner.shutdown()

        reload_model = seen.get("reload_model")
        assert callable(reload_model)
        assert load.call_count == 1
        assert reload_model() is reloaded
        assert load.call_count == 2
        first_call, reload_call = load.call_args_list
        assert reload_call == first_call
        assert reload_call.args[:3] == (request, "owner/atlas", 8)
        assert (reload_call.args[0].lora_paths, reload_call.args[0].lora_weights) == (["owner/style"], [0.5])
        assert reload_call.kwargs == {}


class TestHistoryReplacement:
    def test_a_new_progress_event_replaces_the_previous_one_in_event_id_order(self):
        runner = _runner()
        try:
            job_id = runner.submit_dummy_job(total_steps=1, delay_seconds=0.0)
            wait_for_status(runner, job_id, "completed")
            runner._publish_event(job_id, _downloading(10))
            runner._publish_event(job_id, {"type": "model_loading", "mode": "image", "model": "m"})
            runner._publish_event(job_id, _downloading(20))
            history = _history(runner, job_id)
        finally:
            runner.shutdown()

        kept = [event for event in history if event["type"] == DOWNLOADING_EVENT]
        assert [event["bytes_done"] for event in kept] == [20]
        ids = [event["event_id"] for event in history]
        assert ids == sorted(ids)
        assert history[-1]["event_id"] == kept[0]["event_id"]

    def test_replay_after_a_cursor_holds_only_the_latest_progress_event(self):
        runner = _runner()
        try:
            job_id = runner.submit_dummy_job(total_steps=1, delay_seconds=0.0)
            wait_for_status(runner, job_id, "completed")
            first = runner._get_job(job_id).next_event_id
            runner._publish_event(job_id, _downloading(10))
            runner._publish_event(job_id, _downloading(20))
            runner._publish_event(job_id, _downloading(30))

            async def replay() -> list[dict]:
                return [sse_payload(frame) async for frame in runner.stream_job_events(job_id, after_event_id=first)]

            replayed = asyncio.run(replay())
        finally:
            runner.shutdown()

        assert [(event["type"], event["bytes_done"]) for event in replayed] == [(DOWNLOADING_EVENT, 30)]

    def test_download_progress_does_not_clear_a_review_or_preview(self):
        runner = _runner()
        try:
            job_id = runner.submit_dummy_job(total_steps=1, delay_seconds=0.0)
            wait_for_status(runner, job_id, "completed")
            record = runner._get_job(job_id)
            record.review = {"iteration": 1, "attempt": 1}
            record.preview_jpeg = b"jpeg"
            runner._publish_event(job_id, _downloading(10))
            kept = (record.review, record.preview_jpeg)
        finally:
            runner.shutdown()

        assert kept == ({"iteration": 1, "attempt": 1}, b"jpeg")

    @pytest.mark.parametrize("mode", ["image", "video"])
    def test_the_hook_labels_its_events_with_the_mode_and_counts_every_planned_iteration_across_sets_and_runs(self, monkeypatch, mode):
        seen: list = []
        monkeypatch.setattr(job_downloads_module, "enhancer_plan", lambda repo, revision: (DownloadTarget(repo, revision),))
        monkeypatch.setattr(web_runner_module, "ensure_downloaded", lambda *_a, **_kw: STOPPED)
        runner = _runner()
        try:
            prompts_data = {"a": [("one", None), ("two", None)], "b": [("three", None)]}
            hook = runner._enhancer_download_hook(mode=mode, prompts_data=prompts_data, args=_make_args(runs=4), config={}, progress_callback=seen.append, control_signal=SkipSignal())
            result = hook("a/enhancer", "rev")
        finally:
            runner.shutdown()

        assert result is False
        assert seen == [{"type": "batch_cancelled", "mode": mode, "completed_iterations": 0, "total_iterations": 12, "download": "stopped"}]


class TestMacH3VideoJob:
    """A MiniMax H3 job on macOS plans the Mac downloads and loads with options the MLX backend accepts."""

    _REF = "MiniMaxAI/MiniMax-H3@42ed227ee7df40d41602854ae760620d6eb651fe"

    @pytest.fixture
    def run_job(self, monkeypatch):
        from zvisiongenerator.backends.mac import h3_video
        from zvisiongenerator.utils.config import load_config

        stub_request_job(monkeypatch)
        monkeypatch.setattr("sys.platform", "darwin")
        planned: list = []
        from zvisiongenerator.downloads.plans import video_plan as real_plan

        monkeypatch.setattr(job_downloads_module, "video_plan", lambda *a, **kw: (planned.append(real_plan(*a, **kw)), None)[1])
        backend = h3_video.H3MlxVideoBackend()
        loaded: list = []
        monkeypatch.setattr(h3_video, "resolve_mlx_files", lambda *_a, **_kw: SimpleNamespace(lora_file="turbo.safetensors"))
        monkeypatch.setattr(h3_video, "_turbo_rank", lambda _path: 4)
        monkeypatch.setattr(h3_video, "ensure_text_encoder_copy", lambda models_dir, name, *_a: (loaded.append(name), models_dir / name)[1])
        monkeypatch.setattr(web_runner_module, "get_video_backend", lambda _family: backend)
        monkeypatch.setattr(
            web_runner_module,
            "run_video_batch",
            lambda *, model, progress_callback, **_kw: (loaded.append(model), progress_callback({"type": "batch_completed", "mode": "video", "completed_iterations": 1, "total_iterations": 1}))[1],
        )

        def run(*, image_path=None, extend=False, upscale=None) -> tuple[list, list]:
            runner = _runner()
            try:
                request = VideoGenerationRequest(backend=None, model=None, prompt="prompt", model_family="h3", model_name="h3", image_path=image_path, upscale=upscale)
                args = _make_video_args(extend_source=object() if extend else None)
                job_id = runner.submit_video_request_job(request=request, prompts_data=_PROMPTS, config=load_config(), args=args, model_ref=self._REF)
                snapshot = wait_for_status(runner, job_id, "completed")
                assert snapshot["status"] == "completed", snapshot
            finally:
                runner.shutdown()
            return planned, loaded

        return run

    @pytest.mark.parametrize(("kwargs", "mode"), [({}, "t2v"), ({"image_path": "frame.png"}, "i2v"), ({"extend": True}, "extend")])
    def test_each_mode_loads_quietly_with_what_the_mlx_backend_needs(self, run_job, kwargs, mode):
        planned, loaded = run_job(**kwargs)

        assert [target.repo_id for target in planned[0]] == ["water1234/MiniMax-H3-MLX-Argus-Calibrated-INT8", "MiniMaxAI/MiniMax-H3", "lightx2v/Minimax-h3-Turbo"]
        assert loaded[0] == "h3"
        model = loaded[1]
        assert (model.mode, model.verbose, model.turbo_lora_alpha) == (mode, False, 0.0625 * 4)


class TestCutoutJob:
    """A Remove background job downloads only the matte models, then cuts the subject out."""

    @staticmethod
    def _batch_completed(*_a, progress_callback, **_kw) -> None:
        progress_callback({"type": "batch_completed", "mode": "image", "completed_iterations": 1, "total_iterations": 1})

    def test_the_matte_download_comes_before_the_cut_out(self, monkeypatch, tmp_path):
        monkeypatch.setattr(job_downloads_module, "matte_plan", lambda: (TestMatteDownloads._MATTE_TARGET,))
        _fake_ensure(monkeypatch, run=_child_that_reports(1))
        order: list[str] = []
        monkeypatch.setattr(web_runner_module, "run_cutout", lambda source, **kw: (order.append("run_cutout"), self._batch_completed(**kw))[1])
        runner = _runner()
        events = TestMatteDownloads._record_published(runner)
        publish = runner._publish_event
        runner._publish_event = lambda job_id, event: (order.append(event["type"]), publish(job_id, event))[1]
        try:
            job_id = runner.submit_cutout_job(source=tmp_path / "a.png", context={"output_dir": str(tmp_path)})
            wait_for_status(runner, job_id, "completed")
        finally:
            runner.shutdown()

        assert ("matte", "Background removal") in TestMatteDownloads._roles(events)
        assert order.index(DOWNLOADING_EVENT) < order.index("run_cutout")

    def test_the_source_and_the_job_s_signal_go_to_the_runner(self, monkeypatch, tmp_path):
        monkeypatch.setattr(job_downloads_module, "matte_plan", lambda: None)
        seen: dict = {}
        started, finish = threading.Event(), threading.Event()

        def run_cutout(source, *, progress_callback, skip_signal, **_kw):
            seen.update(source=source)
            started.set()
            finish.wait(2.0)
            seen["quit_pending"] = skip_signal.pending() == "quit"
            progress_callback({"type": "batch_cancelled", "mode": "image", "completed_iterations": 0, "total_iterations": 1})

        monkeypatch.setattr(web_runner_module, "run_cutout", run_cutout)
        runner = _runner()
        try:
            job_id = runner.submit_cutout_job(source=tmp_path / "a.png", context={"output_dir": str(tmp_path)})
            assert started.wait(2.0)
            runner.queue_job_control(job_id, "quit")
            finish.set()
            wait_for_status(runner, job_id, "cancelled")
        finally:
            finish.set()
            runner.shutdown()

        assert seen == {"source": tmp_path / "a.png", "quit_pending": True}

    def test_a_stop_during_the_download_cancels_the_job_without_a_cut_out(self, monkeypatch, tmp_path):
        monkeypatch.setattr(job_downloads_module, "matte_plan", lambda: (TestMatteDownloads._MATTE_TARGET,))
        monkeypatch.setattr(web_runner_module, "ensure_downloaded", lambda *_a, **_kw: STOPPED)
        monkeypatch.setattr(web_runner_module, "run_cutout", MagicMock(side_effect=AssertionError("no cut-out after a stopped download")))
        runner = _runner()
        try:
            job_id = runner.submit_cutout_job(source=tmp_path / "a.png", context={"output_dir": str(tmp_path)})
            wait_for_status(runner, job_id, "cancelled")
            last = _history(runner, job_id)[-1]
        finally:
            runner.shutdown()

        assert last["type"] == "job_cancelled"
        assert (last["total_iterations"], last["download"]) == (1, "stopped")

    def test_a_stop_already_pending_cancels_the_job_before_any_download_or_cut_out(self, monkeypatch, tmp_path):
        ensure = MagicMock(side_effect=AssertionError("no download after a stop"))
        monkeypatch.setattr(web_runner_module, "ensure_downloaded", ensure)
        monkeypatch.setattr(web_runner_module, "run_cutout", MagicMock(side_effect=AssertionError("no cut-out after a stop")))
        runner = _runner()
        signal = SkipSignal()
        signal.queue_action("quit")
        events: list[dict] = []
        try:
            runner._run_cutout_request(source=tmp_path / "a.png", progress_callback=events.append, control_signal=signal)
        finally:
            runner.shutdown()

        assert events == [{"type": "batch_cancelled", "mode": "image", "completed_iterations": 0, "total_iterations": 1}]

    def test_a_resident_prompt_enhancer_is_released_before_the_models_load(self, monkeypatch, tmp_path):
        monkeypatch.setattr(job_downloads_module, "matte_plan", lambda: None)
        order: list[str] = []
        monkeypatch.setattr(web_runner_module.prompt_enhancer_session, "release_resident_enhancer", lambda: order.append("release"))
        monkeypatch.setattr(web_runner_module, "run_cutout", lambda source, **_kw: order.append("run_cutout"))
        runner = _runner()
        try:
            runner._run_cutout_request(source=tmp_path / "a.png", progress_callback=lambda _e: None, control_signal=SkipSignal())
        finally:
            runner.shutdown()

        assert order == ["release", "run_cutout"]

    def test_the_job_is_exclusive_and_only_quits(self, monkeypatch, tmp_path):
        monkeypatch.setattr(job_downloads_module, "matte_plan", lambda: None)
        monkeypatch.setattr(web_runner_module, "run_cutout", lambda source, **kw: self._batch_completed(**kw))
        runner = _runner()
        try:
            job_id = runner.submit_cutout_job(source=tmp_path / "a.png", context={"output_dir": str(tmp_path)})
            snapshot = wait_for_status(runner, job_id, "completed")
        finally:
            runner.shutdown()

        assert snapshot["supported_controls"] == ["quit"]
