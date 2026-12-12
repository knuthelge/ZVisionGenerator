"""Tests for the review before upscaling of videos: LTX backend seam, stages, batch runner and CLI."""

from __future__ import annotations

import contextlib
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image

from tests._factories import _make_mock_video_backend, _make_plan, _make_video_args, make_extend_source, mp4_box, stub_mp4
from tests.video._helpers import make_ltx_info, make_video_request, patch_video_cli_for_preflight

from zvisiongenerator.backends.cuda.video.backend import DiffusersVideoBackend
from zvisiongenerator.backends.mac.video import LtxVideoBackend, _LtxModel
from zvisiongenerator.core.job_plan import EnhanceStatus, JobPlan
from zvisiongenerator.core.types import StageOutcome
from zvisiongenerator import video_runner
from zvisiongenerator.core.video_types import ExtendCut, ExtendSpec, VideoGenerationRequest, VideoWorkingArtifacts
from zvisiongenerator.utils.extend_data import append_extend_data, read_extend_data
from zvisiongenerator.utils.interactive import DecisionTexts, SkipSignal
from zvisiongenerator.utils.prompt_enhance import EnhanceSettings
from zvisiongenerator.video_review import NextPart, VideoCancelled, VideoDiscarded, VideoRetaken, VideoSkipped, discard_label, make_video_review, review_start
from zvisiongenerator.video_runner import run_video_batch
from zvisiongenerator.workflows import video_stages
from zvisiongenerator.workflows.video_stages import image_to_video_stage, text_to_video_stage

_FPS = 24.0
_STAGE1_RESULT = SimpleNamespace(video_tokens="video_tokens", audio_tokens="audio_tokens", latent_dims=(3, 7, 11))


# ---------------------------------------------------------------------------
# LTX MLX backend: the per-call wrapper over the pipeline's _stage1
# ---------------------------------------------------------------------------


class _FakeDistilledPipeline:
    """Stand-in for ``DistilledPipeline`` with the methods the review wrapper touches, recording their order."""

    def __init__(self, *, low_memory: bool, fail_in_stage2: bool = False):
        self.low_memory = low_memory
        self.fail_in_stage2 = fail_in_stage2
        self.dit: object | None = "dit"
        self._loaded = True
        self.upsampler: object | None = "upsampler"
        self.prompt_encoder = MagicMock()
        self.image_conditioner = MagicMock()
        self.vae_decoder: object | None = None
        self.audio_decoder: object | None = None
        self.vocoder: object | None = None
        self.stepwise = None
        self.video_patchifier = MagicMock()
        self.audio_patchifier = MagicMock()
        self.events: list[str] = []
        self.generate_calls = 0
        self.stage1_return = (_STAGE1_RESULT, 49, 480, 704)
        self.seen_by_stage2: tuple[object, bool, tuple] | None = None
        self.decoded_to: Path | None = None
        self.decoded_seed: int | None = None

    def _stage1(self, *args, **kwargs):
        self.events.append("stage1")
        return self.stage1_return

    def _load_decoders(self):
        self.events.append("load_decoders")
        self.vae_decoder, self.audio_decoder, self.vocoder = "vae", "audio", "vocoder"

    def _decode_and_save_video(self, video_latent, audio_latent, output_path, *, frame_rate, seed=0):
        self.events.append("decode")
        self.decoded_to = Path(output_path)
        self.decoded_seed = seed
        Path(output_path).write_bytes(b"mp4")
        if self.low_memory:
            self.dit = None
            self._loaded = False
        return output_path

    def generate_and_save(self, **kwargs):
        self.generate_calls += 1
        result = self._stage1("prompt")
        self.events.append("stage2")
        self.seen_by_stage2 = (self.dit, self._loaded, result)
        if self.fail_in_stage2:
            raise RuntimeError("stage 2 failed")
        return kwargs["output_path"]


@pytest.fixture
def ltx_memory(monkeypatch):
    """Replace the LTX modules the backend imports lazily; no pipeline code is ever loaded."""
    memory = MagicMock()
    for name in ("ltx_core_mlx", "ltx_core_mlx.utils", "ltx_pipelines_mlx"):
        monkeypatch.setitem(sys.modules, name, MagicMock())
    monkeypatch.setitem(sys.modules, "ltx_core_mlx.utils.memory", memory)
    monkeypatch.setitem(sys.modules, "ltx_pipelines_mlx.scheduler", SimpleNamespace(STAGE_2_SIGMAS=[0.9, 0.7, 0.4, 0.0]))
    # The backend calls ``DistilledPipeline.generate_and_save`` itself, whatever pipeline class the handle holds.
    monkeypatch.setitem(sys.modules, "ltx_pipelines_mlx.distilled", SimpleNamespace(DistilledPipeline=_FakeDistilledPipeline))
    monkeypatch.setitem(sys.modules, "ltx_pipelines_mlx.utils", MagicMock())
    # Every generation installs the BT.709 writer into the two modules that build the vendored ffmpeg command.
    monkeypatch.setitem(sys.modules, "ltx_core_mlx.model.video_vae.video_vae", MagicMock())
    monkeypatch.setitem(sys.modules, "ltx_pipelines_mlx.utils.blocks", MagicMock())
    monkeypatch.setitem(
        sys.modules,
        "ltx_pipelines_mlx.utils.args",
        SimpleNamespace(ImageConditioningInput=SimpleNamespace(at=lambda path, frame_idx, strength, crf=None: SimpleNamespace(path=path, frame_idx=frame_idx, strength=strength, crf=crf))),
    )
    return memory


def _generate(pipe, review, *, stage1_steps: int | None = 6, upscale: bool = True, image_path: str | None = None, output_path: str = "/out/o.mp4"):
    backend = LtxVideoBackend()
    kwargs = dict(
        model=_LtxModel(pipeline=pipe, frame_rate=_FPS, upscale=upscale, low_ram_streaming=False),
        prompt="p",
        width=704,
        height=480,
        num_frames=49,
        seed=7,
        steps=8,
        output_path=output_path,
        stage1_steps=stage1_steps,
    )
    if review is not None:
        kwargs["review"] = review
    return backend.text_to_video(**kwargs) if image_path is None else backend.image_to_video(image_path=image_path, **kwargs)


class TestLtxReviewWrapper:
    @pytest.mark.parametrize("with_image", [False, True])
    def test_review_runs_between_the_stages_and_generate_and_save_runs_once(self, ltx_memory, with_image, tmp_path):
        image_path = None
        if with_image:
            image_path = str(tmp_path / "start.png")
            Image.new("RGB", (8, 6)).save(image_path)
        pipe = _FakeDistilledPipeline(low_memory=True)
        reviewed: list[str] = []

        _generate(pipe, lambda path: (pipe.events.append("review"), reviewed.append(str(path))), image_path=image_path)

        assert pipe.generate_calls == 1
        assert pipe.events == ["stage1", "load_decoders", "decode", "review", "stage2"]
        assert len(reviewed) == 1

    def test_the_small_render_exists_during_the_review_outside_the_output_folder_and_is_gone_after(self, ltx_memory, tmp_path):
        pipe = _FakeDistilledPipeline(low_memory=False)
        seen: dict[str, object] = {}

        def _review(path: Path) -> None:
            seen["path"] = path
            seen["exists"] = path.is_file()
            seen["content"] = path.read_bytes()

        _generate(pipe, _review, output_path=str(tmp_path / "out" / "o.mp4"))

        path = seen["path"]
        assert seen["exists"] and seen["content"] == b"mp4"
        assert tmp_path not in path.parents
        assert not path.exists() and not path.parent.exists()

    def test_the_half_size_latents_are_decoded_with_the_clip_settings(self, ltx_memory):
        pipe = _FakeDistilledPipeline(low_memory=False)

        _generate(pipe, lambda path: None)

        pipe.video_patchifier.unpatchify.assert_called_once_with("video_tokens", (3, 7, 11))
        pipe.audio_patchifier.unpatchify.assert_called_once_with("audio_tokens")
        assert pipe.decoded_seed == 7

    def test_the_stage_one_result_reaches_stage_two_unchanged(self, ltx_memory):
        pipe = _FakeDistilledPipeline(low_memory=True)

        _generate(pipe, lambda path: None)

        assert pipe.seen_by_stage2 is not None
        assert pipe.seen_by_stage2[2] is pipe.stage1_return

    def test_the_dit_and_loaded_flag_survive_the_preview_decode(self, ltx_memory):
        """Under low_memory the decode empties the DiT slot; stage 2 and the review must still see it."""
        pipe = _FakeDistilledPipeline(low_memory=True)
        during_review: list[tuple] = []

        _generate(pipe, lambda path: during_review.append((pipe.dit, pipe._loaded)))

        assert during_review == [("dit", True)]
        assert pipe.seen_by_stage2[:2] == ("dit", True)

    def test_a_failing_preview_decode_releases_the_model_under_low_memory_and_removes_the_shadow(self, ltx_memory):
        pipe = _FakeDistilledPipeline(low_memory=True)
        pipe._decode_and_save_video = MagicMock(side_effect=lambda *a, **k: setattr(pipe, "dit", None) or (_ for _ in ()).throw(RuntimeError("decode failed")))

        with pytest.raises(RuntimeError, match="decode failed"):
            _generate(pipe, lambda path: None)

        assert (pipe.dit, pipe._loaded, pipe.upsampler) == (None, False, None)
        assert "_stage1" not in vars(pipe)

    def test_the_decoders_are_freed_before_the_review_under_low_memory(self, ltx_memory):
        pipe = _FakeDistilledPipeline(low_memory=True)
        during_review: list[tuple] = []

        _generate(pipe, lambda path: during_review.append((pipe.vae_decoder, pipe.audio_decoder, pipe.vocoder)))

        assert during_review == [(None, None, None)]
        ltx_memory.aggressive_cleanup.assert_called()

    def test_the_decoders_stay_loaded_without_low_memory(self, ltx_memory):
        pipe = _FakeDistilledPipeline(low_memory=False)

        _generate(pipe, lambda path: None)

        assert (pipe.vae_decoder, pipe.audio_decoder, pipe.vocoder) == ("vae", "audio", "vocoder")

    def test_stage1_is_restored_after_success(self, ltx_memory):
        pipe = _FakeDistilledPipeline(low_memory=True)

        _generate(pipe, lambda path: None)

        assert "_stage1" not in vars(pipe)

    def test_stage1_is_restored_when_the_review_raises(self, ltx_memory):
        pipe = _FakeDistilledPipeline(low_memory=True)
        seen: list[Path] = []

        def _review(path: Path) -> None:
            seen.append(path)
            raise KeyboardInterrupt

        with pytest.raises(KeyboardInterrupt):
            _generate(pipe, _review)

        assert "_stage1" not in vars(pipe)
        assert not seen[0].exists()
        assert pipe.generate_calls == 1

    def test_stage1_is_restored_when_stage_two_raises(self, ltx_memory):
        pipe = _FakeDistilledPipeline(low_memory=True, fail_in_stage2=True)

        with pytest.raises(RuntimeError, match="stage 2 failed"):
            _generate(pipe, lambda path: None)

        assert "_stage1" not in vars(pipe)

    def test_without_review_the_pipeline_is_left_alone(self, ltx_memory):
        pipe = _FakeDistilledPipeline(low_memory=True)

        _generate(pipe, None)

        assert pipe.events == ["stage1", "stage2"]

    def test_review_without_stage1_steps_is_refused_before_generating(self, ltx_memory):
        for upscale in (True, False):
            pipe = _FakeDistilledPipeline(low_memory=True)

            with pytest.raises(ValueError, match="review"):
                _generate(pipe, lambda path: None, stage1_steps=None, upscale=upscale)

            assert pipe.generate_calls == 0 and pipe.events == []


# ---------------------------------------------------------------------------
# Diffusers backend and platform support
# ---------------------------------------------------------------------------


class TestDiffusersReviewNeedsAnUpscale:
    @pytest.mark.parametrize("method", ["text_to_video", "image_to_video"])
    def test_review_without_stage1_steps_raises_before_any_work(self, method):
        model = MagicMock(upsample_pipeline=None)
        kwargs = dict(model=model, prompt="p", width=704, height=448, num_frames=49, seed=1, steps=8, output_path="/tmp/o.mp4", review=lambda path: None)
        if method == "image_to_video":
            kwargs["image_path"] = "/tmp/in.png"

        with pytest.raises(ValueError, match="review"):
            getattr(DiffusersVideoBackend(), method)(**kwargs)

        model.text_to_video.assert_not_called()
        model.image_to_video.assert_not_called()


# ---------------------------------------------------------------------------
# Stages: review is forwarded only with upscale, and its wait is not generation time
# ---------------------------------------------------------------------------


class _Clock:
    """A fake ``time.monotonic``."""

    def __init__(self):
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _request(**overrides) -> VideoGenerationRequest:
    return make_video_request(**{"prompt": "a sunset", "image_path": "/in/start.png", "output_dir": "/out", **overrides})


def _artifacts() -> VideoWorkingArtifacts:
    return VideoWorkingArtifacts(filename="clip.mp4", resolved_prompt="a sunset")


class TestStageReview:
    @pytest.mark.parametrize(("stage", "method"), [(text_to_video_stage, "text_to_video"), (image_to_video_stage, "image_to_video")])
    def test_review_is_forwarded_with_upscale(self, stage, method):
        review = MagicMock()
        request = _request(upscale=2, upscale_steps=6, review=review)
        getattr(request.backend, method).return_value = Path("/out/clip.mp4")

        stage(request, _artifacts())

        kwargs = getattr(request.backend, method).call_args.kwargs
        assert kwargs["stage1_steps"] == 6
        kwargs["review"](Path("/tmp/small.mp4"))
        review.assert_called_once_with(Path("/tmp/small.mp4"))

    @pytest.mark.parametrize(("stage", "method"), [(text_to_video_stage, "text_to_video"), (image_to_video_stage, "image_to_video")])
    def test_review_is_not_forwarded_without_upscale(self, stage, method):
        request = _request(review=MagicMock())
        getattr(request.backend, method).return_value = Path("/out/clip.mp4")

        stage(request, _artifacts())

        kwargs = getattr(request.backend, method).call_args.kwargs
        assert "review" not in kwargs and "stage1_steps" not in kwargs

    @pytest.mark.parametrize(("stage", "method"), [(text_to_video_stage, "text_to_video"), (image_to_video_stage, "image_to_video")])
    def test_no_review_key_when_none_is_set(self, stage, method):
        request = _request(upscale=2, upscale_steps=6)
        getattr(request.backend, method).return_value = Path("/out/clip.mp4")

        stage(request, _artifacts())

        assert "review" not in getattr(request.backend, method).call_args.kwargs

    @pytest.mark.parametrize(("stage", "method"), [(text_to_video_stage, "text_to_video"), (image_to_video_stage, "image_to_video")])
    def test_the_wait_is_not_generation_time(self, monkeypatch, stage, method):
        clock = _Clock()
        monkeypatch.setattr(video_stages.time, "monotonic", clock)
        request = _request(upscale=2, upscale_steps=6, review=lambda path: clock.advance(100.0))

        def _backend_call(**kwargs):
            clock.advance(3.0)
            kwargs["review"](Path("/tmp/small.mp4"))
            clock.advance(4.0)
            return Path("/out/clip.mp4")

        setattr(request.backend, method, _backend_call)
        artifacts = _artifacts()

        outcome = stage(request, artifacts)

        assert outcome is StageOutcome.success
        assert artifacts.generation_time == pytest.approx(7.0)
        assert artifacts.review_wait == pytest.approx(100.0)

    def test_the_wait_is_counted_when_the_review_raises(self, monkeypatch):
        clock = _Clock()
        monkeypatch.setattr(video_stages.time, "monotonic", clock)

        def _review(path: Path) -> None:
            clock.advance(30.0)
            raise KeyboardInterrupt

        request = _request(upscale=2, upscale_steps=6, review=_review, image_path=None)
        request.backend.text_to_video.side_effect = lambda **kwargs: kwargs["review"](Path("/tmp/small.mp4"))
        artifacts = _artifacts()

        with pytest.raises(KeyboardInterrupt):
            text_to_video_stage(request, artifacts)

        assert artifacts.review_wait == pytest.approx(30.0)


# ---------------------------------------------------------------------------
# run_video_batch
# ---------------------------------------------------------------------------


def _review_workflow(clock: _Clock | None = None, *, render_seconds: float = 5.0, wait_seconds: float = 100.0, after_seconds: float = 20.0):
    """Return a workflow that runs the real text-to-video stage against a backend which reviews its small render."""
    backend = MagicMock()

    def _text_to_video(**kwargs):
        if clock is not None:
            clock.advance(render_seconds)
        if "review" in kwargs:
            kwargs["review"](Path("/tmp/ziv-review-x/small-render.mp4"))
        if clock is not None:
            clock.advance(after_seconds)
        return Path(kwargs["output_path"])

    backend.text_to_video.side_effect = _text_to_video
    workflow = MagicMock()

    def _run(request, artifacts):
        artifacts.filename = "clip.mp4"
        return text_to_video_stage(request, artifacts)

    workflow.run.side_effect = _run
    return backend, workflow


def _run_batch(skip, *, prompts=1, review=True, callback=None, args=None, workflow=None, backend=None, scene=None, plan_transform=None):
    backend = backend or _make_mock_video_backend()
    if workflow is None:
        workflow = MagicMock()
        workflow.run.return_value = StageOutcome.success
    args = args or _make_video_args(upscale=2, upscale_steps=6, review=review, output="/out")
    prompt_data = {"set": [(f"prompt {i}", None) for i in range(prompts)]}
    config: dict = {"generation": {"seed_min": 4, "seed_max": 100}}
    plan = _make_plan(prompt_data, args, config=config, scene=scene)
    run_video_batch(
        backend,
        MagicMock(),
        make_ltx_info(),
        workflow,
        prompt_data,
        config,
        args,
        plan=plan if plan_transform is None else plan_transform(plan),
        progress_callback=callback,
        skip_signal=skip,
    )


def _enhanced_plan(plan):
    """Return *plan* with each iteration enhanced: a written scene and action."""
    return JobPlan(
        iterations=tuple(
            replace(it, enhance=EnhanceSettings(), enhance_status=EnhanceStatus.ENHANCED, enhanced_scene="A written scene.", enhanced_prompt="A written action.") for it in plan.iterations
        )
    )


def _decided(*decisions: str) -> SkipSignal:
    """Return a signal whose review answers *decisions* in order."""
    skip = SkipSignal()
    answers = iter(decisions)
    skip.wait_for_review = lambda: next(answers)  # type: ignore[method-assign]
    return skip


def _tiny_mp4(label: str) -> bytes:
    """Return the bytes of a minimal MP4 (a ``ftyp`` and a ``free`` box holding *label*), enough for the extend-data box to be appended and read."""
    return stub_mp4(mp4_box(b"free", label.encode()))


class _ClipWorkflow:
    """A fake workflow that writes a tiny real MP4 under the request's name (``clip.mp4`` without one) and records every request.

    Each take is labelled ``take <n>``; with *data* it also carries the extend-data box ``data <n>``. *after_write* may end the run as it likes.
    """

    def __init__(self, folder: Path, *, data: bool = False, seconds: float = 5.0, clock: _Clock | None = None, after_write=None):
        self.folder = folder
        self.data = data
        self.seconds = seconds
        self.clock = clock
        self.after_write = after_write
        self.requests: list[VideoGenerationRequest] = []

    def run(self, request, artifacts):
        self.requests.append(request)
        take = len(self.requests)
        name = request.filename or "clip.mp4"
        path = Path(request.output_dir if request.output_dir else self.folder) / name
        path.write_bytes(_tiny_mp4(f"take {take}"))
        if self.data:
            append_extend_data(path, f"data {take}".encode())
        if self.clock is not None:
            self.clock.advance(self.seconds)
        artifacts.filename = name
        artifacts.video_path = path
        artifacts.generation_time = self.seconds
        if self.after_write is not None:
            return self.after_write(request, artifacts)
        return StageOutcome.success


def _answering(*answers: tuple[str, str | None] | tuple[str, str | None, str | None]) -> tuple[SkipSignal, object]:
    """Return a signal and an event handler that decide the nth review as ``answers[n]`` says: the decision, the prompt and the scene that come with it."""
    skip = SkipSignal()
    pending = iter(answers)

    def _on_event(event):
        if event["type"] == "job_paused" and "review" in event:
            decision, prompt, *scene = next(pending)
            skip.set_review_decision(decision, prompt=prompt, scene=scene[0] if scene else None)

    return skip, _on_event


def _hidden_folders(folder: Path) -> list[Path]:
    return sorted(path for path in folder.iterdir() if path.name.startswith(".ziv-tmp-"))


def _visible_files(folder: Path) -> list[Path]:
    return sorted(path for path in folder.iterdir() if not path.name.startswith(".ziv-tmp-"))


class TestRunVideoBatchReview:
    def test_review_callable_is_built_only_with_review(self, tmp_path):
        for upscale, review, expect in ((2, True, True), (2, False, False), (None, True, True), (None, False, False)):
            workflow = _ClipWorkflow(tmp_path)
            args = _make_video_args(upscale=upscale, upscale_steps=6 if upscale else None, review=review, output=str(tmp_path))

            _run_batch(_decided("approve"), args=args, workflow=workflow)

            assert (workflow.requests[0].review is not None) is expect

    def test_review_without_a_signal_is_refused(self):
        with pytest.raises(ValueError, match="skip_signal"):
            _run_batch(None)

    def test_approve_pauses_resumes_and_finishes_with_success(self):
        events: list[dict] = []
        backend, workflow = _review_workflow()

        _run_batch(_decided("approve"), callback=events.append, backend=backend, workflow=workflow)

        types = [e["type"] for e in events]
        assert types.index("job_paused") < types.index("job_resumed") < types.index("generation_finished")
        paused = next(e for e in events if e["type"] == "job_paused")
        assert paused["review"] == {"iteration": 1, "attempt": 1, "prompt": "prompt 0", "scene": "", "start": 0.0, "discard_label": "Discard video"}
        assert paused["mode"] == "video"
        assert "preview" not in paused
        assert paused["review_path"] == str(Path("/tmp/ziv-review-x/small-render.mp4"))
        finished = next(e for e in events if e["type"] == "generation_finished")
        assert finished["status"] == "success"
        assert types[-1] == "batch_completed"

    def test_discard_is_skipped_not_failed_and_the_batch_completes(self):
        events: list[dict] = []
        backend, workflow = _review_workflow()

        _run_batch(_decided("discard", "approve"), prompts=2, callback=events.append, backend=backend, workflow=workflow)

        statuses = [e["status"] for e in events if e["type"] == "generation_finished"]
        assert statuses == ["skipped", "success"]
        skipped = next(e for e in events if e["type"] == "generation_finished" and e["status"] == "skipped")
        assert "output_path" not in skipped or skipped["output_path"] is None
        assert events[-1]["type"] == "batch_completed"
        assert events[-1]["completed_iterations"] == 2

    def test_a_retake_makes_the_video_again_and_finishes_once(self):
        events: list[dict] = []
        backend, workflow = _review_workflow()

        _run_batch(_decided("retake", "approve"), callback=events.append, backend=backend, workflow=workflow)

        assert [(e["review"]["iteration"], e["review"]["attempt"]) for e in events if e["type"] == "job_paused"] == [(1, 1), (1, 2)]
        assert [e["status"] for e in events if e["type"] == "generation_finished"] == ["success"]
        assert backend.text_to_video.call_count == 2
        assert events[-1]["type"] == "batch_completed"
        assert events[-1]["completed_iterations"] == events[-1]["total_iterations"] == 1

    def test_a_batch_where_everything_is_discarded_still_completes(self):
        events: list[dict] = []
        backend, workflow = _review_workflow()

        _run_batch(_decided("discard", "discard"), prompts=2, callback=events.append, backend=backend, workflow=workflow)

        assert [e["status"] for e in events if e["type"] == "generation_finished"] == ["skipped", "skipped"]
        assert events[-1]["type"] == "batch_completed"
        assert "batch_failed" not in [e["type"] for e in events]

    def test_quit_during_a_review_cancels_the_batch(self):
        events: list[dict] = []
        backend, workflow = _review_workflow()
        skip = _decided("quit")
        skip.queue_action("quit")

        _run_batch(skip, prompts=2, callback=events.append, backend=backend, workflow=workflow)

        types = [e["type"] for e in events]
        assert types[-1] == "batch_cancelled"
        assert "generation_finished" not in types

    def test_quit_chosen_while_waiting_cancels_the_batch_and_no_second_video_starts(self):
        events: list[dict] = []
        backend, workflow = _review_workflow()
        skip = SkipSignal()
        skip.wait_for_review = lambda: (skip.queue_action("quit"), "quit")[1]  # type: ignore[method-assign]

        _run_batch(skip, prompts=2, callback=events.append, backend=backend, workflow=workflow)

        types = [e["type"] for e in events]
        assert types.count("generation_started") == 1
        assert types[-1] == "batch_cancelled"
        assert "generation_finished" not in types

    def test_timing_excludes_the_wait_for_approved_and_discarded_videos(self, monkeypatch):
        clock = _Clock()
        monkeypatch.setattr(video_stages.time, "monotonic", clock)
        events: list[dict] = []
        backend, workflow = _review_workflow(clock)
        skip = SkipSignal()
        answers = iter(["discard", "approve"])

        def _wait() -> str:
            clock.advance(100.0)
            return next(answers)

        skip.wait_for_review = _wait  # type: ignore[method-assign]

        _run_batch(skip, prompts=2, callback=events.append, backend=backend, workflow=workflow)

        finished = [e for e in events if e["type"] == "generation_finished"]
        assert [e["status"] for e in finished] == ["skipped", "success"]
        assert finished[0]["generation_time"] == pytest.approx(5.0)
        assert finished[1]["generation_time"] == pytest.approx(25.0)
        second_started = [e for e in events if e["type"] == "generation_started"][1]
        assert second_started["avg_secs"] == pytest.approx(5.0)

    def test_the_path_is_printed_only_without_a_callback(self, capsys):
        path = str(Path("/tmp/ziv-review-x/small-render.mp4"))
        backend, workflow = _review_workflow()
        _run_batch(_decided("approve"), backend=backend, workflow=workflow)
        assert path in capsys.readouterr().out

        backend, workflow = _review_workflow()
        _run_batch(_decided("approve"), callback=lambda event: None, backend=backend, workflow=workflow)
        assert path not in capsys.readouterr().out

    @staticmethod
    def _reviewing_workflow(skip: SkipSignal, queue_in_review: list[str], upscaled: list[int]):
        """Return a workflow whose video renders its steps, then reviews, then "upscales" only when the review returns."""
        workflow = MagicMock()
        attempts = iter(range(1, 100))

        def _run(request, artifacts):
            attempt = next(attempts)
            request.step_callback({"current_step": 1, "total_steps": 2})
            if queue_in_review[attempt - 1]:
                skip.queue_action(queue_in_review[attempt - 1])
            request.review(Path("/tmp/ziv-review-x/small-render.mp4"))
            upscaled.append(attempt)
            return StageOutcome.success

        workflow.run.side_effect = _run
        return workflow

    def test_a_next_queued_before_the_review_declines_it_and_the_upscale_never_runs(self):
        events: list[dict] = []
        skip = SkipSignal()
        upscaled: list[int] = []
        workflow = self._reviewing_workflow(skip, ["skip", ""], upscaled)
        answers = iter(["approve"])
        wait = skip.wait_for_review
        skip.wait_for_review = lambda: wait() if skip.pending() == "skip" else next(answers)  # type: ignore[method-assign]

        _run_batch(skip, prompts=2, callback=events.append, workflow=workflow)

        assert upscaled == [2]
        assert [e["status"] for e in events if e["type"] == "generation_finished"] == ["skipped", "success"]
        assert events[-1]["type"] == "batch_completed"
        assert "batch_cancelled" not in [e["type"] for e in events]

    def test_a_repeat_queued_during_the_review_applies_after_a_discard(self):
        events: list[dict] = []
        skip = SkipSignal()
        upscaled: list[int] = []
        workflow = self._reviewing_workflow(skip, ["repeat", ""], upscaled)
        decisions = iter(["discard", "approve"])
        skip.wait_for_review = lambda: next(decisions)  # type: ignore[method-assign]

        _run_batch(skip, callback=events.append, workflow=workflow)

        types = [e["type"] for e in events]
        assert [e["status"] for e in events if e["type"] == "generation_finished"] == ["skipped", "success"]
        assert types.index("generation_finished") < types.index("generation_repeat")
        assert workflow.run.call_count == 2
        assert upscaled == [2]
        assert types[-1] == "batch_completed"

    def test_a_repeat_queued_during_the_review_is_dropped_after_a_next(self):
        events: list[dict] = []
        skip = SkipSignal()
        upscaled: list[int] = []
        workflow = self._reviewing_workflow(skip, ["repeat", ""], upscaled)
        skip.wait_for_review = lambda: (skip.queue_action("skip"), "skip")[1]  # type: ignore[method-assign]

        _run_batch(skip, callback=events.append, workflow=workflow)

        assert upscaled == []
        assert workflow.run.call_count == 1
        assert "generation_repeat" not in [e["type"] for e in events]

    def test_the_quit_key_still_cancels_between_videos_without_review(self):
        events: list[dict] = []
        skip = SkipSignal()
        skip.queue_action("quit")

        _run_batch(skip, review=False, callback=events.append, args=_make_video_args(review=False))

        assert events[-1]["type"] == "batch_cancelled"


# ---------------------------------------------------------------------------
# The review callable: wording, decisions and the terminal's new prompt
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("part", "extends", "label"),
    [
        (1, False, "Discard video"),
        (1, True, "Discard extension"),
        (2, False, "Keep only part 1"),
        (2, True, "Keep only part 1"),
        (3, False, "Keep only parts 1–2"),
        (12, True, "Keep only parts 1–11"),
    ],
)
def test_the_third_action_names_what_is_kept(part, extends, label):
    assert discard_label(part, extends) == label


class TestReviewStart:
    def test_a_new_clip_starts_at_zero(self):
        assert review_start(None, num_frames=97, upscale=False) == 0.0
        assert review_start(None, num_frames=97, upscale=True) == 0.0

    def test_without_an_upscale_the_new_footage_follows_the_source(self):
        extend = ExtendSpec(make_extend_source(frame_count=48, fps=24.0), 24)

        assert review_start(extend, num_frames=49, upscale=False) == 2.0

    def test_with_an_upscale_it_follows_the_frames_the_window_carries(self):
        extend = ExtendSpec(make_extend_source(frame_count=480, fps=24.0), 24)

        assert review_start(extend, num_frames=49, upscale=True) == pytest.approx(25 / 24, abs=1e-3)


def _review(skip, *, callback=None, upscale=False, prompt="walks away", scene="", start=2.5, label="Discard video", next_part=None):
    return make_video_review(
        skip,
        progress_callback=callback,
        ran_iterations=2,
        attempt=3,
        completed_iterations=1,
        total_iterations=4,
        prompt=prompt,
        scene=scene,
        start=start,
        discard_label=label,
        upscale=upscale,
        next_part=next_part,
    )


def _signal(decision: str, *, prompt: str | None = None, scene: str | None = None, answers: tuple[str, ...] = ("", "")) -> MagicMock:
    """Return a signal that decides *decision* with the texts of a web job (*prompt*, *scene*) and answers a terminal's questions with *answers*."""
    skip = MagicMock()
    skip.wait_for_review.return_value = decision
    skip.take_texts.return_value = DecisionTexts(prompt, scene)
    skip.read_lines.return_value = answers
    return skip


_STOPS = {"discard": VideoDiscarded, "skip": VideoSkipped, "quit": VideoCancelled}


class TestMakeVideoReview:
    def test_the_pause_carries_the_prompt_the_start_and_the_label_of_the_third_action(self):
        events: list[dict] = []

        _review(_signal("approve"), callback=events.append, label="Keep only part 1")(Path("/tmp/part-2.mp4"))

        paused = next(event for event in events if event["type"] == "job_paused")
        assert paused["review"] == {"iteration": 2, "attempt": 3, "prompt": "walks away", "scene": "", "start": 2.5, "discard_label": "Keep only part 1"}
        assert paused["review_path"] == str(Path("/tmp/part-2.mp4"))

    @pytest.mark.parametrize("decision", ["quit", "discard", "skip"])
    def test_every_decision_but_approve_and_retake_raises_its_control_exception(self, decision):
        with pytest.raises(_STOPS[decision]):
            _review(_signal(decision), callback=lambda event: None)(Path("clip.mp4"))

    def test_approve_returns(self):
        assert _review(_signal("approve"), callback=lambda event: None)(Path("clip.mp4")) is None

    @pytest.mark.parametrize("decision", ["approve", "discard", "skip", "quit"])
    def test_the_edit_of_a_web_job_is_read_only_for_a_retake(self, decision):
        skip = _signal(decision, prompt="late edit")
        stops = pytest.raises(_STOPS[decision]) if decision in _STOPS else contextlib.nullcontext()

        with stops:
            _review(skip, callback=lambda event: None)(Path("clip.mp4"))

        skip.take_texts.assert_not_called()

    def test_a_retake_of_a_web_job_hands_on_its_edit_stripped_and_never_asks_in_a_terminal(self):
        skip = _signal("retake", prompt="  a new prompt  ")

        with pytest.raises(VideoRetaken) as caught:
            _review(skip, callback=lambda event: None)(Path("clip.mp4"))

        assert caught.value.prompt == "a new prompt"
        skip.read_lines.assert_not_called()
        assert "asks_prompt" not in skip.begin_review.call_args.kwargs

    def test_a_plain_retake_of_a_web_job_keeps_the_text(self):
        with pytest.raises(VideoRetaken) as caught:
            _review(_signal("retake"), callback=lambda event: None)(Path("clip.mp4"))

        assert caught.value.prompt is None

    @pytest.mark.parametrize("scene", ["A beach.", ""])
    def test_the_pause_carries_the_scene_even_when_it_is_blank(self, scene):
        events: list[dict] = []

        _review(_signal("approve"), callback=events.append, scene=scene)(Path("clip.mp4"))

        assert next(event for event in events if event["type"] == "job_paused")["review"]["scene"] == scene

    @pytest.mark.parametrize(
        ("sent", "expected"),
        [("  A beach.  ", "A beach."), ("", ""), ("   ", ""), ("A", None), ("  A ", None), (None, None)],
        ids=["stripped", "blank", "spaces", "equal", "equal-stripped", "absent"],
    )
    def test_a_web_retake_hands_on_its_scene_stripped_and_unchanged_ones_as_none(self, sent, expected):
        with pytest.raises(VideoRetaken) as caught:
            _review(_signal("retake", scene=sent), callback=lambda event: None, scene="A")(Path("clip.mp4"))

        assert caught.value.scene == expected
        assert caught.value.prompt is None

    def test_a_web_retake_hands_on_a_prompt_and_a_scene_together(self):
        with pytest.raises(VideoRetaken) as caught:
            _review(_signal("retake", prompt=" She waves. ", scene=" B "), callback=lambda event: None, scene="A")(Path("clip.mp4"))

        assert (caught.value.prompt, caught.value.scene) == ("She waves.", "B")

    @pytest.mark.parametrize(
        ("sent", "expected"),
        [("  B  ", "B"), ("", ""), ("A", None), (None, None)],
        ids=["stripped", "blank", "equal", "absent"],
    )
    def test_a_web_approve_leaves_the_scene_for_the_next_part_in_the_holder(self, sent, expected):
        holder = NextPart("She walks.")

        _review(_signal("approve", scene=sent), callback=lambda event: None, scene="A", next_part=holder)(Path("part-1.mp4"))

        assert holder.edited_scene == expected
        assert holder.edited is None

    def test_a_web_approve_with_text_and_scene_leaves_both(self):
        holder = NextPart("She walks.")

        _review(_signal("approve", prompt=" She runs. ", scene="B"), callback=lambda event: None, scene="A", next_part=holder)(Path("part-1.mp4"))

        assert (holder.edited, holder.edited_scene) == ("She runs.", "B")

    def test_the_key_messages_are_handed_on_and_differ_with_the_third_action_and_the_upscale(self):
        def messages(**options) -> dict:
            skip = _signal("approve")
            _review(skip, callback=lambda event: None, **options)(Path("clip.mp4"))
            return skip.begin_review.call_args.kwargs

        plain, other_label, upscaled = messages(label="Keep only part 1"), messages(label="Keep only parts 1–2"), messages(upscale=True)
        assert all(isinstance(m[key], str) and m[key] for m in (plain, other_label, upscaled) for key in ("approved", "declined"))
        assert plain["declined"] != other_label["declined"]
        assert plain["approved"] == other_label["approved"] != upscaled["approved"]

    # -- the next part -----------------------------------------------------------

    def test_the_pause_offers_the_next_parts_text_only_when_there_is_a_next_part(self):
        with_next, without = [], []

        _review(_signal("approve"), callback=with_next.append, next_part=NextPart("She turns {left|right}."))(Path("part-1.mp4"))
        _review(_signal("approve"), callback=without.append)(Path("part-3.mp4"))

        assert next(e for e in with_next if e["type"] == "job_paused")["review"]["next_prompt"] == "She turns {left|right}."
        assert "next_prompt" not in next(e for e in without if e["type"] == "job_paused")["review"]

    def test_a_blank_next_text_is_still_offered(self):
        events: list[dict] = []

        _review(_signal("approve"), callback=events.append, next_part=NextPart(""))(Path("part-1.mp4"))

        assert next(e for e in events if e["type"] == "job_paused")["review"]["next_prompt"] == ""

    @pytest.mark.parametrize(("sent", "expected"), [("  She turns.  ", "She turns."), ("", ""), ("   ", ""), (None, None)])
    def test_a_web_approve_leaves_the_stripped_text_for_the_next_part(self, sent, expected):
        holder = NextPart("She walks.")

        _review(_signal("approve", prompt=sent), callback=lambda event: None, next_part=holder)(Path("part-1.mp4"))

        assert holder.edited == expected

    def test_a_web_approve_without_a_next_part_reads_nothing(self):
        skip = _signal("approve", prompt="late edit")

        _review(skip, callback=lambda event: None)(Path("clip.mp4"))

        skip.take_texts.assert_not_called()

    @pytest.mark.parametrize("decision", ["discard", "skip", "quit"])
    def test_a_decision_that_is_not_an_approve_leaves_the_next_part_alone(self, decision):
        holder = NextPart("She walks.")
        skip = _signal(decision, prompt="late edit")

        with pytest.raises(_STOPS[decision]):
            _review(skip, callback=lambda event: None, next_part=holder)(Path("part-1.mp4"))

        assert holder.edited is None
        skip.take_texts.assert_not_called()

    def test_a_retake_with_a_next_part_still_hands_on_its_own_prompt(self):
        holder = NextPart("She walks.")

        with pytest.raises(VideoRetaken) as caught:
            _review(_signal("retake", prompt="  She jumps. "), callback=lambda event: None, next_part=holder)(Path("part-2.mp4"))

        assert caught.value.prompt == "She jumps."
        assert holder.edited is None

    # -- the terminal ----------------------------------------------------------

    @pytest.mark.parametrize("next_part", [NextPart("She walks."), None], ids=["with-next-part", "without"])
    def test_a_terminal_review_lets_e_edit_the_next_part_only_when_there_is_one(self, capsys, next_part):
        skip = _signal("approve")

        _review(skip, next_part=next_part)(Path("clip.mp4"))

        assert skip.begin_review.call_args.kwargs.get("edits_next", False) is (next_part is not None)
        assert ("[e]" in capsys.readouterr().out) is (next_part is not None)

    def test_a_web_review_never_asks_for_the_e_key(self):
        skip = _signal("approve")

        _review(skip, callback=lambda event: None, next_part=NextPart("She walks."))(Path("clip.mp4"))

        assert skip.begin_review.call_args.kwargs.get("edits_next", False) is False

    @pytest.mark.parametrize(
        ("answers", "expected"),
        [
            (("", ""), (None, None)),
            (("   ", "  "), (None, None)),
            (("  New  ", ""), ("New", None)),
            (("", " B "), (None, "B")),
            (("New", "B"), ("New", "B")),
            (("", "A"), (None, None)),
            (("", " A "), (None, None)),
        ],
    )
    def test_a_terminal_e_shows_the_texts_and_reads_both_answers_in_one_hand_over(self, capsys, answers, expected):
        skip = _signal("approve_edit", answers=answers)
        holder = NextPart("She walks.")

        _review(skip, scene="A", next_part=holder)(Path("clip.mp4"))

        assert (holder.edited, holder.edited_scene) == expected
        skip.read_lines.assert_called_once()
        questions = skip.read_lines.call_args.args
        assert len(questions) == 2 and "scene" in questions[1].lower()
        shown = capsys.readouterr().out
        assert "She walks." in shown and "A" in shown
        skip.take_texts.assert_not_called()

    def test_a_terminal_e_reaches_read_lines_even_when_showing_the_text_fails(self, monkeypatch):
        # The e key has stopped the key listener and only read_lines starts it again, so it must run whatever happens before it.
        skip = _signal("approve_edit")
        real_print = print

        def _print(*args, **kwargs):
            if str(args[0]).startswith("Next part:"):
                raise UnicodeEncodeError("ascii", "é", 0, 1, "not encodable")
            real_print(*args, **kwargs)

        monkeypatch.setattr("builtins.print", _print)

        with pytest.raises(UnicodeEncodeError):
            _review(skip, next_part=NextPart("She walks."))(Path("clip.mp4"))

        skip.read_lines.assert_called_once()

    @pytest.mark.parametrize("upscale", [False, True])
    def test_a_terminal_review_prints_the_path_of_the_clip(self, capsys, upscale):
        path = Path("/tmp/clip.mp4")

        _review(_signal("approve"), upscale=upscale)(path)

        assert str(path) in capsys.readouterr().out

    def test_a_terminal_review_asks_the_key_listener_to_hand_the_terminal_over(self):
        skip = _signal("approve")

        _review(skip)(Path("clip.mp4"))

        assert skip.begin_review.call_args.kwargs["asks_prompt"] is True

    @pytest.mark.parametrize(
        ("answers", "expected"),
        [
            (("a new prompt", ""), ("a new prompt", None)),
            (("  spaced  ", "  "), ("spaced", None)),
            (("", ""), (None, None)),
            (("   ", ""), (None, None)),
            (("", " B "), (None, "B")),
            (("new", "B"), ("new", "B")),
            (("", "A"), (None, None)),
        ],
    )
    def test_a_terminal_retake_shows_the_texts_and_reads_both_answers_in_one_hand_over(self, capsys, answers, expected):
        skip = _signal("retake", answers=answers)

        with pytest.raises(VideoRetaken) as caught:
            _review(skip, prompt="She walks away.", scene="A")(Path("clip.mp4"))

        assert (caught.value.prompt, caught.value.scene) == expected
        skip.read_lines.assert_called_once()
        assert skip.read_lines.call_args.args[0] == "New prompt (Enter keeps it): "
        assert len(skip.read_lines.call_args.args) == 2
        shown = capsys.readouterr().out
        assert "She walks away." in shown and "A" in shown
        skip.take_texts.assert_not_called()

    def test_a_terminal_cannot_blank_the_scene_and_a_blank_one_is_shown_as_none(self, capsys):
        skip = _signal("retake", answers=("", ""))

        with pytest.raises(VideoRetaken) as caught:
            _review(skip, scene="")(Path("clip.mp4"))

        assert caught.value.scene is None
        assert "(none)" in capsys.readouterr().out

    @pytest.mark.parametrize(("next_part", "later"), [(NextPart("She walks."), True), (None, False)], ids=["with-later-parts", "last-part"])
    def test_the_scene_question_of_a_retake_names_the_later_parts_only_when_there_are_some(self, next_part, later):
        skip = _signal("retake")

        with pytest.raises(VideoRetaken):
            _review(skip, next_part=next_part)(Path("clip.mp4"))

        assert ("after it" in skip.read_lines.call_args.args[1]) is later

    @pytest.mark.parametrize("decision", ["approve", "discard", "skip", "quit"])
    def test_a_terminal_review_asks_nothing_unless_it_is_retaken(self, decision):
        skip = _signal(decision)
        stops = pytest.raises(_STOPS[decision]) if decision in _STOPS else contextlib.nullcontext()

        with stops:
            _review(skip)(Path("clip.mp4"))

        skip.read_lines.assert_not_called()

    def test_a_terminal_retake_reaches_read_lines_even_when_showing_the_prompt_fails(self, monkeypatch):
        # The r key has stopped the key listener and only read_lines starts it again, so it must run whatever happens before it.
        skip = _signal("retake")
        real_print = print

        def _print(*args, **kwargs):
            if str(args[0]).startswith("Prompt:"):
                raise UnicodeEncodeError("ascii", "é", 0, 1, "not encodable")
            real_print(*args, **kwargs)

        monkeypatch.setattr("builtins.print", _print)

        with pytest.raises(UnicodeEncodeError):
            _review(skip)(Path("clip.mp4"))

        skip.read_lines.assert_called_once()

    def test_a_terminal_retake_asks_the_real_signal_both_questions_at_once(self, monkeypatch):
        skip = SkipSignal()
        asked: list[tuple[str, ...]] = []
        monkeypatch.setattr(skip, "read_lines", lambda *questions: (asked.append(questions), ("", ""))[1])
        monkeypatch.setattr(skip, "wait_for_review", lambda: "retake")

        with pytest.raises(VideoRetaken):
            _review(skip)(Path("clip.mp4"))

        assert len(asked) == 1 and len(asked[0]) == 2 and asked[0][0] == "New prompt (Enter keeps it): "


# ---------------------------------------------------------------------------
# A review without an upscale: the runner calls it on the finished clip
# ---------------------------------------------------------------------------


class TestReviewWithoutUpscale:
    @staticmethod
    def _args(folder: Path, **overrides):
        return _make_video_args(review=True, output=str(folder), **overrides)

    def test_nothing_is_visible_before_approve_and_the_clip_is_saved_as_a_copy_after_it(self, tmp_path):
        events: list[dict] = []
        before: dict = {}
        skip, decide = _answering(("approve", None))

        def _on_event(event):
            if event["type"] == "job_paused":
                clip = Path(event["review_path"])
                before.update(visible=_visible_files(tmp_path), inside_hidden=clip.parent in _hidden_folders(tmp_path), exists=clip.exists())
            events.append(event)
            decide(event)

        _run_batch(skip, args=self._args(tmp_path), workflow=_ClipWorkflow(tmp_path), callback=_on_event)

        assert before == {"visible": [], "inside_hidden": True, "exists": True}
        (video,) = _visible_files(tmp_path)
        assert video.read_bytes() == _tiny_mp4("take 1") and video.suffix == ".mp4" and video.name != "clip.mp4"
        assert _hidden_folders(tmp_path) == []
        types = [e["type"] for e in events]
        assert types.count("job_paused") == 1 and types.index("job_paused") < types.index("job_resumed") < types.index("generation_finished")
        finished = next(e for e in events if e["type"] == "generation_finished")
        assert (finished["status"], finished["output_path"], finished["filename"]) == ("success", str(video), video.name)
        assert events[-1]["type"] == "batch_completed"

    def test_the_clip_is_made_in_a_hidden_folder_and_the_review_is_the_requests_own(self, tmp_path):
        skip, decide = _answering(("approve", None))
        workflow = _ClipWorkflow(tmp_path)

        _run_batch(skip, args=self._args(tmp_path), workflow=workflow, callback=decide)

        (request,) = workflow.requests
        assert request.review is not None and request.upscale is None
        assert Path(request.output_dir).parent == tmp_path and Path(request.output_dir).name.startswith(".ziv-tmp-chain-") and request.filename == "clip.mp4"

    @pytest.mark.parametrize("decision", ["discard", "skip", "quit"])
    def test_anything_but_approve_leaves_no_file_and_no_path(self, tmp_path, decision, capsys):
        events: list[dict] = []
        skip = _decided(decision)
        if decision != "discard":
            skip.queue_action(decision)

        _run_batch(skip, args=self._args(tmp_path), workflow=_ClipWorkflow(tmp_path), callback=events.append)

        assert list(tmp_path.iterdir()) == []
        finished = [e for e in events if e["type"] == "generation_finished"]
        if decision == "quit":
            assert finished == [] and events[-1]["type"] == "batch_cancelled"
        else:
            assert [(e["status"], e.get("output_path")) for e in finished] == [("skipped", None)]
        assert ".ziv-tmp-" not in capsys.readouterr().out

    def test_a_plain_retake_makes_the_clip_again_with_a_new_seed_and_the_same_text(self, tmp_path):
        events: list[dict] = []
        skip, decide = _answering(("retake", None), ("approve", None))
        workflow = _ClipWorkflow(tmp_path)

        with patch("zvisiongenerator.job_controls.random.randint", return_value=55):
            _run_batch(skip, args=self._args(tmp_path), workflow=workflow, callback=lambda e: (events.append(e), decide(e)))

        first, second = workflow.requests
        assert second.seed == 55 and first.seed != 55
        assert first.prompt == second.prompt == "prompt 0" and first.resolved_prompt == second.resolved_prompt
        assert first.output_dir != second.output_dir
        (video,) = _visible_files(tmp_path)
        assert video.read_bytes() == _tiny_mp4("take 2")
        assert _hidden_folders(tmp_path) == []
        assert [e["status"] for e in events if e["type"] == "generation_finished"] == ["success"]
        assert [e["review"]["prompt"] for e in events if e["type"] == "job_paused"] == ["prompt 0", "prompt 0"]

    def test_an_edited_retake_sends_the_new_text_as_the_prompt_alone(self, tmp_path):
        skip, decide = _answering(("retake", "She waves."), ("approve", None))
        events: list[dict] = []
        workflow = _ClipWorkflow(tmp_path)

        _run_batch(skip, args=self._args(tmp_path), workflow=workflow, callback=lambda e: (events.append(e), decide(e)))

        first, second = workflow.requests
        assert (second.prompt, second.resolved_prompt, second.enhanced_prompt, second.prompt_input) == ("She waves.", "She waves.", None, None)
        assert second.enhanced_scene is None and second.scene == first.scene
        assert [e["review"]["prompt"] for e in events if e["type"] == "job_paused"] == ["prompt 0", "She waves."]

    def test_an_edited_retake_tells_clients_to_drop_the_rewrite_of_the_first_take(self, tmp_path):
        skip, decide = _answering(("retake", "She waves."), ("approve", None))
        events: list[dict] = []

        _run_batch(skip, args=self._args(tmp_path), workflow=_ClipWorkflow(tmp_path), callback=lambda e: (events.append(e), decide(e)))

        first, second = [e for e in events if e["type"] == "generation_started"]
        assert "enhanced_prompt" not in first and first["prompt"] == "prompt 0"
        assert (second["prompt"], second["enhanced_prompt"]) == ("She waves.", "")

    def test_the_choices_of_an_edit_are_drawn_once_and_a_plain_retake_after_it_keeps_them(self, tmp_path):
        skip, decide = _answering(("retake", "She {waves|nods}."), ("retake", None), ("approve", None))
        workflow = _ClipWorkflow(tmp_path)

        with patch.object(video_runner, "expand_random_choices", side_effect=["She waves.", "She nods."]) as draw:
            _run_batch(skip, args=self._args(tmp_path), workflow=workflow, callback=decide)

        _, second, third = workflow.requests
        assert second.resolved_prompt == third.resolved_prompt == "She waves."
        assert second.prompt == third.prompt == "She {waves|nods}."
        assert draw.call_count == 1

    def test_a_repeat_after_an_edited_retake_goes_back_to_the_submitted_prompt(self, tmp_path):
        skip = SkipSignal()
        answers = iter([("retake", "She waves."), ("approve", None), ("approve", None)])

        def _on_event(event):
            if event["type"] == "job_paused" and "review" in event:
                decision, prompt = next(answers)
                if event["review"]["attempt"] == 2:
                    skip.queue_action("repeat")
                skip.set_review_decision(decision, prompt=prompt)

        workflow = _ClipWorkflow(tmp_path)

        _run_batch(skip, args=self._args(tmp_path), workflow=workflow, callback=_on_event)

        assert [request.prompt for request in workflow.requests] == ["prompt 0", "She waves.", "prompt 0"]
        assert len(_visible_files(tmp_path)) == 2

    def test_the_pause_of_a_single_clip_offers_the_scene_it_was_sent_with_the_rewrite_when_there_is_one(self, tmp_path):
        offered: dict[str, list[str]] = {}
        for label, options in {"none": {}, "typed": {"scene": "A street."}, "written": {"plan_transform": _enhanced_plan}}.items():
            events: list[dict] = []
            skip, decide = _answering(("approve", None))
            _run_batch(skip, args=self._args(tmp_path), workflow=_ClipWorkflow(tmp_path), callback=lambda e, decide=decide, events=events: (events.append(e), decide(e)), **options)
            offered[label] = [e["review"]["scene"] for e in events if e["type"] == "job_paused"]

        assert offered == {"none": [""], "typed": ["A street."], "written": ["A written scene."]}

    def test_a_scene_only_retake_sends_the_new_scene_and_keeps_the_action_and_its_rewrite(self, tmp_path):
        skip, decide = _answering(("retake", None, "  A beach.  "), ("approve", None))
        events: list[dict] = []
        workflow = _ClipWorkflow(tmp_path)

        _run_batch(skip, args=self._args(tmp_path), workflow=workflow, callback=lambda e: (events.append(e), decide(e)), plan_transform=_enhanced_plan)

        first, second = workflow.requests
        assert (second.resolved_scene, second.enhanced_scene, second.sent_scene, second.scene) == ("A beach.", None, "A beach.", "A beach.")
        assert (second.prompt, second.enhanced_prompt, second.resolved_prompt) == (first.prompt, first.enhanced_prompt, first.resolved_prompt)
        assert [(e["review"]["prompt"], e["review"]["scene"]) for e in events if e["type"] == "job_paused"] == [("A written action.", "A written scene."), ("A written action.", "A beach.")]

    def test_a_scene_only_retake_does_not_tell_clients_to_drop_the_prompt(self, tmp_path):
        skip, decide = _answering(("retake", None, "A beach."), ("approve", None))
        events: list[dict] = []

        _run_batch(skip, args=self._args(tmp_path), workflow=_ClipWorkflow(tmp_path), callback=lambda e: (events.append(e), decide(e)))

        _, second = [e for e in events if e["type"] == "generation_started"]
        assert second["prompt"] == "prompt 0" and "enhanced_prompt" not in second

    def test_a_retake_with_a_prompt_and_a_scene_changes_both(self, tmp_path):
        skip, decide = _answering(("retake", "She waves.", "A beach."), ("approve", None))
        events: list[dict] = []
        workflow = _ClipWorkflow(tmp_path)

        _run_batch(skip, args=self._args(tmp_path), workflow=workflow, callback=lambda e: (events.append(e), decide(e)), scene="A street.")

        _, second = workflow.requests
        assert (second.resolved_prompt, second.resolved_scene) == ("She waves.", "A beach.")
        _, started = [e for e in events if e["type"] == "generation_started"]
        assert (started["prompt"], started["enhanced_prompt"]) == ("She waves.", "")

    def test_a_blank_scene_is_sent_as_no_scene(self, tmp_path):
        skip, decide = _answering(("retake", None, ""), ("approve", None))
        workflow = _ClipWorkflow(tmp_path)

        _run_batch(skip, args=self._args(tmp_path), workflow=workflow, callback=decide, scene="A street.")

        _, second = workflow.requests
        assert (second.resolved_scene, second.sent_scene) == ("", "")

    def test_a_plain_retake_after_a_scene_edit_keeps_the_scene_and_its_draw_and_a_repeat_goes_back(self, tmp_path):
        skip = SkipSignal()
        answers = iter([("retake", "A {a|b} beach."), ("retake", None), ("approve", None), ("approve", None)])

        def _on_event(event):
            if event["type"] == "job_paused" and "review" in event:
                decision, scene = next(answers)
                if event["review"]["attempt"] == 3:
                    skip.queue_action("repeat")
                skip.set_review_decision(decision, scene=scene)

        workflow = _ClipWorkflow(tmp_path)

        with patch.object(video_runner, "expand_random_choices", side_effect=lambda text: text.replace("{a|b}", "a")) as draw:
            _run_batch(skip, args=self._args(tmp_path), workflow=workflow, callback=_on_event, scene="A street.")

        assert [request.sent_scene for request in workflow.requests] == ["A street.", "A a beach.", "A a beach.", "A street."]
        assert draw.call_count == 1

    def test_the_data_box_of_the_approved_take_is_the_one_the_saved_file_carries(self, tmp_path):
        skip, decide = _answering(("retake", None), ("approve", None))

        _run_batch(skip, args=self._args(tmp_path), workflow=_ClipWorkflow(tmp_path, data=True), callback=decide)

        (video,) = _visible_files(tmp_path)
        assert read_extend_data(video) == b"data 2"

    def test_a_save_folder_that_does_not_exist_yet_is_made(self, tmp_path):
        folder = tmp_path / "new" / "videos"
        skip, decide = _answering(("approve", None))

        _run_batch(skip, args=self._args(folder), workflow=_ClipWorkflow(folder), callback=decide)

        assert len(_visible_files(folder)) == 1 and _hidden_folders(folder) == []

    @pytest.mark.filterwarnings("ignore::UserWarning")
    @pytest.mark.parametrize("how", ["stage", "raise"])
    def test_a_stage_that_fails_after_the_write_names_no_hidden_path(self, tmp_path, capsys, how):
        events: list[dict] = []

        def _fail(request, artifacts):
            if how == "raise":
                raise RuntimeError("encode failed")
            artifacts.failure_message = "encode failed"
            return StageOutcome.failed

        _run_batch(_decided("approve"), args=self._args(tmp_path), workflow=_ClipWorkflow(tmp_path, after_write=_fail), callback=events.append)

        (finished,) = [e for e in events if e["type"] == "generation_finished"]
        assert finished["status"] == "failed" and finished.get("output_path") is None
        assert "job_paused" not in [e["type"] for e in events]
        assert list(tmp_path.iterdir()) == []
        assert ".ziv-tmp-" not in capsys.readouterr().out

    def test_the_waits_are_not_generation_time_and_leave_the_eta_alone(self, monkeypatch, tmp_path):
        clock = _Clock()
        monkeypatch.setattr(video_stages.time, "monotonic", clock)
        events: list[dict] = []
        skip = SkipSignal()
        answers = iter(["discard", "approve"])

        def _wait() -> str:
            clock.advance(100.0)
            return next(answers)

        skip.wait_for_review = _wait  # type: ignore[method-assign]

        _run_batch(skip, prompts=2, args=self._args(tmp_path), workflow=_ClipWorkflow(tmp_path, clock=clock), callback=events.append)

        finished = [e for e in events if e["type"] == "generation_finished"]
        assert [e["status"] for e in finished] == ["skipped", "success"]
        assert finished[0]["generation_time"] == pytest.approx(5.0)
        assert finished[1]["generation_time"] == pytest.approx(5.0)
        assert [e for e in events if e["type"] == "generation_started"][1]["avg_secs"] == pytest.approx(5.0)

    def test_a_job_without_review_runs_as_it_did(self, tmp_path):
        workflow = _ClipWorkflow(tmp_path)
        events: list[dict] = []

        _run_batch(SkipSignal(), args=_make_video_args(output=str(tmp_path)), workflow=workflow, callback=events.append)

        (request,) = workflow.requests
        assert request.review is None and request.filename is None and request.output_dir == str(tmp_path)
        assert [p.name for p in tmp_path.iterdir()] == ["clip.mp4"]
        assert "job_paused" not in [e["type"] for e in events]

    def test_with_an_upscale_the_runner_leaves_the_review_to_the_backend(self, tmp_path):
        workflow = _ClipWorkflow(tmp_path)

        _run_batch(SkipSignal(), args=self._args(tmp_path, upscale=2, upscale_steps=6), workflow=workflow)

        (request,) = workflow.requests
        assert request.review is not None and request.filename is None and request.output_dir == str(tmp_path)
        assert _hidden_folders(tmp_path) == []

    @pytest.mark.parametrize(
        ("extra", "frames", "start", "label"),
        [
            ({}, None, 0.0, "Discard video"),
            ({"extend_frames": 24}, 48, 2.0, "Discard extension"),
            ({"extend_frames": 24, "extend_cut": ExtendCut(keep_frames=48, seconds=1.96, original=Path("/videos/original.mp4"))}, 48, 2.0, "Discard extension"),
            ({"extend_frames": 24, "upscale": 2, "upscale_steps": 6, "num_frames": 49}, 48, 25 / 24, "Discard extension"),
        ],
        ids=["new", "extend", "extend-from-a-point", "extend-upscaled"],
    )
    def test_the_pause_names_where_the_new_footage_starts_and_what_the_third_action_does(self, tmp_path, extra, frames, start, label):
        events: list[dict] = []
        if frames is not None:
            extra = {**extra, "extend_source": make_extend_source(frame_count=frames, fps=24.0)}
        skip, decide = _answering(("approve", None))

        def _review_like_a_backend(request, artifacts):
            request.review(Path("/tmp/small.mp4"))
            return StageOutcome.success

        workflow = _ClipWorkflow(tmp_path, after_write=_review_like_a_backend if extra.get("upscale") else None)

        _run_batch(skip, args=self._args(tmp_path, **extra), workflow=workflow, callback=lambda e: (events.append(e), decide(e)))

        paused = next(e for e in events if e["type"] == "job_paused")["review"]
        assert (paused["start"], paused["discard_label"]) == (pytest.approx(start, abs=1e-3), label)

    def test_a_terminal_review_prints_the_path_of_the_clip_it_shows(self, tmp_path, capsys):
        workflow = _ClipWorkflow(tmp_path)

        _run_batch(_decided("approve"), args=self._args(tmp_path), workflow=workflow)

        (request,) = workflow.requests
        assert request.filename in capsys.readouterr().out


# ---------------------------------------------------------------------------
# ziv-video --review
# ---------------------------------------------------------------------------


class _FakeSkipSignal:
    """Records start and stop of the key listener."""

    instances: list[_FakeSkipSignal] = []

    def __init__(self):
        self.calls: list[str] = []
        _FakeSkipSignal.instances.append(self)

    def start(self) -> None:
        self.calls.append("start")

    def stop(self) -> None:
        self.calls.append("stop")


def _tty(monkeypatch, value: bool = True) -> None:
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: value))


class TestVideoCliReview:
    def test_review_flag_is_parsed(self):
        from zvisiongenerator.video_cli import _build_video_parser

        parser = _build_video_parser()

        assert parser.parse_args(["-m", "model", "--upscale", "2", "--review"]).review is True
        assert parser.parse_args(["-m", "model"]).review is False

    @pytest.mark.parametrize("argv", [["--review"], ["--review", "--upscale", "2"]])
    def test_review_without_a_terminal_errors_before_any_heavy_work(self, monkeypatch, argv):
        import zvisiongenerator.video_cli as video_cli

        _tty(monkeypatch, False)
        monkeypatch.setattr(video_cli, "ensure_ffmpeg", MagicMock(side_effect=AssertionError("ffmpeg checked")))

        with patch("sys.argv", ["ziv-video", "-m", "ltx-4", "--prompt", "a dog", *argv]):
            with pytest.raises(SystemExit, match="2"):
                video_cli.main()

    def _patched_main(self, monkeypatch, order, *, batch_error: Exception | None = None):
        video_cli, captured, _workflows = patch_video_cli_for_preflight(monkeypatch, order)
        _FakeSkipSignal.instances.clear()
        monkeypatch.setattr(video_cli, "SkipSignal", _FakeSkipSignal)
        monkeypatch.setattr(video_cli, "ensure_ffmpeg", lambda: order.append("ensure_ffmpeg"))
        real_preflight = video_cli.run_preflight

        def _run_preflight(*args, control=None, **kwargs):
            order.append("run_preflight")
            captured["preflight_control"] = control
            captured["listener_calls_at_preflight"] = list(control.calls) if control is not None else None
            return real_preflight(*args, control=control, **kwargs)

        monkeypatch.setattr(video_cli, "run_preflight", _run_preflight)

        def _run_video_batch(backend, model, model_info, workflow, prompts_data, config, args, *, plan, skip_signal=None):
            order.append("run_video_batch")
            captured["skip_signal"] = skip_signal
            captured["listener_calls_at_batch"] = list(skip_signal.calls) if skip_signal is not None else None
            if batch_error is not None:
                raise batch_error

        monkeypatch.setattr(video_cli, "run_video_batch", _run_video_batch)
        return video_cli, captured

    @staticmethod
    def _argv(tmp_path, *extra):
        return ["ziv-video", "-m", "ltx-4", "--prompt", "a dog", "--upscale", "2", "-o", str(tmp_path), *extra]

    def test_review_without_upscale_is_accepted(self, monkeypatch, tmp_path):
        order: list[str] = []
        _tty(monkeypatch)
        video_cli, captured = self._patched_main(monkeypatch, order)

        with patch("sys.argv", ["ziv-video", "-m", "ltx-4", "--prompt", "a dog", "-o", str(tmp_path), "--review"]):
            video_cli.main()

        assert "run_video_batch" in order
        assert captured["skip_signal"] is _FakeSkipSignal.instances[0]

    @pytest.mark.parametrize("extra", [[], ["--review"]])
    def test_the_listener_starts_after_ffmpeg_and_stops_after_the_batch(self, monkeypatch, tmp_path, extra):
        order: list[str] = []
        _tty(monkeypatch)
        video_cli, captured = self._patched_main(monkeypatch, order)

        with patch("sys.argv", self._argv(tmp_path, *extra)):
            video_cli.main()

        (listener,) = _FakeSkipSignal.instances
        assert captured["preflight_control"] is listener
        assert captured["skip_signal"] is listener
        assert captured["listener_calls_at_preflight"] == ["start"]
        assert captured["listener_calls_at_batch"] == ["start"]
        assert listener.calls == ["start", "stop"]
        assert order.index("ensure_ffmpeg") < order.index("run_preflight") < order.index("load_model") < order.index("run_video_batch")

    def test_the_terminal_is_restored_when_the_batch_is_interrupted(self, monkeypatch, tmp_path):
        order: list[str] = []
        _tty(monkeypatch)
        video_cli, _captured = self._patched_main(monkeypatch, order, batch_error=KeyboardInterrupt())

        with patch("sys.argv", self._argv(tmp_path, "--review")):
            with pytest.raises(KeyboardInterrupt):
                video_cli.main()

        assert _FakeSkipSignal.instances[0].calls == ["start", "stop"]
