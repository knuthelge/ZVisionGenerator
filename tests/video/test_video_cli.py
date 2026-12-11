"""Tests for the ziv-video command line: parsing, refusals before the model loads, defaults and memory checks."""

from __future__ import annotations

import contextlib
import warnings
from pathlib import Path
from unittest.mock import DEFAULT, MagicMock, patch

from huggingface_hub.utils import httpx
import pytest
from huggingface_hub.errors import GatedRepoError

from tests._memory_limits import MemoryLimits
from tests._factories import make_extend_source, metadata_copy, packaged_metadata_copy, use_model_metadata, video_config
from tests.video._helpers import make_ltx_info, patch_video_cli_for_preflight

from zvisiongenerator import video_cli
from argparse import Namespace
from zvisiongenerator.utils.video_parts import ExtendPart
from zvisiongenerator.utils.config import load_config
from zvisiongenerator.utils.memory_verdict import MemoryVerdict, MemoryWeights
from zvisiongenerator.utils.model_memory import GIB, MemoryBudget
from zvisiongenerator.utils.video_parts import is_new_chain
from zvisiongenerator.utils.weight_totals import ResolvedWeights
from zvisiongenerator.utils.video_model_detect import VideoModelInfo
from zvisiongenerator.video_cli import _build_video_parser

_LTX_SETTINGS = video_config()["video_model_presets"]["ltx"]


def _verdict(status: str = "fits", resource: str = "gpu", need_gb: float = 9.0, ram_gb: float | None = None) -> MemoryVerdict:
    """Return the verdict a mocked ``judge`` answers with."""
    return MemoryVerdict(round(need_gb * GIB), None if ram_gb is None else round(ram_gb * GIB), "streamed", status, resource)


_TOO_LARGE = _verdict("too_large", need_gb=40.2)


@pytest.fixture(autouse=True)
def _no_cut_made(monkeypatch):
    """Keep a run from cutting a clip with ffmpeg; ``tests/video/test_video_cut.py`` covers the cut, and a test here can set its own."""
    monkeypatch.setattr(video_cli, "applied_extend_cut", lambda _args: contextlib.nullcontext())


# ---------------------------------------------------------------------------
# _build_video_parser
# ---------------------------------------------------------------------------


class TestBuildVideoParser:
    """Verify argument parser configuration and default handling."""

    def test_minimal_valid_args(self):
        parser = _build_video_parser()
        args = parser.parse_args(["-m", "dgrauet/ltx-2.3-mlx-q4"])
        assert args.model == "dgrauet/ltx-2.3-mlx-q4"
        assert args.runs == 1
        assert args.output == "."


class TestVideoCliHubRefusals:
    """A Hub refusal ends ziv-video with a usage error that says what to do, not a traceback."""

    @staticmethod
    def _gated() -> GatedRepoError:
        return GatedRepoError("boom", response=httpx.Response(403, request=httpx.Request("GET", "https://huggingface.co/api/models/owner/model")))

    @pytest.mark.parametrize("stage", ["detect", "load"])
    def test_gated_model_exits_2_with_the_next_step(self, monkeypatch, tmp_path, capsys, stage):
        backend = MagicMock()
        options = {}
        if stage == "load":
            backend.load_model.side_effect = self._gated()
        else:

            def refuse(_model):
                raise self._gated()

            options["detect"] = refuse
        with pytest.raises(SystemExit, match="2"):
            _run_cli(monkeypatch, tmp_path, ["-m", "owner/model", "--prompt", "a dog"], backend=backend, **options)
        error = capsys.readouterr().err.strip().splitlines()[-1]
        assert "hf auth login" in error
        assert "https://huggingface.co" in error
        assert "Traceback" not in error

    def test_other_load_errors_keep_their_text(self, monkeypatch, tmp_path, capsys):
        backend = MagicMock()
        backend.load_model.side_effect = RuntimeError("out of memory")
        with pytest.raises(SystemExit, match="2"):
            _run_cli(monkeypatch, tmp_path, ["-m", "owner/model", "--prompt", "a dog"], backend=backend)
        assert "out of memory" in capsys.readouterr().err


class TestVideoCliExecution:
    """Verify executable CLI behavior beyond argument parsing."""

    def test_main_reports_unknown_model_guidance_with_the_ltx_aliases(self, monkeypatch, capsys):
        import zvisiongenerator.video_cli as video_cli

        monkeypatch.setattr(video_cli, "load_config", lambda: {})
        monkeypatch.setattr(video_cli, "resolve_model_path", lambda model, **_: model)
        monkeypatch.setattr(video_cli, "ensure_ffmpeg", lambda: None)
        monkeypatch.setattr(
            video_cli,
            "detect_video_model",
            lambda _model: VideoModelInfo(
                family="unknown",
                backend="unknown",
                supports_i2v=False,
                default_fps=24,
                frame_alignment=1,
                resolution_alignment=1,
            ),
        )
        monkeypatch.setattr(video_cli.sys, "platform", "win32")

        with patch("sys.argv", ["ziv-video", "-m", "unknown/repo", "--prompt", "a dog"]):
            with pytest.raises(SystemExit, match="2"):
                video_cli.main()

        assert "'ltx-4' or 'ltx-8'" in capsys.readouterr().err

    def test_main_rejects_remote_lora_before_backend_load(self, monkeypatch, capsys):
        import zvisiongenerator.video_cli as video_cli

        model_info = make_ltx_info()
        backend = MagicMock()

        monkeypatch.setattr(
            video_cli,
            "load_config",
            lambda: {
                "video_generation": {"default_ratio": "16:9", "default_size": "m"},
                "video_sizes": {"16:9": {"m": {"width": 704, "height": 448, "frames": 49}}},
                "video_model_presets": {"ltx": {**_LTX_SETTINGS, "upscale": {}}},
            },
        )
        monkeypatch.setattr(video_cli, "resolve_model_path", lambda model, **_: model)
        monkeypatch.setattr(video_cli, "ensure_ffmpeg", lambda: None)
        monkeypatch.setattr(video_cli, "detect_video_model", lambda _model: model_info)
        monkeypatch.setattr(
            video_cli,
            "resolve_video_defaults",
            lambda _family, _config, cli_overrides: {"steps": 8, "width": 704, "height": 448, "num_frames": 49, **cli_overrides},
        )
        monkeypatch.setattr(video_cli, "get_video_backend", lambda _family: backend)

        with patch("sys.argv", ["ziv-video", "-m", "ltx-4", "--prompt", "a dog", "--lora", "org/lora:0.8"]):
            with pytest.raises(SystemExit, match="2"):
                video_cli.main()

        err = capsys.readouterr().err
        assert "Remote HuggingFace LoRA references are not supported" in err
        assert "org/lora" in err
        backend.load_model.assert_not_called()

    def test_main_reports_platform_alias_mismatch_via_parser_error(self, monkeypatch, tmp_path):
        import zvisiongenerator.video_cli as video_cli

        monkeypatch.setattr(video_cli, "load_config", lambda: {"model_aliases": {"mac-only": {"darwin": "dgrauet/ltx-2.3-mlx-q4"}}})
        monkeypatch.setattr(video_cli.sys, "platform", "win32")

        with patch("sys.argv", ["ziv-video", "-m", "mac-only", "--prompt", "a dog"]):
            with pytest.raises(SystemExit, match="2"):
                video_cli.main()

    def test_main_loads_the_ltx25_alias_on_macos_from_the_pinned_mirror(self, monkeypatch, tmp_path):
        import zvisiongenerator.video_cli as video_cli
        from zvisiongenerator.utils.config import load_config

        monkeypatch.setenv("ZIV_DATA_DIR", str(tmp_path / "ziv"))
        monkeypatch.setattr(video_cli, "load_config", load_config)
        monkeypatch.setattr(video_cli, "ensure_ffmpeg", lambda: None)
        monkeypatch.setattr(video_cli.sys, "platform", "darwin")
        backend = MagicMock()
        backend.load_model.side_effect = RuntimeError("stop after the load request")
        monkeypatch.setattr(video_cli, "get_video_backend", lambda _family: backend)

        with patch("sys.argv", ["ziv-video", "-m", "ltx25-4", "--prompt", "a dog", "-o", str(tmp_path)]):
            with pytest.raises(SystemExit, match="2"):
                video_cli.main()

        backend.load_model.assert_called_once()
        call = backend.load_model.call_args
        assert "MarceloFSO/ltx-2.5-mlx-q4-fast@281bf05bd23207d6feef708fc2e270f84ba992b5" in (*call.args, *call.kwargs.values())

    @pytest.mark.parametrize("with_image", [False, True])
    def test_main_loads_h3_on_macos_with_options_the_mlx_backend_accepts(self, monkeypatch, tmp_path, with_image):
        import zvisiongenerator.video_cli as video_cli
        from zvisiongenerator.backends.mac import h3_video
        from zvisiongenerator.utils.config import load_config
        from zvisiongenerator.utils.model_memory import MemoryBudget

        monkeypatch.setenv("ZIV_DATA_DIR", str(tmp_path / "ziv"))
        monkeypatch.setattr(video_cli, "load_config", load_config)
        monkeypatch.setattr(video_cli, "ensure_ffmpeg", lambda: None)
        monkeypatch.setattr(video_cli.sys, "platform", "darwin")
        monkeypatch.setattr(video_cli, "accelerator_memory_budget_or_none", lambda: MemoryBudget(24 * 1024**3, unified_bytes=32 * 1024**3))
        monkeypatch.setattr(h3_video, "resolve_mlx_files", lambda *_a, **_kw: MagicMock(lora_file="turbo.safetensors"))
        monkeypatch.setattr(h3_video, "_turbo_rank", lambda _path: 4)
        monkeypatch.setattr(h3_video, "ensure_text_encoder_copy", lambda models_dir, name, *_a: models_dir / name)
        loaded = []
        monkeypatch.setattr(video_cli, "get_video_backend", lambda _family: h3_video.H3MlxVideoBackend())
        monkeypatch.setattr(video_cli, "build_video_workflow", lambda _args, **_kwargs: object())
        monkeypatch.setattr(video_cli, "run_video_batch", lambda *, model, **_kw: loaded.append(model))
        argv = ["ziv-video", "-m", "h3", "--prompt", "a dog", "-o", str(tmp_path)]
        if with_image:
            image = tmp_path / "first.png"
            image.write_bytes(b"x")
            argv += ["--image", str(image)]

        with patch("sys.argv", argv):
            video_cli.main()

        (model,) = loaded
        assert (model.mode, model.verbose) == ("i2v" if with_image else "t2v", True)
        assert model.turbo_lora_alpha == 0.0625 * 4

    @staticmethod
    def _run_main_for_load_kwargs(monkeypatch, tmp_path, *, extra_argv):
        """Run ``main`` with a stubbed backend and return that backend's mock."""
        import zvisiongenerator.video_cli as video_cli

        model_info = make_ltx_info()
        backend = MagicMock()
        backend.load_model.return_value = (MagicMock(), model_info)

        monkeypatch.setattr(
            video_cli,
            "load_config",
            lambda: {
                "video_generation": {"default_ratio": "16:9", "default_size": "m"},
                "video_sizes": {"16:9": {"m": {"width": 704, "height": 448, "frames": 49}}},
                **video_config(),
            },
        )
        monkeypatch.setattr(video_cli, "resolve_model_path", lambda model, **_: model)
        monkeypatch.setattr(video_cli, "ensure_ffmpeg", lambda: None)
        monkeypatch.setattr(video_cli, "detect_video_model", lambda _model: model_info)
        monkeypatch.setattr(
            video_cli,
            "resolve_video_defaults",
            lambda _family, _config, cli_overrides: {"steps": 8, "width": 704, "height": 448, "num_frames": 49, **cli_overrides},
        )
        monkeypatch.setattr(video_cli, "get_video_backend", lambda _family: backend)
        monkeypatch.setattr(video_cli, "build_video_workflow", lambda _args, **_kwargs: object())
        monkeypatch.setattr(video_cli, "run_video_batch", lambda *_a, **_k: None)

        argv = ["ziv-video", "-m", "ltx-4", "--prompt", "a dog", "-o", str(tmp_path), *extra_argv]
        with patch("sys.argv", argv):
            video_cli.main()
        return backend

    def test_main_passes_the_declared_latent_upsampler_source_when_upscaling(self, monkeypatch, tmp_path):
        monkeypatch.setattr("sys.platform", "linux")

        backend = self._run_main_for_load_kwargs(monkeypatch, tmp_path, extra_argv=["--upscale", "2"])

        kwargs = backend.load_model.call_args.kwargs
        assert kwargs["upscale"] is True
        assert kwargs["latent_upsampler"] == ("Lightricks/LTX-2.3@c1521179de480464f366a98a9d9b2acc4cc097b9", "ltx-2.3-spatial-upscaler-x2-1.1.safetensors")

    def test_main_omits_latent_upsampler_without_upscale(self, monkeypatch, tmp_path):
        backend = self._run_main_for_load_kwargs(monkeypatch, tmp_path, extra_argv=[])

        assert "latent_upsampler" not in backend.load_model.call_args.kwargs


class TestVideoCliPreflight:
    """ziv-video runs preflight (rewrites, enhancer unload, memory release) before loading the video model."""

    def _patch(self, monkeypatch, order: list[str], *, load_error=None):
        return patch_video_cli_for_preflight(monkeypatch, order, load_error=load_error)

    def test_preflight_before_model_load(self, monkeypatch, tmp_path):
        order: list[str] = []
        video_cli, captured, workflows = self._patch(monkeypatch, order)
        with patch("sys.argv", ["ziv-video", "-m", "ltx-4", "--prompt", "a dog runs", "--enhance", "-o", str(tmp_path)]):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                video_cli.main()
        assert order == ["close", "release_memory", "load_model", "run_video_batch"]
        assert captured["plan"].has_rewrites and workflows == [True]

    def test_scene_reaches_the_rewrite(self, monkeypatch, tmp_path):
        """The reply has no markers, so the scene is not rewritten: the plan carries no enhanced scene (it once echoed the scene)."""
        order: list[str] = []
        video_cli, captured, _workflows = self._patch(monkeypatch, order)
        with patch("sys.argv", ["ziv-video", "-m", "ltx-4", "--scene", "A sunlit beach.", "--prompt", "a dog runs", "--enhance", "-o", str(tmp_path)]):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                video_cli.main()
        (iteration,) = captured["plan"].iterations
        assert iteration.enhanced_prompt == "A dog sprints across a sunlit beach, camera tracking low."
        assert iteration.enhanced_scene is None and iteration.scene == "A sunlit beach."

    def test_enhancer_load_error_exits_before_model_load(self, monkeypatch, tmp_path):
        order: list[str] = []
        video_cli, _captured, _workflows = self._patch(monkeypatch, order, load_error=RuntimeError("Could not load prompt enhancer model a/b"))
        with patch("sys.argv", ["ziv-video", "-m", "ltx-4", "--prompt", "a dog runs", "--enhance", "-o", str(tmp_path)]):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                with pytest.raises(SystemExit, match="2"):
                    video_cli.main()
        assert order == []


def _cli_source(**overrides):
    return make_extend_source(**{"path": Path("clip.mp4"), "height": 288, "frame_count": 120, "scene": "A rainy street.", "prompt": "She waves.", **overrides})


def _run_cli(
    monkeypatch,
    tmp_path,
    argv,
    *,
    backend,
    source=None,
    load_error=None,
    config=None,
    local_models=("org/recorded-model", "ltx-8"),
    extend_supported=True,
    verdict=None,
    weights=True,
    memory=None,
    by_low_memory=None,
    budget=None,
    resolve=None,
    detect=None,
    default_frames=49,
    run_error=None,
    run_result=None,
    chain_judge=None,
):
    """Run ``main()`` with heavy steps patched out; return what the batch received plus the backend and memory-check mocks.

    *chain_judge* answers the engine for a job's parts too (the first-part search of an Auto chain plan and the flag the warning names) and Auto chain's own judgement of the job; without it they judge for real.

    *by_low_memory* maps a Low memory setting to the verdict the engine gives the clip with it, for the row of the other setting; a setting it lacks cannot be judged.
    """
    import zvisiongenerator.video_cli as video_cli

    model_info = make_ltx_info()
    backend.load_model.return_value = (MagicMock(), model_info)
    memory = memory or MagicMock(return_value=verdict or _verdict())
    resolve_weights = MagicMock(return_value=ResolvedWeights(MemoryWeights(), family="ltx") if weights else None)
    monkeypatch.chdir(tmp_path)
    app_config = {"ui": {"default_models": {"video": "ltx-8"}}, **video_config()} if config is None else config
    monkeypatch.setattr(video_cli, "load_config", lambda: app_config)
    monkeypatch.setattr(video_cli, "resolve_model_path", resolve or (lambda model, **_: model))
    if local_models is not None:
        monkeypatch.setattr(video_cli, "video_model_downloaded", lambda ref, **_: ref in local_models)
    monkeypatch.setattr(video_cli, "ensure_ffmpeg", lambda: None)
    monkeypatch.setattr(video_cli, "print_licence_notice", lambda *_args: None)  # its own tests cover it; its plan reads the platform's real download layout
    monkeypatch.setattr(video_cli, "supports_video_extend", lambda: extend_supported)
    monkeypatch.setattr(video_cli, "supports_video_audio", lambda: True)
    monkeypatch.setattr(video_cli, "detect_video_model", detect or (lambda _model: model_info))
    monkeypatch.setattr(video_cli, "resolve_video_defaults", lambda _family, _config, cli_overrides: {"steps": 8, "width": 704, "height": 448, "num_frames": default_frames})
    monkeypatch.setattr(video_cli, "get_video_backend", lambda _family: backend)
    monkeypatch.setattr(video_cli, "accelerator_memory_budget_or_none", lambda: budget or MemoryBudget(16 * GIB))
    monkeypatch.setattr(video_cli, "judge", memory)
    if chain_judge is not None:
        monkeypatch.setattr("zvisiongenerator.utils.auto_chain.judge", chain_judge)
        monkeypatch.setattr("zvisiongenerator.utils.video_memory_job.judge", chain_judge)

    def _judge_row(job, *_):
        if job.low_memory not in (by_low_memory or {}):
            raise ValueError("no weights")
        return by_low_memory[job.low_memory]

    monkeypatch.setattr("zvisiongenerator.utils.memory_rows.judge", _judge_row)
    monkeypatch.setattr("zvisiongenerator.utils.video_memory_job.resolve_ltx_weights", resolve_weights)
    monkeypatch.setattr(video_cli, "build_video_workflow", lambda _args, **_kwargs: object())
    loaded: list[str] = []

    def _load_source(path):
        loaded.append(path)
        if load_error is not None:
            raise load_error
        return source or _cli_source()

    monkeypatch.setattr(video_cli, "load_extend_source", _load_source)
    captured: dict = {"backend": backend, "memory": memory, "resolve_weights": resolve_weights, "loaded": loaded}

    def _fake_run_video_batch(backend, model, model_info, workflow, prompts_data, config, args, *, plan, skip_signal=None):
        captured.update(prompts_data=prompts_data, args=args, plan=plan)
        if run_error is not None:
            raise run_error
        return run_result

    monkeypatch.setattr(video_cli, "run_video_batch", _fake_run_video_batch)
    with patch("sys.argv", ["ziv-video", "-o", str(tmp_path / "out"), *argv]):
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            try:
                video_cli.main()
            finally:
                captured["warnings"] = [str(item.message) for item in seen]
                captured["memory_warnings"] = [message for message in captured["warnings"] if message.startswith("Memory for")]
    return captured


_H3_CONFIG = {**load_config(), "ui": {"default_models": {"video": "ltx-8"}}}


def _h3_repo(model: str, **_) -> str:
    """Resolve the alias ``h3`` to a repo reference, as the real resolver does; other names stay as they are."""
    return "org/h3" if model == "h3" else model


class TestVideoCliScene:
    """``--scene`` reaches the plan; scene-only runs are valid; a run with no scene and no prompt is refused."""

    def _main(self, monkeypatch, tmp_path, argv):
        return _run_cli(monkeypatch, tmp_path, ["-m", "ltx-4", *argv], backend=MagicMock())

    def test_the_picked_model_name_is_kept_beside_the_resolved_model(self, monkeypatch, tmp_path):
        def _resolve(model, **_):
            return f"org/repo-for-{model}"

        captured = _run_cli(monkeypatch, tmp_path, ["-m", "ltx-4", "--prompt", "a dog"], backend=MagicMock(), resolve=_resolve)
        assert (captured["args"].model_name, captured["args"].model) == ("ltx-4", "org/repo-for-ltx-4")

    def test_scene_alone_is_a_scene_only_run(self, monkeypatch, tmp_path):
        captured = self._main(monkeypatch, tmp_path, ["--scene", "A castle at dusk."])
        assert captured["prompts_data"] == {"prompt": [("", None)]}
        (iteration,) = captured["plan"].iterations
        assert iteration.scene == "A castle at dusk." and iteration.resolved_scene == "A castle at dusk." and iteration.resolved_prompt == ""
        assert captured["args"].scene == "A castle at dusk."
        assert captured["args"].scene_input is None and captured["args"].prompt_input is None

    def test_scene_with_prompt_reaches_the_plan(self, monkeypatch, tmp_path):
        captured = self._main(monkeypatch, tmp_path, ["--scene", "  A castle.  ", "--prompt", "a knight rides in"])
        assert captured["prompts_data"] == {"prompt": [("a knight rides in", None)]}
        (iteration,) = captured["plan"].iterations
        assert (iteration.scene, iteration.resolved_prompt) == ("A castle.", "a knight rides in")

    def test_scene_with_an_empty_prompt_is_allowed(self, monkeypatch, tmp_path):
        captured = self._main(monkeypatch, tmp_path, ["--scene", "A castle.", "--prompt", ""])
        assert captured["prompts_data"] == {"prompt": [("", None)]}
        assert captured["plan"].iterations[0].scene == "A castle."

    def test_empty_prompt_without_a_scene_is_refused(self, monkeypatch, tmp_path, capsys):
        with pytest.raises(SystemExit, match="2"):
            self._main(monkeypatch, tmp_path, ["--prompt", "  "])
        assert "--prompt" in capsys.readouterr().err

    def test_blank_scene_and_empty_prompt_is_refused(self, monkeypatch, tmp_path, capsys):
        with pytest.raises(SystemExit, match="2"):
            self._main(monkeypatch, tmp_path, ["--scene", "  ", "--prompt", ""])
        assert "--prompt" in capsys.readouterr().err

    def test_blank_scene_alone_falls_back_to_the_default_prompts_file(self, monkeypatch, tmp_path, capsys):
        with pytest.raises(SystemExit, match="2"):
            self._main(monkeypatch, tmp_path, ["--scene", ""])
        assert "Prompts file not found: prompts.yaml" in capsys.readouterr().err

    def test_prompt_alone_is_unchanged(self, monkeypatch, tmp_path):
        captured = self._main(monkeypatch, tmp_path, ["--prompt", "a dog"])
        assert captured["prompts_data"] == {"prompt": [("a dog", None)]}
        assert captured["args"].scene is None and captured["plan"].iterations[0].scene is None

    def test_no_prompt_source_still_reads_the_default_prompts_file(self, monkeypatch, tmp_path):
        (tmp_path / "prompts.yaml").write_text("s:\n  - prompt: from the default file\n")
        captured = self._main(monkeypatch, tmp_path, [])
        assert captured["prompts_data"] == {"s": [("from the default file", None)]}

    def test_prompts_file_entry_scene_beats_the_job_scene(self, monkeypatch, tmp_path):
        prompts = tmp_path / "mine.yaml"
        prompts.write_text("s:\n  - prompt: one\n    scene: Entry scene.\n  - prompt: two\n")
        captured = self._main(monkeypatch, tmp_path, ["-p", str(prompts), "--scene", "Job scene."])
        assert [it.scene for it in captured["plan"].iterations] == ["Entry scene.", "Job scene."]

    def test_prompts_file_without_scenes_is_unchanged(self, monkeypatch, tmp_path):
        prompts = tmp_path / "mine.yaml"
        prompts.write_text("s:\n  - prompt: one\n")
        captured = self._main(monkeypatch, tmp_path, ["-p", str(prompts)])
        assert captured["plan"].iterations[0].scene is None

    def test_prompt_overrides_a_prompts_file_and_scene_still_applies(self, monkeypatch, tmp_path):
        prompts = tmp_path / "mine.yaml"
        prompts.write_text("s:\n  - prompt: one\n    scene: Entry scene.\n")
        captured = self._main(monkeypatch, tmp_path, ["-p", str(prompts), "--prompt", "inline", "--scene", "Job scene."])
        assert captured["prompts_data"] == {"prompt": [("inline", None)]}
        assert captured["plan"].iterations[0].scene == "Job scene."


class TestVideoCliExtend:
    """``--extend`` loads and checks the source before the model, takes defaults from it, and sets the args the extend workflow reads."""

    _source = staticmethod(_cli_source)

    def _main(self, monkeypatch, tmp_path, argv, **options):
        """Run ``main()`` through :func:`_run_cli`; ``self.backend`` holds the backend mock even when the CLI exits first."""
        backend = self.backend = MagicMock()
        return _run_cli(monkeypatch, tmp_path, argv, backend=backend, **options)

    def test_parser_extend_options(self):
        args = _build_video_parser().parse_args(["--extend", "clip.mp4", "--extend-seconds", "1.5"])
        assert (args.extend_path, args.extend_seconds, args.extend_frames) == ("clip.mp4", 1.5, None)
        args = _build_video_parser().parse_args(["--extend", "clip.mp4", "--extend-frames", "40"])
        assert (args.extend_seconds, args.extend_frames) == (None, 40)

    def test_extend_length_options_are_exclusive(self, monkeypatch, tmp_path, capsys):
        with pytest.raises(SystemExit, match="2"):
            self._main(monkeypatch, tmp_path, ["--extend", "clip.mp4", "--extend-seconds", "2", "--extend-frames", "48"])
        assert "not allowed with argument" in capsys.readouterr().err

    @pytest.mark.parametrize("flag", ["--extend-seconds", "--extend-frames"])
    def test_length_without_extend_is_refused(self, monkeypatch, tmp_path, capsys, flag):
        with pytest.raises(SystemExit, match="2"):
            self._main(monkeypatch, tmp_path, ["-m", "m", "--prompt", "a dog", flag, "16"])
        assert flag in capsys.readouterr().err

    def test_extend_frames_below_eight_is_refused(self, monkeypatch, tmp_path, capsys):
        with pytest.raises(SystemExit, match="2"):
            self._main(monkeypatch, tmp_path, ["--extend", "clip.mp4", "--extend-frames", "4"])
        assert "--extend-frames" in capsys.readouterr().err

    def test_extend_seconds_must_be_positive(self, monkeypatch, tmp_path, capsys):
        with pytest.raises(SystemExit, match="2"):
            self._main(monkeypatch, tmp_path, ["--extend", "clip.mp4", "--extend-seconds", "0"])
        assert "--extend-seconds" in capsys.readouterr().err

    @pytest.mark.parametrize("seconds", ["nan", "inf"])
    def test_extend_seconds_must_be_finite(self, monkeypatch, tmp_path, capsys, seconds):
        with pytest.raises(SystemExit, match="2"):
            self._main(monkeypatch, tmp_path, ["--extend", "clip.mp4", "--extend-seconds", seconds])
        assert "--extend-seconds" in capsys.readouterr().err
        self.backend.load_model.assert_not_called()

    def test_parser_extend_from_option(self):
        assert _build_video_parser().parse_args(["--extend", "clip.mp4", "--extend-from", "3.2"]).extend_from == 3.2
        assert _build_video_parser().parse_args(["--extend", "clip.mp4"]).extend_from is None

    def test_extend_from_without_extend_is_refused(self, monkeypatch, tmp_path, capsys):
        with pytest.raises(SystemExit, match="2"):
            self._main(monkeypatch, tmp_path, ["-m", "m", "--prompt", "a dog", "--extend-from", "2"])
        assert "--extend-from requires --extend" in capsys.readouterr().err

    @pytest.mark.parametrize("seconds", ["-1", "nan", "inf"])
    def test_extend_from_must_be_a_finite_time_of_zero_or_more(self, monkeypatch, tmp_path, capsys, seconds):
        with pytest.raises(SystemExit, match="2"):
            self._main(monkeypatch, tmp_path, ["--extend", "clip.mp4", "--extend-from=" + seconds])
        assert "must be a finite number of seconds, 0 or more" in capsys.readouterr().err
        self.backend.load_model.assert_not_called()

    def test_a_point_that_keeps_under_25_frames_is_refused_before_the_model_loads(self, monkeypatch, tmp_path, capsys):
        with pytest.raises(SystemExit, match="2"):
            self._main(monkeypatch, tmp_path, ["--extend", "clip.mp4", "--extend-from", "0.5"])
        assert "at least 25 frames" in capsys.readouterr().err
        self.backend.load_model.assert_not_called()

    def test_a_point_sets_the_cut_the_job_runs_on(self, monkeypatch, tmp_path):
        source = self._source()
        args = self._main(monkeypatch, tmp_path, ["--extend", "clip.mp4", "--extend-from", "2.51"], source=source)["args"]
        assert args.extend_source is source
        assert (args.extend_cut.keep_frames, args.extend_cut.seconds, args.extend_cut.original) == (61, 2.5, source.path)

    @pytest.mark.parametrize("argv", [[], ["--extend-from", "500"]])
    def test_no_point_or_one_at_the_end_cuts_nothing(self, monkeypatch, tmp_path, argv):
        args = self._main(monkeypatch, tmp_path, ["--extend", "clip.mp4", *argv])["args"]
        assert args.extend_cut is None

    def test_the_cut_is_made_before_the_model_loads_and_wraps_the_load(self, monkeypatch, tmp_path):
        events: list[str] = []
        cut_source = object()
        seen: dict = {}

        @contextlib.contextmanager
        def _applied(args):
            original = args.extend_source
            args.extend_source = cut_source
            seen["args"] = args
            events.append("cut")
            try:
                yield
            finally:
                args.extend_source = original
                events.append("removed")

        def _load(*_args, **_kwargs):
            events.append(f"load on cut: {seen['args'].extend_source is cut_source}")
            return MagicMock(), make_ltx_info()

        monkeypatch.setattr(video_cli, "applied_extend_cut", _applied)
        backend = self.backend = MagicMock()
        backend.load_model.side_effect = _load

        _run_cli(monkeypatch, tmp_path, ["--extend", "clip.mp4", "--extend-from", "2.5"], backend=backend)

        assert events == ["cut", "load on cut: True", "removed"]

    def test_a_cut_that_cannot_be_made_is_a_usage_error_before_the_model_loads(self, monkeypatch, tmp_path, capsys):
        def _failing(_args):
            raise RuntimeError("ffmpeg could not cut the clip")

        monkeypatch.setattr(video_cli, "applied_extend_cut", _failing)
        backend = self.backend = MagicMock()

        with pytest.raises(SystemExit, match="2"):
            _run_cli(monkeypatch, tmp_path, ["--extend", "clip.mp4", "--extend-from", "2.5"], backend=backend)

        assert "ffmpeg could not cut the clip" in capsys.readouterr().err
        backend.load_model.assert_not_called()

    def test_a_runtime_error_from_the_run_is_not_taken_for_a_failed_cut(self, monkeypatch, tmp_path):
        backend = self.backend = MagicMock()

        with pytest.raises(RuntimeError, match="generation broke"):
            _run_cli(monkeypatch, tmp_path, ["--extend", "clip.mp4", "--extend-from", "2.5"], backend=backend, run_error=RuntimeError("generation broke"))

    @pytest.mark.parametrize("path", ["", "   "])
    def test_a_blank_extend_path_is_refused(self, monkeypatch, tmp_path, capsys, path):
        with pytest.raises(SystemExit, match="2"):
            self._main(monkeypatch, tmp_path, ["--extend", path, "--prompt", "a dog"])
        assert "--extend" in capsys.readouterr().err
        self.backend.load_model.assert_not_called()

    def test_capability_gate_refuses_extend_before_the_source_is_read(self, monkeypatch, tmp_path):
        with pytest.raises(SystemExit, match="2"):
            self._main(monkeypatch, tmp_path, ["--extend", "clip.mp4"], extend_supported=False)
        self.backend.load_model.assert_not_called()

    def test_a_family_that_cannot_extend_refuses_the_extension_before_the_model_loads(self, monkeypatch, tmp_path):
        data = metadata_copy()
        data["video_families"]["ltx"]["capabilities"]["extend"] = False
        use_model_metadata(monkeypatch, tmp_path, data)
        config = {"ui": {"default_models": {"video": "ltx-8"}}, **video_config()}

        with pytest.raises(SystemExit, match="2"):
            self._main(monkeypatch, tmp_path, ["--extend", "clip.mp4"], config=config)

        self.backend.load_model.assert_not_called()

    def test_capability_gate_does_not_touch_other_runs(self, monkeypatch, tmp_path):
        captured = self._main(monkeypatch, tmp_path, ["-m", "ltx-8", "--prompt", "a dog"], extend_supported=False)
        assert captured["args"].extend_source is None and captured["loaded"] == []

    @pytest.mark.parametrize(
        ("extra", "flag"),
        [
            (["--image", "pic.png"], "--image"),
            (["--ratio", "16:9"], "--ratio"),
            (["--size", "m"], "--size"),
            (["-W", "512"], "--width"),
            (["-H", "288"], "--height"),
            (["--frames", "49"], "--frames"),
        ],
    )
    def test_options_that_choose_a_size_are_refused(self, monkeypatch, tmp_path, capsys, extra, flag):
        with pytest.raises(SystemExit, match="2"):
            self._main(monkeypatch, tmp_path, ["--extend", "clip.mp4", *extra])
        assert flag in capsys.readouterr().err
        self.backend.load_model.assert_not_called()

    def test_an_upscaled_extension_loads_the_model_with_upscale_and_settles_its_steps(self, monkeypatch, tmp_path):
        captured = self._main(monkeypatch, tmp_path, ["--extend", "clip.mp4", "--upscale", "2"], source=self._source(height=320))

        args = captured["args"]
        assert (args.upscale, args.upscale_steps, args.extend_source is not None) == (2, 8, True)
        assert (args.width, args.height) == (512, 320)
        assert captured["backend"].load_model.call_args.kwargs["upscale"] is True

    def test_an_upscaled_extension_is_judged_with_its_upscale_and_review(self, monkeypatch, tmp_path):
        monkeypatch.setattr(video_cli, "stdin_is_interactive", lambda: True)

        captured = self._main(monkeypatch, tmp_path, ["--extend", "clip.mp4", "--upscale", "2", "--review"], source=self._source(height=320), verdict=_TOO_LARGE)

        job = captured["memory"].call_args.args[0]
        assert (job.mode, job.upscale, job.review) == ("extend", True, True)

    def test_an_extension_without_upscale_loads_without_it(self, monkeypatch, tmp_path):
        captured = self._main(monkeypatch, tmp_path, ["--extend", "clip.mp4"], source=self._source(height=320))

        assert captured["args"].upscale is None
        assert not captured["backend"].load_model.call_args.kwargs.get("upscale")

    def test_an_upscaled_extension_of_an_off_grid_source_is_refused_before_the_model_loads(self, monkeypatch, tmp_path, capsys):
        with pytest.raises(SystemExit, match="2"):
            self._main(monkeypatch, tmp_path, ["--extend", "clip.mp4", "--upscale", "2"], source=self._source(width=864, height=480))

        assert "clip.mp4 cannot be extended: The video is 864x480; with Upscale its width and height must be multiples of 64." in capsys.readouterr().err
        self.backend.load_model.assert_not_called()

    def test_an_off_grid_source_without_upscale_is_extended(self, monkeypatch, tmp_path):
        captured = self._main(monkeypatch, tmp_path, ["--extend", "clip.mp4"], source=self._source(width=864, height=480))

        assert (captured["args"].width, captured["args"].height) == (864, 480)

    def test_source_problems_are_printed_and_exit_before_the_model_loads(self, monkeypatch, tmp_path, capsys):
        error = ValueError("clip.mp4 cannot be extended: The video is HDR. The video is interlaced.")
        with pytest.raises(SystemExit) as exit_info:
            self._main(monkeypatch, tmp_path, ["--extend", "clip.mp4"], load_error=error)
        assert exit_info.value.code == 2
        err = capsys.readouterr().err
        assert "The video is HDR." in err and "The video is interlaced." in err
        self.backend.load_model.assert_not_called()

    def test_missing_source_file_exits_before_the_model_loads(self, monkeypatch, tmp_path, capsys):
        with pytest.raises(SystemExit, match="2"):
            self._main(monkeypatch, tmp_path, ["--extend", "gone.mp4"], load_error=FileNotFoundError("Video not found: gone.mp4"))
        assert "Video not found: gone.mp4" in capsys.readouterr().err
        self.backend.load_model.assert_not_called()

    @pytest.mark.parametrize(
        ("argv", "overrides", "expected"),
        [
            (["--prompt", ""], {}, ""),
            ([], {}, ""),  # a source recorded with a scene continues from an empty action
            ([], {"scene": None, "prompt": None}, ""),
            ([], {"scene": None, "prompt": 'She says "Hi." She waves.'}, 'She says "Hi." She waves.'),  # a legacy source continues from its own prompt
            (["--prompt", ""], {"scene": None, "prompt": "She waves."}, ""),
        ],
        ids=["explicit empty", "omitted", "no recorded prompt", "omitted for a legacy source", "explicit empty for a legacy source"],
    )
    def test_an_omitted_or_empty_prompt_plans_one_iteration(self, monkeypatch, tmp_path, argv, overrides, expected):
        captured = self._main(monkeypatch, tmp_path, ["--extend", "clip.mp4", *argv], source=self._source(**overrides))
        assert captured["prompts_data"] == {"prompt": [(expected, None)]}
        (iteration,) = captured["plan"].iterations
        assert iteration.resolved_prompt == expected
        assert not any("Still the original prompt" in message for message in captured["warnings"])

    def test_a_prompts_file_is_not_replaced_by_a_legacy_prompt(self, monkeypatch, tmp_path):
        prompts = tmp_path / "mine.yaml"
        prompts.write_text("s:\n  - prompt: one\n")
        captured = self._main(monkeypatch, tmp_path, ["--extend", "clip.mp4", "-p", str(prompts)], source=self._source(scene=None, prompt="She waves."))
        assert captured["prompts_data"] == {"s": [("one", None)]}

    def test_a_prompt_is_used_as_given(self, monkeypatch, tmp_path):
        captured = self._main(monkeypatch, tmp_path, ["--extend", "clip.mp4", "--prompt", "She turns away."])
        assert captured["prompts_data"] == {"prompt": [("She turns away.", None)]}

    def test_a_prompts_file_is_read_when_given(self, monkeypatch, tmp_path):
        prompts = tmp_path / "mine.yaml"
        prompts.write_text("s:\n  - prompt: one\n  - prompt: two\n")
        captured = self._main(monkeypatch, tmp_path, ["--extend", "clip.mp4", "-p", str(prompts)])
        assert captured["prompts_data"] == {"s": [("one", None), ("two", None)]}

    def test_a_prompts_file_entry_without_a_prompt_is_refused_by_the_loader(self, monkeypatch, tmp_path, capsys):
        prompts = tmp_path / "mine.yaml"
        prompts.write_text("s:\n  - prompt: one\n  - prompt: ''\n")
        with pytest.raises(SystemExit, match="2"):
            self._main(monkeypatch, tmp_path, ["--extend", "clip.mp4", "-p", str(prompts)])
        assert "empty prompt" in capsys.readouterr().err
        self.backend.load_model.assert_not_called()

    _KEEP_ALL = "style=keep,mood=keep,details=,length=same,motion=,sound="

    def _preflight_spy(self, monkeypatch):
        """Replace the preflight with a spy so no enhancer loads; the spy's ``call_args`` holds what the CLI planned."""
        import zvisiongenerator.video_cli as video_cli

        spy = MagicMock(return_value=MagicMock(cancelled=False, has_rewrites=False))
        monkeypatch.setattr(video_cli, "run_preflight", spy)
        return spy

    def test_keep_everything_runs_when_the_prompt_splits_into_scene_and_action(self, monkeypatch, tmp_path):
        from zvisiongenerator.utils.prompt_enhance import EnhanceSettings

        self._preflight_spy(monkeypatch)
        args = self._main(monkeypatch, tmp_path, ["-m", "ltx-8", "--prompt", "a fox", "--enhance", self._KEEP_ALL])["args"]
        assert args.enhance == EnhanceSettings(style="keep", mood="keep", details=(), length="same", motion=(), sound=())

    def test_parts_action_is_parsed_and_is_not_a_noop_with_a_scene(self, monkeypatch, tmp_path):
        self._preflight_spy(monkeypatch)
        argv = ["-m", "ltx-8", "--scene", "A castle.", "--prompt", "a fox", "--enhance", f"{self._KEEP_ALL},parts=action"]
        assert self._main(monkeypatch, tmp_path, argv)["args"].enhance.parts == "action"

    def test_parts_stays_auto_so_an_extension_with_a_scene_writes_the_action(self, monkeypatch, tmp_path):
        """The default is resolved per job (see ``resolve_parts``): the settings stay unset (auto) and an extension picks the action."""
        self._preflight_spy(monkeypatch)
        args = self._main(monkeypatch, tmp_path, ["--extend", "clip.mp4", "--prompt", "she waves", "--enhance"])["args"]
        assert args.enhance.parts is None

    def test_an_invalid_parts_value_is_refused(self, monkeypatch, tmp_path, capsys):
        with pytest.raises(SystemExit, match="2"):
            self._main(monkeypatch, tmp_path, ["-m", "ltx-8", "--prompt", "a fox", "--enhance", "parts=scene"])
        assert "both, action" in capsys.readouterr().err

    def test_keep_everything_is_a_general_rewrite_with_a_scene(self, monkeypatch, tmp_path):
        self._preflight_spy(monkeypatch)
        args = self._main(monkeypatch, tmp_path, ["-m", "ltx-8", "--scene", "A castle.", "--prompt", "a fox", "--enhance", self._KEEP_ALL])["args"]
        assert args.enhance is not None

    def test_keep_everything_runs_for_an_extension_even_with_a_scene(self, monkeypatch, tmp_path):
        self._preflight_spy(monkeypatch)
        args = self._main(monkeypatch, tmp_path, ["--extend", "clip.mp4", "--scene", "A castle.", "--prompt", "she waves", "--enhance", self._KEEP_ALL])["args"]
        assert args.enhance is not None

    def test_an_entry_with_keep_everything_settings_is_kept_for_an_extension(self, monkeypatch, tmp_path):
        import zvisiongenerator.video_cli as video_cli
        from zvisiongenerator.utils.prompt_enhance import EnhanceSettings

        keep_all = EnhanceSettings(style="keep", mood="keep", details=(), length="same", motion=(), sound=())
        prompts = tmp_path / "mine.yaml"
        prompts.write_text("s:\n  - prompt: one\n")
        inspection = MagicMock(prompts_data={"s": [("one", None)]}, scene_by_set={"s": ["Entry scene."]}, enhance_by_set={"s": [keep_all]})
        monkeypatch.setattr(video_cli, "inspect_prompts_file", lambda _path: inspection)
        spy = self._preflight_spy(monkeypatch)
        self._main(monkeypatch, tmp_path, ["--extend", "clip.mp4", "-p", str(prompts)])
        assert spy.call_args.kwargs["enhance_by_set"] == {"s": [keep_all]}

    def test_a_missing_prompts_file_is_an_error_only_when_given(self, monkeypatch, tmp_path, capsys):
        with pytest.raises(SystemExit, match="2"):
            self._main(monkeypatch, tmp_path, ["--extend", "clip.mp4", "-p", str(tmp_path / "nope.yaml")])
        assert "Prompts file not found" in capsys.readouterr().err

    def test_seconds_convert_at_the_source_frame_rate(self, monkeypatch, tmp_path):
        args = self._main(monkeypatch, tmp_path, ["--extend", "clip.mp4", "--extend-seconds", "2"], source=self._source(fps=30.0))["args"]
        assert (args.extend_frames, args.num_frames, args.fps) == (64, 64 + 25, 30.0)

    def test_seconds_that_do_not_land_on_a_step_warn(self, monkeypatch, tmp_path):
        captured = self._main(monkeypatch, tmp_path, ["--extend", "clip.mp4", "--extend-seconds", "2"], source=self._source(fps=30.0))
        assert any("--extend-seconds" in message for message in captured["warnings"])

    def test_seconds_on_a_step_do_not_warn(self, monkeypatch, tmp_path):
        captured = self._main(monkeypatch, tmp_path, ["--extend", "clip.mp4", "--extend-seconds", "2"])
        assert not any("--extend-seconds" in message for message in captured["warnings"])

    def test_frames_snap_to_a_multiple_of_eight(self, monkeypatch, tmp_path):
        captured = self._main(monkeypatch, tmp_path, ["--extend", "clip.mp4", "--extend-frames", "53"])
        assert captured["args"].extend_frames == 56 and captured["args"].num_frames == 56 + 25
        assert any("--extend-frames" in message for message in captured["warnings"])

    def test_args_for_the_extend_workflow(self, monkeypatch, tmp_path):
        source = self._source()
        args = self._main(monkeypatch, tmp_path, ["--extend", "clip.mp4"], source=source)["args"]
        assert args.extend_source is source
        assert (args.width, args.height) == (512, 288)
        assert (args.extend_frames, args.num_frames, args.fps) == (48, 73, 24.0)
        assert args.ratio is None and args.size is None and args.upscale_steps is None

    def test_size_is_not_aligned_or_resolved(self, monkeypatch, tmp_path):
        args = self._main(monkeypatch, tmp_path, ["--extend", "clip.mp4"], source=self._source(width=96, height=64))["args"]
        assert (args.width, args.height) == (96, 64)

    def test_scene_defaults_to_the_sources_scene(self, monkeypatch, tmp_path):
        captured = self._main(monkeypatch, tmp_path, ["--extend", "clip.mp4", "--prompt", "She leaves."])
        assert captured["args"].scene == "A rainy street."
        assert captured["plan"].iterations[0].scene == "A rainy street."

    def test_an_explicit_scene_wins(self, monkeypatch, tmp_path):
        captured = self._main(monkeypatch, tmp_path, ["--extend", "clip.mp4", "--scene", " A beach. "])
        assert captured["args"].scene == "A beach."

    def test_an_explicit_empty_scene_means_no_scene(self, monkeypatch, tmp_path):
        captured = self._main(monkeypatch, tmp_path, ["--extend", "clip.mp4", "--scene", "", "--prompt", "She leaves."])
        assert captured["args"].scene is None and captured["plan"].iterations[0].scene is None

    def test_a_legacy_source_has_no_default_scene(self, monkeypatch, tmp_path):
        captured = self._main(monkeypatch, tmp_path, ["--extend", "clip.mp4", "--prompt", "She leaves."], source=self._source(scene=None, prompt="She waves."))
        assert captured["args"].scene is None

    def test_a_legacy_prompt_left_unchanged_warns(self, monkeypatch, tmp_path):
        source = self._source(scene=None, prompt="She waves,  then smiles.")
        captured = self._main(monkeypatch, tmp_path, ["--extend", "clip.mp4", "--prompt", "She waves, then smiles."], source=source)
        assert any("Still the original prompt" in message for message in captured["warnings"])

    def test_a_legacy_prompt_that_was_edited_does_not_warn(self, monkeypatch, tmp_path):
        source = self._source(scene=None, prompt="She waves.")
        captured = self._main(monkeypatch, tmp_path, ["--extend", "clip.mp4", "--prompt", "She sits down."], source=source)
        assert not any("Still the original prompt" in message for message in captured["warnings"])

    def test_the_original_prompt_of_a_scene_bearing_source_does_not_warn(self, monkeypatch, tmp_path):
        captured = self._main(monkeypatch, tmp_path, ["--extend", "clip.mp4", "--prompt", "She waves."])
        assert not any("Still the original prompt" in message for message in captured["warnings"])

    def test_model_defaults_to_the_sources_model(self, monkeypatch, tmp_path):
        captured = self._main(monkeypatch, tmp_path, ["--extend", "clip.mp4"], source=self._source(model="org/recorded-model"))
        assert captured["args"].model == "org/recorded-model"
        assert captured["backend"].load_model.call_args.args[0] == "org/recorded-model"
        assert captured["backend"].load_model.call_args.kwargs["mode"] == "extend"
        assert not any("not available locally" in message for message in captured["warnings"])

    def test_a_source_model_whose_every_download_is_present_is_kept(self, monkeypatch, tmp_path):
        from zvisiongenerator.downloads import DownloadTarget

        targets = (DownloadTarget("org/h3", "rev1", ()), DownloadTarget("org/h3-text", "rev2", ()))
        monkeypatch.setattr("zvisiongenerator.downloads.plans.video_plan", lambda *_args, **_kwargs: targets)
        present = {"org/h3", "org/h3-text"}
        monkeypatch.setattr("zvisiongenerator.downloads.presence.target_present_offline", lambda target: target.repo_id in present)
        h3_info = make_ltx_info(family="h3", backend="h3", frame_alignment=17)
        captured = self._main(monkeypatch, tmp_path, ["--extend", "clip.mp4"], source=self._source(model="h3"), local_models=None, detect=lambda _model: h3_info, config=_H3_CONFIG, resolve=_h3_repo)
        assert captured["args"].model_name == "h3"
        assert not any("not available locally" in message for message in captured["warnings"])

    def test_a_source_model_with_one_download_missing_falls_back_with_a_warning(self, monkeypatch, tmp_path):
        from zvisiongenerator.downloads import DownloadTarget

        targets = (DownloadTarget("org/h3", "rev1", ()), DownloadTarget("org/h3-text", "rev2", ()))
        monkeypatch.setattr("zvisiongenerator.downloads.plans.video_plan", lambda *_args, **_kwargs: targets)
        monkeypatch.setattr("zvisiongenerator.downloads.presence.target_present_offline", lambda target: target.repo_id == "org/h3")
        h3_info = make_ltx_info(family="h3", backend="h3", frame_alignment=17)
        captured = self._main(monkeypatch, tmp_path, ["--extend", "clip.mp4"], source=self._source(model="h3"), local_models=None, detect=lambda _model: h3_info, config=_H3_CONFIG, resolve=_h3_repo)
        assert captured["args"].model == "ltx-8"
        assert any("(h3)" in message and "not available locally" in message for message in captured["warnings"])

    def _plans_present(self, monkeypatch, *, plain, reference):
        from zvisiongenerator.downloads import DownloadTarget

        plain_plan = (DownloadTarget("org/h3", "rev1", ()),)
        reference_plan = (DownloadTarget("org/h3-ref", "rev2", ()),)
        monkeypatch.setattr("zvisiongenerator.downloads.plans.video_plan", lambda *_args, **kwargs: reference_plan if kwargs.get("references") else plain_plan)
        present = {"org/h3"} if plain else set()
        present |= {"org/h3-ref"} if reference else set()
        monkeypatch.setattr("zvisiongenerator.downloads.presence.target_present_offline", lambda target: target.repo_id in present)

    def _png(self, tmp_path):
        from PIL import Image

        path = tmp_path / "p.png"
        Image.new("RGB", (8, 8)).save(path)
        return str(path)

    def _extend_h3_source(self, monkeypatch, tmp_path, argv):
        h3_info = make_ltx_info(family="h3", backend="h3", frame_alignment=17)
        ltx_info = make_ltx_info()
        return self._main(
            monkeypatch,
            tmp_path,
            ["--extend", "clip.mp4", *argv],
            source=self._source(model="h3"),
            local_models=None,
            detect=lambda model: ltx_info if model == "ltx-8" else h3_info,
            config=_H3_CONFIG,
            resolve=_h3_repo,
        )

    def test_a_source_model_with_only_its_reference_downloads_is_kept_for_references(self, monkeypatch, tmp_path):
        self._plans_present(monkeypatch, plain=False, reference=True)
        captured = self._extend_h3_source(monkeypatch, tmp_path, ["--reference", self._png(tmp_path)])
        assert captured["args"].model_name == "h3"
        assert not any("not available locally" in message for message in captured["warnings"])

    def test_a_source_model_with_only_its_reference_downloads_falls_back_without_references(self, monkeypatch, tmp_path):
        self._plans_present(monkeypatch, plain=False, reference=True)
        captured = self._extend_h3_source(monkeypatch, tmp_path, [])
        assert captured["args"].model == "ltx-8"
        assert any("(h3)" in message and "not available locally" in message for message in captured["warnings"])

    def test_a_source_model_with_only_its_plain_downloads_is_kept_for_references(self, monkeypatch, tmp_path):
        self._plans_present(monkeypatch, plain=True, reference=False)
        captured = self._extend_h3_source(monkeypatch, tmp_path, ["--reference", self._png(tmp_path)])
        assert captured["args"].model_name == "h3"
        assert not any("not available locally" in message for message in captured["warnings"])

    def test_a_source_model_with_no_downloads_falls_back_for_references_with_a_warning(self, monkeypatch, tmp_path):
        self._plans_present(monkeypatch, plain=False, reference=False)
        warned: list[str] = []
        monkeypatch.setattr(warnings, "warn", lambda message, *_args, **_kwargs: warned.append(str(message)))
        with pytest.raises(SystemExit, match="2"):
            self._extend_h3_source(monkeypatch, tmp_path, ["--reference", self._png(tmp_path)])
        assert any("(h3)" in message and "not available locally" in message for message in warned)

    def test_a_typed_repo_id_of_an_alias_runs_as_that_alias(self, monkeypatch, tmp_path):
        data = packaged_metadata_copy()
        data["models"]["ltx-4"]["downloads"] = [{"ref": "org/ltx-mlx-q4"}]
        use_model_metadata(monkeypatch, tmp_path, data)
        config = {"ui": {"default_models": {"video": "ltx-8"}}, **video_config()}
        captured = _run_cli(monkeypatch, tmp_path, ["-m", "org/ltx-mlx-q4", "--prompt", "a dog"], backend=MagicMock(), config=config)
        assert captured["args"].model_name == "ltx-4"

    def test_an_explicit_model_wins(self, monkeypatch, tmp_path):
        captured = self._main(monkeypatch, tmp_path, ["--extend", "clip.mp4", "-m", "org/other"], source=self._source(model="org/recorded-model"))
        assert captured["args"].model == "org/other"

    def test_an_unavailable_source_model_falls_back_to_the_config_default_with_a_warning(self, monkeypatch, tmp_path):
        captured = self._main(monkeypatch, tmp_path, ["--extend", "clip.mp4"], source=self._source(model="org/not-downloaded"))
        assert captured["args"].model == "ltx-8"
        assert any("org/not-downloaded" in message and "not available locally" in message for message in captured["warnings"])

    def test_a_source_without_a_model_uses_the_config_default_silently(self, monkeypatch, tmp_path):
        captured = self._main(monkeypatch, tmp_path, ["--extend", "clip.mp4"], source=self._source(model=None))
        assert captured["args"].model == "ltx-8"
        assert not any("not available locally" in message for message in captured["warnings"])

    def test_no_model_anywhere_is_an_error(self, monkeypatch, tmp_path, capsys):
        with pytest.raises(SystemExit, match="2"):
            self._main(monkeypatch, tmp_path, ["--extend", "clip.mp4"], source=self._source(model=None), config={})
        assert "--model is required" in capsys.readouterr().err
        self.backend.load_model.assert_not_called()

    def test_loras_default_to_the_sources_existing_loras(self, monkeypatch, tmp_path):
        kept = tmp_path / "kept.safetensors"
        kept.write_text("x")
        source = self._source(lora=f"{kept}:0.8,{tmp_path / 'gone.safetensors'}:0.5")
        captured = self._main(monkeypatch, tmp_path, ["--extend", "clip.mp4"], source=source)
        assert captured["args"].lora_paths == [str(kept)] and captured["args"].lora_weights == [0.8]
        assert captured["backend"].load_model.call_args.kwargs["loras"] == [(str(kept), 0.8)]
        assert any("gone.safetensors" in message and "not found" in message for message in captured["warnings"])

    def test_all_loras_missing_means_none(self, monkeypatch, tmp_path):
        captured = self._main(monkeypatch, tmp_path, ["--extend", "clip.mp4"], source=self._source(lora=f"{tmp_path / 'gone.safetensors'}:0.5"))
        assert captured["args"].lora_paths is None
        assert captured["backend"].load_model.call_args.kwargs["loras"] is None

    def test_explicit_loras_win(self, monkeypatch, tmp_path):
        mine = tmp_path / "mine.safetensors"
        mine.write_text("x")
        source = self._source(lora=f"{tmp_path / 'gone.safetensors'}:0.5")
        captured = self._main(monkeypatch, tmp_path, ["--extend", "clip.mp4", "--lora", f"{mine}:0.3"], source=source)
        assert captured["args"].lora_paths == [str(mine)] and captured["args"].lora_weights == [0.3]
        assert not any("gone.safetensors" in message for message in captured["warnings"])

    def test_a_window_that_does_not_fit_warns_and_the_run_continues(self, monkeypatch, tmp_path):
        captured = self._main(monkeypatch, tmp_path, ["--extend", "clip.mp4", "-m", "org/recorded-model"], verdict=_TOO_LARGE)

        (warning,) = captured["memory_warnings"]
        assert warning == "Memory for this extension (3 s · 512×288 · Low memory on): Needs more GPU memory than this card has (about 40.2 of 16 GB). Continuing."
        assert "args" in captured
        job, machine, _weights = captured["memory"].call_args.args
        assert (job.media, job.family, job.mode, job.width, job.height, job.frames, job.low_memory, job.upscale) == ("video", "ltx", "extend", 512, 288, 73, True, False)
        assert machine == MemoryBudget(16 * GIB)
        assert captured["resolve_weights"].call_args.args == ("org/recorded-model", "org/recorded-model")

    def test_a_window_that_fits_does_not_warn(self, monkeypatch, tmp_path):
        captured = self._main(monkeypatch, tmp_path, ["--extend", "clip.mp4"], verdict=_verdict("fits"))
        assert captured["memory_warnings"] == []

    def test_weights_that_cannot_be_sized_do_not_warn(self, monkeypatch, tmp_path):
        captured = self._main(monkeypatch, tmp_path, ["--extend", "clip.mp4"], verdict=_TOO_LARGE, weights=False)
        assert captured["memory_warnings"] == []
        captured["memory"].assert_not_called()

    def test_audio_follows_the_source_and_the_flag(self, monkeypatch, tmp_path):
        from zvisiongenerator.utils.video_extend import extend_audio_output

        with_audio = self._main(monkeypatch, tmp_path, ["--extend", "clip.mp4"])["args"]
        assert with_audio.no_audio is False and extend_audio_output(with_audio.extend_source, no_audio=with_audio.no_audio)
        muted = self._main(monkeypatch, tmp_path, ["--extend", "clip.mp4", "--no-audio"])["args"]
        assert muted.no_audio is True and not extend_audio_output(muted.extend_source, no_audio=muted.no_audio)

    def test_runs_and_seed_reach_the_batch(self, monkeypatch, tmp_path):
        args = self._main(monkeypatch, tmp_path, ["--extend", "clip.mp4", "-r", "3", "--seed", "7"])["args"]
        assert (args.runs, args.seed) == (3, 7)

    def test_the_source_path_is_expanded(self, monkeypatch, tmp_path):
        monkeypatch.setenv("HOME", str(tmp_path))
        captured = self._main(monkeypatch, tmp_path, ["--extend", "~/clip.mp4"])
        assert captured["loaded"] == [str(tmp_path / "clip.mp4")]

    def test_a_non_extend_run_is_unchanged(self, monkeypatch, tmp_path):
        captured = self._main(monkeypatch, tmp_path, ["-m", "ltx-8", "--prompt", "a dog"])
        args = captured["args"]
        assert args.extend_source is None and (args.width, args.height, args.num_frames) == (704, 448, 49)
        assert captured["memory_warnings"] == []
        assert captured["backend"].load_model.call_args.kwargs["mode"] == "t2v"

    def test_model_is_still_required_without_extend(self, monkeypatch, tmp_path, capsys):
        with pytest.raises(SystemExit, match="2"):
            self._main(monkeypatch, tmp_path, ["--prompt", "a dog"])
        assert "--model is required" in capsys.readouterr().err


class TestVideoCliClipMemory:
    """A text-to-video or image-to-video run judges its aligned size and length once, before any download, and warns when it is Tight or Too large; it never stops."""

    _main = TestVideoCliExtend._main
    _source = staticmethod(TestVideoCliExtend._source)

    def test_a_clip_that_does_not_fit_warns_once_and_the_run_continues(self, monkeypatch, tmp_path):
        captured = self._main(monkeypatch, tmp_path, ["-m", "ltx-8", "--prompt", "a dog", "--runs", "3"], verdict=_TOO_LARGE)

        assert captured["memory"].call_count == 1
        assert captured["memory_warnings"] == ["Memory for this clip (2 s · 704×448 · Low memory on): Needs more GPU memory than this card has (about 40.2 of 16 GB). Continuing."]
        assert "args" in captured

    def test_a_too_large_clip_says_how_it_fits_with_low_memory_the_other_way_round(self, monkeypatch, tmp_path):
        rows = {True: _TOO_LARGE, False: _verdict("fits", need_gb=12.5)}

        captured = self._main(monkeypatch, tmp_path, ["-m", "ltx-8", "--prompt", "a dog", "--no-low-memory"], verdict=_TOO_LARGE, by_low_memory=rows)

        assert captured["memory_warnings"] == [
            "Memory for this clip (2 s · 704×448 · Low memory off): Needs more GPU memory than this card has (about 40.2 of 16 GB). Continuing. Low memory on: Too large (40.2 GB)"
        ]

    def test_a_tight_clip_names_the_other_low_memory_setting_too(self, monkeypatch, tmp_path):
        rows = {True: _verdict("tight", need_gb=15.0), False: _verdict("too_large", need_gb=35.0)}

        captured = self._main(monkeypatch, tmp_path, ["-m", "ltx-8", "--prompt", "a dog"], verdict=rows[True], by_low_memory=rows)

        (warning,) = captured["memory_warnings"]
        assert warning.endswith("Continuing. Low memory off: Too large (35 GB)")

    def test_a_clip_that_fits_does_not_list_the_other_setting(self, monkeypatch, tmp_path):
        rows = {True: _verdict("fits"), False: _TOO_LARGE}

        captured = self._main(monkeypatch, tmp_path, ["-m", "ltx-8", "--prompt", "a dog"], verdict=rows[True], by_low_memory=rows)

        assert captured["memory_warnings"] == []

    def test_a_clip_the_engine_cannot_judge_with_the_other_setting_warns_without_it(self, monkeypatch, tmp_path):
        captured = self._main(monkeypatch, tmp_path, ["-m", "ltx-8", "--prompt", "a dog"], verdict=_TOO_LARGE, by_low_memory={True: _TOO_LARGE})

        assert captured["memory_warnings"] == ["Memory for this clip (2 s · 704×448 · Low memory on): Needs more GPU memory than this card has (about 40.2 of 16 GB). Continuing."]

    def test_an_extension_lists_the_other_low_memory_setting_too(self, monkeypatch, tmp_path):
        rows = {True: _TOO_LARGE, False: _verdict("too_large", need_gb=50.0)}

        captured = self._main(monkeypatch, tmp_path, ["--extend", "clip.mp4", "-m", "org/recorded-model"], verdict=_TOO_LARGE, by_low_memory=rows)

        assert captured["memory_warnings"][0].endswith("Continuing. Low memory off: Too large (50 GB)")

    def test_a_tight_clip_warns_with_its_sentence(self, monkeypatch, tmp_path):
        captured = self._main(monkeypatch, tmp_path, ["-m", "ltx-8", "--prompt", "a dog"], verdict=_verdict("tight", need_gb=15.0))

        (warning,) = captured["memory_warnings"]
        assert warning.endswith("Fits, but close to the GPU's limit. It may run out of memory (about 15 of 16 GB). Continuing.")

    def test_a_discrete_card_names_the_resource_that_set_the_status(self, monkeypatch, tmp_path):
        verdict = _verdict("too_large", resource="ram", need_gb=40.0, ram_gb=40.0)
        captured = self._main(monkeypatch, tmp_path, ["-m", "ltx-8", "--prompt", "a dog"], verdict=verdict, budget=MemoryBudget(16 * GIB, system_bytes=32 * GIB))

        (warning,) = captured["memory_warnings"]
        assert warning.endswith("Needs more RAM than this computer has (about 40 of 32 GB). Continuing.")

    def test_the_warning_carries_no_advice_and_names_low_memory_as_a_choice(self, monkeypatch, tmp_path):
        captured = self._main(monkeypatch, tmp_path, ["-m", "ltx-8", "--prompt", "a dog", "--no-low-memory"], verdict=_TOO_LARGE)

        (warning,) = captured["memory_warnings"]
        assert "Low memory off" in warning
        assert "--frames" not in warning and "--size" not in warning and "--low-memory" not in warning

    def test_a_clip_that_fits_does_not_warn(self, monkeypatch, tmp_path):
        captured = self._main(monkeypatch, tmp_path, ["-m", "ltx-8", "--prompt", "a dog"], verdict=_verdict("fits"))

        assert captured["memory_warnings"] == []
        captured["memory"].assert_called_once()

    def test_weights_that_cannot_be_sized_do_not_warn(self, monkeypatch, tmp_path):
        captured = self._main(monkeypatch, tmp_path, ["-m", "ltx-8", "--prompt", "a dog"], verdict=_TOO_LARGE, weights=False)

        assert captured["memory_warnings"] == []
        captured["memory"].assert_not_called()

    def test_a_job_the_engine_cannot_judge_does_not_warn(self, monkeypatch, tmp_path):
        captured = self._main(monkeypatch, tmp_path, ["-m", "ltx-8", "--prompt", "a dog"], memory=MagicMock(side_effect=ValueError("no weights")))

        assert captured["memory_warnings"] == []

    def test_the_judge_sees_the_aligned_size_and_length(self, monkeypatch, tmp_path):
        captured = self._main(monkeypatch, tmp_path, ["-m", "ltx-8", "--prompt", "a dog", "-W", "700", "-H", "450", "--frames", "50"])

        job, machine, _weights = captured["memory"].call_args.args
        assert (job.width, job.height, job.frames, job.low_memory, job.upscale) == (704, 448, 49, True, False)
        assert machine == MemoryBudget(16 * GIB)

    def test_an_upscaled_clip_is_judged_at_its_final_64_aligned_size(self, monkeypatch, tmp_path):
        captured = self._main(monkeypatch, tmp_path, ["-m", "ltx-8", "--prompt", "a dog", "--upscale", "2", "-W", "700", "-H", "450"])

        job = captured["memory"].call_args.args[0]
        assert (job.width, job.height, job.upscale) == (704, 448, True)

    def test_the_warning_comes_before_the_model_loads(self, monkeypatch, tmp_path):
        backend = MagicMock()
        memory = MagicMock(return_value=_TOO_LARGE)
        judged_before_load: list[bool] = []

        def _load(*_args, **_kwargs):
            judged_before_load.append(memory.called)
            return DEFAULT

        backend.load_model.side_effect = _load

        _run_cli(monkeypatch, tmp_path, ["-m", "ltx-8", "--prompt", "a dog"], backend=backend, memory=memory)

        assert judged_before_load == [True]


# ---------------------------------------------------------------------------
# aligned_video_dims
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# _align_resolution
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# align_frames (the LTX rule)
# ---------------------------------------------------------------------------


class TestVideoCliH3:
    """MiniMax H3 on the CLI: ``--end-image``, the 17k+5 frame rule, and refusals only for what a family lacks."""

    _H3 = make_ltx_info(family="h3", backend="h3", frame_alignment=17)

    @pytest.fixture(autouse=True)
    def _linux(self, monkeypatch):
        import zvisiongenerator.backends as backends_module

        monkeypatch.setattr(backends_module.sys, "platform", "linux")

    def _main(self, monkeypatch, tmp_path, argv, *, family="h3", config=None, backend=None, **options):
        info = self._H3 if family == "h3" else make_ltx_info()
        return _run_cli(monkeypatch, tmp_path, argv, backend=backend or MagicMock(), config=config or load_config(), detect=lambda _model: info, **options)

    def _images(self, tmp_path):
        from PIL import Image

        paths = []
        for name in ("first.png", "last.png"):
            path = tmp_path / name
            Image.new("RGB", (8, 8)).save(path)
            paths.append(str(path))
        return paths

    def test_parser_end_image_option(self):
        args = _build_video_parser().parse_args(["-m", "h3", "--image", "a.png", "--end-image", "b.png"])
        assert (args.image_path, args.end_image_path) == ("a.png", "b.png")
        assert _build_video_parser().parse_args(["-m", "h3"]).end_image_path is None

    def test_an_end_image_without_an_image_is_refused(self, monkeypatch, tmp_path):
        _first, last = self._images(tmp_path)

        with pytest.raises(SystemExit, match="2"):
            self._main(monkeypatch, tmp_path, ["-m", "h3", "--prompt", "a lake", "--end-image", last])

    def test_a_missing_end_image_file_is_refused(self, monkeypatch, tmp_path, capsys):
        first, _last = self._images(tmp_path)

        with pytest.raises(SystemExit, match="2"):
            self._main(monkeypatch, tmp_path, ["-m", "h3", "--prompt", "a lake", "--image", first, "--end-image", str(tmp_path / "gone.png")])

        assert str(tmp_path / "gone.png") in capsys.readouterr().err

    def test_a_family_without_the_capability_refuses_the_end_image(self, monkeypatch, tmp_path, capsys):
        first, last = self._images(tmp_path)

        config = load_config()
        data = metadata_copy()
        data["video_families"]["ltx"]["capabilities"]["end_frame"] = False
        use_model_metadata(monkeypatch, tmp_path, data)

        with pytest.raises(SystemExit, match="2"):
            self._main(monkeypatch, tmp_path, ["-m", "ltx-8", "--prompt", "a lake", "--image", first, "--end-image", last], family="ltx", config=config)

        assert "does not support a last-frame image" in capsys.readouterr().err

    @pytest.mark.parametrize(("extra", "end_image"), [(["--end-image"], True), ([], False)])
    def test_ltx_loads_for_the_last_frame_image_only_when_one_is_given(self, monkeypatch, tmp_path, extra, end_image):
        first, last = self._images(tmp_path)
        backend = MagicMock()
        backend.load_model.return_value = (MagicMock(), make_ltx_info())
        monkeypatch.setattr(video_cli, "run_video_batch", MagicMock())

        self._main(monkeypatch, tmp_path, ["-m", "ltx-8", "--prompt", "a lake", "--image", first, *[a for flag in extra for a in (flag, last)]], family="ltx", backend=backend)

        assert backend.load_model.call_args.kwargs["mode"] == "i2v"
        assert backend.load_model.call_args.kwargs["end_image"] is end_image

    def test_an_extension_refuses_the_end_image(self, monkeypatch, tmp_path, capsys):
        first, last = self._images(tmp_path)

        with pytest.raises(SystemExit, match="2"):
            self._main(monkeypatch, tmp_path, ["--extend", "clip.mp4", "--image", first, "--end-image", last])

        assert "cannot be used with --extend" in capsys.readouterr().err

    def test_an_h3_extension_of_a_30_fps_source_is_refused_before_preflight_and_the_model(self, monkeypatch, tmp_path, capsys):
        backend = MagicMock()
        preflight = MagicMock()
        monkeypatch.setattr(video_cli, "run_preflight", preflight)
        source = _cli_source(fps=30.0, fps_text="30/1")

        with pytest.raises(SystemExit, match="2"):
            _run_cli(monkeypatch, tmp_path, ["-m", "h3", "--extend", "clip.mp4", "--prompt", "a lake"], backend=backend, config=load_config(), detect=lambda _model: self._H3, source=source)

        assert "30 fps" in capsys.readouterr().err
        preflight.assert_not_called()
        backend.load_model.assert_not_called()

    def test_an_h3_extension_of_a_24_fps_source_reaches_the_batch(self, monkeypatch, tmp_path):
        captured = self._main(monkeypatch, tmp_path, ["-m", "h3", "--extend", "clip.mp4", "--prompt", "a lake"], source=_cli_source())

        assert captured["args"].extend_frames is not None

    def test_an_ltx_extension_of_a_30_fps_source_reaches_the_batch(self, monkeypatch, tmp_path):
        captured = self._main(monkeypatch, tmp_path, ["-m", "ltx-8", "--extend", "clip.mp4", "--prompt", "a lake"], family="ltx", source=_cli_source(fps=30.0, fps_text="30/1"))

        assert captured["args"].extend_frames is not None

    def test_h3_on_macos_refuses_an_upscale_before_the_enhancer_and_the_model(self, monkeypatch, tmp_path, capsys):
        import zvisiongenerator.backends as backends_module

        monkeypatch.setattr(backends_module.sys, "platform", "darwin")
        backend = MagicMock()
        preflight = MagicMock()
        monkeypatch.setattr(video_cli, "run_preflight", preflight)

        with pytest.raises(SystemExit, match="2"):
            _run_cli(monkeypatch, tmp_path, ["-m", "h3", "--prompt", "a lake", "--upscale", "2"], backend=backend, config=load_config(), detect=lambda _model: self._H3)

        assert "MiniMax H3 can't upscale a clip on this platform." in capsys.readouterr().err
        preflight.assert_not_called()
        backend.load_model.assert_not_called()

    def test_h3_with_an_upscale_on_cuda_reaches_the_batch(self, monkeypatch, tmp_path):
        captured = self._main(monkeypatch, tmp_path, ["-m", "h3", "--prompt", "a lake", "--upscale", "2"])

        assert captured["args"].upscale == 2

    @pytest.mark.parametrize(("family", "extend_frames", "window"), [("h3", "17", 39), ("ltx", "16", 41)])
    def test_an_extension_records_the_window_of_its_family(self, monkeypatch, tmp_path, family, extend_frames, window):
        captured = self._main(monkeypatch, tmp_path, ["--extend", "clip.mp4", "-m", "h3" if family == "h3" else "ltx-8", "--extend-frames", extend_frames], family=family)

        assert (captured["args"].extend_frames, captured["args"].num_frames) == (int(extend_frames), window)
        assert captured["memory"].call_args.args[0].frames == window

    def test_h3_with_both_images_reaches_the_batch(self, monkeypatch, tmp_path):
        first, last = self._images(tmp_path)

        captured = self._main(monkeypatch, tmp_path, ["-m", "h3", "--prompt", "a lake", "--image", first, "--end-image", last])

        args = captured["args"]
        assert (args.image_path, args.end_image_path, args.model_family) == (first, last, "h3")
        load = captured["backend"].load_model.call_args
        assert load.kwargs["mode"] == "i2v"
        assert load.kwargs["preset"].repo == "MiniMaxAI/MiniMax-H3"
        assert "upscale" not in load.kwargs

    def _references(self, tmp_path, count=2):
        from PIL import Image

        paths = []
        for index in range(count):
            path = tmp_path / f"ref{index}.png"
            Image.new("RGB", (8, 8)).save(path)
            paths.append(str(path))
        return paths

    def test_parser_reference_option_is_a_comma_separated_list(self):
        assert _build_video_parser().parse_args(["-m", "h3", "--reference", "a.png,b.png"]).reference_paths == ["a.png", "b.png"]
        assert _build_video_parser().parse_args(["-m", "h3"]).reference_paths == []

    def test_h3_loads_and_runs_with_references(self, monkeypatch, tmp_path):
        refs = self._references(tmp_path)

        captured = self._main(monkeypatch, tmp_path, ["-m", "h3", "--prompt", "a lake", "--reference", ",".join(refs)])

        assert captured["args"].reference_paths == refs
        assert captured["backend"].load_model.call_args.kwargs["references"] is True

    def test_the_memory_check_counts_the_references(self, monkeypatch, tmp_path):
        refs = self._references(tmp_path)

        with_references = self._main(monkeypatch, tmp_path, ["-m", "h3", "--prompt", "a lake", "--reference", ",".join(refs)])
        without = self._main(monkeypatch, tmp_path, ["-m", "h3", "--prompt", "a lake"])

        assert with_references["memory"].call_args.args[0].references == len(refs)
        assert without["memory"].call_args.args[0].references == 0

    @pytest.mark.parametrize("mode", ["text", "upscale", "extend", "image", "first_and_last", "audio"])
    def test_references_work_in_every_mode(self, monkeypatch, tmp_path, mode):
        first, last = self._images(tmp_path)
        refs = self._references(tmp_path, 1)
        track = tmp_path / "voice.wav"
        track.write_bytes(b"x")
        monkeypatch.setattr(video_cli, "require_readable_track", lambda _track: None)
        extra, frames = {
            "text": ([], (None, None)),
            "upscale": (["--upscale", "2"], (None, None)),
            "extend": (["--extend", "clip.mp4"], (None, None)),
            "image": (["--image", first], (first, None)),
            "first_and_last": (["--image", first, "--end-image", last], (first, last)),
            "audio": (["--audio-file", str(track)], (None, None)),
        }[mode]

        captured = self._main(monkeypatch, tmp_path, ["-m", "h3", "--prompt", "a lake", "--reference", refs[0], *extra])

        assert captured["args"].reference_paths == refs
        assert (captured["args"].image_path, captured["args"].end_image_path) == frames

    def test_an_extension_takes_no_references_from_its_source_and_gives_no_warning(self, monkeypatch, tmp_path):
        captured = self._main(monkeypatch, tmp_path, ["-m", "h3", "--extend", "clip.mp4", "--prompt", "a lake"], source=_cli_source())

        assert captured["args"].reference_paths == []
        assert "references" not in captured["backend"].load_model.call_args.kwargs
        assert not any("reference" in message.lower() for message in captured["warnings"])

    def test_more_references_than_the_model_takes_are_refused_before_the_model_loads(self, monkeypatch, tmp_path):
        refs = self._references(tmp_path, 10)
        backend = MagicMock()

        with pytest.raises(SystemExit, match="2"):
            self._main(monkeypatch, tmp_path, ["-m", "h3", "--prompt", "a lake", "--reference", ",".join(refs)], backend=backend)

        backend.load_model.assert_not_called()

    def test_a_missing_reference_file_is_refused_before_the_model_loads(self, monkeypatch, tmp_path):
        backend = MagicMock()
        gone = str(tmp_path / "gone.png")

        with pytest.raises(SystemExit, match="2"):
            self._main(monkeypatch, tmp_path, ["-m", "h3", "--prompt", "a lake", "--reference", gone], backend=backend)

        backend.load_model.assert_not_called()

    def test_a_reference_that_is_not_an_image_is_refused(self, monkeypatch, tmp_path):
        text = tmp_path / "notes.txt"
        text.write_text("x")

        with pytest.raises(SystemExit, match="2"):
            self._main(monkeypatch, tmp_path, ["-m", "h3", "--prompt", "a lake", "--reference", str(text)])

    def test_a_model_that_takes_no_references_refuses_them(self, monkeypatch, tmp_path):
        refs = self._references(tmp_path, 1)
        backend = MagicMock()

        with pytest.raises(SystemExit, match="2"):
            self._main(monkeypatch, tmp_path, ["-m", "ltx-8", "--prompt", "a lake", "--reference", refs[0]], family="ltx", backend=backend)

        backend.load_model.assert_not_called()

    def test_h3_without_an_end_image_leaves_it_unset(self, monkeypatch, tmp_path):
        first, _last = self._images(tmp_path)

        captured = self._main(monkeypatch, tmp_path, ["-m", "h3", "--prompt", "a lake", "--image", first])

        assert captured["args"].end_image_path is None

    def test_the_upscale_is_passed_to_the_h3_load(self, monkeypatch, tmp_path):
        captured = self._main(monkeypatch, tmp_path, ["-m", "h3", "--prompt", "a lake", "--upscale", "2"])

        assert captured["backend"].load_model.call_args.kwargs["upscale"] is True

    def test_frames_follow_the_17k_plus_5_rule(self, monkeypatch, tmp_path):
        captured = self._main(monkeypatch, tmp_path, ["-m", "h3", "--prompt", "a lake"])

        assert captured["args"].num_frames == 56  # the patched defaults give 49: up to the next 17k+5

    def test_extend_frames_are_multiples_of_17(self, monkeypatch, tmp_path):
        captured = self._main(monkeypatch, tmp_path, ["--extend", "clip.mp4", "-m", "h3", "--extend-frames", "40"])

        assert captured["args"].extend_frames == 34


class TestVideoCliAudioTrack:
    """``--audio-file`` and ``--audio-start``: refusals at parse time, the sound rule and the length rule applied once before the model loads."""

    _H3 = make_ltx_info(family="h3", backend="h3", frame_alignment=17)

    @pytest.fixture(autouse=True)
    def _linux(self, monkeypatch):
        import zvisiongenerator.backends as backends_module

        monkeypatch.setattr(backends_module.sys, "platform", "linux")

    @staticmethod
    def _track(tmp_path, seconds=3.6, monkeypatch=None):
        """Return the path of a stand-in audio file whose probed length is *seconds*."""
        import zvisiongenerator.utils.audio_track as audio_track_module

        path = tmp_path / "voice.mp3"
        path.write_bytes(b"x")
        monkeypatch.setattr(audio_track_module, "probe_track_seconds", lambda _path: seconds)
        return str(path)

    def _main(self, monkeypatch, tmp_path, argv, *, family="ltx", **options):
        info = self._H3 if family == "h3" else make_ltx_info()
        options.setdefault("config", load_config())
        return _run_cli(monkeypatch, tmp_path, argv, backend=options.pop("backend", None) or MagicMock(), detect=lambda _model: info, **options)

    def test_the_main_flow_sets_the_track_the_runner_builds_the_request_from(self, monkeypatch, tmp_path):
        track = self._track(tmp_path, monkeypatch=monkeypatch)

        captured = self._main(monkeypatch, tmp_path, ["-m", "ltx-8", "--prompt", "a lake", "--audio-file", track, "--audio-start", "1.0"])

        assert (captured["args"].audio_track.path, captured["args"].audio_track.start) == (track, 1.0)

    def test_a_video_file_passes_as_the_track(self, monkeypatch, tmp_path):
        import zvisiongenerator.utils.audio_track as audio_track_module

        clip = tmp_path / "clip.mp4"
        clip.write_bytes(b"x")
        monkeypatch.setattr(audio_track_module, "probe_track_seconds", lambda _path: 3.6)

        captured = self._main(monkeypatch, tmp_path, ["-m", "ltx-8", "--prompt", "a lake", "--audio-file", str(clip)])

        assert captured["args"].audio_track.path == str(clip)

    def test_the_start_defaults_to_the_beginning(self, monkeypatch, tmp_path):
        track = self._track(tmp_path, monkeypatch=monkeypatch)

        captured = self._main(monkeypatch, tmp_path, ["-m", "ltx-8", "--prompt", "a lake", "--audio-file", track])

        assert captured["args"].audio_track.start == 0.0

    @pytest.mark.parametrize(
        ("extra", "message"),
        [
            (["--audio-start", "2"], "--audio-start needs --audio-file"),
            (["--audio-file", "voice.mp3", "--audio-start", "-1"], "--audio-start must be"),
            (["--audio-file", "voice.mp3", "--audio-start", "nan"], "--audio-start must be"),
            (["--audio-file", " "], "--audio-file needs a path"),
        ],
    )
    def test_a_bad_option_is_refused_at_parse_time(self, monkeypatch, tmp_path, capsys, extra, message):
        backend = MagicMock()

        with pytest.raises(SystemExit, match="2"):
            self._main(monkeypatch, tmp_path, ["-m", "ltx-8", "--prompt", "a lake", *extra], backend=backend)

        assert message in capsys.readouterr().err
        backend.load_model.assert_not_called()

    def test_a_missing_track_file_is_refused_before_the_model_loads(self, monkeypatch, tmp_path, capsys):
        backend = MagicMock()

        with pytest.raises(SystemExit, match="2"):
            self._main(monkeypatch, tmp_path, ["-m", "ltx-8", "--prompt", "a lake", "--audio-file", str(tmp_path / "gone.mp3")], backend=backend)

        assert "Audio track not found" in capsys.readouterr().err
        backend.load_model.assert_not_called()

    def test_a_file_that_is_not_audio_says_it_cannot_be_read(self, monkeypatch, tmp_path, capsys):
        import zvisiongenerator.utils.audio_track as audio_track_module

        notes = tmp_path / "notes.mp3"
        notes.write_text("hello")
        monkeypatch.setattr(audio_track_module, "probe_track_seconds", MagicMock(side_effect=ValueError(audio_track_module.TRACK_UNREADABLE)))
        backend = MagicMock()

        with pytest.raises(SystemExit, match="2"):
            self._main(monkeypatch, tmp_path, ["-m", "ltx-8", "--prompt", "a lake", "--audio-file", str(notes)], backend=backend)

        assert "Can't read the audio track" in capsys.readouterr().err
        backend.load_model.assert_not_called()

    def test_a_family_without_the_capability_refuses_a_track(self, monkeypatch, tmp_path, capsys):
        track = self._track(tmp_path, monkeypatch=monkeypatch)
        config = load_config()
        data = metadata_copy()
        data["video_families"]["ltx"]["capabilities"]["audio_track"] = False
        use_model_metadata(monkeypatch, tmp_path, data)
        backend = MagicMock()

        with pytest.raises(SystemExit, match="2"):
            self._main(monkeypatch, tmp_path, ["-m", "ltx-8", "--prompt", "a lake", "--audio-file", track], config=config, backend=backend)

        assert "can't follow an audio track" in capsys.readouterr().err
        backend.load_model.assert_not_called()

    def test_h3_refuses_an_upscale_with_a_track(self, monkeypatch, tmp_path, capsys):
        track = self._track(tmp_path, monkeypatch=monkeypatch)
        backend = MagicMock()

        with pytest.raises(SystemExit, match="2"):
            self._main(monkeypatch, tmp_path, ["-m", "h3", "--prompt", "a lake", "--upscale", "2", "--audio-file", track], family="h3", backend=backend)

        assert "can't upscale a clip made from your track" in capsys.readouterr().err
        backend.load_model.assert_not_called()

    def test_ltx_upscales_a_clip_made_from_a_track(self, monkeypatch, tmp_path):
        track = self._track(tmp_path, monkeypatch=monkeypatch)

        captured = self._main(monkeypatch, tmp_path, ["-m", "ltx-8", "--prompt", "a lake", "--upscale", "2", "--audio-file", track])

        assert (captured["args"].upscale, captured["args"].audio_track is not None) == (2, True)

    def test_the_track_overrides_no_audio(self, monkeypatch, tmp_path):
        track = self._track(tmp_path, monkeypatch=monkeypatch)

        with_track = self._main(monkeypatch, tmp_path, ["-m", "ltx-8", "--prompt", "a lake", "--no-audio", "--audio-file", track])
        without = self._main(monkeypatch, tmp_path, ["-m", "ltx-8", "--prompt", "a lake", "--no-audio"])

        assert with_track["args"].no_audio is False
        assert without["args"].no_audio is True

    def test_a_clip_keeps_the_requested_frames_when_the_track_runs_out_first(self, monkeypatch, tmp_path):
        track = self._track(tmp_path, 3.6, monkeypatch)

        captured = self._main(monkeypatch, tmp_path, ["-m", "ltx-8", "--prompt", "a lake", "--audio-file", track], default_frames=121)

        assert captured["args"].num_frames == 121

    def test_an_extension_continues_the_track_its_source_followed_from_where_it_ended(self, monkeypatch, tmp_path):
        track = self._track(tmp_path, 60.0, monkeypatch)
        source = _cli_source(audio_track_path=track, audio_track_end=12.5)

        captured = self._main(monkeypatch, tmp_path, ["--extend", "clip.mp4", "-m", "ltx-8", "--audio-file", track], source=source)

        assert captured["args"].audio_track.start == 12.5

    def test_an_extension_from_a_point_continues_the_track_from_where_the_kept_part_ends(self, monkeypatch, tmp_path):
        track = self._track(tmp_path, 60.0, monkeypatch)
        source = _cli_source(audio_track_path=track, audio_track_end=12.5)  # 120 frames at 24 fps; a point at 2.5 s keeps 61 of them

        captured = self._main(monkeypatch, tmp_path, ["--extend", "clip.mp4", "-m", "ltx-8", "--audio-file", track, "--extend-from", "2.5"], source=source)

        assert captured["args"].audio_track.start == pytest.approx(12.5 - 59 / 24)

    def test_the_start_cannot_move_before_the_start_of_the_track(self, monkeypatch, tmp_path):
        track = self._track(tmp_path, 60.0, monkeypatch)
        source = _cli_source(audio_track_path=track, audio_track_end=1.0)

        captured = self._main(monkeypatch, tmp_path, ["--extend", "clip.mp4", "-m", "ltx-8", "--audio-file", track, "--extend-from", "2.5"], source=source)

        assert captured["args"].audio_track.start == 0.0

    def test_an_explicit_start_wins_over_where_the_source_ended(self, monkeypatch, tmp_path):
        track = self._track(tmp_path, 60.0, monkeypatch)
        source = _cli_source(audio_track_path=track, audio_track_end=12.5)

        captured = self._main(monkeypatch, tmp_path, ["--extend", "clip.mp4", "-m", "ltx-8", "--audio-file", track, "--audio-start", "0"], source=source)

        assert captured["args"].audio_track.start == 0.0


class TestEstimatedTimeLine:
    """The H3 run prints its estimated time, labelled as estimated, on a discrete and on a unified budget."""

    _DISCRETE = MemoryBudget(10 * 1024**3, system_bytes=30 * 1024**3)
    _UNIFIED = MemoryBudget(24 * 1024**3, unified_bytes=32 * 1024**3)

    def _args(self, **overrides):
        import argparse

        values = dict(
            model="MiniMaxAI/MiniMax-H3",
            upscale=None,
            model_name="h3",
            model_family="h3",
            width=864,
            height=480,
            num_frames=124,
            low_memory=True,
            steps=8,
            image_path=None,
            extend_source=None,
            lora_paths=None,
            auto_chain=False,
            end_image_path=None,
        )
        values.update(overrides)
        return argparse.Namespace(**values)

    def _run(self, monkeypatch, budget, args):
        monkeypatch.setattr(video_cli, "accelerator_memory_budget_or_none", lambda: budget)
        video_cli._warn_if_memory_tight(args, extending=args.extend_source is not None, config=video_config())

    def test_the_line_names_the_size_the_frames_and_the_estimated_minutes(self, monkeypatch, capsys):
        self._run(monkeypatch, self._DISCRETE, self._args())

        out = capsys.readouterr().out
        assert "864x480" in out and "124 frames" in out and "estimated" in out

    def test_a_unified_budget_prints_the_line_too(self, monkeypatch, capsys):
        self._run(monkeypatch, self._UNIFIED, self._args(width=768, height=448))

        out = capsys.readouterr().out
        assert "768x448" in out and "124 frames" in out and "estimated" in out

    def test_an_extension_estimates_the_window_in_num_frames(self, monkeypatch, capsys):
        self._run(monkeypatch, self._DISCRETE, self._args(extend_source=make_extend_source(), extend_frames=34, num_frames=56))

        assert "864x480, 56 frames" in capsys.readouterr().out

    def test_the_judge_is_asked_with_the_mode_and_steps_of_the_run(self, monkeypatch):
        judge = MagicMock(return_value=_verdict())
        monkeypatch.setattr(video_cli, "judge", judge)

        for budget_args in (self._args(steps=4, image_path="a.png"), self._args(extend_source=make_extend_source(), extend_frames=34, num_frames=56), self._args(steps=None)):
            self._run(monkeypatch, self._DISCRETE, budget_args)

        jobs = [call.args[0] for call in judge.call_args_list]
        assert [(job.mode, job.forwards, job.frames) for job in jobs] == [("i2v", 4, 124), ("extend", 8, 56), ("t2v", 8, 124)]

    def test_the_judge_knows_whether_the_upscale_pauses_for_review(self, monkeypatch):
        judge = MagicMock(return_value=_verdict())
        monkeypatch.setattr(video_cli, "judge", judge)

        for review in (True, False, None):
            self._run(monkeypatch, self._DISCRETE, self._args(review=review, upscale=2))

        assert [call.args[0].review for call in judge.call_args_list] == [True, False, False]

    @pytest.mark.parametrize("family", ["ltx", "h3"])
    def test_the_judge_is_told_the_size_of_the_runs_lora_files(self, monkeypatch, tmp_path, family):
        judge = MagicMock(return_value=_verdict())
        monkeypatch.setattr(video_cli, "judge", judge)
        monkeypatch.setattr("zvisiongenerator.utils.video_memory_job.resolve_ltx_weights", MagicMock(return_value=ResolvedWeights(MemoryWeights(), family="ltx")))
        first, second = tmp_path / "a.safetensors", tmp_path / "b.safetensors"
        first.write_bytes(b"x" * 300)
        second.write_bytes(b"y" * 45)

        self._run(monkeypatch, self._DISCRETE, self._args(model_family=family, lora_paths=[str(first), str(second)]))

        assert judge.call_args.args[0].lora_bytes == 345

    def test_ltx_prints_no_time_line(self, monkeypatch, capsys):
        monkeypatch.setattr(video_cli, "judge", MagicMock(return_value=_verdict()))
        monkeypatch.setattr("zvisiongenerator.utils.video_memory_job.resolve_ltx_weights", MagicMock(return_value=ResolvedWeights(MemoryWeights(), family="ltx")))

        self._run(monkeypatch, self._DISCRETE, self._args(model_family="ltx"))

        assert capsys.readouterr().out == ""

    def test_the_h3_warning_names_the_clip_and_gives_no_low_memory_advice(self, monkeypatch):
        with pytest.warns(UserWarning) as caught:
            self._run(monkeypatch, MemoryBudget(10 * 1024**3, system_bytes=16 * 1024**3), self._args(width=1920, height=1088, num_frames=345))

        message = str(caught[0].message)
        assert message.startswith("Memory for this clip (14.4 s · 1920×1088):")
        assert "Low memory" not in message and "ltx" not in message
        assert "Continuing." in message

    def test_a_too_large_clip_that_parts_would_fit_names_the_flag(self, monkeypatch):
        limits = MemoryLimits(new=161, extend=121).install(monkeypatch)
        monkeypatch.setattr(video_cli, "judge", limits.judge)

        with pytest.warns(UserWarning) as caught:
            self._run(monkeypatch, self._DISCRETE, self._args(num_frames=481))

        assert str(caught[0].message).endswith("Try --auto-chain to make it in parts.")


class TestVideoCliExitStatus:
    """``main()`` exits non-zero exactly when the batch reports that every clip failed."""

    _argv = ("-m", "ltx-8", "--prompt", "a dog")

    def test_a_batch_where_every_clip_failed_exits_2_with_the_reason(self, monkeypatch, tmp_path, capsys):
        with pytest.raises(SystemExit, match="2"):
            _run_cli(monkeypatch, tmp_path, list(self._argv), backend=MagicMock(), run_result="CUDA out of memory")

        assert "CUDA out of memory" in capsys.readouterr().err

    def test_a_batch_that_produced_a_clip_or_was_stopped_exits_0(self, monkeypatch, tmp_path):
        _run_cli(monkeypatch, tmp_path, list(self._argv), backend=MagicMock(), run_result=None)


def _by_mode_judge(*, clip: int, extend: int):
    """Return a judge that fits a clip of at most *clip* frames and an extension window of at most *extend*, and grades anything longer Too large."""
    caps = {"t2v": clip, "i2v": clip, "extend": extend}

    def judge(job, *_):
        return _verdict("fits" if job.frames <= caps[job.mode] else "too_large")

    return judge


class TestVideoCliAutoChain:
    """``--auto-chain`` is the Web UI's Auto chain: a job that grades Too large is made in the parts of the Web UI's plan or as one clip with the reason, and the warning points at the flag."""

    _main = TestVideoCliExtend._main
    _source = staticmethod(_cli_source)
    _CLIP = ["-m", "ltx-8", "--prompt", "a dog"]
    _EXTEND = ["--extend", "clip.mp4", "--extend-frames", "480"]

    @staticmethod
    def _too_large_beyond(*, clip: int, extend: int):
        """Return the options that make a 481-frame clip Too large as set and give the engine its limits for a clip and an extension window."""
        judge = _by_mode_judge(clip=clip, extend=extend)
        return {"default_frames": 481, "memory": judge, "chain_judge": judge}

    def test_the_flag_is_a_switch_that_is_off_by_default(self):
        parser = _build_video_parser()

        assert parser.parse_args(["-m", "m"]).auto_chain is False
        assert parser.parse_args(["-m", "m", "--auto-chain"]).auto_chain is True

    def test_next_part_repeats_and_keeps_empty_places(self):
        parser = _build_video_parser()

        assert parser.parse_args(["-m", "m"]).next_parts is None
        assert parser.parse_args(["-m", "m", "--next-part", "a", "--next-part", "", "--next-part", "b"]).next_parts == ["a", "", "b"]

    def test_next_parts_of_a_job_made_in_parts_are_cleaned(self, monkeypatch, tmp_path):
        options = self._too_large_beyond(clip=161, extend=121)
        captured = self._main(monkeypatch, tmp_path, [*self._CLIP, "--auto-chain", "--next-part", " a ", "--next-part", "", "--next-part", "b", "--next-part", " "], **options)

        assert captured["args"].video_parts
        assert captured["args"].next_parts == ("a", "", "b")

    @pytest.mark.parametrize("extra", [["--auto-chain"], []], ids=["one-clip", "no-flag"])
    def test_next_parts_of_a_job_made_in_one_clip_are_unused_and_print_nothing(self, monkeypatch, tmp_path, capsys, extra):
        captured = self._main(monkeypatch, tmp_path, [*self._CLIP, *extra, "--next-part", "a", "--next-part", "b"], default_frames=481, chain_judge=lambda *_: _verdict("fits"))

        assert not hasattr(captured["args"], "video_parts")
        assert "next-part" not in capsys.readouterr().out

    def test_no_next_parts_print_no_note(self, monkeypatch, tmp_path, capsys):
        captured = self._main(monkeypatch, tmp_path, self._CLIP)

        assert captured["args"].next_parts == ()
        assert "next-part" not in capsys.readouterr().out

    _LONE_ACTION = "have no action"

    def test_a_chain_with_a_lone_prompt_and_no_enhance_says_once_that_later_parts_get_the_scene_only(self, monkeypatch, tmp_path, capsys):
        options = self._too_large_beyond(clip=161, extend=121)

        self._main(monkeypatch, tmp_path, [*self._CLIP, "--auto-chain"], **options)

        out = capsys.readouterr().out
        assert out.count(self._LONE_ACTION) == 1
        assert "Parts 2-5 have no action" in out

    def test_the_lone_prompt_line_has_a_form_for_two_parts_and_a_range_form_for_more(self):
        def note(count):
            args = Namespace(video_parts=tuple(ExtendPart(80, 80) for _ in range(count)), idea=False, enhance=None, next_parts=(), prompt="She walks.", scene=None)
            return video_cli._lone_action_note(args)

        two, three, five = note(2), note(3), note(5)
        assert "2-" not in two
        assert "2-3" in three and "2-5" in five
        assert two != three
        assert note(1) is None

    @pytest.mark.parametrize("count", [2, 3])
    def test_the_lone_prompt_line_depends_on_whether_the_job_has_a_scene(self, count):
        def note(scene):
            args = Namespace(video_parts=(ExtendPart(80, 80),) * count, idea=False, enhance=None, next_parts=(), prompt="She walks.", scene=scene)
            return video_cli._lone_action_note(args)

        with_scene, without_scene = note("A street."), note(None)
        assert with_scene is not None and without_scene is not None
        assert with_scene != without_scene
        assert note("  ") == without_scene

    @pytest.mark.parametrize(
        "extra",
        [
            pytest.param(["--next-part", "She sits."], id="a-next-part"),
            pytest.param(["--enhance"], id="enhance"),
            pytest.param(["--enhance-note", "rainy"], id="enhance-note"),
        ],
    )
    def test_the_lone_prompt_line_is_not_printed_when_later_parts_get_text_or_are_enhanced(self, monkeypatch, tmp_path, capsys, extra):
        monkeypatch.setattr(video_cli, "run_preflight", MagicMock(return_value=MagicMock(cancelled=False, has_rewrites=False)))
        self._main(monkeypatch, tmp_path, [*self._CLIP, "--auto-chain", *extra], **self._too_large_beyond(clip=161, extend=121))

        assert self._LONE_ACTION not in capsys.readouterr().out

    def test_a_next_part_left_empty_still_counts_as_a_lone_prompt(self, monkeypatch, tmp_path, capsys):
        self._main(monkeypatch, tmp_path, [*self._CLIP, "--auto-chain", "--next-part", ""], **self._too_large_beyond(clip=161, extend=121))

        assert capsys.readouterr().out.count(self._LONE_ACTION) == 1

    def test_a_scene_only_chain_and_a_one_clip_job_print_no_lone_prompt_line(self, monkeypatch, tmp_path, capsys):
        self._main(monkeypatch, tmp_path, ["-m", "ltx-8", "--scene", "A rainy street.", "--auto-chain"], **self._too_large_beyond(clip=161, extend=121))
        self._main(monkeypatch, tmp_path, [*self._CLIP, "--auto-chain"], default_frames=481, chain_judge=lambda *_: _verdict("fits"))

        assert self._LONE_ACTION not in capsys.readouterr().out

    def test_a_prompts_file_chain_without_enhance_says_once_that_later_parts_have_no_action(self, monkeypatch, tmp_path, capsys):
        prompts = tmp_path / "mine.yaml"
        prompts.write_text("s:\n  - prompt: one\n  - prompt: two\n")

        self._main(monkeypatch, tmp_path, ["-m", "ltx-8", "-p", str(prompts), "--auto-chain"], **self._too_large_beyond(clip=161, extend=121))

        out = capsys.readouterr().out
        assert out.count(self._LONE_ACTION) == 1
        assert "Parts 2-5 have no action" in out

    def test_a_prompts_file_chain_with_enhance_or_in_one_clip_prints_no_lone_prompt_line(self, monkeypatch, tmp_path, capsys):
        prompts = tmp_path / "mine.yaml"
        prompts.write_text("s:\n  - prompt: one\n")
        monkeypatch.setattr(video_cli, "run_preflight", MagicMock(return_value=MagicMock(cancelled=False, has_rewrites=False)))

        self._main(monkeypatch, tmp_path, ["-m", "ltx-8", "-p", str(prompts), "--auto-chain", "--enhance"], **self._too_large_beyond(clip=161, extend=121))
        self._main(monkeypatch, tmp_path, ["-m", "ltx-8", "-p", str(prompts), "--auto-chain"], default_frames=481, chain_judge=lambda *_: _verdict("fits"))

        assert self._LONE_ACTION not in capsys.readouterr().out

    def test_next_part_is_refused_with_a_prompts_file(self, monkeypatch, tmp_path, capsys):
        prompts = tmp_path / "mine.yaml"
        prompts.write_text("s:\n  - prompt: one\n")

        with pytest.raises(SystemExit, match="2"):
            self._main(monkeypatch, tmp_path, ["-m", "ltx-8", "-p", str(prompts), "--auto-chain", "--next-part", "a"])

        assert "--next-part can't be used with a prompts file" in capsys.readouterr().err

    def test_next_part_is_refused_with_the_default_prompts_file(self, monkeypatch, tmp_path, capsys):
        (tmp_path / "prompts.yaml").write_text("s:\n  - prompt: one\n")

        with pytest.raises(SystemExit, match="2"):
            self._main(monkeypatch, tmp_path, ["-m", "ltx-8", "--auto-chain", "--next-part", "a"])

        assert "--next-part can't be used with a prompts file" in capsys.readouterr().err

    def test_next_part_is_allowed_in_an_inline_run_with_only_a_scene(self, monkeypatch, tmp_path):
        captured = self._main(monkeypatch, tmp_path, ["-m", "ltx-8", "--scene", "A rainy street.", "--auto-chain", "--next-part", "She sits."], **self._too_large_beyond(clip=161, extend=121))

        assert captured["args"].next_parts == ("She sits.",)

    def test_next_part_is_refused_with_an_idea(self, monkeypatch, tmp_path, capsys):
        with pytest.raises(SystemExit, match="2"):
            self._main(monkeypatch, tmp_path, ["-m", "ltx-8", "--idea", "a fox", "--auto-chain", "--next-part", "a"])

        assert "--next-part" in capsys.readouterr().err

    def test_a_too_large_prompts_file_job_is_made_in_parts(self, monkeypatch, tmp_path):
        prompts = tmp_path / "mine.yaml"
        prompts.write_text("s:\n  - prompt: one\n  - prompt: two\n")

        captured = self._main(monkeypatch, tmp_path, ["-m", "ltx-8", "-p", str(prompts), "--auto-chain"], **self._too_large_beyond(clip=161, extend=121))

        assert len(captured["args"].video_parts) > 1
        assert captured["args"].num_frames == captured["args"].video_parts[0].window
        assert captured["args"].next_parts == ()

    def test_a_prompts_file_job_that_is_not_too_large_says_nothing_about_parts(self, monkeypatch, tmp_path, capsys):
        prompts = tmp_path / "mine.yaml"
        prompts.write_text("s:\n  - prompt: one\n")

        self._main(monkeypatch, tmp_path, ["-m", "ltx-8", "-p", str(prompts), "--auto-chain"], default_frames=481, chain_judge=lambda *_: _verdict("fits"))

        assert "Auto chain:" not in capsys.readouterr().out

    def test_the_too_large_hint_offers_auto_chain_for_a_prompts_file(self, monkeypatch, tmp_path):
        prompts = tmp_path / "mine.yaml"
        prompts.write_text("s:\n  - prompt: one\n")

        captured = self._main(monkeypatch, tmp_path, ["-m", "ltx-8", "-p", str(prompts)], verdict=_TOO_LARGE, default_frames=481, chain_judge=_by_mode_judge(clip=161, extend=121))

        (warning,) = captured["memory_warnings"]
        assert "--auto-chain" in warning

    def test_without_the_flag_a_too_large_job_runs_as_it_is(self, monkeypatch, tmp_path):
        captured = self._main(monkeypatch, tmp_path, self._CLIP, **self._too_large_beyond(clip=161, extend=121))

        assert not hasattr(captured["args"], "video_parts")
        assert captured["args"].num_frames == 481
        assert captured["backend"].load_model.call_args.kwargs["also_extend"] is False

    @pytest.mark.parametrize("status", ["fits", "tight"])
    def test_a_job_that_is_not_too_large_is_one_clip(self, monkeypatch, tmp_path, status):
        captured = self._main(monkeypatch, tmp_path, [*self._CLIP, "--auto-chain"], default_frames=481, chain_judge=lambda *_: _verdict(status))

        assert not hasattr(captured["args"], "video_parts")
        assert captured["args"].num_frames == 481
        assert captured["backend"].load_model.call_args.kwargs["also_extend"] is False

    def test_a_too_large_new_clip_is_the_plan_the_web_ui_makes(self, monkeypatch, tmp_path, capsys):
        from zvisiongenerator.utils.config import video_family
        from zvisiongenerator.utils.video_parts import plan_new

        captured = self._main(monkeypatch, tmp_path, [*self._CLIP, "--auto-chain"], **self._too_large_beyond(clip=161, extend=121))
        assert "Auto chain: 5 parts, each continuing the last." in capsys.readouterr().out

        args = captured["args"]
        family = video_family(video_config(), "ltx")
        assert args.video_parts == plan_new(481, family, lambda frames: frames <= 161, lambda frames: frames <= 121)
        assert [part.frames for part in args.video_parts] == [161, 96, 96, 96, 32]
        assert args.num_frames == 161
        load = captured["backend"].load_model.call_args.kwargs
        assert (load["mode"], load["also_extend"]) == ("t2v", True)
        assert is_new_chain(args)
        assert captured["memory_warnings"] == []

    def test_a_job_whose_shortest_part_is_too_large_is_one_clip_and_says_why(self, monkeypatch, tmp_path, capsys):
        judge = _by_mode_judge(clip=10, extend=10)

        captured = self._main(monkeypatch, tmp_path, [*self._CLIP, "--auto-chain"], default_frames=481, memory=judge, chain_judge=judge)

        assert not hasattr(captured["args"], "video_parts")
        assert captured["args"].num_frames == 481
        assert "Even the shortest part is too large for this computer, so this runs as one clip." in capsys.readouterr().out

    def test_a_part_that_grades_tight_is_made_and_one_that_is_too_large_is_not(self, monkeypatch, tmp_path):
        def judge(job, *_):
            return _verdict("fits" if job.frames <= 121 else "tight" if job.frames <= 177 else "too_large")

        captured = self._main(monkeypatch, tmp_path, [*self._CLIP, "--auto-chain"], default_frames=481, memory=judge, chain_judge=judge)

        parts = captured["args"].video_parts
        assert parts[0].frames == 177
        assert all(part.window <= 177 for part in parts)

    def test_a_too_large_h3_clip_is_the_plan_the_web_ui_makes_and_loads_one_handle(self, monkeypatch, tmp_path):
        from zvisiongenerator.utils.config import video_family
        from zvisiongenerator.utils.video_parts import plan_new

        h3_info = make_ltx_info(family="h3", backend="h3", frame_alignment=17)
        judge = _by_mode_judge(clip=158, extend=124)
        captured = self._main(
            monkeypatch,
            tmp_path,
            ["-m", "h3", "--prompt", "a dog", "--auto-chain"],
            default_frames=481,
            memory=judge,
            chain_judge=judge,
            detect=lambda _model: h3_info,
            config=_H3_CONFIG,
            resolve=_h3_repo,
            local_models=None,
        )

        args = captured["args"]
        family = video_family(_H3_CONFIG, "h3")
        assert args.video_parts == plan_new(481, family, lambda frames: frames <= 158, lambda frames: frames <= 124)
        assert len(args.video_parts) == 5 and args.video_parts[0].frames == args.num_frames == 158
        load = captured["backend"].load_model.call_args.kwargs
        assert (load["mode"], load["also_extend"]) == ("t2v", True)
        assert is_new_chain(args)

    def test_a_too_large_extension_is_split_into_the_fewest_extends_that_fit(self, monkeypatch, tmp_path):
        options = {"source": self._source(frame_count=120), **self._too_large_beyond(clip=1000, extend=121)}
        captured = self._main(monkeypatch, tmp_path, [*self._EXTEND, "--auto-chain"], **options)

        args = captured["args"]
        assert [part.frames for part in args.video_parts] == [96] * 5
        assert (args.extend_frames, args.num_frames) == (480, args.video_parts[0].window)
        assert captured["backend"].load_model.call_args.kwargs["also_extend"] is False
        assert not is_new_chain(args)
        assert captured["memory_warnings"] == []

    def test_an_extension_that_fits_is_one_extend(self, monkeypatch, tmp_path):
        options = {"source": self._source(frame_count=120), "memory": _by_mode_judge(clip=1000, extend=1000), "chain_judge": _by_mode_judge(clip=1000, extend=1000)}
        captured = self._main(monkeypatch, tmp_path, [*self._EXTEND, "--auto-chain"], **options)

        assert not hasattr(captured["args"], "video_parts")

    @staticmethod
    def _by_low_memory_judge(*, off: int, on: int, extend: int = 121):
        """Return a judge whose New clip fits *off* frames with Low memory off and *on* with it on, and whose Extend window fits *extend*."""

        def judge(job, *_):
            limit = extend if job.mode == "extend" else on if job.low_memory else off
            return _verdict("fits" if job.frames <= limit else "too_large")

        return judge

    def test_low_memory_is_left_off_and_the_job_is_chained_at_that_level(self, monkeypatch, tmp_path):
        judge = self._by_low_memory_judge(off=161, on=481)

        captured = self._main(monkeypatch, tmp_path, [*self._CLIP, "--no-low-memory", "--auto-chain"], memory=judge, chain_judge=judge, default_frames=481)

        assert captured["args"].low_memory is False
        assert captured["backend"].load_model.call_args.kwargs["low_memory"] is False
        assert [part.frames for part in captured["args"].video_parts] == [161, 96, 96, 96, 32]

    def test_low_memory_off_that_has_no_part_but_would_with_it_on_names_the_flag(self, monkeypatch, tmp_path, capsys):
        judge = self._by_low_memory_judge(off=17, on=481)

        captured = self._main(monkeypatch, tmp_path, [*self._CLIP, "--no-low-memory", "--auto-chain"], memory=judge, chain_judge=judge, default_frames=481)

        assert captured["args"].low_memory is False
        assert not hasattr(captured["args"], "video_parts")
        assert "Auto chain: use --low-memory to make it fit; this runs as one clip." in capsys.readouterr().out

    def test_low_memory_stays_off_when_turning_it_on_would_not_help_and_the_job_is_chained(self, monkeypatch, tmp_path):
        captured = self._main(
            monkeypatch,
            tmp_path,
            [*self._CLIP, "--no-low-memory", "--auto-chain"],
            by_low_memory={True: _TOO_LARGE, False: _TOO_LARGE},
            **self._too_large_beyond(clip=161, extend=121),
        )

        assert captured["args"].low_memory is False
        assert len(captured["args"].video_parts) == 5

    def test_low_memory_already_on_is_not_flipped_and_the_job_is_chained(self, monkeypatch, tmp_path):
        captured = self._main(
            monkeypatch,
            tmp_path,
            [*self._CLIP, "--auto-chain"],
            by_low_memory={True: _TOO_LARGE, False: _verdict("fits")},
            **self._too_large_beyond(clip=161, extend=121),
        )

        assert captured["args"].low_memory is True
        assert len(captured["args"].video_parts) == 5

    def test_a_clip_with_a_last_frame_cannot_be_split_and_runs_as_one_clip(self, monkeypatch, tmp_path, capsys):
        (tmp_path / "a.png").write_bytes(b"x")
        (tmp_path / "b.png").write_bytes(b"x")
        extra = ["--image", str(tmp_path / "a.png"), "--end-image", str(tmp_path / "b.png")]

        captured = self._main(monkeypatch, tmp_path, [*self._CLIP, *extra, "--auto-chain"], **self._too_large_beyond(clip=161, extend=121))

        assert not hasattr(captured["args"], "video_parts")
        assert captured["backend"].load_model.call_args.kwargs["also_extend"] is False
        # The reason is worded with the command line's flag, not the Web UI's switch.
        line = next(line for line in capsys.readouterr().out.splitlines() if line.startswith("Auto chain:"))
        assert "--end-image" in line and "runs as one clip" in line

    def test_an_upscaled_clip_is_made_in_parts_and_stays_upscaled(self, monkeypatch, tmp_path):
        captured = self._main(monkeypatch, tmp_path, [*self._CLIP, "--upscale", "2", "--auto-chain"], **self._too_large_beyond(clip=161, extend=121))

        assert [part.frames for part in captured["args"].video_parts] == [161, 96, 96, 96, 32]
        assert captured["args"].upscale == 2
        assert captured["backend"].load_model.call_args.kwargs["also_extend"] is True
        assert captured["backend"].load_model.call_args.kwargs["upscale"] is True

    def test_a_clip_whose_shortest_part_does_not_fit_runs_as_one_clip(self, monkeypatch, tmp_path):
        captured = self._main(monkeypatch, tmp_path, [*self._CLIP, "--auto-chain"], **self._too_large_beyond(clip=17, extend=17))

        assert not hasattr(captured["args"], "video_parts")
        assert captured["args"].num_frames == 481

    def test_an_extension_whose_shortest_part_does_not_fit_runs_as_one_extend(self, monkeypatch, tmp_path):
        options = {"source": self._source(frame_count=120), **self._too_large_beyond(clip=1000, extend=17)}
        captured = self._main(monkeypatch, tmp_path, [*self._EXTEND, "--auto-chain"], **options)

        assert not hasattr(captured["args"], "video_parts")
        assert captured["args"].extend_frames == 480

    def test_a_family_that_cannot_extend_runs_a_new_clip_as_one_clip(self, monkeypatch, tmp_path):
        monkeypatch.setattr("zvisiongenerator.utils.auto_chain.unsupported_video_request", lambda *_args, extend, **_kwargs: "LTX can't extend a clip." if extend else None)

        captured = self._main(monkeypatch, tmp_path, [*self._CLIP, "--auto-chain"], **self._too_large_beyond(clip=161, extend=121))

        assert not hasattr(captured["args"], "video_parts")
        assert captured["args"].num_frames == 481

    @pytest.mark.parametrize("options", [{"weights": False}, {"budget": MemoryBudget(0)}])
    def test_without_a_memory_estimate_it_runs_as_one_clip(self, monkeypatch, tmp_path, capsys, options):
        captured = self._main(monkeypatch, tmp_path, [*self._CLIP, "--auto-chain"], default_frames=481, **options)

        assert not hasattr(captured["args"], "video_parts")
        assert captured["args"].num_frames == 481
        assert "Auto chain: No memory estimate" in capsys.readouterr().out

    def test_the_longest_part_is_a_number_of_seconds_that_is_off_by_default(self):
        parser = _build_video_parser()

        assert parser.parse_args(["-m", "m"]).longest_part is None
        assert parser.parse_args(["-m", "m", "--auto-chain", "--longest-part", "10.5"]).longest_part == 10.5

    @pytest.mark.parametrize(("extra", "message"), [([], "--longest-part needs --auto-chain"), (["--auto-chain", "--longest-part", "0"], "greater than 0")])
    def test_a_longest_part_without_auto_chain_or_without_seconds_is_refused(self, monkeypatch, tmp_path, capsys, extra, message):
        argv = [*self._CLIP, "--longest-part", "10"] if not extra else [*self._CLIP, *extra]

        with pytest.raises(SystemExit, match="2"):
            self._main(monkeypatch, tmp_path, argv)

        assert message in capsys.readouterr().err

    @pytest.mark.parametrize("value", ["-3", "nan", "inf"])
    def test_a_longest_part_that_is_not_a_positive_finite_number_is_refused(self, monkeypatch, tmp_path, capsys, value):
        with pytest.raises(SystemExit, match="2"):
            self._main(monkeypatch, tmp_path, [*self._CLIP, "--auto-chain", "--longest-part", value])

        assert "--longest-part must be a finite number" in capsys.readouterr().err

    def test_a_clip_that_fits_but_is_longer_than_the_cap_is_made_in_parts_and_prints_the_usual_line(self, monkeypatch, tmp_path, capsys):
        judge = _by_mode_judge(clip=1000, extend=1000)

        captured = self._main(monkeypatch, tmp_path, [*self._CLIP, "--auto-chain", "--longest-part", "10"], default_frames=481, memory=judge, chain_judge=judge)

        assert [part.frames for part in captured["args"].video_parts] == [241, 240]
        assert captured["args"].num_frames == 241
        assert "Auto chain: 2 parts, each continuing the last." in capsys.readouterr().out

    def test_an_h3_clip_of_481_frames_at_10_seconds_is_260_and_221(self, monkeypatch, tmp_path, capsys):
        import zvisiongenerator.backends as backends_module

        monkeypatch.setattr(backends_module.sys, "platform", "linux")
        judge = _by_mode_judge(clip=1000, extend=1000)

        captured = self._main(
            monkeypatch,
            tmp_path,
            ["-m", "h3", "--prompt", "a dog", "--auto-chain", "--longest-part", "10"],
            default_frames=481,
            memory=judge,
            chain_judge=judge,
            detect=lambda _model: make_ltx_info(family="h3", backend="h3", frame_alignment=17),
            config=_H3_CONFIG,
            resolve=_h3_repo,
            local_models=None,
        )

        assert [part.frames for part in captured["args"].video_parts] == [260, 221]
        assert "Auto chain: 2 parts, each continuing the last." in capsys.readouterr().out

    def test_a_clip_within_the_cap_is_one_clip(self, monkeypatch, tmp_path, capsys):
        judge = _by_mode_judge(clip=1000, extend=1000)

        captured = self._main(monkeypatch, tmp_path, [*self._CLIP, "--auto-chain", "--longest-part", "30"], default_frames=481, memory=judge, chain_judge=judge)

        assert not hasattr(captured["args"], "video_parts")
        assert "Auto chain" not in capsys.readouterr().out

    def test_a_last_frame_over_the_cap_prints_why_it_is_one_clip(self, monkeypatch, tmp_path, capsys):
        judge = _by_mode_judge(clip=1000, extend=1000)
        end_image = tmp_path / "end.png"
        end_image.write_bytes(b"x")
        start_image = tmp_path / "start.png"
        start_image.write_bytes(b"x")

        captured = self._main(
            monkeypatch,
            tmp_path,
            [*self._CLIP, "--image", str(start_image), "--end-image", str(end_image), "--auto-chain", "--longest-part", "10"],
            default_frames=481,
            memory=judge,
            chain_judge=judge,
        )

        assert not hasattr(captured["args"], "video_parts")
        assert "Auto chain: --end-image can't be made in parts" in capsys.readouterr().out

    def test_an_extension_over_the_cap_is_made_in_parts(self, monkeypatch, tmp_path):
        judge = _by_mode_judge(clip=1000, extend=1000)
        options = {"source": self._source(frame_count=120), "memory": judge, "chain_judge": judge}

        captured = self._main(monkeypatch, tmp_path, [*self._EXTEND, "--auto-chain", "--longest-part", "10"], **options)

        assert [part.frames for part in captured["args"].video_parts] == [240, 240]

    def test_the_help_does_not_claim_the_flag_turns_low_memory_on(self):
        help_text = " ".join(_build_video_parser().format_help().split())
        auto_chain = help_text[help_text.index("--auto-chain") :]

        assert "turns Low memory on" not in auto_chain

    def test_the_estimated_time_is_reported_for_a_plain_run_and_not_in_parts(self, monkeypatch, tmp_path):
        options = {"default_frames": 481, "chain_judge": _by_mode_judge(clip=161, extend=121)}
        reported = MagicMock()
        monkeypatch.setattr(video_cli, "_print_estimated_time", reported)

        self._main(monkeypatch, tmp_path, self._CLIP, **options)
        plain = reported.call_count
        self._main(monkeypatch, tmp_path, [*self._CLIP, "--auto-chain"], **options)

        assert (plain, reported.call_count) == (1, 1)

    @pytest.mark.parametrize(
        ("argv", "options"),
        [
            pytest.param(_CLIP, {"default_frames": 481, "chain_judge": _by_mode_judge(clip=161, extend=121)}, id="new"),
            pytest.param(["--extend", "clip.mp4", "--extend-frames", "480"], {"chain_judge": _by_mode_judge(clip=1000, extend=121), "source": _cli_source(frame_count=120)}, id="extend"),
        ],
    )
    def test_a_too_large_run_names_the_flag(self, monkeypatch, tmp_path, argv, options):
        captured = self._main(monkeypatch, tmp_path, argv, verdict=_TOO_LARGE, **options)

        (warning,) = captured["memory_warnings"]
        assert "--auto-chain" in warning

    def test_the_hint_is_for_a_run_that_can_be_split(self, monkeypatch, tmp_path):
        captured = self._main(monkeypatch, tmp_path, self._CLIP, verdict=_TOO_LARGE, default_frames=481, chain_judge=_by_mode_judge(clip=17, extend=17))

        (warning,) = captured["memory_warnings"]
        assert "--auto-chain" not in warning

    def test_a_new_clip_with_an_upscale_is_pointed_at_the_flag(self, monkeypatch, tmp_path):
        captured = self._main(monkeypatch, tmp_path, [*self._CLIP, "--upscale", "2"], verdict=_TOO_LARGE, default_frames=481, chain_judge=_by_mode_judge(clip=161, extend=121))

        (warning,) = captured["memory_warnings"]
        assert "--auto-chain" in warning

    def test_a_tight_run_does_not_name_the_flag(self, monkeypatch, tmp_path):
        captured = self._main(monkeypatch, tmp_path, self._CLIP, verdict=_verdict("tight"), default_frames=481, chain_judge=_by_mode_judge(clip=161, extend=121))

        (warning,) = captured["memory_warnings"]
        assert "--auto-chain" not in warning

    def test_low_memory_the_other_way_that_avoids_too_large_is_named_beside_the_flag(self, monkeypatch, tmp_path):
        rows = {True: _verdict("fits", need_gb=12.5), False: _TOO_LARGE}

        captured = self._main(monkeypatch, tmp_path, [*self._CLIP, "--no-low-memory"], verdict=_TOO_LARGE, by_low_memory=rows, default_frames=481, chain_judge=_by_mode_judge(clip=161, extend=121))

        (warning,) = captured["memory_warnings"]
        assert "Low memory on: Fits (12.5 GB)" in warning and "--auto-chain" in warning

    def test_a_run_with_the_flag_on_is_not_told_to_use_it(self, monkeypatch, tmp_path):
        captured = self._main(monkeypatch, tmp_path, [*self._CLIP, "--auto-chain"], verdict=_TOO_LARGE, default_frames=481, chain_judge=_by_mode_judge(clip=161, extend=121))

        (warning,) = captured["memory_warnings"]
        assert "--auto-chain" not in warning

    def test_a_run_already_in_parts_does_not_name_the_flag(self, monkeypatch, tmp_path):
        captured = self._main(monkeypatch, tmp_path, [*self._CLIP, "--auto-chain"], verdict=_TOO_LARGE, default_frames=481, chain_judge=_by_mode_judge(clip=161, extend=121))

        assert not any("--auto-chain" in message for message in captured["warnings"])


class TestVideoCliIdea:
    """``--idea`` writes a prompt per clip: it reaches the preflight as the one prompt, with default or given enhance settings."""

    @staticmethod
    def _main(monkeypatch, tmp_path, argv):
        import zvisiongenerator.video_cli as video_cli

        spy = MagicMock(return_value=MagicMock(cancelled=False, has_rewrites=True))
        monkeypatch.setattr(video_cli, "run_preflight", spy)
        captured = _run_cli(monkeypatch, tmp_path, ["-m", "ltx-8", *argv], backend=MagicMock())
        captured["preflight"] = spy
        return captured

    def test_the_idea_is_the_one_prompt_and_runs_sets_the_count(self, monkeypatch, tmp_path):
        from zvisiongenerator.utils.prompt_enhance import EnhanceSettings

        captured = self._main(monkeypatch, tmp_path, ["--idea", "a fox in the snow", "-r", "3"])

        assert captured["prompts_data"] == {"prompt": [("a fox in the snow", None)]}
        assert captured["args"].idea is True and captured["args"].runs == 3
        assert captured["args"].enhance == EnhanceSettings()
        assert captured["preflight"].call_args.args[0] == {"prompt": [("a fox in the snow", None)]}

    def test_the_loras_reach_the_preflight_that_keeps_their_trigger_words(self, monkeypatch, tmp_path):
        lora = tmp_path / "style.safetensors"
        lora.write_bytes(b"x")

        captured = self._main(monkeypatch, tmp_path, ["--idea", "ohwx woman", "--lora", f"{lora}:0.8"])

        args = captured["preflight"].call_args.args[2]
        assert args.idea is True and args.lora_paths == [str(lora)]

    def test_the_enhance_spec_note_and_model_guide_the_writing(self, monkeypatch, tmp_path):
        argv = ["--idea", "x", "--enhance", "style=film", "--enhance-note", "at night", "--enhance-model", "smart", "-r", "3"]
        args = self._main(monkeypatch, tmp_path, argv)["args"]

        assert args.idea is True and args.enhance.style == "film" and args.enhance.note == "at night" and args.enhance_model == "smart"

    def test_the_idea_overrides_a_prompts_file(self, monkeypatch, tmp_path):
        prompts = tmp_path / "mine.yaml"
        prompts.write_text("s:\n  - prompt: one\n")

        captured = self._main(monkeypatch, tmp_path, ["--idea", "x", "-p", str(prompts)])

        assert captured["prompts_data"] == {"prompt": [("x", None)]}

    def test_no_idea_leaves_the_enhance_settings_alone(self, monkeypatch, tmp_path):
        args = self._main(monkeypatch, tmp_path, ["--prompt", "a fox"])["args"]

        assert args.idea is False and args.enhance is None

    @pytest.mark.parametrize(
        ("extra", "flag"),
        [
            (["--prompt", "a fox"], "--prompt"),
            (["--no-enhance"], "--no-enhance"),
            (["--scene", "A castle."], "--scene"),
            (["--extend", "clip.mp4"], "--extend"),
            (["--next-part", "one"], "--next-part"),
        ],
    )
    def test_a_combination_that_has_no_meaning_is_refused_before_anything_loads(self, monkeypatch, tmp_path, capsys, extra, flag):
        backend = MagicMock()
        with pytest.raises(SystemExit, match="2"):
            _run_cli(monkeypatch, tmp_path, ["-m", "ltx-8", "--idea", "x", *extra], backend=backend)

        assert flag in capsys.readouterr().err
        backend.load_model.assert_not_called()

    def test_an_empty_idea_is_refused(self, monkeypatch, tmp_path, capsys):
        with pytest.raises(SystemExit, match="2"):
            self._main(monkeypatch, tmp_path, ["--idea", "  "])

        assert "--idea must not be empty" in capsys.readouterr().err

    def test_parts_in_the_spec_is_refused(self, monkeypatch, tmp_path, capsys):
        with pytest.raises(SystemExit, match="2"):
            self._main(monkeypatch, tmp_path, ["--idea", "x", "--enhance", "parts=action"])

        assert "parts" in capsys.readouterr().err

    def test_an_idea_still_takes_the_memory_check_and_the_model_load(self, monkeypatch, tmp_path):
        captured = self._main(monkeypatch, tmp_path, ["--idea", "a fox runs"])

        captured["memory"].assert_called()  # the memory estimate for the clip
        captured["backend"].load_model.assert_called_once()
        assert captured["plan"] is captured["preflight"].return_value
