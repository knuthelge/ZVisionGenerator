"""Tests for the CUDA MiniMax H3 backend: stage order, releases, upscale, extend and file resolution.

Every model-loading building block is replaced by a recorder fake, so no weights, GPU or network are involved.
"""

from __future__ import annotations

import dataclasses
import json
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from PIL import Image

torch = pytest.importorskip("torch")

from tests._factories import make_extend_source, stub_mp4  # noqa: E402
from tests._images import is_bluish, is_reddish, write_cutout, write_sideways_photo  # noqa: E402

from zvisiongenerator.backends.cuda.video.h3 import audio as h3_audio  # noqa: E402
from zvisiongenerator.backends.cuda.video.h3 import backend as h3_backend  # noqa: E402
from zvisiongenerator.backends.cuda.video.h3 import conditioning, decode, sampler, schedule, sources, stored_copy, text_conditioning, text_encoder  # noqa: E402
from zvisiongenerator.backends.cuda.video.h3.backend import H3VideoBackend  # noqa: E402
from zvisiongenerator.core.video_backend import VideoBackend  # noqa: E402
from zvisiongenerator.core.video_types import AudioTrack, ExtendSegment  # noqa: E402
from zvisiongenerator.utils import hf_snapshot  # noqa: E402
from zvisiongenerator.utils.extend_data import append_extend_data, read_extend_data  # noqa: E402
from zvisiongenerator.utils.h3_tail import H3Tail, pack_h3_tail, unpack_h3_tail  # noqa: E402
from zvisiongenerator.downloads.target import HubFiles  # noqa: E402
from zvisiongenerator.utils.h3_memory import h3_cuda_system_bytes  # noqa: E402
from zvisiongenerator.utils.h3_preset import H3Files, H3Preset, H3Schedule, reference_preset  # noqa: E402
from zvisiongenerator.utils.model_memory import MemoryBudget  # noqa: E402
from zvisiongenerator.utils.video_model_detect import VideoModelInfo  # noqa: E402

WIDTH, HEIGHT = 96, 64
MP4 = stub_mp4()
FRAMES = 22  # the smallest valid clip, 17 * 1 + 5

PRESET = H3Preset(
    repo="MiniMaxAI/MiniMax-H3",
    revision="rev-main",
    repo_allow=("model_index.json", "transformer/*", "vae/*"),
    repo_ignore=("text_encoder/*",),
    text_encoder=HubFiles("te/repo", "rev-te", ("config.json", "model.safetensors.index.json", "model-1.safetensors", "model-2.safetensors")),
    text_encoder_layers=50,
    lora=HubFiles("lora/repo", "rev-lora", ("turbo.safetensors",)),
    lora_scale=0.0625,
    latent_upsampler=HubFiles("upsampler/repo", "rev-up", ("upsampler.safetensors",)),
    schedules={8: H3Schedule(8, 6.0, 3.0), 4: H3Schedule(4, 6.0, 3.0)},
    reference_transformer=HubFiles("ref/repo", "rev-ref", ("transformer.safetensors",)),
    reference_lora=HubFiles("ref-lora/repo", "rev-ref-lora", ("turbo.safetensors",)),
    reference_lora_scale=1.0,
    reference_schedules={8: H3Schedule(8, 12.0, 3.0), 4: H3Schedule(4, 12.0, 3.0)},
)


class _Stop(Exception):
    """Raised by a review to end the generation."""


REFINED = 7.0  # what the stand-in text front end makes of the text: every value of the refined text


class _FrontEnd:
    """Stands in for ``TextFrontEnd``: counts its refinements and answers with text of :data:`REFINED` of the same shape."""

    def __init__(self, rig: Rig) -> None:
        self.rig = rig
        self.refinements: list[torch.Tensor] = []

    def refine(self, embeds: torch.Tensor, device: Any) -> torch.Tensor:
        self.refinements.append(embeds)
        self.rig.order.append("text")
        return torch.full_like(embeds, REFINED)


class Rig:
    """The recorder: an ordered event log, the arguments of each stage and the knobs the fakes read."""

    def __init__(self, tmp_path: Path) -> None:
        self.events: list[str] = []
        self.tmp_path = tmp_path
        self.real_encode = False
        self.row_sets: list[str] = []
        self.refine_forwards: list[int] = []
        self.front_ends: list[_FrontEnd] = []  # one per transformer loaded
        self.order: list[str] = []  # "text" (a front end refined), "denoise" and "refine" (a sampler ran), kept apart from the events
        self.calls: dict[str, list[Any]] = {}
        self.window_waveform: Any = None  # a callable (latent audio frames) -> (2, samples), else a quiet sine
        self.oom_in: str | None = None
        self.gpu_bytes = 10 * 2**30  # the card the backend asks about
        self.curves = np.tile(np.arange(256, dtype=np.uint8), (3, 1))  # what the measured colour curves come out as: the identity

    def note(self, name: str, **info: Any) -> None:
        self.events.append(name)
        self.calls.setdefault(name, []).append(info)

    def last(self, name: str) -> dict[str, Any]:
        return self.calls[name][-1]

    def maybe_oom(self, stage: str) -> None:
        if self.oom_in == stage:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")


def _frames_of(latent_frames: int) -> int:
    return (latent_frames - 2) // 5 * 17 + 5


@pytest.fixture
def rig(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Rig:
    rig = Rig(tmp_path)
    real_encode = h3_backend.encode_video

    # --- load_model
    monkeypatch.setattr(h3_backend, "require_cuda", lambda *_a, **_k: rig.note("require_cuda"))
    monkeypatch.setattr(h3_backend, "configure_torch_runtime", lambda *_a, **_k: rig.note("configure_torch_runtime"))
    monkeypatch.setattr(h3_backend, "_models_dir", lambda: tmp_path / "models")
    monkeypatch.setattr(h3_backend, "_gpu_total_bytes", lambda device: rig.gpu_bytes)
    monkeypatch.setattr(h3_backend, "_check_system_memory", lambda loras, **_kwargs: None)
    files = H3Files(tmp_path / "repo", tmp_path / "te", (tmp_path / "te" / "model-1.safetensors",), tmp_path / "turbo.safetensors")
    monkeypatch.setattr(h3_backend, "resolve_files", lambda ref, preset, *, upscale=False: (rig.note("resolve_files", ref=ref, upscale=upscale), files)[1])
    monkeypatch.setattr(h3_backend, "transformer_files", lambda repo_dir: ([repo_dir / "transformer" / "a.safetensors"], {"config": 1}))
    monkeypatch.setattr(h3_backend, "_all_fold_keys", lambda preset, repo_dir: [(0.0,), (0.5, 1.0)])
    monkeypatch.setattr(stored_copy, "ensure_copy", lambda *args: (rig.note("ensure_copy", args=args), tmp_path / "models" / "h3@q4")[1])

    # --- stages
    monkeypatch.setattr(h3_backend, "release_memory", lambda: rig.note("release"))
    monkeypatch.setattr(schedule, "build_schedulers", lambda sched, config_dir=None: (rig.note("schedulers", schedule=sched, config_dir=config_dir), ("video", "audio"))[1])

    def tokenize(prompt, tokenizer_dir, processor_dir, images):
        rig.note("presentation", prompt=prompt, tokenizer_dir=tokenizer_dir, processor_dir=processor_dir, images=list(images))
        return SimpleNamespace(token_tags=(1,) * 2 + (0,) * len(images) + (1,))

    monkeypatch.setattr(text_encoder, "tokenize_presentation", tokenize)
    monkeypatch.setattr(
        text_encoder, "load_text_encoder", lambda config_dir, shards, device, *, layers, vision: (rig.note("text_encoder.load", layers=layers, vision=vision, shards=shards), "encoder")[1]
    )
    monkeypatch.setattr(text_encoder, "encode", lambda encoder, presentation, device: (rig.note("text_encoder.encode"), torch.zeros(1, 3, 4))[1])
    monkeypatch.setattr(conditioning, "load_vae_encoder", lambda vae_dir, device: (rig.note("vae_encoder.load", vae_dir=vae_dir), "vae-encoder")[1])
    monkeypatch.setattr(conditioning, "encode_keyframe", lambda enc, image, w, h: (rig.note("keyframe", size=image.size, canvas=(w, h)), torch.zeros(1, 24, 1, h // 16, w // 16))[1])
    monkeypatch.setattr(conditioning, "encode_tail", lambda enc, frames: (rig.note("tail", shape=tuple(frames.shape)), torch.zeros(1, 24, 7, frames.shape[1] // 16, frames.shape[2] // 16))[1])
    monkeypatch.setattr(h3_audio, "load_audio_vae", lambda audio_dir, device: (rig.note("audio_vae.load", audio_dir=audio_dir), "audio-vae")[1])
    monkeypatch.setattr(
        conditioning,
        "encode_tail_audio",
        lambda vae, waveform, latents=conditioning.TAIL_AUDIO_LATENTS: (rig.note("tail_audio", shape=tuple(waveform.shape), latents=latents), torch.zeros(2 * latents, 32))[1],
    )
    monkeypatch.setattr(
        h3_backend,
        "_fold_keys",
        lambda schedulers, row_set, start=0: (rig.row_sets.append(row_set), [("fold", row_set) if start == 0 else ("fold", row_set, start)])[1],
    )
    monkeypatch.setattr(stored_copy, "load_copy", lambda copy_dir, keys, device, *, loras=(), lora_names=(): (rig.note("copy.load", keys=keys, loras=loras), object())[1])
    monkeypatch.setattr(h3_backend, "install_int8_attention", lambda transformer, device: False)  # the fake transformer has no attention modules
    monkeypatch.setattr(h3_backend, "install_lean_forward", lambda transformer: None)  # the fake transformer is not a module
    monkeypatch.setattr(text_conditioning, "detach_front_end", lambda transformer: (rig.front_ends.append(_FrontEnd(rig)), rig.front_ends[-1])[1])  # the fake transformer has no text front end

    def denoise(transformer, embeds, geo, schedulers, seed, device, *, conditioning=None, step_callback=None, phase="video", text_token_tags=None):
        rig.note("denoise", geo=geo, seed=seed, conditioning=conditioning, text_token_tags=text_token_tags, phase=phase, transformer=transformer, schedulers=schedulers, embeds=embeds)
        rig.order.append("denoise")
        rig.maybe_oom("denoise")
        forwards = rig.last("schedulers")["schedule"].forwards
        for step in range(forwards):
            if step_callback is not None:
                step_callback({"phase": phase, "current_step": step + 1, "total_steps": forwards})
        return torch.zeros(1, 24, geo.latent_frames, geo.latent_height, geo.latent_width), torch.zeros(2, 32, geo.audio_latents)

    monkeypatch.setattr(sampler, "denoise", denoise)
    monkeypatch.setattr(decode, "load_video_vae", lambda vae_dir, device: (rig.note("video_vae.load", vae_dir=vae_dir), "video-vae")[1])

    def decode_video(vae, latents):
        rig.note("decode_video", shape=tuple(latents.shape))
        rig.maybe_oom("decode")
        count, height, width = _frames_of(latents.shape[2]), latents.shape[3] * 16, latents.shape[4] * 16
        return [np.full((height, width, 3), index % 256, dtype=np.uint8) for index in range(count)]

    monkeypatch.setattr(decode, "decode_video", decode_video)

    def decode_audio(vae, latents):
        rig.note("decode_audio", shape=tuple(latents.shape))
        if rig.window_waveform is not None:
            return rig.window_waveform(latents.shape[2])
        return torch.sin(torch.arange(latents.shape[2] * 800, dtype=torch.float32) / 50).repeat(2, 1) * 0.1

    monkeypatch.setattr(h3_audio, "decode_audio", decode_audio)

    def encode_video(frames, fps, output_path, audio=None, audio_sample_rate=None):
        rig.note("encode_video", frames=frames, fps=fps, output_path=output_path, audio=audio, audio_sample_rate=audio_sample_rate)
        if rig.real_encode:
            real_encode(frames, fps, output_path, audio=audio, audio_sample_rate=audio_sample_rate)
        else:
            Path(output_path).write_bytes(MP4)

    monkeypatch.setattr(h3_backend, "encode_video", encode_video)

    # --- upscale
    def upscale_latents(model, latents):
        rig.note("upsampler", shape=tuple(latents.shape))
        rig.maybe_oom("upsampler")
        return torch.zeros(1, 24, latents.shape[2], latents.shape[3] * 2, latents.shape[4] * 2)

    monkeypatch.setattr(h3_backend, "_upscale_latents", upscale_latents)

    def refine(transformer, embeds, geo, schedulers, latents, audio_rows, noise, *, start, device, conditioning=None, keyframe_seed=None, step_callback=None, phase="video", text_token_tags=None):
        rig.note(
            "refine",
            geo=geo,
            start=start,
            latents=latents,
            audio_rows=audio_rows,
            noise=noise,
            conditioning=conditioning,
            keyframe_seed=keyframe_seed,
            phase=phase,
            text_token_tags=text_token_tags,
            embeds=embeds,
            transformer=transformer,
        )
        rig.order.append("refine")
        rig.maybe_oom("refine")
        forwards = rig.last("schedulers")["schedule"].forwards - start
        rig.refine_forwards.append(forwards)
        for step in range(forwards):
            if step_callback is not None:
                step_callback({"phase": phase, "current_step": step + 1, "total_steps": forwards})
        return torch.full(latents.shape, float(len(rig.calls["refine"]) - 1))

    monkeypatch.setattr(sampler, "refine", refine)

    # --- extend
    monkeypatch.setattr(h3_backend, "read_source_tail", lambda source, frames: (rig.note("read_tail", frames=frames), np.zeros((frames, source.height, source.width, 3), np.uint8))[1])
    monkeypatch.setattr(
        h3_backend,
        "read_source_tail_audio",
        lambda source, sample_rate, frames: (rig.note("read_tail_audio", sample_rate=sample_rate, frames=frames), np.zeros((2, round(frames / 24 * sample_rate)), np.float32))[1],
    )

    def write_segment_frames(frames, command):
        rig.note("segment_frames", frames=list(frames), command=command)
        Path(command[-1]).write_bytes(MP4)  # the segment file the stored latents are appended to

    monkeypatch.setattr(h3_backend, "write_segment_frames", write_segment_frames)

    def measure_curves(given, decoded):
        rig.calls.setdefault("color_curves", []).append({"given": np.asarray(given), "decoded": np.asarray(decoded)})  # not an event: the stage order tests stay as they are
        return rig.curves

    monkeypatch.setattr(h3_backend, "color_curves", measure_curves)
    return rig


def _load(rig: Rig, **kwargs: Any) -> Any:
    kwargs.setdefault("preset", PRESET)
    model, _info = H3VideoBackend().load_model(kwargs.pop("path", "MiniMaxAI/MiniMax-H3"), **kwargs)
    model = dataclasses.replace(model, device=torch.device("cpu"))  # the stand-ins run anywhere; macOS CI has no CUDA
    rig.events.clear()
    rig.calls.clear()
    rig.row_sets.clear()
    rig.refine_forwards.clear()
    rig.front_ends.clear()
    rig.order.clear()
    return model


def _image(path: Path, size: tuple[int, int] = (200, 100), color: tuple[int, int, int] = (200, 30, 30)) -> str:
    Image.new("RGB", size, color).save(path)
    return str(path)


def _t2v(model: Any, output: Path, **kwargs: Any) -> Any:
    arguments: dict[str, Any] = dict(prompt="waves", width=WIDTH, height=HEIGHT, num_frames=FRAMES, seed=5, steps=8, output_path=str(output))
    arguments.update(kwargs)
    return H3VideoBackend().text_to_video(model, **arguments)


# --- load_model ----------------------------------------------------------------------------------------------------


class TestLoadModel:
    @pytest.mark.parametrize("mode", ["t2v", "i2v", "extend"])
    def test_accepts_every_mode_and_returns_the_h3_info(self, rig, mode):
        model, info = H3VideoBackend().load_model("MiniMaxAI/MiniMax-H3", mode=mode, preset=PRESET)
        assert model.mode == mode
        assert isinstance(info, VideoModelInfo)
        assert (info.family, info.backend, info.supports_i2v, info.default_fps, info.resolution_alignment) == ("h3", "h3", True, 24, 32)

    @pytest.mark.parametrize(("mode", "references", "vision"), [("t2v", False, False), ("i2v", False, True), ("extend", False, False), ("t2v", True, True)])
    def test_the_memory_check_counts_the_vision_tower_of_a_keyframe_or_references(self, rig, monkeypatch, mode, references, vision):
        asked: list[bool] = []
        monkeypatch.setattr(h3_backend, "_check_system_memory", lambda loras, *, vision: asked.append(vision))
        monkeypatch.setattr(h3_backend.converted_h3, "ensure_ref2va_copy", lambda *_a, **_k: rig.tmp_path / "ref2va")
        monkeypatch.setattr(h3_backend, "_converted_copy", lambda *_a, **_k: (rig.note("copy"), (None, rig.tmp_path))[1])
        monkeypatch.setattr(h3_backend, "read_converted_h3", lambda *_a, **_k: None)

        H3VideoBackend().load_model("m", mode=mode, preset=PRESET, references=references)

        assert asked == [vision]

    def test_defaults_to_text_to_video(self, rig):
        assert H3VideoBackend().load_model("m", preset=PRESET)[0].mode == "t2v"

    def test_ensures_the_stored_copy_for_the_whole_key_union_and_the_turbo_scale(self, rig, tmp_path):
        model, _ = H3VideoBackend().load_model("MiniMaxAI/MiniMax-H3", preset=PRESET)
        models_dir, name, shards, config, lora_file, scale, keys, _device = rig.last("ensure_copy")["args"]
        assert models_dir == tmp_path / "models"
        assert name == "MiniMaxAI--MiniMax-H3"
        assert shards == [tmp_path / "repo" / "transformer" / "a.safetensors"]
        assert config == {"config": 1}
        assert lora_file == tmp_path / "turbo.safetensors"
        assert scale == 0.0625
        assert keys == [(0.0,), (0.5, 1.0)]
        assert model.copy_dir == tmp_path / "models" / "h3@q4"

    def test_the_stored_copy_is_named_after_the_model_it_was_picked_by(self, rig):
        H3VideoBackend().load_model("MiniMaxAI/MiniMax-H3@rev", preset=PRESET, model_name="h3")
        assert rig.last("ensure_copy")["args"][1] == "h3"
        H3VideoBackend().load_model("/data/my-tune", preset=PRESET, model_name="my-tune")
        assert rig.last("ensure_copy")["args"][1] == "my-tune"

    def test_checks_cuda_and_configures_the_runtime_before_resolving_files(self, rig):
        H3VideoBackend().load_model("m", preset=PRESET)
        assert rig.events == ["require_cuda", "configure_torch_runtime", "resolve_files", "ensure_copy"]

    def test_an_upscale_load_resolves_the_latent_upsampler_and_a_plain_load_does_not(self, rig):
        H3VideoBackend().load_model("m", preset=PRESET, upscale=True)
        assert rig.last("resolve_files")["upscale"] is True
        H3VideoBackend().load_model("m", preset=PRESET)
        assert rig.last("resolve_files")["upscale"] is False

    def test_an_upscale_needs_the_8_step_schedule_in_the_preset(self, rig):
        only_four = H3Preset(**{**PRESET.__dict__, "schedules": {4: H3Schedule(4, 6.0, 3.0)}})
        with pytest.raises(ValueError, match=r"8-step schedule"):
            H3VideoBackend().load_model("m", preset=only_four, upscale=True)
        assert rig.events == []
        assert H3VideoBackend().load_model("m", preset=only_four)[0].upscale is False

    def test_accepts_loras_and_upscale_and_ignores_low_memory_model_name_and_end_image(self, rig, tmp_path):
        lora = tmp_path / "style.safetensors"
        lora.write_bytes(b"x")
        model, _ = H3VideoBackend().load_model("m", preset=PRESET, loras=[(str(lora), 0.7)], upscale=True, low_memory=True, model_name="h3", end_image=True)
        assert model.loras == ((lora, 0.7),)
        assert model.upscale is True

    @pytest.mark.parametrize("key", ["quantize", "unheard_of"])
    def test_refuses_options_it_does_not_take_naming_them(self, rig, key):
        with pytest.raises(ValueError, match=key):
            H3VideoBackend().load_model("m", preset=PRESET, **{key: 1})
        assert "ensure_copy" not in rig.calls

    def test_names_every_refused_option(self, rig):
        with pytest.raises(ValueError, match=r"quantize.*sampler"):
            H3VideoBackend().load_model("m", preset=PRESET, sampler="euler_ancestral", quantize=4)

    def test_needs_the_preset(self, rig):
        with pytest.raises(ValueError, match="preset"):
            H3VideoBackend().load_model("m")

    def test_rejects_an_unknown_mode(self, rig):
        with pytest.raises(ValueError, match="mode"):
            H3VideoBackend().load_model("m", preset=PRESET, mode="v2v")

    def test_a_missing_lora_file_fails_before_anything_is_loaded(self, rig, tmp_path):
        with pytest.raises(FileNotFoundError, match="nope.safetensors"):
            H3VideoBackend().load_model("m", preset=PRESET, loras=[(str(tmp_path / "nope.safetensors"), 1.0)])
        assert rig.events == []

    def test_the_backend_follows_the_protocols(self):
        backend = H3VideoBackend()
        assert backend.name == "h3"
        assert isinstance(backend, VideoBackend)
        assert callable(backend.extend_video)


# --- text_to_video -------------------------------------------------------------------------------------------------


class TestTextToVideo:
    def test_runs_the_stages_in_order_releasing_each_before_the_next(self, rig, tmp_path):
        model = _load(rig)
        assert _t2v(model, tmp_path / "out.mp4") == tmp_path / "out.mp4"
        assert rig.events == [
            "schedulers",
            "presentation",
            "text_encoder.load",
            "text_encoder.encode",
            "release",
            "copy.load",
            "release",  # the text front end ran and let go of its GPU memory
            "denoise",
            "release",
            "video_vae.load",
            "decode_video",
            "release",
            "audio_vae.load",
            "decode_audio",
            "release",
            "encode_video",
            "release",
        ]

    def test_text_only_prompt_loads_no_vision_tower_and_no_vae_encoder(self, rig, tmp_path):
        model = _load(rig)
        _t2v(model, tmp_path / "out.mp4")
        assert rig.last("text_encoder.load")["vision"] is False
        assert rig.last("presentation")["images"] == []
        assert "vae_encoder.load" not in rig.calls
        held = rig.last("denoise")["conditioning"]
        assert (held.keyframes, held.anchors, held.tail_latents, held.tail_audio) == ((), (), None, None)
        assert rig.row_sets == ["plain"]

    def test_passes_the_files_and_the_presentation_tags_on(self, rig, tmp_path):
        model = _load(rig)
        _t2v(model, tmp_path / "out.mp4", prompt="a quiet sea", seed=11)
        presentation = rig.last("presentation")
        assert presentation["prompt"] == "a quiet sea"
        assert presentation["tokenizer_dir"] == tmp_path / "repo" / "tokenizer"
        assert presentation["processor_dir"] == tmp_path / "repo" / "processor"
        assert rig.last("text_encoder.load")["layers"] == 50
        assert rig.last("video_vae.load")["vae_dir"] == tmp_path / "repo" / "vae"
        assert rig.last("audio_vae.load")["audio_dir"] == tmp_path / "repo" / "audio_vae"
        denoise = rig.last("denoise")
        assert denoise["text_token_tags"] == (1, 1, 1)
        assert denoise["seed"] == 11
        assert (denoise["geo"].width, denoise["geo"].height, denoise["geo"].num_frames) == (WIDTH, HEIGHT, FRAMES)

    @pytest.mark.parametrize("steps", [4, 8])
    def test_steps_select_the_schedule(self, rig, tmp_path, steps):
        model = _load(rig)
        _t2v(model, tmp_path / "out.mp4", steps=steps)
        chosen = rig.last("schedulers")
        assert chosen["schedule"] == PRESET.schedules[steps]
        assert chosen["config_dir"] == tmp_path / "repo"

    def test_loads_the_transformer_with_the_keys_of_the_row_set_and_the_loras(self, rig, tmp_path):
        lora = tmp_path / "style.safetensors"
        lora.write_bytes(b"x")
        model = _load(rig, loras=[(str(lora), 0.5)])
        _t2v(model, tmp_path / "out.mp4")
        loaded = rig.last("copy.load")
        assert loaded["keys"] == [("fold", "plain")]
        assert loaded["loras"] == ((lora, 0.5),)

    @pytest.mark.parametrize(("setting", "expected_calls"), [(4, [4, 4, 4, 3]), (None, [15])])
    def test_the_feed_forwards_run_in_the_presets_chunks(self, rig, tmp_path, monkeypatch, setting, expected_calls):
        calls: list[int] = []

        class _Block:
            def __init__(self):
                self.ff = SimpleNamespace(forward=lambda hidden_states: (calls.append(hidden_states.shape[1]), hidden_states * 2)[1])

        transformer = SimpleNamespace(transformer_blocks=[_Block()])
        monkeypatch.setattr(stored_copy, "load_copy", lambda *_a, **_k: transformer)
        rig_denoise = sampler.denoise

        def denoise(tr, *args, **kwargs):
            tr.transformer_blocks[0].ff.forward(torch.ones(1, 15, 2))
            return rig_denoise(tr, *args, **kwargs)

        monkeypatch.setattr(sampler, "denoise", denoise)
        model = _load(rig, preset=dataclasses.replace(PRESET, ffn_chunk_tokens=setting))
        _t2v(model, tmp_path / "out.mp4")
        assert calls == expected_calls

    def test_unsupported_steps_fail_before_any_stage(self, rig, tmp_path):
        model = _load(rig)
        with pytest.raises(ValueError, match="4 or 8 steps, got 6"):
            _t2v(model, tmp_path / "out.mp4", steps=6)
        assert rig.events == []

    def test_a_frame_count_off_the_17n_plus_5_grid_is_refused(self, rig, tmp_path):
        model = _load(rig)
        with pytest.raises(ValueError, match="17"):
            _t2v(model, tmp_path / "out.mp4", num_frames=25)

    def test_reports_progress_under_the_video_phase(self, rig, tmp_path):
        model = _load(rig)
        events: list[dict[str, Any]] = []
        _t2v(model, tmp_path / "out.mp4", step_callback=events.append)
        assert events == [{"phase": "video", "current_step": step, "total_steps": 8} for step in range(1, 9)]

    def test_encode_video_gets_frames_at_24_fps_with_stereo_audio_at_32_khz(self, rig, tmp_path):
        model = _load(rig)
        _t2v(model, tmp_path / "out.mp4")
        call = rig.last("encode_video")
        assert isinstance(call["frames"], list) and len(call["frames"]) == FRAMES
        assert all(isinstance(frame, np.ndarray) and frame.dtype == np.uint8 and frame.shape == (HEIGHT, WIDTH, 3) for frame in call["frames"])
        assert call["fps"] == 24
        assert call["output_path"] == str(tmp_path / "out.mp4")
        assert call["audio"].shape[0] == 2 and call["audio"].dtype == torch.float32
        assert call["audio_sample_rate"] == 32000 == h3_audio.AUDIO_SAMPLE_RATE

    def test_a_model_loaded_for_another_mode_is_refused(self, rig, tmp_path):
        model = _load(rig, mode="i2v")
        with pytest.raises(RuntimeError, match="'i2v'"):
            _t2v(model, tmp_path / "out.mp4")
        assert rig.events == []

    def test_releases_memory_when_a_stage_fails(self, rig, tmp_path, monkeypatch):
        model = _load(rig)

        def broken(*_args: Any, **_kwargs: Any) -> Any:
            raise RuntimeError("boom")

        monkeypatch.setattr(sampler, "denoise", broken)
        with pytest.raises(RuntimeError, match="boom"):
            _t2v(model, tmp_path / "out.mp4")
        assert rig.events[-1] == "release"
        assert "encode_video" not in rig.calls

    def test_upscale_arguments_need_an_upscale_model(self, rig, tmp_path):
        model = _load(rig)
        with pytest.raises(RuntimeError, match="upscale=True"):
            _t2v(model, tmp_path / "out.mp4", stage1_steps=4)
        with pytest.raises(ValueError, match="review needs stage1_steps"):
            _t2v(model, tmp_path / "out.mp4", review=lambda _path: None)


# --- image_to_video ------------------------------------------------------------------------------------------------


class TestImageToVideo:
    def test_first_frame_only(self, rig, tmp_path):
        model = _load(rig, mode="i2v")
        H3VideoBackend().image_to_video(model, _image(tmp_path / "a.png"), "waves", WIDTH, HEIGHT, FRAMES, 3, 8, str(tmp_path / "out.mp4"))
        assert rig.events == [
            "schedulers",
            "presentation",
            "text_encoder.load",
            "text_encoder.encode",
            "release",
            "vae_encoder.load",
            "keyframe",
            "release",
            "copy.load",
            "release",  # the text front end ran and let go of its GPU memory
            "denoise",
            "release",
            "video_vae.load",
            "decode_video",
            "release",
            "audio_vae.load",
            "decode_audio",
            "release",
            "encode_video",
            "release",
        ]
        assert [image.size for image in rig.last("presentation")["images"]] == [(WIDTH, HEIGHT)]  # fitted to the canvas
        assert rig.last("text_encoder.load")["vision"] is True
        held = rig.last("denoise")["conditioning"]
        assert (len(held.keyframes), held.anchors) == (1, ("first",))
        assert rig.last("denoise")["text_token_tags"] == (1, 1, 0, 1)
        assert rig.row_sets == ["keyframe"]
        assert rig.last("copy.load")["keys"] == [("fold", "keyframe")]

    def test_first_and_last_frame(self, rig, tmp_path):
        model = _load(rig, mode="i2v")
        first, last = _image(tmp_path / "a.png", color=(255, 0, 0)), _image(tmp_path / "b.png", size=(80, 160), color=(0, 0, 255))
        H3VideoBackend().image_to_video(model, first, "waves", WIDTH, HEIGHT, FRAMES, 3, 4, str(tmp_path / "out.mp4"), end_image=last)
        images = rig.last("presentation")["images"]
        assert [image.size for image in images] == [(WIDTH, HEIGHT), (WIDTH, HEIGHT)]
        assert images[0].getpixel((0, 0)) == (255, 0, 0) and images[1].getpixel((0, 0)) == (0, 0, 255)
        held = rig.last("denoise")["conditioning"]
        assert (len(held.keyframes), held.anchors) == (2, ("first", "last"))
        assert rig.calls["keyframe"] == [{"size": (WIDTH, HEIGHT), "canvas": (WIDTH, HEIGHT)}] * 2
        assert rig.last("denoise")["text_token_tags"] == (1, 1, 0, 0, 1)
        assert rig.row_sets == ["keyframe"]
        assert rig.last("schedulers")["schedule"] == PRESET.schedules[4]

    def test_the_first_and_last_frames_are_opened_upright_and_on_white(self, rig, tmp_path):
        model = _load(rig, mode="i2v")
        first, last = write_sideways_photo(tmp_path / "phone.jpg"), write_cutout(tmp_path / "cutout.png")

        H3VideoBackend().image_to_video(model, first, "waves", 32, 64, FRAMES, 3, 4, str(tmp_path / "out.mp4"), end_image=last)

        upright, flattened = rig.last("presentation")["images"]
        assert upright.size == (32, 64) and is_reddish(upright.getpixel((16, 3))) and is_bluish(upright.getpixel((16, 60)))
        assert flattened.getpixel((30, 32)) == (255, 255, 255)

    def test_a_text_to_video_model_is_refused(self, rig, tmp_path):
        model = _load(rig)
        with pytest.raises(RuntimeError, match="'t2v'"):
            H3VideoBackend().image_to_video(model, _image(tmp_path / "a.png"), "x", WIDTH, HEIGHT, FRAMES, 3, 8, str(tmp_path / "out.mp4"))


# --- upscale -------------------------------------------------------------------------------------------------------

_REAL_REFINE = sampler.refine  # the rig replaces these with recorders; some tests run the real code
_REAL_UPSCALE_LATENTS = h3_backend._upscale_latents


def _names(rig: Rig, *names: str) -> list[str]:
    """Return the events of *rig* that are one of *names*, in order."""
    return [event for event in rig.events if event in names]


class TestUpscale:
    def _run(self, rig: Rig, tmp_path: Path, **kwargs: Any) -> Any:
        model = _load(rig, upscale=True)
        arguments: dict[str, Any] = dict(width=128, height=64, num_frames=FRAMES, stage1_steps=4)
        arguments.update(kwargs)
        return _t2v(model, tmp_path / "out.mp4", **arguments)

    def test_stage_one_runs_at_half_size_then_the_latent_upscale_then_the_refine_then_one_full_size_decode(self, rig, tmp_path):
        self._run(rig, tmp_path)
        geo = rig.last("denoise")["geo"]
        assert (geo.width, geo.height) == (64, 32)
        assert PRESET.schedules[4] in [call["schedule"] for call in rig.calls["schedulers"]]
        assert _names(rig, "denoise", "decode_audio", "upsampler", "copy.load", "refine", "decode_video", "encode_video") == [
            "copy.load",
            "denoise",
            "decode_audio",
            "upsampler",
            "refine",
            "decode_video",
            "encode_video",
        ]
        assert rig.events.count("copy.load") == 1  # one load serves stage 1 and the refine
        assert rig.last("upsampler")["shape"] == (1, 24, 7, 2, 4)
        assert rig.last("decode_video")["shape"] == (1, 24, 7, 4, 8)  # the one decode is at the full size, 128x64
        final = rig.last("encode_video")
        assert len(rig.calls["encode_video"]) == 1
        assert all(frame.shape == (64, 128, 3) for frame in final["frames"]) and len(final["frames"]) == FRAMES
        assert final["audio"].shape[0] == 2 and final["audio_sample_rate"] == 32000
        assert rig.events[-1] == "release"

    def test_the_stage_one_sound_is_decoded_from_the_stage_one_audio_and_muxed(self, rig, tmp_path):
        self._run(rig, tmp_path)
        assert rig.last("decode_audio")["shape"] == (2, 32, 37)
        assert rig.last("encode_video")["audio"].shape == (2, 37 * 800)

    def test_each_stage_is_released_before_the_next(self, rig, tmp_path):
        self._run(rig, tmp_path)
        for stage in ("denoise", "decode_audio", "upsampler", "refine", "decode_video"):
            assert rig.events[rig.events.index(stage) + 1] == "release", stage

    def test_review_decodes_the_half_size_clip_and_looks_at_it_before_the_upscaler(self, rig, tmp_path):
        seen: dict[str, Any] = {}

        def review(path: Path) -> None:
            rig.note("review")
            seen["path"] = path
            seen["existed"] = path.is_file()
            seen["frames"] = [frame.shape for frame in rig.last("encode_video")["frames"]]

        self._run(rig, tmp_path, review=review)
        assert seen["existed"] is True
        assert seen["path"].suffix == ".mp4" and seen["path"].parent.name.startswith("ziv-review-")
        assert not seen["path"].exists()  # deleted afterwards
        assert set(seen["frames"]) == {(32, 64, 3)}
        assert [call["shape"] for call in rig.calls["decode_video"]] == [(1, 24, 7, 2, 4), (1, 24, 7, 4, 8)]  # half size for the review, then full size
        assert _names(rig, "decode_audio", "decode_video", "encode_video", "review", "upsampler", "refine") == [
            "decode_audio",
            "decode_video",
            "encode_video",
            "review",
            "upsampler",
            "refine",
            "decode_video",
            "encode_video",
        ]
        assert rig.events[rig.events.index("review") + 1] == "release"
        assert len(rig.calls["encode_video"]) == 2  # the preview and the final video
        assert rig.events.count("copy.load") == 2  # the half-size decode needs the memory, so the refine loads its own transformer

    def test_a_review_that_raises_stops_before_the_upscaler(self, rig, tmp_path):
        def review(path: Path) -> None:
            raise _Stop("rejected")

        with pytest.raises(_Stop, match="rejected"):
            self._run(rig, tmp_path, review=review)
        assert "upsampler" not in rig.calls and "refine" not in rig.calls
        assert rig.events.count("copy.load") == 1  # stage 1 only
        assert len(rig.calls["decode_video"]) == 1
        assert len(rig.calls["encode_video"]) == 1  # only the preview
        assert not (tmp_path / "out.mp4").exists()
        assert rig.events[-1] == "release"

    def test_progress_runs_through_stage_one_then_the_refine_forwards(self, rig, tmp_path):
        events: list[dict[str, Any]] = []
        self._run(rig, tmp_path, step_callback=events.append)
        assert events[:4] == [{"phase": "video_upscale_stage_1", "current_step": step, "total_steps": 6} for step in range(1, 5)]
        assert events[4:] == [{"phase": "video_upscale_stage_2", "current_step": step, "total_steps": 6} for step in (5, 6)]

    def test_two_windows_make_a_total_of_eight_with_four_stage_one_steps(self, rig, tmp_path):
        events: list[dict[str, Any]] = []
        self._run(rig, tmp_path, step_callback=events.append, num_frames=124)
        assert len(rig.calls["refine"]) == 2
        assert {event["total_steps"] for event in events} == {8}
        assert [(event["phase"], event["current_step"]) for event in events[4:]] == [("video_upscale_stage_2", step) for step in (5, 6, 7, 8)]

    def test_eight_stage_one_steps_count_eight_forwards_before_the_refine(self, rig, tmp_path):
        events: list[dict[str, Any]] = []
        self._run(rig, tmp_path, step_callback=events.append, stage1_steps=8)
        assert [event["current_step"] for event in events] == list(range(1, 11))
        assert {event["total_steps"] for event in events} == {10}

    @pytest.mark.parametrize("stage1_steps", [4, 8])
    def test_the_refine_starts_at_step_six_of_the_eight_step_schedule_whatever_stage_one_ran(self, rig, tmp_path, stage1_steps):
        self._run(rig, tmp_path, stage1_steps=stage1_steps)
        assert PRESET.schedules[stage1_steps] in [call["schedule"] for call in rig.calls["schedulers"]]
        assert rig.last("schedulers")["schedule"] == PRESET.schedules[8]
        assert [call["start"] for call in rig.calls["refine"]] == [6]
        assert rig.refine_forwards == [2]

    def test_every_window_runs_exactly_two_forwards(self, rig, tmp_path):
        self._run(rig, tmp_path, num_frames=175)
        assert len(rig.calls["refine"]) == 3
        assert rig.refine_forwards == [2, 2, 2]
        assert {call["phase"] for call in rig.calls["refine"]} == {"video_upscale_stage_2"}

    def test_a_callback_that_raises_on_the_first_stage_two_event_ends_the_run_before_any_decode_or_write(self, rig, tmp_path):
        class Cancelled(Exception):
            pass

        def cancel(event: dict[str, Any]) -> None:
            if event["phase"] == "video_upscale_stage_2":
                raise Cancelled

        with pytest.raises(Cancelled):
            self._run(rig, tmp_path, step_callback=cancel)
        assert "decode_video" not in rig.calls and "encode_video" not in rig.calls
        assert not (tmp_path / "out.mp4").exists()
        assert rig.events[-1] == "release"

    def test_the_refine_loads_the_copy_once_with_the_user_loras(self, rig, tmp_path):
        lora = tmp_path / "style.safetensors"
        lora.write_bytes(b"x")
        model = _load(rig, upscale=True, loras=[(str(lora), 0.7)])
        _t2v(model, tmp_path / "out.mp4", width=128, height=64, stage1_steps=4, num_frames=124)
        assert [call["loras"] for call in rig.calls["copy.load"]] == [((lora, 0.7),)]
        assert len(rig.calls["copy.load"]) == 1  # one load for stage 1 and every window
        assert len({id(call["transformer"]) for call in rig.calls["refine"]}) == 1
        assert rig.calls["refine"][0]["transformer"] is rig.last("denoise")["transformer"]

    def test_the_shared_transformer_loads_after_the_text_and_keyframe_encoders_have_let_go(self, rig, tmp_path):
        model = _load(rig, mode="i2v", upscale=True)
        H3VideoBackend().image_to_video(model, _image(tmp_path / "a.png"), "x", 128, 64, FRAMES, 3, 8, str(tmp_path / "out.mp4"), stage1_steps=4)
        events = rig.events
        load = events.index("copy.load")
        assert events.count("copy.load") == 1
        assert load > max(events.index("text_encoder.encode"), events.index("vae_encoder.load"), events.index("keyframe"))
        assert events[load - 1] == "release"  # the last encoder was released before the load
        assert events[load + 1 : load + 3] == ["release", "denoise"]  # the text front end ran and let go before the first forward

    def test_a_review_makes_the_refine_load_its_own_copy_with_the_user_loras(self, rig, tmp_path):
        lora = tmp_path / "style.safetensors"
        lora.write_bytes(b"x")
        model = _load(rig, upscale=True, loras=[(str(lora), 0.7)])
        _t2v(model, tmp_path / "out.mp4", width=128, height=64, stage1_steps=4, num_frames=124, review=lambda path: None)
        assert [call["loras"] for call in rig.calls["copy.load"]] == [((lora, 0.7),), ((lora, 0.7),)]
        assert len({id(call["transformer"]) for call in rig.calls["refine"]}) == 1
        assert rig.calls["refine"][0]["transformer"] is not rig.last("denoise")["transformer"]

    def test_a_card_that_cannot_hold_the_resident_transformer_loads_twice(self, rig, tmp_path):
        rig.gpu_bytes = 2**30
        self._run(rig, tmp_path)
        assert [call["keys"] for call in rig.calls["copy.load"]] == [[("fold", "plain")], [("fold", "plain", 6)]]
        assert rig.calls["refine"][0]["transformer"] is not rig.last("denoise")["transformer"]

    def test_the_decision_uses_the_cards_memory_the_clip_size_the_mode_and_the_loras(self, rig, tmp_path, monkeypatch):
        asked: list[tuple[Any, ...]] = []
        monkeypatch.setattr(h3_backend, "h3_upscale_keeps_transformer", lambda *args, **kwargs: (asked.append((args, kwargs)), False)[1])
        lora = tmp_path / "style.safetensors"
        lora.write_bytes(b"12345")
        model = _load(rig, mode="i2v", upscale=True, loras=[(str(lora), 0.7)])
        H3VideoBackend().image_to_video(model, _image(tmp_path / "a.png"), "x", 128, 64, FRAMES, 3, 8, str(tmp_path / "out.mp4"), stage1_steps=4)
        assert asked == [((128, 64, FRAMES, rig.gpu_bytes), {"mode": "i2v", "loras_bytes": 5, "references": ()})]
        assert len(rig.calls["copy.load"]) == 2

    def test_the_shared_transformer_is_let_go_before_the_full_size_decode(self, rig, tmp_path, monkeypatch):
        import gc
        import weakref

        class _Transformer:
            pass

        monkeypatch.setattr(stored_copy, "load_copy", lambda copy_dir, keys, device, *, loras=(), lora_names=(): (rig.note("copy.load", keys=keys, loras=loras), _Transformer())[1])
        seen: dict[str, Any] = {}
        real_decode = decode.decode_video

        def decode_video(vae, latents):
            for stage in ("denoise", "refine"):
                for call in rig.calls[stage]:
                    call["transformer"] = None
            gc.collect()
            seen["alive"] = seen["ref"]() is not None
            return real_decode(vae, latents)

        real_refine = sampler.refine

        def refine(transformer, *args, **kwargs):
            seen["ref"] = weakref.ref(transformer)
            return real_refine(transformer, *args, **kwargs)

        monkeypatch.setattr(sampler, "refine", refine)
        monkeypatch.setattr(decode, "decode_video", decode_video)
        self._run(rig, tmp_path)
        assert seen["alive"] is False

    def test_a_failure_in_a_stage_between_the_passes_lets_go_of_the_transformer_and_releases_memory(self, rig, tmp_path):
        rig.oom_in = "upsampler"
        with pytest.raises(RuntimeError, match="ran out of GPU memory at 128x64"):
            self._run(rig, tmp_path)
        assert "refine" not in rig.calls and "decode_video" not in rig.calls
        assert rig.events[-1] == "release"

    def test_windows_get_their_own_slice_of_one_noise_draw_and_the_audio_at_proportional_offsets(self, rig, tmp_path):
        from zvisiongenerator.backends.cuda.video.h3 import refine as refine_module

        self._run(rig, tmp_path, num_frames=124)
        noise_video, noise_audio = refine_module.draw_refine_noise((1, 24, 37, 4, 8), (2, 32, 207), 5)
        first, second = rig.calls["refine"]
        assert first["latents"].shape == second["latents"].shape == (1, 24, 22, 4, 8)
        assert torch.equal(first["noise"][0], noise_video[:, :, 0:22]) and torch.equal(second["noise"][0], noise_video[:, :, 15:37])
        offset = round(15 / 37 * 207)
        assert torch.equal(second["noise"][1], refine_module.window_audio_rows(noise_audio, offset, 122))
        assert first["audio_rows"].shape == second["audio_rows"].shape == (244, 32)
        assert (first["geo"].num_frames, first["geo"].width, first["geo"].height) == (73, 128, 64)

    def test_the_windows_are_stitched_into_one_latent_for_the_decode(self, rig, tmp_path):
        self._run(rig, tmp_path, num_frames=124)
        assert rig.last("decode_video")["shape"] == (1, 24, 37, 4, 8)

    def test_stage_one_text_conditioning_is_reused_by_every_window(self, rig, tmp_path):
        self._run(rig, tmp_path, num_frames=124)
        assert len(rig.calls["presentation"]) == 1
        assert all(call["text_token_tags"] == rig.last("denoise")["text_token_tags"] for call in rig.calls["refine"])

    def test_an_upscale_model_needs_stage1_steps(self, rig, tmp_path):
        model = _load(rig, upscale=True)
        with pytest.raises(ValueError, match="stage1_steps must be provided"):
            _t2v(model, tmp_path / "out.mp4")

    def test_the_canvas_must_halve_to_a_multiple_of_32(self, rig, tmp_path):
        model = _load(rig, upscale=True)
        with pytest.raises(ValueError, match="divisible by 64"):
            _t2v(model, tmp_path / "out.mp4", width=96, height=64, stage1_steps=4)

    def test_image_to_video_encodes_the_keyframes_at_the_half_canvas_then_again_at_the_full_canvas(self, rig, tmp_path):
        model = _load(rig, mode="i2v", upscale=True)
        H3VideoBackend().image_to_video(model, _image(tmp_path / "a.png"), "x", 128, 64, FRAMES, 3, 8, str(tmp_path / "out.mp4"), end_image=_image(tmp_path / "b.png"), stage1_steps=8)
        assert [image.size for image in rig.last("presentation")["images"]] == [(64, 32), (64, 32)]
        assert [call["canvas"] for call in rig.calls["keyframe"]] == [(64, 32), (64, 32), (128, 64), (128, 64)]
        assert [call["size"] for call in rig.calls["keyframe"][2:]] == [(128, 64), (128, 64)]
        names = _names(rig, "upsampler", "vae_encoder.load", "refine")
        assert names[-3:] == ["upsampler", "vae_encoder.load", "refine"]

    def test_a_single_window_holds_both_images(self, rig, tmp_path):
        model = _load(rig, mode="i2v", upscale=True)
        H3VideoBackend().image_to_video(model, _image(tmp_path / "a.png"), "x", 128, 64, FRAMES, 3, 8, str(tmp_path / "out.mp4"), end_image=_image(tmp_path / "b.png"), stage1_steps=4)
        held = rig.last("refine")
        assert held["conditioning"].anchors == ("first", "last")
        assert all(frame.shape == (1, 24, 1, 4, 8) for frame in held["conditioning"].keyframes)
        assert held["keyframe_seed"] == 3 + 2

    def test_chunked_first_and_last_images_are_held_by_the_outer_windows_only(self, rig, tmp_path):
        model = _load(rig, mode="i2v", upscale=True)
        H3VideoBackend().image_to_video(model, _image(tmp_path / "a.png"), "x", 128, 64, 175, 3, 8, str(tmp_path / "out.mp4"), end_image=_image(tmp_path / "b.png"), stage1_steps=4)
        assert [call["conditioning"].anchors for call in rig.calls["refine"]] == [("first",), (), ("last",)]
        assert [len(call["conditioning"].keyframes) for call in rig.calls["refine"]] == [1, 0, 1]

    def test_a_clip_without_images_holds_nothing_and_encodes_no_keyframe(self, rig, tmp_path):
        self._run(rig, tmp_path, num_frames=175)
        assert "keyframe" not in rig.calls
        assert all(call["conditioning"].keyframes == () for call in rig.calls["refine"])

    def test_the_refine_loads_the_union_of_the_fold_keys_of_the_row_sets_its_windows_use(self, rig, tmp_path):
        model = _load(rig, mode="i2v", upscale=True)
        H3VideoBackend().image_to_video(model, _image(tmp_path / "a.png"), "x", 128, 64, 175, 3, 8, str(tmp_path / "out.mp4"), stage1_steps=4)
        assert len(rig.calls["copy.load"]) == 1
        # stage 1 keeps the whole-clip keys; window 0 holds the image and the others hold none
        assert set(rig.calls["copy.load"][0]["keys"]) == {("fold", "keyframe"), ("fold", "keyframe", 6), ("fold", "plain", 6)}

    def test_a_text_to_video_refine_loads_only_the_plain_keys(self, rig, tmp_path):
        self._run(rig, tmp_path, num_frames=175)
        assert rig.calls["copy.load"][-1]["keys"] == [("fold", "plain"), ("fold", "plain", 6)]

    def test_a_single_window_with_an_image_loads_only_the_keyframe_keys(self, rig, tmp_path):
        model = _load(rig, mode="i2v", upscale=True)
        H3VideoBackend().image_to_video(model, _image(tmp_path / "a.png"), "x", 128, 64, FRAMES, 3, 8, str(tmp_path / "out.mp4"), stage1_steps=4)
        assert rig.calls["copy.load"][-1]["keys"] == [("fold", "keyframe"), ("fold", "keyframe", 6)]


class TestUpscaleLatents:
    def _model(self, rig: Rig, tmp_path: Path, *, stats: dict[str, Any] | None, with_file: bool = True) -> Any:
        model = _load(rig, upscale=True)
        (model.files.repo_dir / "vae").mkdir(parents=True)
        if stats is not None:
            (model.files.repo_dir / "vae" / "config.json").write_text(json.dumps(stats))
        files = dataclasses.replace(model.files, latent_upsampler_file=tmp_path / "net.safetensors" if with_file else None)
        return dataclasses.replace(model, files=files)

    def test_it_loads_the_net_and_upscales_with_the_vae_statistics(self, rig, tmp_path, monkeypatch):
        from zvisiongenerator.backends.cuda.video.h3 import latent_upsampler

        model = self._model(rig, tmp_path, stats={"latents_mean": [0.5] * 24, "latents_std": [2.0] * 24})
        calls: dict[str, Any] = {}
        monkeypatch.setattr(latent_upsampler, "load_latent_upsampler", lambda path, device: (calls.__setitem__("load", (path, device)), "net")[1])
        monkeypatch.setattr(latent_upsampler, "upscale_latents", lambda net, latents, mean, std: (calls.__setitem__("up", (net, tuple(latents.shape), mean, std)), "result")[1])

        assert _REAL_UPSCALE_LATENTS(model, torch.zeros(1, 24, 7, 2, 4)) == "result"
        assert calls["load"] == (tmp_path / "net.safetensors", model.device)
        assert calls["up"] == ("net", (1, 24, 7, 2, 4), [0.5] * 24, [2.0] * 24)

    def test_a_vae_config_without_statistics_is_refused(self, rig, tmp_path):
        model = self._model(rig, tmp_path, stats={"scaling_factor": 1})
        with pytest.raises(RuntimeError, match="latents_mean"):
            _REAL_UPSCALE_LATENTS(model, torch.zeros(1, 24, 7, 2, 4))

    def test_a_model_loaded_without_the_net_file_is_refused(self, rig, tmp_path):
        model = self._model(rig, tmp_path, stats={"latents_mean": [0.0], "latents_std": [1.0]}, with_file=False)
        with pytest.raises(RuntimeError, match="latent upscaler"):
            _REAL_UPSCALE_LATENTS(model, torch.zeros(1, 24, 7, 2, 4))


class TestRefineStart:
    def test_it_is_the_last_two_forwards_of_the_eight_step_schedule(self):
        assert h3_backend._refine_start(PRESET) == 6


# --- extend --------------------------------------------------------------------------------------------------------

EXTEND = 17
WINDOW = 22 + EXTEND


def _window_waveform(latent_frames: int) -> torch.Tensor:
    """A window whose sound is silent under the carried 22 frames and a constant 0.5 afterwards."""
    samples = latent_frames * 800
    wave_ = torch.full((2, samples), 0.5)
    wave_[:, : round(22 / 24 * 32000)] = 0.0
    return wave_


class TestExtend:
    def _extend(self, rig: Rig, tmp_path: Path, *, source=None, model=None, **kwargs: Any) -> Any:
        arguments: dict[str, Any] = dict(extend_frames=EXTEND, seed=7, steps=8, segment_dir=tmp_path, audio_output=True)
        arguments.update(kwargs)
        return H3VideoBackend().extend_video(model or _load(rig, mode="extend"), source or make_extend_source(width=WIDTH, height=HEIGHT), "she waves", **arguments)

    def test_stages_in_order_with_the_tail_and_its_audio_encoded_first(self, rig, tmp_path):
        self._extend(rig, tmp_path)
        assert rig.events == [
            "read_tail",
            "read_tail_audio",
            "schedulers",
            "presentation",
            "text_encoder.load",
            "text_encoder.encode",
            "release",
            "vae_encoder.load",
            "tail",
            "release",
            "audio_vae.load",
            "tail_audio",
            "release",
            "copy.load",
            "release",  # the text front end ran and let go of its GPU memory
            "denoise",
            "release",
            "video_vae.load",
            "decode_video",
            "release",
            "audio_vae.load",
            "decode_audio",
            "release",
            "segment_frames",
            "release",
        ]
        assert rig.row_sets == ["extend"]

    def test_reads_22_frames_and_their_audio_at_32_khz(self, rig, tmp_path):
        self._extend(rig, tmp_path)
        assert rig.last("read_tail") == {"frames": 22}
        assert rig.last("read_tail_audio") == {"sample_rate": 32000, "frames": 22}
        assert rig.last("tail")["shape"] == (22, HEIGHT, WIDTH, 3)
        assert rig.last("tail_audio")["shape"] == (2, round(22 / 24 * 32000))

    def test_the_window_is_the_22_tail_frames_plus_the_new_ones(self, rig, tmp_path):
        self._extend(rig, tmp_path)
        denoise = rig.last("denoise")
        assert denoise["geo"].num_frames == WINDOW
        assert (denoise["geo"].width, denoise["geo"].height) == (WIDTH, HEIGHT)
        held = denoise["conditioning"]
        assert held.keyframes == () and held.anchors == ()
        assert tuple(held.tail_latents.shape[:3]) == (1, 24, 7)
        assert tuple(held.tail_audio.shape) == (74, 32)
        assert rig.last("presentation")["images"] == [] and rig.last("text_encoder.load")["vision"] is False
        assert denoise["seed"] == 7
        assert rig.last("copy.load")["keys"] == [("fold", "extend")]

    def test_the_segment_has_only_the_new_frames(self, rig, tmp_path):
        segment = self._extend(rig, tmp_path)
        written = rig.last("segment_frames")
        # the fake decode fills frame i with the value i: the 22 carried frames (0..21) are gone
        assert [int(frame[0, 0, 0]) for frame in written["frames"]] == list(range(22, WINDOW))
        assert len(written["frames"]) == EXTEND
        assert str(tmp_path / "segment.mp4") in written["command"]
        assert isinstance(segment, ExtendSegment)
        assert segment.video_path == tmp_path / "segment.mp4"

    def test_the_audio_segment_starts_at_the_new_frames_and_has_the_exact_length(self, rig, tmp_path):
        rig.window_waveform = _window_waveform
        segment = self._extend(rig, tmp_path)
        assert segment.audio_path == tmp_path / "segment.wav"
        assert segment.lead_samples == 0
        with wave.open(str(segment.audio_path), "rb") as reader:
            assert (reader.getnchannels(), reader.getframerate(), reader.getnframes()) == (2, 48000, EXTEND * 2000)
            pcm = np.frombuffer(reader.readframes(reader.getnframes()), dtype=np.int16).reshape(-1, 2).T / 32767
        # silence under the carried frames was dropped: the new part is the constant 0.5 from its first samples on
        assert np.abs(pcm[:, 300:-300] - 0.5).max() < 0.02
        assert np.abs(pcm[:, :40]).max() > 0.2

    def test_the_audio_is_cut_at_the_join_rate_by_the_tail_length(self, rig):
        waveform = _window_waveform(65)  # 52000 samples at 32 kHz: 39 frames
        assert waveform.shape[1] == 52000
        audio = h3_backend._new_audio(waveform, EXTEND)
        assert audio.shape == (2, EXTEND * 2000)
        assert audio.dtype == np.float32

    def test_a_short_window_audio_is_faded_and_padded_to_the_exact_length(self, rig):
        audio = h3_backend._new_audio(torch.full((2, 40000), 0.5), EXTEND)  # ends before the window does
        assert audio.shape == (2, EXTEND * 2000)
        assert audio[:, -1].max() == 0.0

    def test_audio_output_off_writes_the_video_only(self, rig, tmp_path):
        segment = self._extend(rig, tmp_path, audio_output=False)
        assert segment.audio_path is None and segment.lead_samples == 0
        assert not (tmp_path / "segment.wav").exists()

    def test_a_silent_source_reads_no_audio_and_writes_none(self, rig, tmp_path):
        segment = self._extend(rig, tmp_path, source=make_extend_source(width=WIDTH, height=HEIGHT, has_audio=False))
        assert "read_tail_audio" not in rig.calls and "tail_audio" not in rig.calls
        assert rig.last("denoise")["conditioning"].tail_audio is None
        assert rig.row_sets == ["keyframe"]  # without a held sound the forwards need the keys of a keyframe-only clip
        assert segment.audio_path is None

    def test_longer_extensions_make_longer_windows(self, rig, tmp_path):
        self._extend(rig, tmp_path, extend_frames=34)
        assert rig.last("denoise")["geo"].num_frames == 56
        assert len(rig.last("segment_frames")["frames"]) == 34

    @pytest.mark.parametrize("frames", [-17, 18])
    def test_extend_frames_must_be_a_positive_multiple_of_17(self, rig, tmp_path, frames):
        with pytest.raises(ValueError, match="multiple of 17"):
            self._extend(rig, tmp_path, extend_frames=frames)
        assert rig.events == []

    @pytest.mark.parametrize("fps", [23.976])
    def test_a_source_that_is_not_24_fps_is_refused(self, rig, tmp_path, fps):
        with pytest.raises(ValueError, match="24 fps"):
            self._extend(rig, tmp_path, source=make_extend_source(width=WIDTH, height=HEIGHT, fps=fps))
        assert rig.events == []

    def test_a_source_that_is_not_32_aligned_is_refused(self, rig, tmp_path):
        with pytest.raises(ValueError, match="multiple of 32"):
            self._extend(rig, tmp_path, source=make_extend_source(width=100, height=HEIGHT))
        assert rig.events == []

    def test_a_model_not_loaded_for_extend_is_refused(self, rig, tmp_path):
        with pytest.raises(RuntimeError, match="'extend'"):
            self._extend(rig, tmp_path, model=_load(rig, mode="i2v"))

    def test_a_window_that_decodes_to_the_wrong_length_is_an_error(self, rig, tmp_path, monkeypatch):
        monkeypatch.setattr(decode, "decode_video", lambda vae, latents: [np.zeros((HEIGHT, WIDTH, 3), np.uint8)] * 30)
        with pytest.raises(RuntimeError, match="30 frames, expected 39"):
            self._extend(rig, tmp_path)

    def test_progress_runs_under_the_video_phase(self, rig, tmp_path):
        events: list[dict[str, Any]] = []
        self._extend(rig, tmp_path, step_callback=events.append)
        assert [event["current_step"] for event in events] == list(range(1, 9))
        assert {event["phase"] for event in events} == {"video"}

    # --- out of memory -------------------------------------------------------------------------------------------------

    @pytest.mark.parametrize(
        ("kind", "stage", "width", "height", "frames"),
        [
            ("t2v", "denoise", WIDTH, HEIGHT, FRAMES),
            ("upscale", "refine", 128, 64, FRAMES),
            ("upscale", "decode", 128, 64, FRAMES),
            ("extend", "denoise", WIDTH, HEIGHT, WINDOW),
        ],
    )
    def test_an_out_of_memory_error_reports_the_target_size_and_frames(self, rig, tmp_path, kind, stage, width, height, frames):
        # One wrapper serves t2v, i2v and the upscale stages (which report the target size, not the half-size stage), and extend has its own.
        with pytest.raises(RuntimeError) as raised:
            if kind == "extend":
                rig.oom_in = stage
                TestExtend()._extend(rig, tmp_path)
            else:
                model = _load(rig, upscale=kind == "upscale")
                rig.oom_in = stage
                _t2v(model, tmp_path / "out.mp4", **({"width": width, "height": height, "stage1_steps": 4} if kind == "upscale" else {}))
        message = str(raised.value)
        assert f"{width}x{height}" in message and f"{frames} frames" in message
        assert isinstance(raised.value.__cause__, torch.cuda.OutOfMemoryError)
        assert rig.events[-1] == "release"

    def test_other_errors_are_not_rewritten(self, rig, tmp_path, monkeypatch):
        model = _load(rig)
        monkeypatch.setattr(decode, "decode_video", lambda vae, latents: (_ for _ in ()).throw(ValueError("bad latents")))
        with pytest.raises(ValueError, match="bad latents"):
            _t2v(model, tmp_path / "out.mp4")


# --- real encode ---------------------------------------------------------------------------------------------------


# --- audio track ---------------------------------------------------------------------------------------------------


TRACK = AudioTrack("/audio/voice.mp3", 1.5)
TRACK_FRAMES = 39  # 17 * 2 + 5: 65 audio latents per channel, more than the 37 of a tail


@pytest.fixture
def track_reads(rig: Rig, monkeypatch: pytest.MonkeyPatch) -> Rig:
    """Replace the track readers with recorders that return a constant 0.25."""

    def read_track(track, rate, seconds):
        rig.note("read_track", path=track.path, rate=rate, start=track.start, seconds=seconds)
        return np.full((2, round(seconds * rate)), 0.25, np.float32)

    def window_waveform(source, track, *, carry_frames, extend_frames, rate):
        rig.note("window_waveform", track=track, carry_frames=carry_frames, extend_frames=extend_frames, rate=rate)
        return np.full((2, round((carry_frames + extend_frames) / 24 * rate)), 0.25, np.float32)

    monkeypatch.setattr(h3_backend, "read_track", read_track)
    monkeypatch.setattr(h3_backend, "window_waveform", window_waveform)
    return rig


class TestTextFrontEnd:
    """The transformer's text front end (context embedder and token refiner) runs once per clip, before the forwards, and every forward takes its result."""

    REFINED_TEXT = torch.full((1, 3, 4), REFINED)

    def _upscaled(self, rig: Rig, tmp_path: Path, **kwargs: Any) -> Any:
        arguments: dict[str, Any] = dict(width=128, height=64, num_frames=FRAMES, stage1_steps=4)
        arguments.update(kwargs)
        return _t2v(_load(rig, upscale=True), tmp_path / "out.mp4", **arguments)

    def test_a_clip_refines_the_encoders_text_once_before_its_forwards(self, rig, tmp_path):
        _t2v(_load(rig), tmp_path / "out.mp4")

        assert [len(front_end.refinements) for front_end in rig.front_ends] == [1]
        assert torch.equal(rig.front_ends[0].refinements[0], torch.zeros(1, 3, 4))  # what the text encoder made
        assert rig.order == ["text", "denoise"]

    def test_the_forwards_take_the_refined_text(self, rig, tmp_path):
        _t2v(_load(rig), tmp_path / "out.mp4")

        assert torch.equal(rig.last("denoise")["embeds"], self.REFINED_TEXT)

    def test_a_shared_transformer_refines_once_for_stage_one_and_every_refine_window(self, rig, tmp_path):
        self._upscaled(rig, tmp_path, num_frames=124)

        assert len(rig.calls["refine"]) == 2
        assert [len(front_end.refinements) for front_end in rig.front_ends] == [1]
        assert rig.order == ["text", "denoise", "refine", "refine"]
        assert torch.equal(rig.calls["denoise"][0]["embeds"], self.REFINED_TEXT)
        assert all(torch.equal(call["embeds"], self.REFINED_TEXT) for call in rig.calls["refine"])

    def test_the_second_load_of_a_review_takes_the_stage_one_text_and_refines_nothing(self, rig, tmp_path):
        self._upscaled(rig, tmp_path, review=lambda path: None)

        assert rig.events.count("copy.load") == 2
        assert [len(front_end.refinements) for front_end in rig.front_ends] == [1, 0]
        assert rig.order == ["text", "denoise", "refine"]
        assert torch.equal(rig.last("refine")["embeds"], self.REFINED_TEXT)

    def test_an_extension_refines_once(self, rig, tmp_path):
        H3VideoBackend().extend_video(
            _load(rig, mode="extend"), make_extend_source(width=WIDTH, height=HEIGHT), "she waves", extend_frames=EXTEND, seed=7, steps=8, segment_dir=tmp_path, audio_output=True
        )

        assert [len(front_end.refinements) for front_end in rig.front_ends] == [1]
        assert rig.order == ["text", "denoise"]

    def test_each_clip_refines_its_own_text(self, rig, tmp_path):
        model = _load(rig)
        _t2v(model, tmp_path / "first.mp4")
        _t2v(model, tmp_path / "second.mp4")

        assert [len(front_end.refinements) for front_end in rig.front_ends] == [1, 1]

    def test_user_loras_are_in_the_transformer_before_its_front_end_is_taken(self, rig, tmp_path):
        lora = tmp_path / "style.safetensors"
        lora.write_bytes(b"x")

        _t2v(_load(rig, loras=[(str(lora), 0.7)]), tmp_path / "out.mp4")

        assert rig.last("copy.load")["loras"] == ((lora, 0.7),)  # the load merges the refiner and sets the embedder's adapter; the front end then runs as loaded
        assert len(rig.front_ends) == 1

    def test_a_shared_front_end_is_handed_over_once(self):
        shared = h3_backend._SharedTransformer([])
        shared.front_end = _FrontEnd(Rig(Path()))

        shared.take_front_end()

        with pytest.raises(RuntimeError, match="no text front end"):
            shared.take_front_end()


class TestClipSpecRowSet:
    def _spec(self, **overrides: Any) -> h3_backend._ClipSpec:
        return h3_backend._ClipSpec(prompt="p", width=WIDTH, height=HEIGHT, num_frames=TRACK_FRAMES, seed=1, forwards=8, **overrides)

    @pytest.mark.parametrize(
        ("overrides", "row_set"),
        [
            ({}, "plain"),
            ({"tail": np.zeros(1), "tail_audio": np.zeros(1)}, "extend"),
            ({"track": True, "tail_audio": np.zeros(1)}, "track"),
            ({"track": True, "tail_audio": np.zeros(1), "tail": np.zeros(1)}, "track_keyframe"),
        ],
    )
    def test_a_track_never_uses_the_extend_keys(self, overrides, row_set):
        assert self._spec(**overrides).row_set == row_set


class TestAudioTrack:
    def test_text_to_video_holds_every_audio_row_of_the_track_window(self, track_reads, tmp_path):
        rig = track_reads
        model = _load(rig)
        _t2v(model, tmp_path / "out.mp4", num_frames=TRACK_FRAMES, audio_track=TRACK)
        assert rig.last("read_track") == {"path": "/audio/voice.mp3", "rate": 32000, "start": 1.5, "seconds": TRACK_FRAMES / 24}
        assert rig.events.index("read_track") < rig.events.index("schedulers")  # an unreadable track fails before any model loads
        assert rig.last("tail_audio") == {"shape": (2, round(TRACK_FRAMES / 24 * 32000)), "latents": 65}
        held = rig.last("denoise")["conditioning"]
        assert held.keyframes == () and held.tail_latents is None
        assert tuple(held.tail_audio.shape) == (130, 32) and held.held_audio_latents == rig.last("denoise")["geo"].audio_latents
        assert rig.row_sets == ["track"]
        assert "vae_encoder.load" not in rig.calls  # no keyframe and no tail to encode

    def test_a_clip_without_a_track_holds_nothing(self, track_reads, tmp_path):
        rig = track_reads
        _t2v(_load(rig), tmp_path / "out.mp4")
        assert "read_track" not in rig.calls and "tail_audio" not in rig.calls
        assert rig.last("denoise")["conditioning"].tail_audio is None
        assert rig.row_sets == ["plain"]

    def test_image_to_video_holds_the_track_with_the_keyframe_keys(self, track_reads, tmp_path):
        rig = track_reads
        model = _load(rig, mode="i2v")
        H3VideoBackend().image_to_video(model, _image(tmp_path / "a.png"), "waves", WIDTH, HEIGHT, TRACK_FRAMES, 3, 8, str(tmp_path / "out.mp4"), audio_track=TRACK)
        held = rig.last("denoise")["conditioning"]
        assert (len(held.keyframes), held.anchors) == (1, ("first",))
        assert tuple(held.tail_audio.shape) == (130, 32)
        assert rig.row_sets == ["track_keyframe"]
        assert rig.last("copy.load")["keys"] == [("fold", "track_keyframe")]

    def test_the_clip_is_written_with_the_models_own_decoding_of_the_held_sound(self, track_reads, tmp_path):
        rig = track_reads
        _t2v(_load(rig), tmp_path / "out.mp4", num_frames=TRACK_FRAMES, audio_track=TRACK)
        assert rig.last("encode_video")["audio_sample_rate"] == 32000 and rig.last("decode_audio")["shape"] == (2, 32, 65)

    def _extend(self, rig: Rig, tmp_path: Path, **kwargs: Any) -> Any:
        source = kwargs.pop("source", None) or make_extend_source(width=WIDTH, height=HEIGHT)
        arguments: dict[str, Any] = dict(extend_frames=EXTEND, seed=7, steps=8, segment_dir=tmp_path, audio_track=TRACK)
        arguments.update(kwargs)
        # The workflow generates no sound of its own with a track.
        arguments.setdefault("audio_output", arguments["audio_track"] is None)
        return H3VideoBackend().extend_video(_load(rig, mode="extend"), source, "she waves", **arguments)

    @pytest.mark.parametrize("has_audio", [True, False])
    def test_extend_holds_the_whole_window_and_writes_no_segment_wav(self, track_reads, tmp_path, has_audio):
        rig = track_reads
        segment = self._extend(rig, tmp_path, source=make_extend_source(width=WIDTH, height=HEIGHT, has_audio=has_audio))
        assert rig.last("window_waveform") == {"track": TRACK, "carry_frames": 22, "extend_frames": EXTEND, "rate": 32000}
        assert "read_tail_audio" not in rig.calls  # the source's sound is the first part of the window waveform
        assert rig.last("tail_audio") == {"shape": (2, round(WINDOW / 24 * 32000)), "latents": 65}
        held = rig.last("denoise")["conditioning"]
        assert tuple(held.tail_latents.shape[:3]) == (1, 24, 7)
        assert held.held_audio_latents == rig.last("denoise")["geo"].audio_latents
        assert rig.row_sets == ["track_keyframe"]  # never "extend": no audio row is generated
        assert segment.audio_path is None and segment.lead_samples == 0
        assert not (tmp_path / "segment.wav").exists()
        assert (tmp_path / "segment.mp4") == segment.video_path

    def test_extend_without_a_track_still_pins_the_tail_sound_and_writes_the_wav(self, track_reads, tmp_path):
        rig = track_reads
        rig.window_waveform = _window_waveform
        segment = self._extend(rig, tmp_path, audio_track=None)
        assert "window_waveform" not in rig.calls
        assert rig.last("tail_audio")["latents"] == conditioning.TAIL_AUDIO_LATENTS
        assert rig.row_sets == ["extend"]
        assert segment.audio_path == tmp_path / "segment.wav"


# --- reference images ----------------------------------------------------------------------------------------------


@pytest.fixture
def refs(rig: Rig, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Rig:
    """The rig with the Ref2VA copy, the continuation presentation and the reference encoder replaced by recorders."""
    files = H3Files(tmp_path / "repo", tmp_path / "te", (tmp_path / "te" / "model-1.safetensors",), tmp_path / "turbo.safetensors")
    ref2va_dir = tmp_path / "models" / "h3@ref2va-q4"
    monkeypatch.setattr(h3_backend.converted_h3, "ensure_ref2va_copy", lambda models_dir, preset, device: (rig.note("ensure_ref2va_copy", models_dir=models_dir, preset=preset), ref2va_dir)[1])
    monkeypatch.setattr(h3_backend, "_converted_copy", lambda folder, manifest, preset, upscale: (rig.note("converted_copy", folder=folder, upscale=upscale, preset=preset), (files, folder))[1])
    monkeypatch.setattr(
        text_encoder,
        "tokenize_continuation",
        lambda prompt, tokenizer_dir, processor_dir, images, tail, has_sound: (
            rig.note("continuation", prompt=prompt, images=list(images), tail=tuple(tail.shape), has_sound=has_sound),
            SimpleNamespace(token_tags=(1,) * 2 + (0,) * (len(images) + 1) + (1,)),
        )[1],
    )
    monkeypatch.setattr(conditioning, "encode_reference", lambda enc, image: (rig.note("reference", size=image.size), torch.zeros(1, 24, 1, image.size[1] // 16, image.size[0] // 16))[1])
    return rig


def _load_refs(rig: Rig, **kwargs: Any) -> Any:
    return _load(rig, references=True, **kwargs)


def _picture(path: Path, color: tuple[int, int, int] = (30, 30, 200)) -> str:
    return _image(path, (200, 100), color)  # prepares to 2048 x 1024: the short edge becomes 1024


REFERENCE_SIZE = (2048, 1024)


class TestReferencesLoad:
    def test_the_ref2va_copy_is_built_after_the_runtime_is_configured_and_serves_the_stock_model(self, refs, tmp_path):
        model, _ = H3VideoBackend().load_model("MiniMaxAI/MiniMax-H3", preset=PRESET, references=True)
        assert refs.events.index("configure_torch_runtime") < refs.events.index("ensure_ref2va_copy")
        assert refs.last("ensure_ref2va_copy")["models_dir"] == tmp_path / "models" and refs.last("ensure_ref2va_copy")["preset"] == reference_preset(PRESET)
        assert refs.last("converted_copy") == {"folder": tmp_path / "models" / "h3@ref2va-q4", "upscale": False, "preset": reference_preset(PRESET)}
        assert model.copy_dir == tmp_path / "models" / "h3@ref2va-q4"
        assert "ensure_copy" not in refs.calls and "resolve_files" not in refs.calls  # stock's own transformer is never read

    @staticmethod
    def _folder(tmp_path: Path, **manifest: Any) -> Path:
        from zvisiongenerator.utils.h3_converted import write_converted_h3

        folder = tmp_path / "my-tune"
        folder.mkdir()
        write_converted_h3(folder, {"storage": "nf4-folded", "turbo": "distilled", **manifest})
        return folder

    def test_a_converted_normal_model_with_pictures_runs_itself_with_the_normal_preset(self, refs, tmp_path):
        folder = self._folder(tmp_path)
        model, _ = H3VideoBackend().load_model(str(folder), preset=PRESET, references=True, model_name="my-tune")
        assert model.copy_dir == folder
        assert "ensure_ref2va_copy" not in refs.calls  # stock's Ref2VA copy is never built or read
        assert (model.preset.lora_scale, model.preset.schedules) == (PRESET.lora_scale, PRESET.schedules)

    def test_a_converted_normal_model_feeds_its_pictures_through_the_reference_layout(self, refs, tmp_path):
        folder = self._folder(tmp_path)
        model = _load(refs, references=True, path=str(folder))
        _t2v(model, tmp_path / "out.mp4", references=[_picture(tmp_path / "a.png")])
        assert refs.last("presentation")["prompt"] == "[reference generation] waves"
        assert refs.row_sets == ["keyframe"]

    @pytest.mark.parametrize("references", [True, False])
    def test_a_converted_reference_model_runs_itself_with_the_reference_preset_with_or_without_pictures(self, refs, tmp_path, references):
        folder = self._folder(tmp_path, partition="reference")
        model, _ = H3VideoBackend().load_model(str(folder), preset=PRESET, references=references)
        assert model.copy_dir == folder
        assert "ensure_ref2va_copy" not in refs.calls and "ensure_copy" not in refs.calls
        assert (model.preset.lora_scale, model.preset.schedules) == (PRESET.reference_lora_scale, PRESET.reference_schedules)
        assert refs.last("converted_copy")["preset"] == reference_preset(PRESET)

    @pytest.mark.parametrize("steps", [4, 8])
    def test_a_converted_reference_model_without_pictures_samples_the_reference_schedule(self, refs, tmp_path, steps):
        model = _load(refs, path=str(self._folder(tmp_path, partition="reference")))
        _t2v(model, tmp_path / "out.mp4", steps=steps)
        assert refs.last("schedulers")["schedule"] == PRESET.reference_schedules[steps]
        assert refs.last("presentation")["prompt"] == "waves"

    def test_an_upscale_load_asks_for_the_upsampler(self, refs):
        H3VideoBackend().load_model("MiniMaxAI/MiniMax-H3", preset=PRESET, references=True, upscale=True)
        assert refs.last("converted_copy")["upscale"] is True

    def test_user_loras_apply_to_the_ref2va_copy(self, refs, tmp_path):
        lora = tmp_path / "style.safetensors"
        lora.write_bytes(b"x")
        model = _load_refs(refs, loras=[(str(lora), 0.7)])
        _t2v(model, tmp_path / "out.mp4", references=[_picture(tmp_path / "r.png")])
        assert refs.last("copy.load")["loras"] == ((lora, 0.7),)

    def test_a_load_without_references_keeps_the_stock_route(self, refs):
        H3VideoBackend().load_model("MiniMaxAI/MiniMax-H3", preset=PRESET)
        assert "ensure_ref2va_copy" not in refs.calls and "ensure_copy" in refs.calls

    def test_the_ref2va_copy_and_the_model_use_the_reference_strength_and_schedules(self, refs):
        model, _ = H3VideoBackend().load_model("MiniMaxAI/MiniMax-H3", preset=PRESET, references=True)
        built = refs.last("ensure_ref2va_copy")["preset"]
        assert (built.lora_scale, built.schedules) == (PRESET.reference_lora_scale, PRESET.reference_schedules)
        assert (model.preset.lora_scale, model.preset.schedules) == (PRESET.reference_lora_scale, PRESET.reference_schedules)

    def test_a_load_without_references_keeps_the_family_strength_and_schedules(self, refs):
        model, _ = H3VideoBackend().load_model("MiniMaxAI/MiniMax-H3", preset=PRESET)
        assert (model.preset.lora_scale, model.preset.schedules) == (PRESET.lora_scale, PRESET.schedules)
        assert refs.last("ensure_copy")["args"][5] == PRESET.lora_scale

    @pytest.mark.parametrize("steps", [4, 8])
    def test_a_clip_with_references_samples_the_reference_schedule(self, refs, tmp_path, steps):
        _t2v(_load_refs(refs), tmp_path / "out.mp4", steps=steps, references=[_picture(tmp_path / "a.png")])
        assert refs.last("schedulers")["schedule"] == PRESET.reference_schedules[steps]


class TestReferencesTextToVideo:
    def test_the_references_are_encoded_at_their_own_size_and_not_fitted_to_the_canvas(self, refs, tmp_path):
        _t2v(_load_refs(refs), tmp_path / "out.mp4", references=[_picture(tmp_path / "a.png"), _picture(tmp_path / "b.png")])
        assert [call["size"] for call in refs.calls["reference"]] == [REFERENCE_SIZE, REFERENCE_SIZE]
        assert [image.size for image in refs.last("presentation")["images"]] == [REFERENCE_SIZE, REFERENCE_SIZE]
        held = refs.last("denoise")["conditioning"]
        assert [tuple(latents.shape) for latents in held.references] == [(1, 24, 1, 64, 128)] * 2
        assert held.keyframes == () and "keyframe" not in refs.calls

    def test_the_vision_tower_loads_and_the_vae_encoder_runs_for_the_references(self, refs, tmp_path):
        _t2v(_load_refs(refs), tmp_path / "out.mp4", references=[_picture(tmp_path / "a.png")])
        assert refs.last("text_encoder.load")["vision"] is True
        assert refs.events.index("text_encoder.encode") < refs.events.index("vae_encoder.load") < refs.events.index("denoise")

    def test_the_prompt_is_the_task_tag_then_the_users_text(self, refs, tmp_path):
        _t2v(_load_refs(refs), tmp_path / "out.mp4", references=[_picture(tmp_path / "a.png")])
        assert refs.last("presentation")["prompt"] == "[reference generation] waves"

    def test_the_row_set_has_the_reference_rows(self, refs, tmp_path):
        _t2v(_load_refs(refs), tmp_path / "out.mp4", references=[_picture(tmp_path / "a.png")])
        assert refs.row_sets == ["keyframe"]
        assert refs.last("copy.load")["keys"] == [("fold", "keyframe")]

    def test_a_clip_without_references_sends_the_plain_prompt_and_holds_none(self, refs, tmp_path):
        _t2v(_load_refs(refs), tmp_path / "out.mp4")
        assert refs.last("presentation")["prompt"] == "waves" and refs.last("denoise")["conditioning"].references == ()
        assert refs.row_sets == ["plain"] and "reference" not in refs.calls

    def test_an_audio_track_adds_the_audio_reuse_clause_and_the_track_row_set(self, refs, track_reads, tmp_path):
        _t2v(_load_refs(refs), tmp_path / "out.mp4", references=[_picture(tmp_path / "a.png")], audio_track=TRACK)
        assert refs.last("presentation")["prompt"] == "[reference generation + audio reuse] waves"
        assert refs.row_sets == ["track_keyframe"]

    def test_a_missing_reference_fails_before_any_model_loads(self, refs, tmp_path):
        with pytest.raises(FileNotFoundError):
            _t2v(_load_refs(refs), tmp_path / "out.mp4", references=[str(tmp_path / "missing.png")])
        assert "presentation" not in refs.calls


class TestReferencesImageToVideo:
    def test_the_first_frame_follows_the_references_as_the_next_picture_at_the_canvas_size(self, refs, tmp_path):
        model = _load_refs(refs, mode="i2v")
        H3VideoBackend().image_to_video(
            model, _image(tmp_path / "first.png"), "waves", WIDTH, HEIGHT, FRAMES, 3, 8, str(tmp_path / "out.mp4"), references=[_picture(tmp_path / "a.png"), _picture(tmp_path / "b.png")]
        )
        assert refs.last("presentation")["prompt"] == "[reference generation + keyframe completion] waves"
        assert [image.size for image in refs.last("presentation")["images"]] == [REFERENCE_SIZE, REFERENCE_SIZE, (WIDTH, HEIGHT)]
        held = refs.last("denoise")["conditioning"]
        assert (len(held.references), len(held.keyframes), held.anchors) == (2, 1, ("first",))
        assert [call["canvas"] for call in refs.calls["keyframe"]] == [(WIDTH, HEIGHT)]
        assert refs.row_sets == ["keyframe"]

    def test_the_last_frame_follows_the_first_as_the_last_picture(self, refs, tmp_path):
        model = _load_refs(refs, mode="i2v")
        H3VideoBackend().image_to_video(
            model,
            _image(tmp_path / "first.png"),
            "waves",
            WIDTH,
            HEIGHT,
            FRAMES,
            3,
            8,
            str(tmp_path / "out.mp4"),
            references=[_picture(tmp_path / "a.png")],
            end_image=_image(tmp_path / "last.png"),
        )
        assert refs.last("presentation")["prompt"] == "[reference generation + keyframe completion] waves"
        assert [image.size for image in refs.last("presentation")["images"]] == [REFERENCE_SIZE, (WIDTH, HEIGHT), (WIDTH, HEIGHT)]
        held = refs.last("denoise")["conditioning"]
        assert (len(held.references), len(held.keyframes), held.anchors) == (1, 2, ("first", "last"))
        assert refs.row_sets == ["keyframe"]

    def test_an_audio_track_adds_the_audio_reuse_clause(self, refs, track_reads, tmp_path):
        model = _load_refs(refs, mode="i2v")
        H3VideoBackend().image_to_video(
            model, _image(tmp_path / "f.png"), "waves", WIDTH, HEIGHT, TRACK_FRAMES, 3, 8, str(tmp_path / "out.mp4"), references=[_picture(tmp_path / "a.png")], audio_track=TRACK
        )
        assert refs.last("presentation")["prompt"] == "[reference generation + keyframe completion + audio reuse] waves"
        assert refs.row_sets == ["track_keyframe"]


class TestReferencesExtend:
    def _extend(self, rig: Rig, tmp_path: Path, **kwargs: Any) -> Any:
        source = kwargs.pop("source", None) or make_extend_source(width=WIDTH, height=HEIGHT)
        arguments: dict[str, Any] = dict(extend_frames=EXTEND, seed=7, steps=8, segment_dir=tmp_path, audio_output=True, references=[_picture(tmp_path / "a.png")])
        arguments.update(kwargs)
        return H3VideoBackend().extend_video(_load_refs(rig, mode="extend"), source, "she waves", **arguments)

    def test_the_tail_is_presented_as_a_video_after_the_pictures_with_the_tagged_prompt(self, refs, tmp_path):
        self._extend(refs, tmp_path)
        call = refs.last("continuation")
        assert call["prompt"] == ("[video continuation + reference generation] The target video continues <Video 1> as one continuous shot with no cut. she waves")
        assert [image.size for image in call["images"]] == [REFERENCE_SIZE]
        assert call["tail"] == (22, HEIGHT, WIDTH, 3) and call["has_sound"] is True
        assert "presentation" not in refs.calls and refs.last("text_encoder.load")["vision"] is True

    def test_the_tail_and_the_references_are_pinned_with_the_extend_row_set(self, refs, tmp_path):
        self._extend(refs, tmp_path)
        held = refs.last("denoise")["conditioning"]
        assert tuple(held.tail_latents.shape[:3]) == (1, 24, 7) and len(held.references) == 1 and held.keyframes == ()
        assert refs.row_sets == ["extend"]
        assert refs.last("tail")["shape"] == (22, HEIGHT, WIDTH, 3) and [call["size"] for call in refs.calls["reference"]] == [REFERENCE_SIZE]

    def test_a_silent_source_holds_no_sound_and_has_no_audio_label(self, refs, tmp_path):
        self._extend(refs, tmp_path, source=make_extend_source(width=WIDTH, height=HEIGHT, has_audio=False))
        assert refs.last("continuation")["has_sound"] is False
        assert refs.row_sets == ["keyframe"]

    def test_an_audio_track_runs_with_the_audio_reuse_tag(self, refs, track_reads, tmp_path):
        segment = self._extend(refs, tmp_path, audio_track=TRACK, audio_output=False)
        call = refs.last("continuation")
        assert call["prompt"] == ("[video continuation + reference generation + audio reuse] The target video continues <Video 1> as one continuous shot with no cut. she waves")
        assert call["has_sound"] is True
        assert refs.row_sets == ["track_keyframe"]
        assert segment.audio_path is None


class TestAlsoExtend:
    """``also_extend``: a t2v or i2v handle also extends, and an Extend with references still carries the ``extend`` task tag."""

    @staticmethod
    def _extend(rig: Rig, tmp_path: Path, model: Any, **kwargs: Any) -> Any:
        arguments: dict[str, Any] = dict(extend_frames=EXTEND, seed=7, steps=8, segment_dir=tmp_path, audio_output=True)
        arguments.update(kwargs)
        return H3VideoBackend().extend_video(model, make_extend_source(width=WIDTH, height=HEIGHT), "she waves", **arguments)

    def test_the_load_key_is_accepted_and_off_by_default(self, rig):
        assert H3VideoBackend().load_model("m", preset=PRESET, also_extend=True)[0].also_extend is True
        assert H3VideoBackend().load_model("m", preset=PRESET)[0].also_extend is False

    @pytest.mark.parametrize("mode", ["t2v", "i2v"])
    def test_a_flagged_handle_extends(self, rig, tmp_path, mode):
        segment = self._extend(rig, tmp_path, _load(rig, mode=mode, also_extend=True))
        assert isinstance(segment, ExtendSegment) and rig.row_sets == ["extend"]

    @pytest.mark.parametrize("mode", ["t2v", "i2v"])
    def test_an_unflagged_handle_still_refuses(self, rig, tmp_path, mode):
        with pytest.raises(RuntimeError, match="'extend'"):
            self._extend(rig, tmp_path, _load(rig, mode=mode))

    def test_the_flag_does_not_let_a_handle_make_the_other_new_modes(self, rig, tmp_path):
        with pytest.raises(RuntimeError, match="'t2v'"):
            _t2v(_load(rig, mode="i2v", also_extend=True), tmp_path / "out.mp4")

    def test_a_flagged_upscale_handle_needs_stage1_steps_to_extend(self, rig, tmp_path):
        with pytest.raises(ValueError, match="stage1_steps must be provided"):
            self._extend(rig, tmp_path, _load(rig, mode="t2v", also_extend=True, upscale=True))
        assert rig.events == []

    @pytest.mark.parametrize("mode", ["t2v", "i2v"])
    def test_an_extend_with_references_uses_the_extend_tag_whatever_the_handle_was_loaded_for(self, refs, tmp_path, mode):
        self._extend(refs, tmp_path, _load_refs(refs, mode=mode, also_extend=True), references=[_picture(tmp_path / "a.png")])
        assert refs.last("continuation")["prompt"] == ("[video continuation + reference generation] The target video continues <Video 1> as one continuous shot with no cut. she waves")

    def test_a_new_clip_on_a_flagged_handle_keeps_its_own_tag(self, refs, tmp_path):
        model = _load_refs(refs, mode="t2v", also_extend=True)
        _t2v(model, tmp_path / "out.mp4", references=[_picture(tmp_path / "a.png")])
        assert refs.last("presentation")["prompt"] == "[reference generation] waves"


class TestReferencesUpscale:
    def _run(self, refs: Rig, tmp_path: Path, frames: int = FRAMES, **kwargs: Any) -> Any:
        model = _load_refs(refs, mode="i2v", upscale=True)
        return H3VideoBackend().image_to_video(
            model,
            _image(tmp_path / "first.png"),
            "waves",
            128,
            64,
            frames,
            3,
            8,
            str(tmp_path / "out.mp4"),
            stage1_steps=4,
            references=[_picture(tmp_path / "a.png"), _picture(tmp_path / "b.png")],
            **kwargs,
        )

    def test_stage_one_holds_the_references_and_the_half_size_first_frame_as_the_next_picture(self, refs, tmp_path):
        self._run(refs, tmp_path)
        assert refs.last("presentation")["prompt"] == "[reference generation + keyframe completion] waves"
        assert [image.size for image in refs.last("presentation")["images"]] == [REFERENCE_SIZE, REFERENCE_SIZE, (64, 32)]
        assert len(refs.last("denoise")["conditioning"].references) == 2

    def test_the_references_are_encoded_once_and_every_window_holds_the_same_latents(self, refs, tmp_path):
        self._run(refs, tmp_path, frames=175)
        assert len(refs.calls["reference"]) == 2  # stage 1 only; the refine reuses them
        stage_one = refs.last("denoise")["conditioning"].references
        windows = [call["conditioning"] for call in refs.calls["refine"]]
        assert len(windows) == 3
        for held in windows:
            assert len(held.references) == 2 and all(a is b for a, b in zip(held.references, stage_one, strict=True))
        assert [len(held.keyframes) for held in windows] == [1, 0, 0]  # the full-size first frame, window 0 only
        assert [call["canvas"] for call in refs.calls["keyframe"]] == [(64, 32), (128, 64)]

    def test_the_last_frame_is_held_with_the_references_in_the_final_window_only(self, refs, tmp_path):
        self._run(refs, tmp_path, frames=175, end_image=_image(tmp_path / "last.png"))
        windows = [call["conditioning"] for call in refs.calls["refine"]]
        assert [held.anchors for held in windows] == [("first",), (), ("last",)]
        assert all(len(held.references) == 2 for held in windows)
        assert [call["canvas"] for call in refs.calls["keyframe"]] == [(64, 32), (64, 32), (128, 64), (128, 64)]

    def test_the_keep_loaded_decision_is_asked_with_the_references_prepared_sizes(self, refs, tmp_path, monkeypatch):
        asked: list[dict[str, Any]] = []
        monkeypatch.setattr(h3_backend, "h3_upscale_keeps_transformer", lambda *args, **kwargs: (asked.append(kwargs), False)[1])
        self._run(refs, tmp_path)
        assert [call["references"] for call in asked] == [(REFERENCE_SIZE, REFERENCE_SIZE)]

    def test_the_stage_one_text_conditioning_is_reused_by_every_window(self, refs, tmp_path):
        self._run(refs, tmp_path, frames=175)
        assert len(refs.calls["presentation"]) == 1
        assert all(call["embeds"] is refs.calls["refine"][0]["embeds"] for call in refs.calls["refine"])

    def test_every_window_uses_the_keyframe_fold_keys_on_the_shared_transformer(self, refs, tmp_path):
        self._run(refs, tmp_path, frames=175)
        assert len(refs.calls["copy.load"]) == 1
        assert set(refs.calls["copy.load"][0]["keys"]) == {("fold", "keyframe"), ("fold", "keyframe", 6)}

    def test_a_text_to_video_upscale_with_references_needs_no_plain_keys(self, refs, tmp_path):
        model = _load_refs(refs, upscale=True)
        _t2v(model, tmp_path / "out.mp4", width=128, height=64, stage1_steps=4, references=[_picture(tmp_path / "a.png")], num_frames=175)
        assert {key[1] for key in refs.calls["copy.load"][-1]["keys"]} == {"keyframe"}
        assert all(len(call["conditioning"].references) == 1 for call in refs.calls["refine"])


class TestExtendUpscale:
    """An upscaled Extend: the window at half size from a halved tail, the latents enlarged 2x, the refine holding the full-size tail."""

    SIZE = (128, 64)  # a multiple of 64, so the half-size stage is a multiple of 32

    @pytest.fixture
    def tails(self, rig: Rig, monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
        """Give the source a tail of distinct pixels, and record each tail the VAE encoder is given and the latents it returns."""
        pixels = np.random.default_rng(3).integers(0, 256, (conditioning.TAIL_FRAMES, self.SIZE[1], self.SIZE[0], 3), dtype=np.uint8)
        monkeypatch.setattr(h3_backend, "read_source_tail", lambda source, frames: (rig.note("read_tail", frames=frames), pixels.copy())[1])
        encoded: list[dict[str, Any]] = []
        real = conditioning.encode_tail

        def encode_tail(encoder, frames):
            latents = real(encoder, frames)
            encoded.append({"frames": frames, "latents": latents})
            return latents

        monkeypatch.setattr(conditioning, "encode_tail", encode_tail)
        encoded.append({"source": pixels})
        return encoded

    def _extend(self, rig: Rig, tmp_path: Path, *, model: Any = None, source: Any = None, **kwargs: Any) -> Any:
        arguments: dict[str, Any] = dict(extend_frames=EXTEND, seed=7, steps=8, segment_dir=tmp_path, audio_output=True, stage1_steps=4)
        arguments.update(kwargs)
        model = model or _load(rig, mode="extend", upscale=True)
        return H3VideoBackend().extend_video(model, source or make_extend_source(width=self.SIZE[0], height=self.SIZE[1]), "she waves", **arguments)

    def test_stage_one_runs_at_half_size_from_the_tail_averaged_2x2_with_the_source_sound_held(self, rig, tails, tmp_path):
        self._extend(rig, tmp_path)
        geo = rig.calls["denoise"][0]["geo"]
        assert (geo.width, geo.height, geo.num_frames) == (64, 32, WINDOW)
        held = rig.calls["denoise"][0]["conditioning"]
        assert held.tail_audio is not None and tuple(held.tail_latents.shape) == (1, 24, 7, 2, 4)
        source = tails[0]["source"]
        half = tails[2]["frames"]  # the first encode is the full-size tail, the second the half-size one stage 1 holds
        assert half.shape == (conditioning.TAIL_FRAMES, 32, 64, 3)
        expected = source.reshape(22, 32, 2, 64, 2, 3).astype(np.float32).mean(axis=(2, 4))
        assert np.abs(half.astype(np.float32) - expected).max() <= 0.5

    def test_the_refine_holds_the_full_size_tail_encoded_once_before_stage_one(self, rig, tails, tmp_path):
        self._extend(rig, tmp_path)
        assert [call["shape"] for call in rig.calls["tail"]] == [(22, 64, 128, 3), (22, 32, 64, 3)]
        assert rig.events.index("tail") < rig.events.index("copy.load")  # no transformer is resident while the encoder runs
        assert rig.events.index("tail") < rig.events.index("text_encoder.load")
        refine = rig.last("refine")["conditioning"]
        assert refine.tail_latents is tails[1]["latents"] and tuple(refine.tail_latents.shape) == (1, 24, 7, 4, 8)
        assert refine.tail_audio is None  # the refine holds the tail's picture only
        assert (rig.last("refine")["geo"].width, rig.last("refine")["geo"].height) == (128, 64)

    def test_the_stages_run_in_order_and_only_the_new_frames_are_written_at_full_size(self, rig, tails, tmp_path):
        segment = self._extend(rig, tmp_path)
        assert _names(rig, "denoise", "decode_audio", "upsampler", "refine", "decode_video", "segment_frames") == ["denoise", "decode_audio", "upsampler", "refine", "decode_video", "segment_frames"]
        assert rig.last("upsampler")["shape"] == (1, 24, 12, 2, 4)
        assert rig.last("decode_video")["shape"] == (1, 24, 12, 4, 8)
        assert len(rig.calls["decode_video"]) == 1  # no half-size decode without a review
        written = rig.last("segment_frames")["frames"]
        assert len(written) == EXTEND and all(frame.shape == (64, 128, 3) for frame in written)
        assert [int(frame[0, 0, 0]) for frame in written] == list(range(22, WINDOW))
        assert segment.video_path == tmp_path / "segment.mp4" and segment.audio_path == tmp_path / "segment.wav"
        assert len(rig.calls["decode_audio"]) == 1  # the sound is the stage-1 pass's

    def test_progress_runs_through_stage_one_then_the_refine(self, rig, tails, tmp_path):
        events: list[dict[str, Any]] = []
        self._extend(rig, tmp_path, step_callback=events.append)
        assert [(event["phase"], event["current_step"], event["total_steps"]) for event in events] == [("video_upscale_stage_1", step, 6) for step in range(1, 5)] + [
            ("video_upscale_stage_2", step, 6) for step in range(5, 7)
        ]

    def test_without_review_and_with_room_on_the_card_the_transformer_loads_once_with_the_tail_keys(self, rig, tails, tmp_path):
        self._extend(rig, tmp_path)
        assert len(rig.calls["copy.load"]) == 1
        assert set(rig.calls["copy.load"][0]["keys"]) == {("fold", "extend"), ("fold", "keyframe", 6)}
        assert rig.calls["refine"][0]["transformer"] is rig.last("denoise")["transformer"]

    def test_a_card_that_cannot_hold_the_resident_transformer_loads_it_twice(self, rig, tails, tmp_path):
        rig.gpu_bytes = 2**30
        self._extend(rig, tmp_path)
        assert [call["keys"] for call in rig.calls["copy.load"]] == [[("fold", "extend")], [("fold", "keyframe", 6)]]

    def test_a_review_sees_the_half_size_window_before_the_upscale_and_the_transformer_loads_twice(self, rig, tails, tmp_path):
        seen: dict[str, Any] = {}

        def review(path: Path) -> None:
            rig.note("review")
            seen["existed"] = path.is_file()
            seen["frames"] = [frame.shape for frame in rig.last("encode_video")["frames"]]

        self._extend(rig, tmp_path, review=review)
        assert rig.events.count("review") == 1 and seen["existed"] is True
        assert seen["frames"] == [(32, 64, 3)] * WINDOW  # the whole window at half size, the carried end included
        assert rig.events.index("review") < rig.events.index("upsampler")
        assert len(rig.calls["copy.load"]) == 2
        assert [call["shape"] for call in rig.calls["decode_video"]] == [(1, 24, 12, 2, 4), (1, 24, 12, 4, 8)]

    def test_a_review_that_raises_stops_before_the_upscale_and_writes_nothing(self, rig, tails, tmp_path):
        def review(path: Path) -> None:
            raise _Stop("rejected")

        with pytest.raises(_Stop, match="rejected"):
            self._extend(rig, tmp_path, review=review)
        assert "upsampler" not in rig.calls and "refine" not in rig.calls and "segment_frames" not in rig.calls
        assert rig.events[-1] == "release"

    def test_only_the_first_refine_window_holds_the_tail(self, rig, tails, tmp_path):
        self._extend(rig, tmp_path, extend_frames=153)  # a 175-frame window: three refine windows
        assert [call["conditioning"].tail_latents is not None for call in rig.calls["refine"]] == [True, False, False]
        assert set(rig.calls["copy.load"][0]["keys"]) == {("fold", "extend"), ("fold", "keyframe", 6), ("fold", "plain", 6)}
        assert len(rig.last("segment_frames")["frames"]) == 153

    def test_the_keep_decision_is_judged_as_an_extend_on_a_handle_loaded_for_text_to_video(self, rig, tails, tmp_path, monkeypatch):
        asked: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
        monkeypatch.setattr(h3_backend, "h3_upscale_keeps_transformer", lambda *args, **kwargs: (asked.append((args, kwargs)), True)[1])
        self._extend(rig, tmp_path, model=_load(rig, mode="t2v", also_extend=True, upscale=True))
        assert asked == [((128, 64, WINDOW, rig.gpu_bytes), {"mode": "extend", "loras_bytes": 0, "references": ()})]

    def test_a_new_clip_on_the_same_handle_is_still_judged_by_the_handles_mode(self, rig, tmp_path, monkeypatch):
        asked: list[dict[str, Any]] = []
        monkeypatch.setattr(h3_backend, "h3_upscale_keeps_transformer", lambda *args, **kwargs: (asked.append(kwargs), True)[1])
        _t2v(_load(rig, mode="t2v", also_extend=True, upscale=True), tmp_path / "out.mp4", width=128, height=64, stage1_steps=4)
        assert [call["mode"] for call in asked] == ["t2v"]

    def test_an_out_of_memory_error_reports_the_source_size_and_the_window(self, rig, tails, tmp_path):
        rig.oom_in = "refine"
        with pytest.raises(RuntimeError) as raised:
            self._extend(rig, tmp_path)
        assert "128x64" in str(raised.value) and f"{WINDOW} frames" in str(raised.value)

    # --- arguments -------------------------------------------------------------------------------------------------

    def test_review_without_stage1_steps_is_refused(self, rig, tmp_path):
        with pytest.raises(ValueError, match="review needs stage1_steps"):
            self._extend(rig, tmp_path, model=_load(rig, mode="extend"), stage1_steps=None, review=lambda path: None)
        assert rig.events == []

    def test_an_upscale_handle_needs_stage1_steps(self, rig, tmp_path):
        with pytest.raises(ValueError, match="stage1_steps must be provided"):
            self._extend(rig, tmp_path, stage1_steps=None)
        assert rig.events == []

    def test_stage1_steps_on_a_handle_loaded_without_upscale_is_refused(self, rig, tmp_path):
        with pytest.raises(RuntimeError, match="not loaded with upscale"):
            self._extend(rig, tmp_path, model=_load(rig, mode="extend"))
        assert rig.events == []

    def test_a_source_that_is_not_a_multiple_of_64_is_refused_with_the_upscale(self, rig, tmp_path):
        with pytest.raises(ValueError, match="64"):
            self._extend(rig, tmp_path, source=make_extend_source(width=864, height=480))
        assert rig.events == []

    def test_a_32_aligned_source_extends_without_the_upscale(self, rig, tmp_path):
        segment = TestExtend()._extend(rig, tmp_path, source=make_extend_source(width=864, height=480))
        assert isinstance(segment, ExtendSegment)

    # --- references ------------------------------------------------------------------------------------------------

    def test_references_with_the_upscale_hold_them_and_the_tail_in_stage_one_and_in_refine_window_zero(self, refs, tails, tmp_path):
        model = _load_refs(refs, mode="extend", upscale=True)
        self._extend(refs, tmp_path, model=model, references=[_picture(tmp_path / "a.png")])
        call = refs.last("continuation")
        assert call["tail"] == (22, 32, 64, 3) and call["has_sound"] is True  # the halved tail, in the continuation presentation
        assert "presentation" not in refs.calls
        assert [image.size for image in call["images"]] == [REFERENCE_SIZE]
        stage_one = refs.last("denoise")["conditioning"]
        assert len(stage_one.references) == 1 and stage_one.tail_latents is not None
        held = refs.last("refine")["conditioning"]
        assert len(held.references) == 1 and held.references[0] is stage_one.references[0]
        assert held.tail_latents is tails[1]["latents"]
        assert len(refs.calls["reference"]) == 1  # encoded in stage 1 only
        assert set(refs.calls["copy.load"][0]["keys"]) == {("fold", "extend"), ("fold", "keyframe", 6)}


# --- stored latents and colour match -------------------------------------------------------------------------------


def _shifted(by: int) -> np.ndarray:
    """Colour curves ``(3, 256)`` that lift every level by *by*."""
    return np.tile(np.clip(np.arange(256) + by, 0, 255).astype(np.uint8), (3, 1))


def _stored_source(
    directory: Path, *, width: int = WIDTH, height: int = HEIGHT, frames: int = 49, half: bool = False, curves: np.ndarray | None = None, stored_frames: int | None = None
) -> tuple[Any, H3Tail]:
    """Return a source whose file carries extend data (full latents of 3.0, half-size ones of 4.0) and the tail that was stored."""
    path = directory / "source.mp4"
    path.write_bytes(MP4)
    tail = H3Tail(
        full=np.full((24, 7, height // 16, width // 16), 3.0, np.float16),
        half=np.full((24, 7, height // 32, width // 32), 4.0, np.float16) if half else None,
        curves=curves,
    )
    append_extend_data(path, pack_h3_tail(tail, frame_count=frames if stored_frames is None else stored_frames))
    return make_extend_source(path=path, width=width, height=height, frame_count=frames), tail


def _saved(path: Path, *, width: int = WIDTH, height: int = HEIGHT, frame_count: int) -> H3Tail:
    """Return the tail stored in the file at *path*, failing when there is none that fits."""
    data = read_extend_data(path)
    assert data is not None, "no extend data in the file"
    tail = unpack_h3_tail(data, width=width, height=height, frame_count=frame_count)
    assert tail is not None, "the extend data does not fit the file"
    return tail


@pytest.fixture
def marked(rig: Rig, monkeypatch: pytest.MonkeyPatch) -> Rig:
    """The rig whose stage-1 latents hold their own latent frame index and whose refined latents hold 100 plus it."""
    denoise, refine = sampler.denoise, sampler.refine

    def marked_denoise(*args, **kwargs):
        video, audio = denoise(*args, **kwargs)
        return video + torch.arange(video.shape[2], dtype=torch.float32).view(1, 1, -1, 1, 1), audio

    def marked_refine(*args, **kwargs):
        video = refine(*args, **kwargs)
        return video + 100 + torch.arange(video.shape[2], dtype=torch.float32).view(1, 1, -1, 1, 1)

    monkeypatch.setattr(sampler, "denoise", marked_denoise)
    monkeypatch.setattr(sampler, "refine", marked_refine)
    return rig


class TestStoredLatents:
    """Every clip ends with its last 7 latent frames; the review's small render has none."""

    def test_a_new_clip_stores_the_last_7_latent_frames_as_float16(self, marked, tmp_path):
        rig = marked
        _t2v(_load(rig), tmp_path / "out.mp4", num_frames=39)  # 12 latent frames
        saved = _saved(tmp_path / "out.mp4", frame_count=39)
        assert saved.full.dtype == np.float16 and saved.full.shape == (24, 7, HEIGHT // 16, WIDTH // 16)
        assert saved.full[0, :, 0, 0].tolist() == [5, 6, 7, 8, 9, 10, 11]  # layout (channels, frames, height, width)
        assert saved.half is None and saved.curves is None
        assert (tmp_path / "out.mp4").read_bytes().startswith(MP4)  # the video comes first and is not touched

    def test_an_image_clip_stores_them_too(self, marked, tmp_path):
        rig = marked
        H3VideoBackend().image_to_video(_load(rig, mode="i2v"), _image(tmp_path / "a.png"), "waves", WIDTH, HEIGHT, 39, 3, 8, str(tmp_path / "out.mp4"))
        assert _saved(tmp_path / "out.mp4", frame_count=39).full[0, :, 0, 0].tolist() == [5, 6, 7, 8, 9, 10, 11]

    def test_an_upscaled_clip_stores_the_refined_latents_and_the_stage_one_latents(self, marked, tmp_path):
        rig = marked
        _t2v(_load(rig, upscale=True), tmp_path / "out.mp4", width=128, height=64, num_frames=39, stage1_steps=4)
        saved = _saved(tmp_path / "out.mp4", width=128, height=64, frame_count=39)
        assert saved.full.shape == (24, 7, 4, 8) and saved.half is not None and saved.half.shape == (24, 7, 2, 4)
        assert saved.full[0, :, 0, 0].tolist() == [105, 106, 107, 108, 109, 110, 111]  # from the refine, not the enlarged latents
        assert saved.half[0, :, 0, 0].tolist() == [5, 6, 7, 8, 9, 10, 11]

    def test_the_review_sees_a_small_render_without_the_data(self, rig, tmp_path):
        seen: list[bytes] = []
        _t2v(_load(rig, upscale=True), tmp_path / "out.mp4", width=128, height=64, stage1_steps=4, review=lambda path: seen.append(path.read_bytes()))
        assert seen == [MP4]
        assert read_extend_data(tmp_path / "out.mp4") is not None

    def test_an_extend_stores_the_last_7_latents_of_its_window_including_pinned_ones(self, marked, tmp_path):
        rig = marked
        source, _ = _stored_source(tmp_path)
        segment = TestExtend()._extend(rig, tmp_path, source=source)
        # a 17-frame Extend is a 12 latent frame window: its last 7 are frames 5 to 11, and the tail pins frames 0 to 6
        saved = _saved(segment.video_path, frame_count=49 + EXTEND)
        assert saved.full[0, :, 0, 0].tolist() == [5, 6, 7, 8, 9, 10, 11]

    def test_an_upscaled_extend_stores_both_sizes(self, marked, tmp_path):
        rig = marked
        source, _ = _stored_source(tmp_path, width=128, height=64, half=True)
        segment = TestExtendUpscale()._extend(rig, tmp_path, source=source)
        saved = _saved(segment.video_path, width=128, height=64, frame_count=49 + EXTEND)
        assert saved.full[0, :, 0, 0].tolist() == [105, 106, 107, 108, 109, 110, 111]
        assert saved.half is not None and saved.half[0, :, 0, 0].tolist() == [5, 6, 7, 8, 9, 10, 11]


class TestExtendWithoutUsableData:
    """A source with no data (or data that does not fit) is encoded as before and colour matched."""

    def test_the_tail_is_encoded_and_the_new_frames_are_matched_to_the_carried_ones(self, rig, tmp_path):
        rig.curves = _shifted(5)
        segment = TestExtend()._extend(rig, tmp_path)
        assert rig.last("tail")["shape"] == (22, HEIGHT, WIDTH, 3)
        match = rig.last("color_curves")
        assert match["given"].shape == (17, HEIGHT, WIDTH, 3) and match["decoded"].shape == (17, HEIGHT, WIDTH, 3)
        assert [int(frame[0, 0, 0]) for frame in match["decoded"]] == list(range(17))  # window frames 0 to 16
        written = rig.last("segment_frames")["frames"]
        assert [int(frame[0, 0, 0]) for frame in written] == [index + 5 for index in range(22, WINDOW)]  # all new frames, none of the carried
        assert _saved(segment.video_path, frame_count=49 + EXTEND).curves.tolist() == rig.curves.tolist()

    def test_the_curve_is_measured_against_the_sources_own_tail_frames(self, rig, tmp_path, monkeypatch):
        pixels = np.random.default_rng(1).integers(0, 256, (22, HEIGHT, WIDTH, 3), dtype=np.uint8)
        monkeypatch.setattr(h3_backend, "read_source_tail", lambda source, frames: pixels.copy())
        TestExtend()._extend(rig, tmp_path)
        assert np.array_equal(rig.last("color_curves")["given"], pixels[:17])

    def test_a_normal_clip_extended_upscaled_is_matched_with_both_tails_encoded(self, rig, tmp_path):
        rig.curves = _shifted(2)
        source, _ = _stored_source(tmp_path, width=128, height=64)  # full-size latents only: no half-size set to pin
        segment = TestExtendUpscale()._extend(rig, tmp_path, source=source)
        assert [call["shape"] for call in rig.calls["tail"]] == [(22, 64, 128, 3), (22, 32, 64, 3)]
        assert len(rig.calls["color_curves"]) == 1
        assert rig.last("color_curves")["decoded"].shape == (17, 64, 128, 3)  # measured on the full-size window
        saved = _saved(segment.video_path, width=128, height=64, frame_count=49 + EXTEND)
        assert saved.half is not None and saved.curves.tolist() == rig.curves.tolist()

    @pytest.mark.parametrize("frame_count", [48, 50])
    def test_data_that_does_not_fit_the_file_is_the_same_as_none(self, rig, tmp_path, frame_count):
        source, _ = _stored_source(tmp_path, stored_frames=frame_count)
        TestExtend()._extend(rig, tmp_path, source=source)
        assert "tail" in rig.calls and "color_curves" in rig.calls and "vae_encoder.load" in rig.calls

    def test_a_clip_extended_twice_uses_data_the_second_time_and_keeps_its_curve(self, rig, tmp_path):
        rig.curves = _shifted(5)
        first = tmp_path / "first"
        first.mkdir()
        segment = TestExtend()._extend(rig, first)
        # the part's file becomes the next source (its frame count is the sum the data was stored for)
        joined = tmp_path / "joined.mp4"
        joined.write_bytes(segment.video_path.read_bytes())
        rig.calls.clear()
        TestExtend()._extend(rig, tmp_path, source=make_extend_source(path=joined, width=WIDTH, height=HEIGHT, frame_count=49 + EXTEND))
        assert "tail" not in rig.calls and "color_curves" not in rig.calls and "vae_encoder.load" not in rig.calls
        written = rig.last("segment_frames")["frames"]
        assert [int(frame[0, 0, 0]) for frame in written] == [index + 5 for index in range(22, WINDOW)]  # the saved curve, unchanged


class TestExtendWithData:
    """A source with usable data has it pinned: nothing is encoded and no curve is measured."""

    def test_a_curve_stored_with_the_data_is_applied_unchanged_and_stored_again(self, rig, tmp_path):
        rig.curves = _shifted(99)  # must not be used
        source, stored = _stored_source(tmp_path, curves=_shifted(9))
        segment = TestExtend()._extend(rig, tmp_path, source=source)
        assert "tail" not in rig.calls and "color_curves" not in rig.calls and "vae_encoder.load" not in rig.calls
        held = rig.last("denoise")["conditioning"]
        assert held.tail_latents.dtype == torch.float32 and tuple(held.tail_latents.shape) == (1, 24, 7, HEIGHT // 16, WIDTH // 16)
        assert torch.equal(held.tail_latents[0], torch.from_numpy(stored.full).float())
        written = rig.last("segment_frames")["frames"]
        assert [int(frame[0, 0, 0]) for frame in written] == [index + 9 for index in range(22, WINDOW)]
        assert _saved(segment.video_path, frame_count=49 + EXTEND).curves.tolist() == _shifted(9).tolist()

    def test_data_without_a_curve_leaves_the_new_frames_alone(self, rig, tmp_path):
        rig.curves = _shifted(99)
        source, _ = _stored_source(tmp_path)
        segment = TestExtend()._extend(rig, tmp_path, source=source)
        assert "color_curves" not in rig.calls and "tail" not in rig.calls
        assert [int(frame[0, 0, 0]) for frame in rig.last("segment_frames")["frames"]] == list(range(22, WINDOW))
        assert _saved(segment.video_path, frame_count=49 + EXTEND).curves is None

    def test_pinning_changes_only_the_tail_tensor_so_the_noise_draws_are_the_same(self, rig, tmp_path):
        TestExtend()._extend(rig, tmp_path)
        encoded = rig.last("denoise")
        rig.calls.clear()
        rig.row_sets.clear()
        source, _ = _stored_source(tmp_path)
        TestExtend()._extend(rig, tmp_path, source=source)
        pinned = rig.last("denoise")
        assert (pinned["seed"], pinned["geo"]) == (encoded["seed"], encoded["geo"])
        a, b = encoded["conditioning"], pinned["conditioning"]
        assert (a.keyframes, a.anchors, a.references) == (b.keyframes, b.anchors, b.references)
        assert (a.tail_latents.dtype, a.tail_latents.shape) == (b.tail_latents.dtype, b.tail_latents.shape)
        assert torch.equal(a.tail_audio, b.tail_audio)
        assert rig.row_sets == ["extend"] and rig.last("copy.load")["keys"] == [("fold", "extend")]

    def test_the_tail_pixels_are_still_read_and_the_vae_encoder_never_loads(self, rig, tmp_path):
        source, _ = _stored_source(tmp_path)
        TestExtend()._extend(rig, tmp_path, source=source)
        assert rig.last("read_tail") == {"frames": 22}
        assert "vae_encoder.load" not in rig.calls
        assert "tail_audio" in rig.calls  # the held sound is encoded as before

    def test_a_source_with_a_track_pins_the_data_too(self, track_reads, tmp_path):
        rig = track_reads
        source, stored = _stored_source(tmp_path)
        TestAudioTrack()._extend(rig, tmp_path, source=source)
        assert "tail" not in rig.calls and rig.row_sets == ["track_keyframe"]
        assert torch.equal(rig.last("denoise")["conditioning"].tail_latents[0], torch.from_numpy(stored.full).float())

    def test_references_are_encoded_but_the_tail_is_pinned_and_still_presented(self, refs, tmp_path):
        source, stored = _stored_source(tmp_path)
        TestReferencesExtend()._extend(refs, tmp_path, source=source)
        assert refs.last("continuation")["tail"] == (22, HEIGHT, WIDTH, 3)  # <Video 1> is still the carried pixels
        assert "tail" not in refs.calls and len(refs.calls["reference"]) == 1 and "vae_encoder.load" in refs.calls
        held = refs.last("denoise")["conditioning"]
        assert torch.equal(held.tail_latents[0], torch.from_numpy(stored.full).float()) and len(held.references) == 1
        assert refs.row_sets == ["extend"]


class TestUpscaledExtendWithData:
    """The upscale pins the half-size set in stage 1 and the full-size set in the first refine window."""

    def _extend(self, rig: Rig, tmp_path: Path, source: Any, **kwargs: Any) -> Any:
        return TestExtendUpscale()._extend(rig, tmp_path, source=source, **kwargs)

    def test_stage_one_pins_the_half_set_and_the_refine_the_full_set_with_nothing_encoded(self, rig, tmp_path):
        rig.curves = _shifted(99)
        source, stored = _stored_source(tmp_path, width=128, height=64, half=True, curves=_shifted(4))
        segment = self._extend(rig, tmp_path, source)
        assert "tail" not in rig.calls and "color_curves" not in rig.calls and "vae_encoder.load" not in rig.calls
        stage_one = rig.calls["denoise"][0]["conditioning"].tail_latents
        assert tuple(stage_one.shape) == (1, 24, 7, 2, 4) and torch.equal(stage_one[0], torch.from_numpy(stored.half).float())
        refine = [call["conditioning"].tail_latents for call in rig.calls["refine"]]
        assert torch.equal(refine[0][0], torch.from_numpy(stored.full).float()) and tuple(refine[0].shape) == (1, 24, 7, 4, 8)
        assert [int(frame[0, 0, 0]) for frame in rig.last("segment_frames")["frames"]] == [index + 4 for index in range(22, WINDOW)]
        assert _saved(segment.video_path, width=128, height=64, frame_count=49 + EXTEND).curves.tolist() == _shifted(4).tolist()

    def test_a_clip_that_was_upscaled_extends_without_the_upscale_from_its_full_set(self, rig, tmp_path):
        source, stored = _stored_source(tmp_path, width=128, height=64, half=True)
        segment = TestExtend()._extend(rig, tmp_path, source=source)
        assert "tail" not in rig.calls and "color_curves" not in rig.calls
        assert torch.equal(rig.last("denoise")["conditioning"].tail_latents[0], torch.from_numpy(stored.full).float())
        assert _saved(segment.video_path, width=128, height=64, frame_count=49 + EXTEND).half is None  # the new clip was not upscaled

    def test_a_review_still_sees_the_half_size_window_without_the_data(self, rig, tmp_path):
        source, _ = _stored_source(tmp_path, width=128, height=64, half=True)
        seen: list[bytes] = []
        self._extend(rig, tmp_path, source, review=lambda path: seen.append(path.read_bytes()))
        assert seen == [MP4]


class TestRefineFoldKeysWithATail:
    SCHEDULERS = ("video", "audio")

    def test_references_and_a_tail_give_every_window_the_keyframe_rows(self, rig):
        assert h3_backend._refine_fold_keys(self.SCHEDULERS, (), 3, 6, references=True, tail=True) == [("fold", "keyframe", 6)]

    def test_a_tail_gives_the_first_window_the_keyframe_rows_and_the_others_the_plain_ones(self, rig):
        assert set(h3_backend._refine_fold_keys(self.SCHEDULERS, (), 3, 6, tail=True)) == {("fold", "keyframe", 6), ("fold", "plain", 6)}

    def test_without_a_tail_or_an_image_every_window_is_plain(self, rig):
        assert h3_backend._refine_fold_keys(self.SCHEDULERS, (), 3, 6) == [("fold", "plain", 6)]


class TestRealEncode:
    def test_a_clip_encodes_to_an_mp4_with_video_and_stereo_audio(self, rig, tmp_path):
        av = pytest.importorskip("av")
        rig.real_encode = True
        model = _load(rig)
        output = tmp_path / "clip.mp4"
        _t2v(model, output)
        with av.open(str(output)) as container:
            video, audio = container.streams.video[0], container.streams.audio[0]
            assert (video.width, video.height) == (WIDTH, HEIGHT)
            assert float(video.average_rate) == 24.0
            assert sum(1 for _ in container.decode(video=0)) == FRAMES
            assert audio.rate == 32000 and audio.codec_context.channels == 2


# --- fold keys against the real schedulers -------------------------------------------------------------------------


class TestFoldKeys:
    def test_every_key_a_clip_asks_for_is_in_the_stored_copy(self, tmp_path):
        pytest.importorskip("diffusers")
        from diffusers import MiniMaxH3Scheduler

        for folder, shift in (("scheduler", 6.0), ("audio_scheduler", 3.0)):
            MiniMaxH3Scheduler(shift=shift).save_pretrained(tmp_path / folder)
        stored = set(h3_backend._all_fold_keys(PRESET, tmp_path))
        assert stored
        for steps, preset_schedule in PRESET.schedules.items():
            schedulers = schedule.build_schedulers(preset_schedule, tmp_path)
            for row_set in schedule.ROW_SETS:
                keys = h3_backend._fold_keys(schedulers, row_set)
                assert keys and set(keys) <= stored, (steps, row_set)


class _TimestepRecorder(torch.nn.Module):
    """A stand-in transformer that records the distinct row timesteps of each forward and returns a zero velocity."""

    def __init__(self) -> None:
        super().__init__()
        self.keys: set[tuple[float, ...]] = set()

    def forward(self, hidden_states, audio_hidden_states, timestep, **_kwargs):
        self.keys.add(tuple(float(value) for value in timestep.tolist()))
        return torch.zeros_like(hidden_states), torch.zeros_like(audio_hidden_states)


def _clip_specs(forwards: int) -> dict[str, h3_backend._ClipSpec]:
    """Return one spec per kind of clip the backend makes, built as the backend builds them."""
    image = Image.new("RGB", (WIDTH, HEIGHT))
    common = {"prompt": "p", "width": WIDTH, "height": HEIGHT, "seed": 1, "forwards": forwards}
    tail = np.zeros((conditioning.TAIL_FRAMES, HEIGHT, WIDTH, 3), np.uint8)
    sound = np.zeros((2, 8), np.float32)
    window = conditioning.TAIL_FRAMES + 17
    return {
        "t2v": h3_backend._ClipSpec(num_frames=FRAMES, **common),
        "i2v": h3_backend._ClipSpec(num_frames=FRAMES, keyframes=(image,), anchors=("first",), **common),
        "first+last": h3_backend._ClipSpec(num_frames=FRAMES, keyframes=(image, image), anchors=("first", "last"), **common),
        "extend with audio": h3_backend._ClipSpec(num_frames=window, tail=tail, tail_audio=sound, **common),
        "extend without audio": h3_backend._ClipSpec(num_frames=window, tail=tail, **common),
    }


def _held_media(spec: h3_backend._ClipSpec, geo: Any) -> sampler.Conditioning:
    """Return the sampler conditioning a *spec* is rendered with, filled with zero latents of the right shapes."""
    cell = (geo.latent_height, geo.latent_width)
    return sampler.Conditioning(
        keyframes=tuple(torch.zeros(1, 24, 1, *cell) for _ in spec.keyframes),
        anchors=spec.anchors,
        tail_latents=torch.zeros(1, 24, 7, *cell) if spec.tail is not None else None,
        tail_audio=torch.zeros(2 * conditioning.TAIL_AUDIO_LATENTS, 32) if spec.tail_audio is not None else None,
    )


class TestRowSetCoversTheForwards:
    @pytest.mark.parametrize("forwards", [4, 8])
    @pytest.mark.parametrize("kind", ["t2v", "i2v", "first+last", "extend with audio", "extend without audio"])
    def test_the_timesteps_a_clip_runs_with_are_in_the_keys_its_row_set_loads(self, tmp_path, kind, forwards):
        pytest.importorskip("diffusers")
        from diffusers import MiniMaxH3Scheduler

        for folder, shift in (("scheduler", 6.0), ("audio_scheduler", 3.0)):
            MiniMaxH3Scheduler(shift=shift).save_pretrained(tmp_path / folder)
        spec = _clip_specs(forwards)[kind]
        schedulers = schedule.build_schedulers(PRESET.schedules[forwards], tmp_path)
        geo = h3_backend.geometry(spec.width, spec.height, spec.num_frames)
        recorder = _TimestepRecorder()
        sampler.denoise(recorder, torch.zeros(1, 3, 4), geo, schedulers, spec.seed, "cpu", conditioning=_held_media(spec, geo), text_token_tags=[0, 0, 0])
        loaded = set(h3_backend._fold_keys(schedulers, spec.row_set))
        assert len(recorder.keys) > 1
        assert recorder.keys <= loaded, (kind, forwards, spec.row_set, recorder.keys - loaded)


class TestRefineRowSetsCoverTheForwards:
    """The refine loads the union of the tail keys of the row sets its windows use; every window kind must find its keys in it."""

    @staticmethod
    def _schedulers(tmp_path: Path) -> Any:
        pytest.importorskip("diffusers")
        from diffusers import MiniMaxH3Scheduler

        for folder, shift in (("scheduler", 6.0), ("audio_scheduler", 3.0)):
            MiniMaxH3Scheduler(shift=shift).save_pretrained(tmp_path / folder)
        return schedule.build_schedulers(PRESET.schedules[8], tmp_path)

    @pytest.mark.parametrize("held", [(), ("first",), ("last",), ("first", "last")], ids=["none", "first", "last", "both"])
    def test_the_timesteps_of_every_window_kind_are_in_the_loaded_keys(self, tmp_path, held):
        schedulers = self._schedulers(tmp_path)
        loaded = set(h3_backend._fold_keys(schedulers, "plain", 6)) | set(h3_backend._fold_keys(schedulers, "keyframe", 6))
        geo = h3_backend.geometry(WIDTH, HEIGHT, FRAMES)
        cell = (geo.latent_height, geo.latent_width)
        conditioning_ = sampler.Conditioning(keyframes=tuple(torch.zeros(1, 24, 1, *cell) for _ in held), anchors=held)
        recorder = _TimestepRecorder()
        _REAL_REFINE(
            recorder,
            torch.zeros(1, 3, 4),
            geo,
            schedulers,
            torch.zeros(1, 24, geo.latent_frames, *cell),
            torch.zeros(geo.audio_rows, 32),
            (torch.zeros(1, 24, geo.latent_frames, *cell), torch.zeros(geo.audio_rows, 32)),
            start=h3_backend._refine_start(PRESET),
            device="cpu",
            conditioning=conditioning_,
            text_token_tags=[0, 0, 0],
        )
        assert len(recorder.keys) == 2
        assert recorder.keys <= loaded


# --- file resolution -----------------------------------------------------------------------------------------------


class _Downloader:
    """A ``snapshot_download`` stand-in that records its calls and lays out the files it was asked for."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.calls: list[dict[str, Any]] = []

    def __call__(self, **kwargs: Any) -> str:
        self.calls.append(kwargs)
        folder = self.root / kwargs["repo_id"].replace("/", "--")
        folder.mkdir(parents=True, exist_ok=True)
        for name in kwargs.get("allow_patterns") or ():
            if "*" not in name:
                (folder / name).parent.mkdir(parents=True, exist_ok=True)
                (folder / name).write_bytes(b"x")
        return str(folder)


class TestResolveFiles:
    @pytest.fixture(autouse=True)
    def _no_cache(self, monkeypatch):
        monkeypatch.setattr(hf_snapshot, "cached_snapshot_dirs", lambda repo_id, revision: [])

    def test_downloads_each_target_with_its_own_filters_and_revision(self, tmp_path):
        download = _Downloader(tmp_path)
        files = sources.resolve_files("MiniMaxAI/MiniMax-H3", PRESET, snapshot_download=download)
        main, text, lora = download.calls
        assert main == {"repo_id": "MiniMaxAI/MiniMax-H3", "revision": "rev-main", "allow_patterns": list(PRESET.repo_allow), "ignore_patterns": list(PRESET.repo_ignore)}
        assert (text["repo_id"], text["revision"], text["allow_patterns"]) == ("te/repo", "rev-te", list(PRESET.text_encoder.files))
        assert (lora["repo_id"], lora["revision"], lora["allow_patterns"]) == ("lora/repo", "rev-lora", ["turbo.safetensors"])
        assert files.repo_dir == tmp_path / "MiniMaxAI--MiniMax-H3"
        assert files.text_encoder_dir == tmp_path / "te--repo"
        assert [path.name for path in files.text_encoder_shards] == ["model-1.safetensors", "model-2.safetensors"]
        assert files.lora_file == tmp_path / "lora--repo" / "turbo.safetensors"

    def test_a_reference_with_its_own_revision_keeps_it(self, tmp_path):
        download = _Downloader(tmp_path)
        sources.resolve_files("MiniMaxAI/MiniMax-H3@abc123", PRESET, snapshot_download=download)
        assert download.calls[0]["revision"] == "abc123"

    def test_a_local_folder_is_used_as_it_is(self, tmp_path):
        folder = tmp_path / "h3"
        folder.mkdir()
        (folder / "model_index.json").write_text("{}")
        download = _Downloader(tmp_path / "hub")
        files = sources.resolve_files(str(folder), PRESET, snapshot_download=download)
        assert files.repo_dir == folder
        assert [call["repo_id"] for call in download.calls] == ["te/repo", "lora/repo"]

    def test_a_local_folder_without_a_model_index_is_refused(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="model_index.json"):
            sources.resolve_files(str(tmp_path), PRESET, snapshot_download=_Downloader(tmp_path / "hub"))

    def test_a_cached_snapshot_with_the_files_is_not_downloaded_again(self, tmp_path, monkeypatch):
        snapshot = tmp_path / "cached"
        snapshot.mkdir()
        for name in PRESET.text_encoder.files + PRESET.lora.files:
            (snapshot / name).write_bytes(b"x")
        monkeypatch.setattr(hf_snapshot, "cached_snapshot_dirs", lambda repo_id, revision: [snapshot])
        download = _Downloader(tmp_path / "hub")
        files = sources.resolve_files("MiniMaxAI/MiniMax-H3", PRESET, snapshot_download=download)
        assert [call["repo_id"] for call in download.calls] == ["MiniMaxAI/MiniMax-H3"]
        assert files.text_encoder_dir == snapshot and files.lora_file == snapshot / "turbo.safetensors"

    def test_an_upscale_resolves_the_latent_upsampler_with_the_files_of_its_plan_target(self, tmp_path):
        download = _Downloader(tmp_path)
        files = sources.resolve_files("MiniMaxAI/MiniMax-H3", PRESET, upscale=True, snapshot_download=download)
        planned = download.calls[-1]
        assert (planned["repo_id"], planned["revision"], planned["allow_patterns"]) == ("upsampler/repo", "rev-up", ["upsampler.safetensors"])
        assert files.latent_upsampler_file == tmp_path / "upsampler--repo" / "upsampler.safetensors"

    def test_a_latent_upsampler_in_a_subfolder_of_its_repository_resolves_to_that_file(self, tmp_path):
        preset = H3Preset(**{**PRESET.__dict__, "latent_upsampler": HubFiles("upsampler/repo", "rev-up", ("net_v1/net_fp16.safetensors",))})
        download = _Downloader(tmp_path)
        files = sources.resolve_files("MiniMaxAI/MiniMax-H3", preset, upscale=True, snapshot_download=download)
        assert download.calls[-1]["allow_patterns"] == ["net_v1/net_fp16.safetensors"]
        assert files.latent_upsampler_file == tmp_path / "upsampler--repo" / "net_v1" / "net_fp16.safetensors"

    def test_without_an_upscale_the_latent_upsampler_is_not_requested(self, tmp_path):
        download = _Downloader(tmp_path)
        files = sources.resolve_files("MiniMaxAI/MiniMax-H3", PRESET, snapshot_download=download)
        assert files.latent_upsampler_file is None
        assert "upsampler/repo" not in [call["repo_id"] for call in download.calls]

    def test_a_missing_latent_upsampler_file_is_reported(self, tmp_path):
        download = _Downloader(tmp_path)

        def without_upsampler(**kwargs: Any) -> str:
            folder = download(**kwargs)
            if kwargs["repo_id"] == "upsampler/repo":
                (Path(folder) / "upsampler.safetensors").unlink()
            return folder

        with pytest.raises(FileNotFoundError, match="Latent upsampler not found"):
            sources.resolve_files("MiniMaxAI/MiniMax-H3", PRESET, upscale=True, snapshot_download=without_upsampler)

    def test_a_failed_download_names_the_model(self, tmp_path):
        def failing(**_kwargs: Any) -> str:
            raise OSError("offline")

        with pytest.raises(RuntimeError, match="MiniMaxAI/MiniMax-H3.*offline"):
            sources.resolve_files("MiniMaxAI/MiniMax-H3", PRESET, snapshot_download=failing)

    def test_a_missing_lora_file_is_reported(self, tmp_path):
        download = _Downloader(tmp_path)

        def without_lora(**kwargs: Any) -> str:
            folder = download(**kwargs)
            if kwargs["repo_id"] == "lora/repo":
                (Path(folder) / "turbo.safetensors").unlink()
            return folder

        with pytest.raises(FileNotFoundError, match="Turbo LoRA"):
            sources.resolve_files("MiniMaxAI/MiniMax-H3", PRESET, snapshot_download=without_lora)

    def test_the_lora_must_be_one_file(self, tmp_path):
        preset = H3Preset(**{**PRESET.__dict__, "lora": HubFiles("lora/repo", "rev", ("a", "b"))})
        with pytest.raises(ValueError, match="one file"):
            sources.resolve_files("MiniMaxAI/MiniMax-H3", preset, snapshot_download=_Downloader(tmp_path))


class TestTransformerFiles:
    def test_lists_the_shards_the_index_names(self, tmp_path):
        folder = tmp_path / "transformer"
        folder.mkdir()
        (folder / "config.json").write_text(json.dumps({"layers": 2}))
        (folder / "diffusion_pytorch_model.safetensors.index.json").write_text(json.dumps({"weight_map": {"a": "m-2.safetensors", "b": "m-1.safetensors", "c": "m-2.safetensors"}}))
        shards, config = sources.transformer_files(tmp_path)
        assert [path.name for path in shards] == ["m-1.safetensors", "m-2.safetensors"]
        assert config == {"layers": 2}

    def test_falls_back_to_every_safetensors_file(self, tmp_path):
        folder = tmp_path / "transformer"
        folder.mkdir()
        (folder / "config.json").write_text("{}")
        (folder / "diffusion_pytorch_model.safetensors").write_bytes(b"x")
        assert [path.name for path in sources.transformer_files(tmp_path)[0]] == ["diffusion_pytorch_model.safetensors"]

    def test_missing_files_are_reported(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="config.json"):
            sources.transformer_files(tmp_path)
        (tmp_path / "transformer").mkdir()
        (tmp_path / "transformer" / "config.json").write_text("{}")
        with pytest.raises(FileNotFoundError, match="no transformer weights"):
            sources.transformer_files(tmp_path)


# --- the leaf moves ------------------------------------------------------------------------------------------------


class TestRuntimeLeaves:
    def test_fit_image_covers_the_canvas_and_crops_the_centre(self):
        from zvisiongenerator.backends.cuda.video.runtime import fit_image

        image = Image.new("RGB", (200, 100), (0, 0, 0))
        image.paste((255, 0, 0), (75, 0, 125, 100))
        fitted = fit_image(image, 64, 64)
        assert fitted.size == (64, 64)
        assert fitted.getpixel((32, 32)) == (255, 0, 0) and fitted.getpixel((0, 32)) == (0, 0, 0)


class TestSystemMemoryCheck:
    """``load_model`` refuses a load that is Too large for system memory (the tag's line) and loads a Tight one without a warning of its own."""

    @pytest.fixture
    def machine(self, monkeypatch):
        import zvisiongenerator.backends as backends

        def _set(total_gib: float, *, gpu_gib: float = 10, system_gib: float | None = None) -> None:
            monkeypatch.setattr("psutil.virtual_memory", lambda: SimpleNamespace(total=int(total_gib * 1024**3)))
            budget = MemoryBudget(int(gpu_gib * 1024**3), system_bytes=int((system_gib or total_gib) * 1024**3))
            monkeypatch.setattr(backends, "accelerator_memory_budget_or_none", lambda: budget)

        return _set

    def test_a_machine_with_less_than_the_base_is_refused(self, machine):
        machine(12)

        with pytest.raises(RuntimeError, match=r"needs about 15.5 GB of system memory; this machine has 12 GB"):
            h3_backend._check_system_memory(())

    def test_a_tight_machine_loads_without_a_warning(self, machine, recwarn):
        """The command line and the tag have already said Tight: the load adds no second warning."""
        machine(18)

        h3_backend._check_system_memory(())

        assert len(recwarn) == 0

    def test_a_machine_just_above_the_need_loads_and_just_below_it_is_refused(self, machine, recwarn):
        need = h3_cuda_system_bytes()
        machine(need / 1024**3 + 0.01)
        h3_backend._check_system_memory(())

        machine(need / 1024**3 - 0.01)
        with pytest.raises(RuntimeError, match="system memory"):
            h3_backend._check_system_memory(())
        assert len(recwarn) == 0

    def test_a_keyframe_or_references_load_the_vision_tower_and_count_toward_the_estimate(self, machine, recwarn):
        machine(16)
        h3_backend._check_system_memory(())

        with pytest.raises(RuntimeError, match=r"needs about 16.2 GB of system memory; this machine has 16 GB"):
            h3_backend._check_system_memory((), vision=True)
        assert len(recwarn) == 0

    def test_a_roomy_machine_loads_silently(self, machine, recwarn):
        machine(32)

        h3_backend._check_system_memory(())

        assert len(recwarn) == 0

    def test_a_lora_counts_toward_the_estimate(self, machine, tmp_path):
        lora = tmp_path / "big.safetensors"
        with lora.open("wb") as handle:
            handle.truncate(2 * 1024**3)
        machine(16)

        with pytest.raises(RuntimeError, match="system memory"):
            h3_backend._check_system_memory(((lora, 1.0),))
