"""Tests for the staged MiniMax H3 path (keyframes, references, tracks and an Extend's tail): the real fork functions and MLX run on tiny arrays, the components are fakes."""

from __future__ import annotations

import gc
import json
import weakref
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from collections.abc import Callable

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_vlm")

from PIL import Image  # noqa: E402

from minimax_h3_mlx.video_vae import VideoVAE  # noqa: E402

from zvisiongenerator.backends.mac import h3_staged  # noqa: E402
from zvisiongenerator.utils.h3_preset import H3Schedule  # noqa: E402

SCHEDULE = H3Schedule(4, 6.0, 3.0)
FRAMES = 22
SIZE = 32
LATENT_CHANNELS = 2
AUDIO_CHANNELS_LATENT = 3
SAMPLE_RATE = 16000
IMAGE_TOKEN = 9
VIDEO_TOKEN = 10
# 22 frames: 7 latent frames, 37 audio latents. A 32 px canvas is a 4 x 4 latent grid, 4 rows of 8 values per frame.
LATENT_FRAMES = 7
AUDIO_LATENTS = 37
ROWS_PER_FRAME = 4
# An Extend window of 22 carried and 17 new frames: 12 latent frames, 65 audio latents; its tail is 7 latent frames and 37 audio latents.
WINDOW_FRAMES = 39
WINDOW_LATENT_FRAMES = 12
WINDOW_AUDIO_LATENTS = 65
TAIL_ROWS = 7 * ROWS_PER_FRAME


def _latent_frames(frames: int) -> int:
    return (frames - 5) // 17 * 5 + 2


class _Component:
    """A weakref-able stand-in for one loaded model; it records which earlier components were still alive when it loaded."""

    def __init__(self, rig: SimpleNamespace, name: str) -> None:
        rig.events.append(f"load {name}")
        rig.alive_at_load[name] = [other for other, ref in rig.refs if ref() is not None]
        rig.refs.append((name, weakref.ref(self)))
        self.rig = rig


class _VideoVae(_Component):
    chunks = 0

    def _encode_clip(self, pixels: Any) -> Any:
        _, _, height, width, _ = pixels.shape
        return mx.zeros((1, 1, height // 8, width // 8, 2 * LATENT_CHANNELS))

    def encode(self, pixels: Any) -> Any:
        """Return moments whose mean names its latent channel and frame (``channel * 10 + frame``) and whose spread is nil."""
        self.rig.encoded_pixels = np.array(pixels)
        _, _, frames, height, width = pixels.shape
        grid = np.arange(_latent_frames(frames))[None, None, :, None, None] + 10 * np.arange(LATENT_CHANNELS)[None, :, None, None, None] + np.zeros((1, 1, 1, height // 8, width // 8))
        return mx.array(np.concatenate([grid, np.full_like(grid, -30.0)], axis=1).astype(np.float32))

    # What the fork's ``VideoVAE`` gives the chunked decode: chunks of 5 latent frames, 3 dropped, so a clip's last 2 are cross-faded into the next chunk.
    config = SimpleNamespace(token_drop=3, clip_length=17, temporal_compression_ratio=4)
    tokens_chunk_size, token_overlap, frame_overlap, frame_pre_padding = 5, 2, 5, 3
    _blend = staticmethod(VideoVAE._blend)

    def _decode_clip(self, z: Any) -> Any:
        """Record the chunk's latents (channels last), put them back in the whole clip's ``decoded_video`` and return black pictures of the clip's length."""
        chunk = np.array(z).transpose(0, 4, 1, 2, 3)
        start = self.tokens_chunk_size * self.chunks
        self.chunks += 1
        whole = getattr(self.rig, "decoded_video", None)
        grown = np.zeros((*chunk.shape[:2], start + chunk.shape[2], *chunk.shape[3:]), dtype=chunk.dtype)
        if whole is not None:
            grown[:, :, : whole.shape[2]] = whole
        grown[:, :, start:] = chunk
        self.rig.decoded_video = grown
        return mx.zeros((1, z.shape[1] * 4, SIZE, SIZE, 3))


class _AudioVae(_Component):
    def encode(self, sample: Any) -> tuple[Any, Any]:
        """Return a posterior whose value names its stereo channel and frame: ``stereo * 50 + frame`` on every latent channel."""
        assert sample.shape[:2] == (2, 1)
        frames = -(-sample.shape[2] // 800)
        grid = np.arange(2)[:, None, None] * 50 + np.arange(frames)[None, None, :] + np.zeros((1, AUDIO_CHANNELS_LATENT, 1))
        return mx.array(grid.astype(np.float32)), mx.zeros_like(mx.array(grid.astype(np.float32)))

    def decode(self, latents: Any) -> Any:
        assert latents.shape == (2, AUDIO_CHANNELS_LATENT, round(self.rig.frames / 24 * 40))
        self.rig.decoded_audio = np.array(latents)
        return mx.zeros((2, 1, 100))


class _Dit(_Component):
    """Returns zero velocities and checks the packed shapes it is handed."""

    def __call__(self, video: Any, audio: Any, embeds: Any, table: Any, indices: Any, tags: Any, positions: Any, video_indices: Any, audio_indices: Any, text_indices: Any, **kwargs: Any) -> Any:
        self.rig.dit_calls.append({"video": video.shape, "audio": audio.shape, "embeds_dtype": embeds.dtype, "kwargs": sorted(kwargs)})
        return mx.zeros_like(video), mx.zeros_like(audio)


class _VisionModel(_Component):
    def __init__(self, rig: SimpleNamespace, config: Any) -> None:
        super().__init__(rig, "vision")
        rig.vision_config = config

    def sanitize(self, weights: dict[str, Any]) -> dict[str, Any]:
        self.rig.sanitized = dict(weights)
        return weights

    def load_weights(self, items: list, strict: bool) -> None:
        self.rig.loaded_weights = (dict(items), strict)

    def __call__(self, pixels: Any, grid: Any) -> Any:
        """Return one row per merged patch of the grid, filled with 5 (deepstack 6 and 7) for pictures and 50 (60, 70) for a video's patches."""
        self.rig.vision_input = (pixels.dtype, grid.dtype, grid.tolist())
        self.rig.vision_calls.append((tuple(pixels.shape), grid.tolist()))
        rows = int(np.array(grid).prod(axis=1).sum()) // 4
        fill = (5, 6, 7) if pixels.shape[1] != 3 * 2 * 16 * 16 else (50, 60, 70)
        return mx.full((rows, 4), fill[0], dtype=mx.bfloat16), [mx.full((rows, 4), fill[1], dtype=mx.bfloat16), mx.full((rows, 4), fill[2], dtype=mx.bfloat16)]


class _Tokenizer:
    """A tokenizer whose text ids are the characters' code points and whose specials are above them."""

    SPECIAL = {"<|vision_start|>": 1001, "<|vision_end|>": 1002, "<|image_pad|>": IMAGE_TOKEN, "<|video_pad|>": VIDEO_TOKEN}

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, list[int]]:
        return {"input_ids": [ord(char) for char in text]}

    def convert_tokens_to_ids(self, token: str) -> int:
        return self.SPECIAL[token]


class _TextEncoder(_Component):
    image_token_id = IMAGE_TOKEN
    merge_size = 2

    def __init__(self, rig: SimpleNamespace, model_dir: Path, **kwargs: Any) -> None:
        super().__init__(rig, "text encoder")
        rig.encoder_kwargs = kwargs
        self.tokenizer = _Tokenizer()
        self.language = SimpleNamespace(embed_tokens=lambda ids: mx.zeros((1, ids.shape[1], 4), dtype=mx.bfloat16))

    def encode(self, prompt: str) -> tuple[Any, np.ndarray]:
        self.rig.text_only_prompt = prompt
        return mx.ones((1, 4, 4), dtype=mx.bfloat16), np.array([1, 1, 1, 1])

    @property
    def processor(self) -> Any:
        return self._processor

    def build_request(self, prompt: str, images: list) -> tuple[Any, np.ndarray, tuple[None, np.ndarray]]:
        self.rig.request = (prompt, self._processor.image_processor)
        self.rig.request_images = list(images)
        ids = [1, IMAGE_TOKEN, IMAGE_TOKEN, IMAGE_TOKEN, 2, 3]
        return mx.array(np.array([ids], dtype=np.int32)), np.array([1, 0, 0, 0, 1, 1]), (None, np.array([[1, 2, 6]]))

    def _hidden_states(self, input_ids: Any, position_ids: Any, inputs_embeds: Any, visual_pos_masks: Any, deepstack_visual_embeds: list) -> Any:
        self.rig.hidden_ids = np.array(input_ids)[0]
        self.rig.table_at_layers = self.language.embed_tokens
        self.rig.hidden_inputs = (np.array(inputs_embeds.astype(mx.float32)), np.array(visual_pos_masks), [np.array(item.astype(mx.float32)) for item in deepstack_visual_embeds])
        return inputs_embeds + 1


@pytest.fixture
def rig(tmp_path, monkeypatch):
    """Fake every component loader of the fork and mlx-vlm; the fork's own packing, schedulers and keyframe and decode functions run for real."""
    import minimax_h3_mlx.adaln as adaln
    import minimax_h3_mlx.load as load
    import minimax_h3_mlx.streaming as streaming
    import minimax_h3_mlx.text_encoder as text_encoder
    from mlx_vlm.models.qwen3_vl import language, vision
    from mlx_vlm.models.qwen3_vl.config import VisionConfig

    rig = SimpleNamespace(events=[], refs=[], alive_at_load={}, rng=[], dit_calls=[], dit_loads=[], vision_calls=[], rope_calls=[], sanitized=None, tmp=tmp_path, frames=FRAMES)
    fl2va, encoder, transformer = tmp_path / "FL2VA", tmp_path / "te", tmp_path / "int8"
    for folder in (fl2va / "processor", encoder, transformer):
        folder.mkdir(parents=True)
    (transformer / "config.json").write_text("{}", encoding="utf-8")
    (encoder / "config.json").write_text(json.dumps({"vision_config": {"depth": 2}}), encoding="utf-8")
    mx.save_safetensors(str(encoder / "model-visual.safetensors"), {"model.visual.patch_embed.proj.weight": mx.zeros((2, 2)), "model.visual.merger.bias": mx.zeros((2,))})
    index = {
        "weight_map": {
            "model.visual.patch_embed.proj.weight": "model-visual.safetensors",
            "model.visual.merger.bias": "model-visual.safetensors",
            "model.language_model.norm.weight": "model-00001.safetensors",
        }
    }
    (encoder / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")
    rig.dirs = SimpleNamespace(fl2va=fl2va, encoder=encoder, transformer=transformer)

    video_config = SimpleNamespace(spatial_compression_ratio=8, latent_channels=LATENT_CHANNELS, latents_mean=(0.0,) * LATENT_CHANNELS, latents_std=(1.0,) * LATENT_CHANNELS)
    audio_config = SimpleNamespace(latent_channels=AUDIO_CHANNELS_LATENT, sampling_rate=SAMPLE_RATE, latents_mean=(0.0,) * AUDIO_CHANNELS_LATENT, latents_std=(1.0,) * AUDIO_CHANNELS_LATENT)
    rig.video_config = video_config
    monkeypatch.setattr(load, "read_video_vae_config", lambda folder: video_config)
    monkeypatch.setattr(load, "read_audio_vae_config", lambda folder: audio_config)
    monkeypatch.setattr(load, "load_video_vae", lambda folder: _VideoVae(rig, "video vae"))
    monkeypatch.setattr(h3_staged, "load_video_vae_encoder", lambda folder: _VideoVae(rig, "video vae encoder"))  # the encode phases load the encoder half only
    monkeypatch.setattr(load, "load_audio_vae", lambda folder: _AudioVae(rig, "audio vae"))

    def load_streaming_dit(folder: Path, **kwargs: Any) -> tuple[_Dit, _Component]:
        rig.dit_loads.append(kwargs)
        return _Dit(rig, "dit"), _Component(rig, "block provider")

    monkeypatch.setattr(streaming, "load_streaming_dit", load_streaming_dit)
    monkeypatch.setattr(adaln.ModulationCache, "build_streaming", classmethod(lambda cls, dit, provider, table, dtype=None: _Component(rig, "modulation cache")))
    monkeypatch.setattr(text_encoder, "MiniMaxH3TextEncoder", lambda model_dir, **kwargs: _TextEncoder(rig, model_dir, **kwargs))
    monkeypatch.setattr(vision, "VisionModel", lambda config: _VisionModel(rig, config))
    monkeypatch.setattr(VisionConfig, "from_dict", classmethod(lambda cls, raw: raw))

    def rope_index(encoder: Any, ids: Any, **kwargs: Any) -> Any:
        rig.rope_calls.append(kwargs)
        return mx.zeros((3, 1, ids.shape[1])), None

    monkeypatch.setattr(language.LanguageModel, "get_rope_index", rope_index)

    def processor(images: list, return_tensors: str) -> dict[str, np.ndarray]:
        rig.processed_images = list(images)
        return {"pixel_values": np.zeros((12, 6), dtype=np.float32), "image_grid_thw": np.array([[1, 2, 6]])}

    monkeypatch.setattr(h3_staged, "_image_processor", lambda folder: processor)
    rig.processor = processor

    real_seed, real_normal = mx.random.seed, mx.random.normal
    monkeypatch.setattr(mx.random, "seed", lambda value: (rig.rng.append(("seed", value)), real_seed(value))[1])
    monkeypatch.setattr(mx.random, "normal", lambda *args, **kwargs: (rig.rng.append(("draw",)), real_normal(*args, **kwargs))[1])
    monkeypatch.setattr(h3_staged, "release_memory", lambda: (gc.collect(), rig.events.append("release")))
    return rig


def _generate(
    rig: SimpleNamespace,
    *,
    turbo: Path | None = Path("turbo.safetensors"),
    callback: Callable[[int, int], None] | None = None,
    anchors: tuple[str, ...] = ("first",),
    images: int | None = None,
    seed: int = 7,
    track_audio: np.ndarray | None = None,
    references: tuple[tuple[int, int], ...] = (),
    frames: int = FRAMES,
    tail_frames: np.ndarray | None = None,
    tail_latents: np.ndarray | None = None,
    tail_audio: np.ndarray | None = None,
) -> h3_staged.StagedClip:
    """Run a clip; *references* are the ``(width, height)`` of each reference image."""
    image = Image.new("RGB", (SIZE, SIZE), (200, 30, 30))
    rig.frames = frames
    return h3_staged.generate_conditioned(
        fl2va_dir=rig.dirs.fl2va,
        transformer_dir=rig.dirs.transformer,
        text_encoder_dir=rig.dirs.encoder,
        turbo_lora_path=turbo,
        turbo_lora_alpha=None if turbo is None else 8.0,
        turbo_lora_scale=1.0,
        schedule=SCHEDULE,
        prompt="a fox",
        width=SIZE,
        height=SIZE,
        frames=frames,
        seed=seed,
        images=[image] * (len(anchors) if images is None else images),
        anchors=anchors,
        step_callback=callback,
        verbose=False,
        track_audio=track_audio,
        references=[Image.new("RGB", size, (30, 30, 200)) for size in references],
        tail_frames=tail_frames,
        tail_latents=tail_latents,
        tail_audio=tail_audio,
    )


def _waveform() -> np.ndarray:
    """Return a stereo waveform that the fake audio VAE encodes to the clip's audio latents."""
    return np.zeros((2, AUDIO_LATENTS * 800), dtype=np.float32)


class TestPhases:
    def test_the_phases_run_in_order_and_release_after_each(self, rig):
        _generate(rig)

        assert rig.events == [
            "load video vae encoder",
            "release",
            "load vision",
            "release",
            "load text encoder",
            "release",
            "load dit",
            "load block provider",
            "load modulation cache",
            "release",
            "load video vae",
            "release",  # before the clip's only chunk is decoded
            "release",
            "load audio vae",
            "release",
        ]

    def test_the_video_decode_runs_one_chunk_at_a_time_and_releases_before_each(self, rig):
        clip = _generate(rig, frames=39)

        decode = rig.events[rig.events.index("load video vae") : rig.events.index("load audio vae")]
        assert decode == ["load video vae", "release", "release", "release"]  # a release before each of the 2 chunks, one after the phase
        assert rig.decoded_video.shape[2] == _latent_frames(39) and clip.video.shape == (39, SIZE, SIZE, 3)

    def test_each_phases_components_are_collected_before_the_next_phase_loads(self, rig):
        _generate(rig)

        assert {name: alive for name, alive in rig.alive_at_load.items() if name != "video vae"} == {
            "video vae encoder": [],
            "vision": [],
            "text encoder": [],
            "dit": [],
            "block provider": ["dit"],  # the same phase
            "modulation cache": ["dit", "block provider"],
            "audio vae": [],
        }
        assert rig.alive_at_load["video vae"] == []
        assert all(ref() is None for _, ref in rig.refs)

    def test_returns_the_decoded_clip_and_the_audio_rate(self, rig):
        clip = _generate(rig)

        assert (clip.video.dtype, clip.video.shape) == (np.uint8, (FRAMES, SIZE, SIZE, 3))
        assert (clip.audio.dtype, clip.audio.shape, clip.sample_rate) == (np.float32, (2, 100), SAMPLE_RATE)

    def test_a_failing_step_callback_cancels_and_loads_nothing_after_it(self, rig):
        def cancel(done: int, total: int) -> None:
            raise RuntimeError("cancelled")

        with pytest.raises(RuntimeError, match="cancelled"):
            _generate(rig, callback=cancel)
        assert "load audio vae" not in rig.events and len(rig.dit_calls) == 1

    def test_the_images_and_anchors_must_match(self, rig):
        with pytest.raises(ValueError, match="anchor"):
            _generate(rig, anchors=("first", "last"), images=1)
        assert rig.events == []
        with pytest.raises(ValueError, match="keyframe"):
            _generate(rig, anchors=(), images=0)


class TestSeeds:
    def test_the_keyframe_draw_runs_under_seed_42_and_every_request_draw_under_the_request_seed(self, rig):
        _generate(rig, seed=7)

        # One keyframe sample; then condition, video and audio noise.
        assert rig.rng == [("seed", 42), ("draw",), ("seed", 7), ("draw",), ("draw",), ("draw",)]

    def test_two_keyframes_draw_before_the_request_seed(self, rig):
        _generate(rig, anchors=("first", "last"), seed=3)

        assert rig.rng == [("seed", 42), ("draw",), ("draw",), ("seed", 3), ("draw",), ("draw",), ("draw",)]


class TestDenoise:
    def test_one_forward_per_step_with_the_conditioning_rows_in_the_video_input(self, rig):
        steps: list[tuple[int, int]] = []
        _generate(rig, callback=lambda done, total: steps.append((done, total)), anchors=("first", "last"))

        assert steps == [(1, 4), (2, 4), (3, 4), (4, 4)]
        # Two conditioning frames plus the generated frames, 8 values a row; stereo audio rows.
        assert {call["video"] for call in rig.dit_calls} == {(1, (2 + LATENT_FRAMES) * ROWS_PER_FRAME, 8)}
        assert {call["audio"] for call in rig.dit_calls} == {(1, 2 * AUDIO_LATENTS, AUDIO_CHANNELS_LATENT)}
        assert {call["embeds_dtype"] for call in rig.dit_calls} == {mx.bfloat16}
        assert {tuple(call["kwargs"]) for call in rig.dit_calls} == {("block_provider", "modulation_cache")}

    def test_the_turbo_adapter_reaches_the_streaming_loader(self, rig):
        _generate(rig, turbo=Path("turbo.safetensors"))

        assert rig.dit_loads == [{"turbo_lora_path": Path("turbo.safetensors"), "turbo_lora_alpha": 8.0, "turbo_lora_scale": 1.0, "verbose": False}]

    def test_a_converted_folder_loads_the_transformer_with_no_adapter(self, rig):
        _generate(rig, turbo=None)

        assert rig.dit_loads[0]["turbo_lora_path"] is None and rig.dit_loads[0]["turbo_lora_alpha"] is None


class TestVision:
    def test_the_copys_vision_tensors_go_through_sanitize_with_their_prefix_stripped_and_load_strictly(self, rig):
        _generate(rig)

        assert sorted(rig.sanitized) == ["merger.bias", "patch_embed.proj.weight"]
        assert sorted(rig.loaded_weights[0]) == ["merger.bias", "patch_embed.proj.weight"]
        assert rig.loaded_weights[1] is True
        assert rig.vision_config == {"depth": 2}

    def test_the_tower_gets_bf16_pixels_and_int32_grids_from_the_pil_processor(self, rig):
        _generate(rig)

        assert rig.vision_input == (mx.bfloat16, mx.int32, [[1, 2, 6]])


class TestPromptRows:
    def test_the_vision_rows_replace_the_image_token_positions_only(self, rig):
        _generate(rig)

        embeds, mask, deepstack = rig.hidden_inputs
        assert embeds[0, :, 0].tolist() == [0, 5, 5, 5, 0, 0]
        assert mask[0].tolist() == [False, True, True, True, False, False]
        assert [float(item[0, 0]) for item in deepstack] == [6, 7]

    def test_the_embedding_table_is_released_before_the_layers_run(self, rig):
        _generate(rig)

        assert rig.table_at_layers is None

    def test_a_vision_row_count_that_misses_the_image_positions_is_an_error(self, rig, monkeypatch):
        monkeypatch.setattr(h3_staged, "_vision_rows", lambda *args: (np.zeros((2, 4), dtype=np.float32), []))
        with pytest.raises(ValueError, match="3 vision positions"):
            _generate(rig)


class TestConditioningRows:
    """The fork's denoise rules the staged loop mirrors: held anchors, their own timestep, only generated rows stepped."""

    @pytest.fixture
    def seen(self, rig, monkeypatch):
        calls: list[dict[str, Any]] = []

        def forward(
            dit: _Dit, video: Any, audio: Any, embeds: Any, table: Any, indices: Any, tags: Any, positions: Any, video_indices: Any, audio_indices: Any, text_indices: Any, **kwargs: Any
        ) -> Any:
            rows = np.array(table)[np.array(indices)]
            calls.append({"video": np.array(video[0].astype(mx.float32)), "audio": np.array(audio[0].astype(mx.float32)), "row_timesteps": rows, "video_indices": np.array(video_indices)})
            return mx.ones_like(video), mx.ones_like(audio)

        monkeypatch.setattr(_Dit, "__call__", forward)
        return calls

    def test_the_anchor_rows_are_held_unchanged_while_the_generated_rows_are_stepped(self, rig, seen):
        _generate(rig, anchors=("first", "last"))

        held = 2 * ROWS_PER_FRAME
        assert len(seen) == SCHEDULE.forwards
        for call in seen[1:]:
            np.testing.assert_array_equal(call["video"][:held], seen[0]["video"][:held])
        assert all(not np.array_equal(later["video"][held:], earlier["video"][held:]) for earlier, later in zip(seen, seen[1:], strict=False))
        assert all(not np.array_equal(later["audio"], earlier["audio"]) for earlier, later in zip(seen, seen[1:], strict=False))

    def test_the_anchor_rows_sit_at_the_noise_augmentation_timestep_and_the_generated_rows_at_the_schedule(self, rig, seen):
        from minimax_h3_mlx.packing import KEYFRAME_NOISE_AUG
        from minimax_h3_mlx.scheduler import MiniMaxH3Scheduler

        _generate(rig, anchors=("first",))

        scheduler = MiniMaxH3Scheduler(shift=SCHEDULE.video_shift)
        scheduler.set_timesteps(SCHEDULE.num_inference_steps)
        for call, timestep in zip(seen, scheduler.timesteps.tolist(), strict=True):
            video_rows = call["row_timesteps"][call["video_indices"]]
            assert set(video_rows[:ROWS_PER_FRAME].tolist()) == {np.float32(max(timestep, KEYFRAME_NOISE_AUG))}
            assert set(video_rows[ROWS_PER_FRAME:].tolist()) == {np.float32(timestep)}


class TestAudioTrack:
    """A track replaces the audio noise with clean rows that every step holds; the model makes the picture only."""

    @pytest.fixture
    def seen(self, rig, monkeypatch):
        calls: list[dict[str, Any]] = []

        def forward(
            dit: _Dit, video: Any, audio: Any, embeds: Any, table: Any, indices: Any, tags: Any, positions: Any, video_indices: Any, audio_indices: Any, text_indices: Any, **kwargs: Any
        ) -> Any:
            rows = np.array(table)[np.array(indices)]
            calls.append({"video": video.shape, "audio": np.array(audio[0].astype(mx.float32)), "row_timesteps": rows, "audio_indices": np.array(audio_indices), "embeds": embeds.shape})
            return mx.ones_like(video), mx.ones_like(audio)

        monkeypatch.setattr(_Dit, "__call__", forward)
        return calls

    def test_text_to_video_builds_no_vision_request_and_encodes_the_prompt_alone(self, rig, seen):
        _generate(rig, anchors=(), images=0, track_audio=_waveform())

        assert rig.text_only_prompt == "a fox"
        assert rig.encoder_kwargs["load_vision"] is False
        assert not hasattr(rig, "request") and not hasattr(rig, "vision_input")

    def test_text_to_video_draws_noise_for_the_video_only(self, rig, seen):
        _generate(rig, anchors=(), images=0, track_audio=_waveform(), seed=5)

        assert rig.rng == [("seed", 5), ("draw",)]

    def test_text_to_video_packs_the_text_rows_and_the_generated_video_rows_only(self, rig, seen):
        _generate(rig, anchors=(), images=0, track_audio=_waveform())

        assert {call["video"] for call in seen} == {(1, LATENT_FRAMES * ROWS_PER_FRAME, 8)}
        assert {call["embeds"] for call in seen} == {(1, 4, 4)}

    def test_with_keyframes_the_conditioning_noise_still_precedes_the_video_draw(self, rig, seen):
        _generate(rig, track_audio=_waveform(), seed=3)

        assert rig.rng == [("seed", 42), ("draw",), ("seed", 3), ("draw",), ("draw",)]
        assert {call["video"] for call in seen} == {(1, (1 + LATENT_FRAMES) * ROWS_PER_FRAME, 8)}

    def test_the_audio_rows_are_the_encoded_track_channel_major_and_never_stepped(self, rig, seen):
        _generate(rig, anchors=(), images=0, track_audio=_waveform())

        assert len(seen) == SCHEDULE.forwards
        expected = np.concatenate([np.tile((stereo * 50 + np.arange(AUDIO_LATENTS))[:, None], (1, AUDIO_CHANNELS_LATENT)) for stereo in range(2)]).astype(np.float32)
        assert expected.shape == (2 * AUDIO_LATENTS, AUDIO_CHANNELS_LATENT)
        for call in seen:
            np.testing.assert_array_equal(call["audio"], expected)

    def test_every_audio_row_sits_at_timestep_one_and_the_table_holds_it(self, rig, seen):
        _generate(rig, track_audio=_waveform())

        for call in seen:
            assert call["audio_indices"].shape == (2 * AUDIO_LATENTS,)
            assert set(call["row_timesteps"][call["audio_indices"]].tolist()) == {np.float32(1.0)}

    def test_the_clip_comes_back_with_silence_of_its_length_and_the_track_is_not_decoded(self, rig, seen):
        clip = _generate(rig, anchors=(), images=0, track_audio=_waveform())

        assert clip.video.shape == (FRAMES, SIZE, SIZE, 3)
        assert (clip.audio.dtype, clip.audio.shape, clip.sample_rate) == (np.float32, (2, round(FRAMES / 24 * SAMPLE_RATE)), SAMPLE_RATE)
        assert not clip.audio.any()
        assert rig.events.count("load audio vae") == 1


class TestReferences:
    """Reference images (Ref2VA): encoded at their own size ahead of the keyframes, held like them, in a layout from ``ref2va_sequence``."""

    WIDE = (64, 32)  # a 4 x 8 latent grid: 8 rows
    TALL = (32, 64)  # an 8 x 4 latent grid: 8 rows
    REFERENCE_ROWS = 8

    @pytest.fixture
    def seen(self, rig, monkeypatch):
        """Record the encoder calls, the layout the sampler asked for and every transformer forward."""
        from minimax_h3_mlx.pipeline import MiniMaxH3Pipeline
        import zvisiongenerator.utils.h3_ref2va as ref2va

        seen = SimpleNamespace(encoded=[], layouts=[], forwards=[])
        real_encode = MiniMaxH3Pipeline._encode_keyframes

        def encode(host: Any, images: list, height: int, width: int) -> Any:
            seen.encoded.append(([image.size for image in images], height, width))
            return real_encode(host, images, height, width)

        def layout(*args: Any, **kwargs: Any) -> Any:
            sequence = ref2va.ref2va_sequence(*args, **kwargs)
            seen.layouts.append((args, kwargs, sequence))
            return sequence

        def forward(
            dit: _Dit, video: Any, audio: Any, embeds: Any, table: Any, indices: Any, tags: Any, positions: Any, video_indices: Any, audio_indices: Any, text_indices: Any, **kwargs: Any
        ) -> Any:
            rows = np.array(table)[np.array(indices)]
            seen.forwards.append(
                {
                    "video": np.array(video[0].astype(mx.float32)),
                    "audio": np.array(audio[0].astype(mx.float32)),
                    "row_timesteps": rows,
                    "tags": np.array(tags),
                    "positions": np.array(positions),
                    "video_indices": np.array(video_indices),
                    "audio_indices": np.array(audio_indices),
                    "text_indices": np.array(text_indices),
                }
            )
            return mx.ones_like(video), mx.ones_like(audio)

        monkeypatch.setattr(MiniMaxH3Pipeline, "_encode_keyframes", encode)
        monkeypatch.setattr(h3_staged, "ref2va_sequence", layout)
        monkeypatch.setattr(_Dit, "__call__", forward)
        return seen

    def test_each_reference_is_encoded_alone_at_its_own_size_then_the_keyframe_on_the_canvas(self, rig, seen):
        _generate(rig, references=(self.WIDE, self.TALL))

        assert seen.encoded == [([self.WIDE], 32, 64), ([self.TALL], 64, 32), ([(SIZE, SIZE)], SIZE, SIZE)]

    def test_the_vision_tower_and_the_request_get_the_references_then_the_keyframe(self, rig, seen):
        _generate(rig, references=(self.WIDE, self.TALL))

        expected = [self.WIDE, self.TALL, (SIZE, SIZE)]
        assert [image.size for image in rig.processed_images] == expected
        assert [image.size for image in rig.request_images] == expected

    def test_the_layout_is_the_ref2va_one_with_the_references_latent_shapes_and_the_first_frame(self, rig, seen):
        _generate(rig, references=(self.WIDE, self.TALL))

        (text_tags, shapes), kwargs, sequence = seen.layouts[0]
        assert text_tags.tolist() == [1, 0, 0, 0, 1, 1]
        assert list(shapes) == [(1, 4, 8), (1, 8, 4)]
        assert (kwargs["latent_frames"], kwargs["latent_height"], kwargs["latent_width"], kwargs["audio_latents"]) == (LATENT_FRAMES, 4, 4, AUDIO_LATENTS)
        assert (tuple(kwargs["anchors"]), kwargs["patch"], kwargs["audio_channels"]) == (("first",), (1, 2, 2), 2)
        assert sequence.keyframe_rows == 2 * self.REFERENCE_ROWS + ROWS_PER_FRAME
        for forward in seen.forwards:
            np.testing.assert_array_equal(forward["positions"], sequence.position_ids.numpy().astype(np.float32))
            np.testing.assert_array_equal(forward["tags"], sequence.token_tags.numpy())
            np.testing.assert_array_equal(forward["video_indices"], sequence.video_indices.numpy())
            np.testing.assert_array_equal(forward["audio_indices"], sequence.audio_indices.numpy())

    def test_the_transformer_input_holds_the_reference_rows_then_the_keyframe_rows_then_the_generated_rows(self, rig, seen):
        _generate(rig, references=(self.WIDE, self.TALL))

        held = 2 * self.REFERENCE_ROWS + ROWS_PER_FRAME
        assert {forward["video"].shape for forward in seen.forwards} == {(held + LATENT_FRAMES * ROWS_PER_FRAME, 8)}
        assert {forward["audio"].shape for forward in seen.forwards} == {(2 * AUDIO_LATENTS, AUDIO_CHANNELS_LATENT)}

    def test_the_held_rows_never_change_and_sit_at_the_keyframe_timestep_while_the_generated_rows_are_stepped(self, rig, seen):
        from minimax_h3_mlx.packing import KEYFRAME_NOISE_AUG
        from minimax_h3_mlx.scheduler import MiniMaxH3Scheduler

        _generate(rig, references=(self.WIDE,))

        held = self.REFERENCE_ROWS + ROWS_PER_FRAME
        scheduler = MiniMaxH3Scheduler(shift=SCHEDULE.video_shift)
        scheduler.set_timesteps(SCHEDULE.num_inference_steps)
        assert len(seen.forwards) == SCHEDULE.forwards
        for forward, timestep in zip(seen.forwards, scheduler.timesteps.tolist(), strict=True):
            np.testing.assert_array_equal(forward["video"][:held], seen.forwards[0]["video"][:held])
            video_rows = forward["row_timesteps"][forward["video_indices"]]
            assert set(video_rows[:held].tolist()) == {np.float32(max(timestep, KEYFRAME_NOISE_AUG))}
            assert set(video_rows[held:].tolist()) == {np.float32(timestep)}
        assert not np.array_equal(seen.forwards[-1]["video"][held:], seen.forwards[0]["video"][held:])

    def test_a_last_frame_follows_the_first_after_the_references_in_the_layout_and_the_request(self, rig, seen):
        _generate(rig, anchors=("first", "last"), references=(self.WIDE,))

        expected = [self.WIDE, (SIZE, SIZE), (SIZE, SIZE)]
        assert [image.size for image in rig.processed_images] == expected
        assert [image.size for image in rig.request_images] == expected
        assert seen.encoded == [([self.WIDE], 32, 64), ([(SIZE, SIZE), (SIZE, SIZE)], SIZE, SIZE)]
        _, kwargs, sequence = seen.layouts[0]
        assert tuple(kwargs["anchors"]) == ("first", "last")
        held = self.REFERENCE_ROWS + 2 * ROWS_PER_FRAME
        assert sequence.keyframe_rows == held
        assert {forward["video"].shape for forward in seen.forwards} == {(held + LATENT_FRAMES * ROWS_PER_FRAME, 8)}

    def test_text_to_video_holds_the_references_alone_and_has_no_first_frame(self, rig, seen):
        _generate(rig, anchors=(), images=0, references=(self.WIDE,))

        assert seen.encoded == [([self.WIDE], 32, 64)]
        assert [image.size for image in rig.request_images] == [self.WIDE]
        (_, shapes), kwargs, sequence = seen.layouts[0]
        assert (list(shapes), tuple(kwargs["anchors"])) == ([(1, 4, 8)], ())
        assert sequence.keyframe_rows == self.REFERENCE_ROWS
        assert {forward["video"].shape for forward in seen.forwards} == {(self.REFERENCE_ROWS + LATENT_FRAMES * ROWS_PER_FRAME, 8)}

    def test_the_draws_run_per_encode_under_seed_42_references_first_then_the_request_seed(self, rig, seen):
        _generate(rig, references=(self.WIDE, self.TALL), seed=5)

        assert rig.rng == [("seed", 42), ("draw",), ("seed", 42), ("draw",), ("seed", 42), ("draw",), ("seed", 5), ("draw",), ("draw",), ("draw",)]

    def test_with_a_track_the_references_are_held_beside_the_held_audio(self, rig, seen):
        _generate(rig, anchors=(), images=0, references=(self.WIDE,), track_audio=_waveform())

        assert not hasattr(rig, "text_only_prompt")  # the references make it a picture request
        assert len(seen.forwards) == SCHEDULE.forwards
        expected = np.concatenate([np.tile((stereo * 50 + np.arange(AUDIO_LATENTS))[:, None], (1, AUDIO_CHANNELS_LATENT)) for stereo in range(2)]).astype(np.float32)
        for forward in seen.forwards:
            assert forward["video"].shape == (self.REFERENCE_ROWS + LATENT_FRAMES * ROWS_PER_FRAME, 8)
            np.testing.assert_array_equal(forward["audio"], expected)
            assert set(forward["row_timesteps"][forward["audio_indices"]].tolist()) == {np.float32(1.0)}
        assert rig.events.count("load audio vae") == 1

    def test_without_references_the_forks_layout_is_used(self, rig, seen):
        _generate(rig)

        assert seen.layouts == [] and seen.encoded == [([(SIZE, SIZE)], SIZE, SIZE)]


class TestTail:
    """An Extend's tail: 22 frames encoded to 7 latent frames, pinned in the window's first rows, and the sound under them held."""

    WIDE = (64, 32)  # a 4 x 8 latent grid: 8 rows
    HELD = [*range(37), *(WINDOW_AUDIO_LATENTS + n for n in range(37))]

    @pytest.fixture
    def seen(self, rig, monkeypatch):
        """Record every transformer forward: the packed rows, the timestep of every row and the index arrays."""
        forwards: list[dict[str, Any]] = []

        def forward(
            dit: _Dit, video: Any, audio: Any, embeds: Any, table: Any, indices: Any, tags: Any, positions: Any, video_indices: Any, audio_indices: Any, text_indices: Any, **kwargs: Any
        ) -> Any:
            forwards.append(
                {
                    "video": np.array(video[0].astype(mx.float32)),
                    "audio": np.array(audio[0].astype(mx.float32)),
                    "row_timesteps": np.array(table)[np.array(indices)],
                    "video_indices": np.array(video_indices),
                    "audio_indices": np.array(audio_indices),
                    "embeds": embeds.shape,
                }
            )
            return mx.ones_like(video), mx.ones_like(audio)

        monkeypatch.setattr(_Dit, "__call__", forward)
        return forwards

    @staticmethod
    def _frames(value: int = 255) -> np.ndarray:
        return np.full((22, SIZE, SIZE, 3), value, dtype=np.uint8)

    @staticmethod
    def _latents(rig: SimpleNamespace) -> np.ndarray:
        """Return the normalised latents the fake encoder's output comes to: ``channel * 10 + frame``, then ``(x - mean) / std``."""
        raw = np.arange(7)[None, :, None, None] + 10 * np.arange(LATENT_CHANNELS)[:, None, None, None] + np.zeros((1, 1, SIZE // 8, SIZE // 8))
        mean = np.array(rig.video_config.latents_mean).reshape(-1, 1, 1, 1)
        std = np.array(rig.video_config.latents_std).reshape(-1, 1, 1, 1)
        return ((raw - mean) / std).astype(np.float32)

    @staticmethod
    def _rows(latents: np.ndarray) -> np.ndarray:
        from minimax_h3_mlx.packing import patchify_video_latents

        return np.array(patchify_video_latents(mx.array(latents)[None], (1, 2, 2)))

    @staticmethod
    def _held_rows() -> np.ndarray:
        """Return the held sound the fake audio VAE encodes (stereo * 50 + frame on every latent channel), channel-major."""
        return np.concatenate([np.tile((stereo * 50 + np.arange(37))[:, None], (1, AUDIO_CHANNELS_LATENT)) for stereo in range(2)]).astype(np.float32)

    def _extend(self, rig: SimpleNamespace, **overrides: Any) -> h3_staged.StagedClip:
        options: dict[str, Any] = {"anchors": (), "images": 0, "frames": WINDOW_FRAMES, "tail_frames": self._frames()} | overrides
        return _generate(rig, **options)

    def test_the_22_frames_are_encoded_in_one_pass_as_imagenet_normalised_pixels(self, rig, seen):
        self._extend(rig)

        pixels = rig.encoded_pixels
        assert pixels.shape == (1, 3, 22, SIZE, SIZE)
        for channel, (mean, std) in enumerate(zip((0.485, 0.456, 0.406), (0.229, 0.224, 0.225), strict=True)):
            np.testing.assert_allclose(pixels[0, channel], (1.0 - mean) / std, rtol=1e-5)

    def test_the_first_7_latent_frames_of_the_window_are_the_tail_noised_to_the_keyframe_level(self, rig, seen):
        rig.video_config.latents_mean, rig.video_config.latents_std = (1.0, 2.0), (2.0, 4.0)
        self._extend(rig)

        assert len(seen) == SCHEDULE.forwards
        assert seen[0]["video"].shape == (WINDOW_LATENT_FRAMES * ROWS_PER_FRAME, 8)
        # x_t = t * latents + (1 - t) * noise at t = 0.999: the noise moves a row by a few thousandths.
        np.testing.assert_allclose(seen[0]["video"][:TAIL_ROWS], 0.999 * self._rows(self._latents(rig)), atol=0.02)

    def test_the_pinned_rows_never_change_and_sit_at_the_keyframe_timestep_while_the_rest_is_stepped(self, rig, seen):
        from minimax_h3_mlx.packing import KEYFRAME_NOISE_AUG
        from minimax_h3_mlx.scheduler import MiniMaxH3Scheduler

        self._extend(rig)

        scheduler = MiniMaxH3Scheduler(shift=SCHEDULE.video_shift)
        scheduler.set_timesteps(SCHEDULE.num_inference_steps)
        for call, timestep in zip(seen, scheduler.timesteps.tolist(), strict=True):
            np.testing.assert_array_equal(call["video"][:TAIL_ROWS], seen[0]["video"][:TAIL_ROWS])
            video_rows = call["row_timesteps"][call["video_indices"]]
            assert set(video_rows[:TAIL_ROWS].tolist()) == {np.float32(max(timestep, KEYFRAME_NOISE_AUG))}
            assert set(video_rows[TAIL_ROWS:].tolist()) == {np.float32(timestep)}
        assert not np.array_equal(seen[-1]["video"][TAIL_ROWS:], seen[0]["video"][TAIL_ROWS:])

    def test_the_window_is_a_plain_layout_with_the_prompt_alone(self, rig, seen):
        self._extend(rig)

        assert rig.text_only_prompt == "a fox" and not hasattr(rig, "request")
        assert len(seen[0]["video_indices"]) == WINDOW_LATENT_FRAMES * ROWS_PER_FRAME
        assert {call["embeds"] for call in seen} == {(1, 4, 4)}

    def test_the_encode_runs_under_seed_42_then_the_tail_and_the_window_noise_under_the_request_seed(self, rig, seen):
        self._extend(rig, seed=7)

        # The encode's sample; then the tail's pre-noise, the window's video noise and its audio noise.
        assert rig.rng == [("seed", 42), ("draw",), ("seed", 7), ("draw",), ("draw",), ("draw",)]

    def test_the_tail_encode_loads_the_encoder_half_and_the_decode_loads_the_whole_vae(self, rig, seen):
        self._extend(rig, seed=7)

        assert rig.events.count("load video vae encoder") == 1  # the tail's encode
        assert rig.events.count("load video vae") == 1  # the decode

    def test_the_tail_given_as_latents_skips_the_encode(self, rig, seen):
        rig.video_config.latents_mean, rig.video_config.latents_std = (1.0, 2.0), (2.0, 4.0)
        latents = self._latents(rig).astype(np.float16)
        self._extend(rig, tail_frames=None, tail_latents=latents, seed=7)

        assert rig.events.count("load video vae") == 1  # the decode alone
        assert "load video vae encoder" not in rig.events
        assert not hasattr(rig, "encoded_pixels")
        assert rig.rng == [("seed", 7), ("draw",), ("draw",), ("draw",)]
        np.testing.assert_allclose(seen[0]["video"][:TAIL_ROWS], 0.999 * self._rows(latents.astype(np.float32)), atol=0.02)

    def test_the_decoded_window_starts_with_the_pinned_tail(self, rig, seen):
        rig.video_config.latents_mean, rig.video_config.latents_std = (1.0, 2.0), (2.0, 4.0)
        clip = self._extend(rig)

        assert clip.video.shape == (WINDOW_FRAMES, SIZE, SIZE, 3)
        assert rig.decoded_video.shape == (1, LATENT_CHANNELS, WINDOW_LATENT_FRAMES, SIZE // 8, SIZE // 8)
        # The decode undoes the normalisation, so the pinned frames come back as the encoder's own values (``channel * 10 + frame``).
        raw = np.arange(7)[None, :, None, None] + 10 * np.arange(LATENT_CHANNELS)[:, None, None, None] + np.zeros((1, 1, SIZE // 8, SIZE // 8))
        np.testing.assert_allclose(rig.decoded_video[0, :, :7], raw, atol=0.05)
        assert not np.allclose(rig.decoded_video[0, :, 7:], raw[:, 6:7], atol=0.5)
        # Held at 0.999, not clean: the pinned rows carry a thousandth of noise (a tail held at 1.0 would come back exactly).
        assert np.abs(rig.decoded_video[0, :, :7] - raw).max() > 1e-4

    def test_the_22_frames_reach_the_encoder_in_order_with_their_rows_columns_and_colours_in_place(self, rig, seen):
        frames = np.zeros((22, SIZE, SIZE, 3), dtype=np.uint8)
        frame, row, column, colour = np.meshgrid(np.arange(22), np.arange(SIZE), np.arange(SIZE), np.arange(3), indexing="ij")
        frames[:] = frame * 9 + row * 3 + column % 5 + colour * 40
        self._extend(rig, tail_frames=frames)

        mean = np.array((0.485, 0.456, 0.406), dtype=np.float32).reshape(1, 3, 1, 1, 1)
        std = np.array((0.229, 0.224, 0.225), dtype=np.float32).reshape(1, 3, 1, 1, 1)
        expected = (frames.astype(np.float32).transpose(3, 0, 1, 2)[None] / 255.0 - mean) / std
        np.testing.assert_allclose(rig.encoded_pixels, expected, rtol=1e-5, atol=1e-6)

    def test_the_tails_noise_is_drawn_before_the_windows(self, rig, seen, monkeypatch):
        """The seed's draws are the tail's rows, then the window's video latents, then its audio rows."""
        drawn: list[tuple[int, ...]] = []
        current = mx.random.normal
        monkeypatch.setattr(mx.random, "normal", lambda shape, *args, **kwargs: (drawn.append(tuple(shape)), current(shape, *args, **kwargs))[1])

        self._extend(rig, seed=7)

        # The first draw is the encode's sample.
        assert drawn[1:] == [
            (TAIL_ROWS, 8),
            (1, LATENT_CHANNELS, WINDOW_LATENT_FRAMES, SIZE // 8, SIZE // 8),
            (2 * WINDOW_AUDIO_LATENTS, AUDIO_CHANNELS_LATENT),
        ]

    def test_the_sound_under_the_tail_is_held_clean_in_the_first_37_latents_of_each_channel(self, rig, seen):
        from minimax_h3_mlx.scheduler import MiniMaxH3Scheduler

        self._extend(rig, tail_audio=np.zeros((2, 37 * 800), dtype=np.float32))

        audio_scheduler = MiniMaxH3Scheduler(shift=SCHEDULE.audio_shift)
        audio_scheduler.set_timesteps(SCHEDULE.num_inference_steps)
        generated = np.setdiff1d(np.arange(2 * WINDOW_AUDIO_LATENTS), self.HELD)
        assert {call["audio"].shape for call in seen} == {(2 * WINDOW_AUDIO_LATENTS, AUDIO_CHANNELS_LATENT)}
        for call, timestep in zip(seen, audio_scheduler.timesteps.tolist(), strict=True):
            np.testing.assert_array_equal(call["audio"][self.HELD], self._held_rows())
            audio_rows = call["row_timesteps"][call["audio_indices"]]
            assert set(audio_rows[self.HELD].tolist()) == {np.float32(1.0)}
            assert set(audio_rows[generated].tolist()) == {np.float32(timestep)}
        assert all(not np.array_equal(later["audio"][generated], earlier["audio"][generated]) for earlier, later in zip(seen, seen[1:], strict=False))

    def test_the_transformer_is_handed_the_audio_rows_in_order_and_only_the_timestep_plan_puts_the_held_ones_first(self, rig, seen):
        self._extend(rig, tail_audio=np.zeros((2, 37 * 800), dtype=np.float32))

        for call in seen:
            assert np.all(np.diff(call["audio_indices"]) == 1)

    def test_the_decoded_sound_holds_the_tail_rows_and_the_generated_rows_of_the_whole_window(self, rig, seen):
        clip = self._extend(rig, tail_audio=np.zeros((2, 37 * 800), dtype=np.float32))

        assert rig.decoded_audio.shape == (2, AUDIO_CHANNELS_LATENT, WINDOW_AUDIO_LATENTS)
        for stereo in range(2):
            np.testing.assert_array_equal(rig.decoded_audio[stereo, :, :37], np.tile((stereo * 50 + np.arange(37))[None], (AUDIO_CHANNELS_LATENT, 1)))
            assert not np.array_equal(rig.decoded_audio[stereo, :, 37:], np.tile((stereo * 50 + np.arange(37, WINDOW_AUDIO_LATENTS))[None], (AUDIO_CHANNELS_LATENT, 1)))
        assert clip.audio.shape == (2, 100)

    def test_a_silent_source_holds_no_sound_and_the_audio_is_generated_throughout(self, rig, seen):
        self._extend(rig)

        assert rig.events.count("load audio vae") == 1  # the decode alone
        assert {call["audio"].shape for call in seen} == {(2 * WINDOW_AUDIO_LATENTS, AUDIO_CHANNELS_LATENT)}
        assert all(not np.array_equal(later["audio"], earlier["audio"]) for earlier, later in zip(seen, seen[1:], strict=False))
        assert all(len(set(call["row_timesteps"][call["audio_indices"]].tolist())) == 1 and 1.0 not in call["row_timesteps"][call["audio_indices"]] for call in seen)

    def test_a_track_beside_the_tail_holds_every_audio_row_and_draws_no_audio_noise(self, rig, seen):
        self._extend(rig, track_audio=np.zeros((2, WINDOW_AUDIO_LATENTS * 800), dtype=np.float32), seed=7)

        assert rig.rng == [("seed", 42), ("draw",), ("seed", 7), ("draw",), ("draw",)]
        expected = np.concatenate([np.tile((stereo * 50 + np.arange(WINDOW_AUDIO_LATENTS))[:, None], (1, AUDIO_CHANNELS_LATENT)) for stereo in range(2)]).astype(np.float32)
        for call in seen:
            np.testing.assert_array_equal(call["audio"], expected)
            assert set(call["row_timesteps"][call["audio_indices"]].tolist()) == {np.float32(1.0)}
            np.testing.assert_array_equal(call["video"][:TAIL_ROWS], seen[0]["video"][:TAIL_ROWS])

    def test_with_references_the_tail_follows_their_rows_and_the_window_has_no_keyframe(self, rig, seen):
        from minimax_h3_mlx.packing import KEYFRAME_NOISE_AUG
        from minimax_h3_mlx.scheduler import MiniMaxH3Scheduler

        self._extend(rig, references=(self.WIDE,), seed=5)

        held = 8 + TAIL_ROWS  # the reference's 8 rows, then the tail's
        scheduler = MiniMaxH3Scheduler(shift=SCHEDULE.video_shift)
        scheduler.set_timesteps(SCHEDULE.num_inference_steps)
        assert [image.size for image in rig.processed_images] == [self.WIDE]
        assert {call["video"].shape for call in seen} == {(8 + WINDOW_LATENT_FRAMES * ROWS_PER_FRAME, 8)}
        for call, timestep in zip(seen, scheduler.timesteps.tolist(), strict=True):
            np.testing.assert_array_equal(call["video"][:held], seen[0]["video"][:held])
            video_rows = call["row_timesteps"][call["video_indices"]]
            assert set(video_rows[:held].tolist()) == {np.float32(max(timestep, KEYFRAME_NOISE_AUG))}
            assert set(video_rows[held:].tolist()) == {np.float32(timestep)}
        # Each encode seeds 42 and draws once, the reference's then the tail's; the request draws condition, tail, video and audio noise.
        assert rig.rng == [("seed", 42), ("draw",), ("seed", 42), ("draw",), ("seed", 5), ("draw",), ("draw",), ("draw",), ("draw",)]

    def test_latents_and_frames_given_together_pin_the_latents_and_encode_nothing(self, rig, seen):
        rig.video_config.latents_mean, rig.video_config.latents_std = (1.0, 2.0), (2.0, 4.0)
        latents = self._latents(rig).astype(np.float16)
        self._extend(rig, tail_latents=latents, seed=7)

        assert not hasattr(rig, "encoded_pixels")
        assert rig.rng == [("seed", 7), ("draw",), ("draw",), ("draw",)]
        np.testing.assert_allclose(seen[0]["video"][:TAIL_ROWS], 0.999 * self._rows(latents.astype(np.float32)), atol=0.02)

    def test_the_clip_comes_back_with_the_last_7_latent_frames_of_its_window(self, rig, seen):
        clip = self._extend(rig)

        # The fake VAE's decode got the window's latents (the statistics are the identity); the tail is their last 7 frames.
        assert (clip.tail.dtype, clip.tail.shape) == (np.float16, (LATENT_CHANNELS, 7, SIZE // 8, SIZE // 8))
        np.testing.assert_array_equal(clip.tail, rig.decoded_video[0, :, -7:].astype(np.float16))
        assert not np.array_equal(clip.tail[:, 0], self._latents(rig)[:, 6]), "frames 5 and 6 of the window are the pinned ones; the rest were generated"

    def test_a_track_clip_carries_its_tail_too(self, rig, seen):
        clip = self._extend(rig, track_audio=np.zeros((2, WINDOW_AUDIO_LATENTS * 800), dtype=np.float32))

        assert not clip.audio.any()
        np.testing.assert_array_equal(clip.tail, rig.decoded_video[0, :, -7:].astype(np.float16))

    def test_a_new_clip_carries_its_last_7_latent_frames_which_are_all_of_a_22_frame_clip(self, rig):
        clip = _generate(rig)

        assert clip.tail.shape == (LATENT_CHANNELS, 7, SIZE // 8, SIZE // 8)
        np.testing.assert_array_equal(clip.tail, rig.decoded_video[0].astype(np.float16))


class TestLatentTail:
    def test_it_inverts_the_forks_patchify_and_keeps_the_last_7_frames_as_float16(self):
        from minimax_h3_mlx.packing import patchify_video_latents

        latents = np.random.default_rng(4).standard_normal((3, 12, 4, 6)).astype(np.float32)
        rows = np.array(patchify_video_latents(mx.array(latents)[None], (1, 2, 2)))

        tail = h3_staged.latent_tail(rows, latent_frames=12, latent_height=4, latent_width=6, channels=3, patch=(1, 2, 2))

        assert (tail.dtype, tail.shape) == (np.float16, (3, 7, 4, 6))
        np.testing.assert_array_equal(tail, latents[:, -7:].astype(np.float16))
        assert tail.flags.c_contiguous

    def test_a_clip_of_exactly_7_frames_is_all_tail(self):
        from minimax_h3_mlx.packing import patchify_video_latents

        latents = np.random.default_rng(5).standard_normal((2, 7, 2, 2)).astype(np.float32)
        rows = np.array(patchify_video_latents(mx.array(latents)[None], (1, 2, 2)))

        tail = h3_staged.latent_tail(rows, latent_frames=7, latent_height=2, latent_width=2, channels=2, patch=(1, 2, 2))

        np.testing.assert_array_equal(tail, latents.astype(np.float16))


class TestVideoBlock:
    """An Extend with references shows the text encoder its tail: the pictures, ``<Audio 1>`` with sound, ``<Video 1>``, then the prompt."""

    WIDE = (64, 32)
    PICTURE_TOKENS = 3  # the fake processor gives every picture the grid (1, 2, 6)
    VIDEO_TOKENS = 1  # a 32 x 32 canvas: the tail's one merged pair is a 2 x 2 patch grid, one token after the merge

    @pytest.fixture
    def seen(self, rig, monkeypatch):
        """Record the forwards, and give every picture its own grid row, as the real processor does."""
        forwards: list[dict[str, Any]] = []

        def forward(dit: _Dit, video: Any, audio: Any, embeds: Any, table: Any, indices: Any, *args: Any, **kwargs: Any) -> Any:
            forwards.append({"video": np.array(video[0].astype(mx.float32))})
            return mx.ones_like(video), mx.ones_like(audio)

        def processor(images: list, return_tensors: str) -> dict[str, np.ndarray]:
            rig.processed_images = list(images)
            return {"pixel_values": np.zeros((12 * len(images), 6), dtype=np.float32), "image_grid_thw": np.tile(np.array([[1, 2, 6]]), (len(images), 1))}

        monkeypatch.setattr(_Dit, "__call__", forward)
        monkeypatch.setattr(h3_staged, "_image_processor", lambda folder: processor)
        return forwards

    @staticmethod
    def _extend(rig: SimpleNamespace, **overrides: Any) -> h3_staged.StagedClip:
        options: dict[str, Any] = {"anchors": (), "images": 0, "frames": WINDOW_FRAMES, "references": (TestVideoBlock.WIDE,), "tail_frames": TestTail._frames()} | overrides
        return _generate(rig, **options)

    @staticmethod
    def _text(rig: SimpleNamespace) -> str:
        """Return the presentation's text: the characters of the text ids, a vision block as ``#`` and a video block as ``%``."""
        marks = {1001: "", 1002: "", IMAGE_TOKEN: "#", VIDEO_TOKEN: "%"}
        return "".join(marks[int(token)] if int(token) in marks else chr(int(token)) for token in rig.hidden_ids)

    def test_the_tower_runs_on_the_pictures_then_on_the_tails_video_grid(self, rig, seen):
        self._extend(rig)

        pixel_shapes = [shape for shape, _ in rig.vision_calls]
        assert [grid for _, grid in rig.vision_calls] == [[[1, 2, 6]], [[1, 2, 2]]]
        assert pixel_shapes[0][1] != 3 * 2 * 16 * 16 and pixel_shapes[1] == (self.VIDEO_TOKENS * 4, 3 * 2 * 16 * 16)

    def test_the_presentation_is_the_pictures_the_video_label_its_blocks_timestamp_and_the_prompt(self, rig, seen):
        self._extend(rig)

        assert self._text(rig) == "<Picture 1>: ###<Video 1>: <0.2 seconds>%a fox"

    def test_sound_adds_the_audio_label_before_the_video(self, rig, seen):
        self._extend(rig, tail_audio=np.zeros((2, 37 * 800), dtype=np.float32))

        assert self._text(rig) == "<Picture 1>: ###<Audio 1>: <Video 1>: <0.2 seconds>%a fox"

    def test_a_track_counts_as_sound_as_it_does_on_cuda(self, rig, seen):
        self._extend(rig, track_audio=np.zeros((2, WINDOW_AUDIO_LATENTS * 800), dtype=np.float32))

        assert "<Audio 1>: " in self._text(rig)

    def test_the_towers_rows_and_deepstack_features_go_into_the_picture_and_the_video_pads_in_sequence_order(self, rig, seen):
        self._extend(rig)

        embeds, mask, deepstack = rig.hidden_inputs
        pads = np.isin(rig.hidden_ids, [IMAGE_TOKEN, VIDEO_TOKEN])
        assert mask[0].tolist() == pads.tolist() and int(pads.sum()) == self.PICTURE_TOKENS + self.VIDEO_TOKENS
        assert embeds[0, rig.hidden_ids == IMAGE_TOKEN, 0].tolist() == [5] * self.PICTURE_TOKENS
        assert embeds[0, rig.hidden_ids == VIDEO_TOKEN, 0].tolist() == [50] * self.VIDEO_TOKENS
        assert [item[:, 0].tolist() for item in deepstack] == [[6] * self.PICTURE_TOKENS + [60] * self.VIDEO_TOKENS, [7] * self.PICTURE_TOKENS + [70] * self.VIDEO_TOKENS]

    def test_the_rope_index_gets_the_picture_grids_and_the_video_grid(self, rig, seen):
        self._extend(rig)

        (call,) = rig.rope_calls
        assert call["image_grid_thw"].tolist() == [[1, 2, 6]] and call["video_grid_thw"].tolist() == [[1, 2, 2]]

    def test_every_reference_is_a_picture_and_the_tail_is_a_single_video(self, rig, seen):
        self._extend(rig, references=(self.WIDE, self.WIDE))

        assert self._text(rig).startswith("<Picture 1>: ###<Picture 2>: ###<Video 1>: ")
        assert self._text(rig).count("<Video") == 1

    def test_data_pins_the_latents_and_the_frames_are_still_shown(self, rig, seen):
        latents = np.zeros((LATENT_CHANNELS, 7, SIZE // 8, SIZE // 8), dtype=np.float16)
        self._extend(rig, tail_latents=latents, seed=7)

        assert not hasattr(rig, "encoded_pixels"), "the frames are not encoded when the latents are given"
        assert rig.rng == [("seed", 42), ("draw",), ("seed", 7), ("draw",), ("draw",), ("draw",), ("draw",)]  # the reference's encode, then the request's draws
        assert "<Video 1>: " in self._text(rig) and len(rig.vision_calls) == 2

    def test_references_without_an_extend_are_presented_as_before(self, rig, seen):
        _generate(rig, anchors=(), images=0, references=(self.WIDE,))

        assert len(rig.vision_calls) == 1 and rig.rope_calls[0]["video_grid_thw"] is None
        assert not np.isin(rig.hidden_ids, [VIDEO_TOKEN]).any()
        assert [image.size for image in rig.request_images] == [self.WIDE]

    def test_an_extend_without_references_shows_the_encoder_the_prompt_alone(self, rig, seen):
        self._extend(rig, references=())

        assert rig.text_only_prompt == "a fox" and rig.vision_calls == [] and rig.rope_calls == []
