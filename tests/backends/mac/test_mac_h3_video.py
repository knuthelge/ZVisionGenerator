"""Tests for the macOS MiniMax H3 backend, against a fake ``minimax_h3_mlx`` and a fake ``mlx``: no Apple hardware, no models."""

from __future__ import annotations

import ast
import dataclasses
import gc
import json
import re
import sys
import types
import wave
import weakref
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from PIL import Image

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")
from safetensors import safe_open  # noqa: E402
from safetensors.torch import load_file, save_file  # noqa: E402

from tests._factories import make_extend_source, stub_mp4  # noqa: E402
from tests._images import is_bluish, is_reddish, write_cutout, write_sideways_photo  # noqa: E402
from tests._paths import REPO_ROOT  # noqa: E402

from zvisiongenerator.backends.mac import h3_video  # noqa: E402
from zvisiongenerator.backends.mac.h3_staged import StagedClip  # noqa: E402
from zvisiongenerator.utils.extend_data import read_extend_data  # noqa: E402
from zvisiongenerator.utils.h3_tail import H3Tail, unpack_h3_tail  # noqa: E402
from zvisiongenerator.backends.mac.h3_video import (  # noqa: E402
    H3_MLX_COMMIT,
    H3MlxVideoBackend,
    combine_loras,
    ensure_text_encoder_copy,
    resolve_mlx_files,
)
from zvisiongenerator.core.video_backend import VideoBackend  # noqa: E402
from zvisiongenerator.core.video_types import AudioTrack, ExtendSegment  # noqa: E402
from zvisiongenerator.utils import h3_tail, hf_snapshot  # noqa: E402
from zvisiongenerator.downloads.target import HubFiles  # noqa: E402
from zvisiongenerator.utils.h3_preset import H3MlxFiles, H3MlxPreset, H3Schedule, reference_preset  # noqa: E402
from zvisiongenerator.utils.h3_ref2va import task_tag  # noqa: E402

HIDDEN = 8
FF = 6
# projection -> (output rows, input columns)
TARGET_SHAPES = {
    "attn.to_q": (HIDDEN, HIDDEN),
    "attn.to_k": (HIDDEN, HIDDEN),
    "attn.to_v": (HIDDEN, HIDDEN),
    "attn.to_out.0": (HIDDEN, HIDDEN),
    "ff.net.0.proj": (2 * FF, HIDDEN),
    "ff.net.2": (HIDDEN, FF),
}
TURBO_RANK = 4
PRESET = H3MlxPreset(
    transformer=HubFiles("int8/repo", "rev-int8", ("config.json",)),
    components=HubFiles("main/repo", "rev-main", ("FL2VA/model_index.json",)),
    text_encoder_bits=4,
    text_encoder_group_size=64,
    text_encoder_layers=50,
    schedules={4: H3Schedule(4, 6.0, 3.0), 8: H3Schedule(8, 6.0, 3.0)},
    reference_transformer=HubFiles("ref/repo", "rev-ref", ("transformer.safetensors",)),
    reference_lora=HubFiles("ref-lora/repo", "rev-ref-lora", ("turbo.safetensors",)),
    reference_lora_scale=1.0,
    reference_schedules={4: H3Schedule(4, 12.0, 3.0), 8: H3Schedule(8, 12.0, 3.0)},
)
TURBO_SCALE = 0.0625
LORA = HubFiles("lora/repo", "rev-lora", ("turbo.safetensors",))
MODEL_REF = "MiniMaxAI/MiniMax-H3@rev-main"


# ---- Helpers ---------------------------------------------------------------------------------------------------------


def _bf16_exact(tensor: torch.Tensor) -> torch.Tensor:
    """Return *tensor* rounded to bf16, so scaled sums of products in fp32 stay exact."""
    return tensor.to(torch.bfloat16)


def _write_turbo(path: Path, *, rank: int = TURBO_RANK, blocks: int = 2, refiners: int = 1, seed: int = 0, metadata: dict[str, str] | None = None) -> Path:
    """Write a turbo-style adapter: PEFT diffusers keys for every projection of every block and refiner block."""
    generator = torch.Generator().manual_seed(seed)
    tensors = {}
    for family, count in (("transformer_blocks", blocks), ("token_refiner.refiner_blocks", refiners)):
        for index in range(count):
            for target, (rows, columns) in TARGET_SHAPES.items():
                prefix = f"base_model.model.{family}.{index}.{target}"
                tensors[f"{prefix}.lora_A.default.weight"] = _bf16_exact(torch.randn(rank, columns, generator=generator))
                tensors[f"{prefix}.lora_B.default.weight"] = _bf16_exact(torch.randn(rows, rank, generator=generator))
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(path), metadata=metadata or {"alpha": "8"})
    return path


def _write_kohya(path: Path, modules: dict[str, tuple[int, int]], rank: int, alpha: float, seed: int = 1) -> Path:
    """Write a musubi/kohya file (original module names, flattened; a per-module ``.alpha`` tensor) covering only *modules*."""
    generator = torch.Generator().manual_seed(seed)
    tensors = {}
    for module, (rows, columns) in modules.items():
        base = "lora_unet_" + module.replace(".", "_")
        tensors[f"{base}.lora_down.weight"] = torch.randn(rank, columns, generator=generator)
        tensors[f"{base}.lora_up.weight"] = torch.randn(rows, rank, generator=generator)
        tensors[f"{base}.alpha"] = torch.tensor(float(alpha))
    save_file(tensors, str(path))
    return path


def _write_peft(path: Path, modules: dict[str, tuple[int, int]], rank: int, metadata: dict[str, str], seed: int = 2) -> Path:
    """Write an ai-toolkit style file whose factors are bf16-exact."""
    generator = torch.Generator().manual_seed(seed)
    tensors = {}
    for module, (rows, columns) in modules.items():
        tensors[f"diffusion_model.{module}.lora_A.weight"] = _bf16_exact(torch.randn(rank, columns, generator=generator)).float()
        tensors[f"diffusion_model.{module}.lora_B.weight"] = _bf16_exact(torch.randn(rows, rank, generator=generator)).float()
    save_file(tensors, str(path), metadata=metadata)
    return path


def _delta(tensors: dict[str, torch.Tensor], module: str) -> torch.Tensor:
    return tensors[f"{module}.lora_B.default.weight"].float() @ tensors[f"{module}.lora_A.default.weight"].float()


def _raw_delta(tensors: dict[str, torch.Tensor], module: str, scale: float) -> torch.Tensor:
    """Return ``scale * B @ A`` of the turbo file's factors (keys carry the file's ``base_model.model.`` prefix)."""
    return scale * (tensors[f"base_model.model.{module}.lora_B.default.weight"].float() @ tensors[f"base_model.model.{module}.lora_A.default.weight"].float())


def _provider_key_pattern() -> re.Pattern[str]:
    """Return the key regex of the vendored ``TurboLoRAProvider``, read from its source without importing mlx."""
    tree = ast.parse((REPO_ROOT / "packages" / "minimax_h3_mlx" / "turbo_lora.py").read_text(encoding="utf-8"))
    node = next(n for n in tree.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "_KEY" for t in n.targets))
    return re.compile(ast.literal_eval(node.value.args[0]))


# ---- Fake minimax_h3_mlx and mlx -------------------------------------------------------------------------------------


def _grid(count: int) -> int:
    """Round *count* up to the 17 * n + 5 grid, as the fork does."""
    return max(0, -(-(count - 5) // 17)) * 17 + 5


def _clip(env: SimpleNamespace, frames: int, height: int, width: int) -> tuple[np.ndarray, np.ndarray]:
    """Return a fake clip: frame *k* is filled with ``k % 256`` and the audio is a ramp of ``k / 100000``."""
    video = np.stack([np.full((height, width, 3), index % 256, dtype=np.uint8) for index in range(frames)])
    samples = round(frames / 24 * env.sample_rate)
    audio = np.tile((np.arange(samples, dtype=np.float32) / 100000)[None], (2, 1))
    return video, audio


def _latent_frames(frames: int) -> int:
    return (frames - 5) // 17 * 5 + 2


def _latents(frames: int, height: int, width: int) -> np.ndarray:
    """Return the normalised latents ``(24, latent frames, height / 16, width / 16)`` a fake clip of *frames* frames was made of."""
    shape = (24, _latent_frames(frames), height // 16, width // 16)
    return (np.arange(np.prod(shape), dtype=np.float32).reshape(shape) % 997 / 100).astype(np.float16).astype(np.float32)


def _tail_of(frames: int, height: int, width: int) -> np.ndarray:
    """Return what the clip's file must store: the last 7 latent frames as float16 ``(24, 7, h, w)``."""
    return _latents(frames, height, width)[:, -7:].astype(np.float16)


def _packed(latents: np.ndarray) -> np.ndarray:
    """Return *latents* ``(24, F, h, w)`` as the packed rows ``(F * h/2 * w/2, 96)`` of the patch ``(1, 2, 2)``, frame-major then row-major."""
    channels, frames, height, width = latents.shape
    return latents.reshape(channels, frames, 1, height // 2, 2, width // 2, 2).transpose(1, 3, 5, 0, 2, 4, 6).reshape(-1, channels * 4)


class _FakePipeline:
    """Stands in for the fork's low-memory ``MiniMaxH3Pipeline``: records its call and decodes through ``self._decode_video``, as the fork does."""

    _video_config = SimpleNamespace(latent_channels=24)
    _dit_config = SimpleNamespace(patch_size=(1, 2, 2))

    def __init__(self, env: SimpleNamespace) -> None:
        self.env = env
        self.video_vae = object()  # the low-memory pipeline loads it just before the decode

    def _decode_video(self, rows: Any, num_latent_frames: int, latent_height: int, latent_width: int) -> np.ndarray:
        raise AssertionError("the fork's whole-clip decode holds every chunk and three float32 copies of the clip; the backend decodes chunk by chunk instead")

    def __call__(self, prompt: str, **kwargs: Any) -> SimpleNamespace:
        env = self.env
        env.calls.append({"prompt": prompt, **kwargs})
        if env.fail_in_call:
            raise RuntimeError("out of memory")
        env.frames = _grid(round(kwargs["duration_seconds"] * 24))
        height, width = kwargs["height"], kwargs["width"]
        video = self._decode_video(_packed(_latents(env.frames, height, width)), _latent_frames(env.frames), height // 16, width // 16)
        audio = _clip(env, env.frames, height, width)[1]
        return SimpleNamespace(video=video, audio=audio, sample_rate=env.sample_rate)


@pytest.fixture
def env(tmp_path, monkeypatch):
    """Fake ``minimax_h3_mlx`` (pipeline and converter) and ``mlx.core`` in ``sys.modules``, plus the files a load resolves."""
    state = SimpleNamespace(
        calls=[],
        pipes=[],
        decoded=[],
        decode_inputs=[],
        staged=[],
        loads=[],
        converts=[],
        limits=[],
        released=0,
        sample_rate=32000,
        fail_in_call=False,
        tmp=tmp_path,
    )

    class Pipeline:
        @classmethod
        def from_pretrained(cls, **kwargs: Any) -> _FakePipeline:
            state.loads.append(kwargs)
            state.pipes.append(_FakePipeline(state))
            return state.pipes[-1]

    def convert(source: Path, output: Path, *, bits: int, group_size: int, num_layers: int) -> dict:
        state.converts.append((source, output, bits, group_size, num_layers))
        shard = "model-00001-of-00014.safetensors"
        save_file({"model.language_model.layers.0.w": torch.ones(2, 2)}, str(output / shard))
        (output / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": 16}, "weight_map": {"model.language_model.layers.0.w": shard}}), encoding="utf-8")
        (output / "quant_config.json").write_text("{}", encoding="utf-8")
        (output / "config.json").write_text("{}", encoding="utf-8")
        return {}

    mx = types.ModuleType("mlx.core")
    mx.set_cache_limit = lambda value: state.limits.append(("cache", value)) or 111
    mx.set_memory_limit = lambda value: state.limits.append(("memory", value)) or 222
    mlx = types.ModuleType("mlx")
    mlx.core = mx
    package = types.ModuleType("minimax_h3_mlx")
    package.__path__ = []
    pipeline_module = types.ModuleType("minimax_h3_mlx.pipeline")
    pipeline_module.MiniMaxH3Pipeline = Pipeline
    quantize_module = types.ModuleType("minimax_h3_mlx.quantize_text_encoder")
    quantize_module.convert = convert
    for name, module in (("mlx", mlx), ("mlx.core", mx), ("minimax_h3_mlx", package), ("minimax_h3_mlx.pipeline", pipeline_module), ("minimax_h3_mlx.quantize_text_encoder", quantize_module)):
        monkeypatch.setitem(sys.modules, name, module)

    def generate_conditioned(**kwargs: Any) -> StagedClip:
        state.staged.append(kwargs)
        if state.fail_in_call:
            raise RuntimeError("out of memory")
        total = kwargs["schedule"].forwards
        for done in range(1, total + 1):
            kwargs["step_callback"](done, total)
        frames = _grid(kwargs["frames"])
        video, audio = _clip(state, frames, kwargs["height"], kwargs["width"])
        return StagedClip(video, audio, state.sample_rate, _tail_of(frames, kwargs["height"], kwargs["width"]))

    def decode_video_rows(vae: Any, video_config: Any, patch_size: Any, rows: Any, num_latent_frames: int, latent_height: int, latent_width: int, *, release: Any) -> np.ndarray:
        state.released_by_decode = release
        state.decoded.append((np.array(rows), num_latent_frames, latent_height, latent_width))
        state.decode_inputs.append((vae, video_config, patch_size))
        return _clip(state, _grid(state.frames), latent_height * 16, latent_width * 16)[0]

    monkeypatch.setattr(h3_video, "generate_conditioned", generate_conditioned)
    monkeypatch.setattr(h3_video, "decode_video_rows", decode_video_rows)
    state.files = _make_files(tmp_path)
    monkeypatch.setattr(h3_video, "resolve_mlx_files", lambda *_a, **_k: state.files)
    monkeypatch.setattr(h3_video, "release_memory", lambda: setattr(state, "released", state.released + 1))
    return state


def _make_files(root: Path) -> H3MlxFiles:
    """Build a tiny text-encoder release (language shard 1, vision shard 14), a turbo LoRA and an empty transformer folder."""
    fl2va = root / "release" / "FL2VA"
    encoder = fl2va / "text_encoder"
    encoder.mkdir(parents=True)
    (fl2va / "model_index.json").write_text("{}", encoding="utf-8")
    (encoder / "config.json").write_text("{}", encoding="utf-8")
    save_file({"model.language_model.layers.0.w": torch.ones(2, 2)}, str(encoder / "model-00001-of-00014.safetensors"))
    save_file(
        {"model.visual.blocks.0.w": torch.arange(6, dtype=torch.bfloat16).reshape(2, 3), "model.visual.merger.b": torch.ones(3, dtype=torch.bfloat16)},
        str(encoder / "model-00014-of-00014.safetensors"),
    )
    weight_map = {
        "model.language_model.layers.0.w": "model-00001-of-00014.safetensors",
        "model.visual.blocks.0.w": "model-00014-of-00014.safetensors",
        "model.visual.merger.b": "model-00014-of-00014.safetensors",
    }
    (encoder / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": 100}, "weight_map": weight_map}), encoding="utf-8")
    transformer = root / "int8"
    transformer.mkdir()
    return H3MlxFiles(fl2va_dir=fl2va, transformer_dir=transformer, text_encoder_source=encoder, lora_file=_write_turbo(root / "lora" / "turbo.safetensors"))


def _load(env: SimpleNamespace, mode: str = "t2v", **extra: Any) -> Any:
    model, _ = H3MlxVideoBackend().load_model(MODEL_REF, **{"mode": mode, "preset": PRESET, "lora": LORA, "lora_scale": TURBO_SCALE, "models_dir": env.tmp / "models", **extra})
    return model


def _image(path: Path, size: tuple[int, int], color: tuple[int, int, int] = (200, 30, 30)) -> str:
    Image.new("RGB", size, color).save(path)
    return str(path)


_STUB_MP4 = stub_mp4()


def _stored(path: Path, *, width: int, height: int, frame_count: int) -> H3Tail | None:
    """Return the extend data a clip's file holds, as the next Extend would read it for a clip of this size and length."""
    data = read_extend_data(path)
    return None if data is None else unpack_h3_tail(data, width=width, height=height, frame_count=frame_count)


@pytest.fixture
def written(monkeypatch):
    """Replace the ffmpeg writers: the encoded frames and the WAV settings are recorded, and the output file is a stub MP4 (an ``ftyp`` box)."""
    record = SimpleNamespace(frames=None, wav=None, commands=[], muxed=[])

    def write_frames(frames, command):
        record.frames = np.array(list(frames))
        record.commands.append(command)
        Path(command[-1]).write_bytes(_STUB_MP4)

    def mux(video, wav, output):
        record.muxed.append((Path(video), Path(wav), Path(output)))
        with wave.open(str(wav)) as reader:
            record.wav = (reader.getnchannels(), reader.getframerate(), reader.getnframes())
        Path(output).write_bytes(_STUB_MP4)

    monkeypatch.setattr(h3_video, "write_segment_frames", write_frames)
    monkeypatch.setattr(h3_video, "mux_audio", mux)
    return record


# ---- Constants, protocol ---------------------------------------------------------------------------------------------


def test_backend_satisfies_the_video_protocol() -> None:
    backend = H3MlxVideoBackend()
    assert backend.name == "h3"
    assert isinstance(backend, VideoBackend)
    assert callable(backend.extend_video)


def test_mlx_the_fork_and_torch_are_imported_lazily() -> None:
    tree = ast.parse(Path(h3_video.__file__).read_text(encoding="utf-8"))
    modules = [node.module or "" for node in tree.body if isinstance(node, ast.ImportFrom)] + [alias.name for node in tree.body if isinstance(node, ast.Import) for alias in node.names]
    assert not [name for name in modules if name.split(".")[0] in {"mlx", "minimax_h3_mlx", "torch", "safetensors", "diffusers", "scipy", "PIL", "numpy"}]


# ---- resolve_mlx_files -----------------------------------------------------------------------------------------------


class TestResolveFiles:
    def test_a_hub_reference_downloads_the_three_targets_into_their_snapshots(self, tmp_path, monkeypatch):
        monkeypatch.setattr(hf_snapshot, "cached_snapshot_dirs", lambda *_a: [])
        calls = []

        def download(**kwargs):
            calls.append(kwargs)
            return str(tmp_path / kwargs["repo_id"].replace("/", "_"))

        (tmp_path / "lora_repo").mkdir()
        (tmp_path / "lora_repo" / "turbo.safetensors").write_bytes(b"x")

        files = resolve_mlx_files(MODEL_REF, PRESET, lora=LORA, snapshot_download=download)

        assert {call["repo_id"] for call in calls} == {"main/repo", "int8/repo", "lora/repo"}
        assert next(call for call in calls if call["repo_id"] == "main/repo") == {"repo_id": "main/repo", "revision": "rev-main", "allow_patterns": ["FL2VA/model_index.json"]}
        assert files.fl2va_dir == tmp_path / "main_repo" / "FL2VA"
        assert files.text_encoder_source == files.fl2va_dir / "text_encoder"
        assert files.transformer_dir == tmp_path / "int8_repo"
        assert files.lora_file == tmp_path / "lora_repo" / "turbo.safetensors"

    def test_a_cached_snapshot_with_every_file_is_not_downloaded_again(self, tmp_path, monkeypatch):
        snapshots = {"main/repo": tmp_path / "m", "int8/repo": tmp_path / "t", "lora/repo": tmp_path / "l"}
        for snapshot, name in ((snapshots["main/repo"], "FL2VA/model_index.json"), (snapshots["int8/repo"], "config.json"), (snapshots["lora/repo"], "turbo.safetensors")):
            (snapshot / name).parent.mkdir(parents=True, exist_ok=True)
            (snapshot / name).write_bytes(b"x")
        monkeypatch.setattr(hf_snapshot, "cached_snapshot_dirs", lambda repo_id, _revision: [snapshots[repo_id]])

        def no_download(**_kwargs):
            raise AssertionError("downloaded")

        files = resolve_mlx_files(MODEL_REF, PRESET, lora=LORA, snapshot_download=no_download)
        assert files.transformer_dir == snapshots["int8/repo"]

    def test_a_local_folder_supplies_the_release_and_the_others_still_resolve(self, tmp_path, monkeypatch):
        monkeypatch.setattr(hf_snapshot, "cached_snapshot_dirs", lambda *_a: [])
        (tmp_path / "h3" / "FL2VA").mkdir(parents=True)
        (tmp_path / "h3" / "FL2VA" / "model_index.json").write_text("{}", encoding="utf-8")
        (tmp_path / "lora").mkdir()
        (tmp_path / "lora" / "turbo.safetensors").write_bytes(b"x")
        downloads = []

        def download(**kwargs):
            downloads.append(kwargs["repo_id"])
            return str(tmp_path / ("lora" if kwargs["repo_id"] == "lora/repo" else "int8"))

        files = resolve_mlx_files(str(tmp_path / "h3"), PRESET, lora=LORA, snapshot_download=download)
        assert files.fl2va_dir == tmp_path / "h3" / "FL2VA"
        assert "main/repo" not in downloads

    @staticmethod
    def _local_h3(tmp_path: Path) -> Path:
        folder = tmp_path / "h3"
        (folder / "FL2VA").mkdir(parents=True)
        (folder / "FL2VA" / "model_index.json").write_text("{}", encoding="utf-8")
        (tmp_path / "lora").mkdir(exist_ok=True)
        (tmp_path / "lora" / "turbo.safetensors").write_bytes(b"x")
        return folder

    @staticmethod
    def _int8(folder: Path, *, shards: tuple[str, ...] = ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors")) -> Path:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "config.json").write_text("{}", encoding="utf-8")
        (folder / "quant_config.json").write_text('{"bits": 8, "group_size": 32}', encoding="utf-8")
        (folder / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {f"w{n}": name for n, name in enumerate(shards)}}), encoding="utf-8")
        for name in shards:
            (folder / name).write_bytes(b"x")
        return folder

    def _resolve(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, folder: Path) -> tuple[H3MlxFiles, list[str]]:
        monkeypatch.setattr(hf_snapshot, "cached_snapshot_dirs", lambda *_a: [])
        downloads: list[str] = []

        def download(**kwargs):
            downloads.append(kwargs["repo_id"])
            return str(tmp_path / ("lora" if kwargs["repo_id"] == "lora/repo" else "int8"))

        return resolve_mlx_files(str(folder), PRESET, lora=LORA, snapshot_download=download), downloads

    @pytest.mark.parametrize("where", ["FL2VA/transformer", "transformer"])
    def test_a_local_int8_transformer_is_used_and_not_downloaded(self, tmp_path, monkeypatch, where):
        folder = self._local_h3(tmp_path)
        transformer = self._int8(folder / where)

        files, downloads = self._resolve(tmp_path, monkeypatch, folder)

        assert files.transformer_dir == transformer
        assert downloads == ["lora/repo"]

    @pytest.mark.parametrize("where", ["FL2VA/transformer", "transformer"])
    def test_a_local_transformer_in_another_layout_is_refused_not_replaced_by_the_stock_one(self, tmp_path, monkeypatch, where):
        folder = self._local_h3(tmp_path)
        (folder / where).mkdir(parents=True)
        (folder / where / "config.json").write_text("{}", encoding="utf-8")
        (folder / where / "diffusion_pytorch_model-00001-of-00014.safetensors").write_bytes(b"x")

        with pytest.raises(ValueError):
            self._resolve(tmp_path, monkeypatch, folder)

    def test_a_bf16_transformer_beside_an_int8_one_does_not_hide_the_int8_one(self, tmp_path, monkeypatch):
        folder = self._local_h3(tmp_path)
        (folder / "FL2VA" / "transformer").mkdir()
        (folder / "FL2VA" / "transformer" / "model-00001-of-00013.safetensors").write_bytes(b"x")
        transformer = self._int8(folder / "transformer")

        files, _downloads = self._resolve(tmp_path, monkeypatch, folder)

        assert files.transformer_dir == transformer

    def test_a_local_int8_transformer_missing_a_shard_is_refused(self, tmp_path, monkeypatch):
        folder = self._local_h3(tmp_path)
        transformer = self._int8(folder / "FL2VA" / "transformer")
        (transformer / "model-00002-of-00002.safetensors").unlink()

        with pytest.raises(FileNotFoundError, match="model-00002-of-00002"):
            self._resolve(tmp_path, monkeypatch, folder)

    def test_a_local_folder_without_a_transformer_takes_the_presets_int8_one(self, tmp_path, monkeypatch):
        folder = self._local_h3(tmp_path)
        (folder / "transformer").mkdir()  # an empty folder is no transformer

        files, downloads = self._resolve(tmp_path, monkeypatch, folder)

        assert files.transformer_dir == tmp_path / "int8"
        assert sorted(downloads) == ["int8/repo", "lora/repo"]

    def test_the_download_plan_agrees_with_the_loader_for_a_local_folder(self, tmp_path, monkeypatch):
        from zvisiongenerator.backends.mac.download_plan import h3_mlx_download_plan

        monkeypatch.setattr(hf_snapshot, "cached_snapshot_dirs", lambda *_a: [])
        bare = self._local_h3(tmp_path)
        with_int8 = self._local_h3(tmp_path / "a")
        self._int8(with_int8 / "FL2VA" / "transformer")
        with_bf16 = self._local_h3(tmp_path / "b")
        (with_bf16 / "transformer").mkdir()
        (with_bf16 / "transformer" / "model-00001-of-00014.safetensors").write_bytes(b"x")

        for folder, loader_downloads in ((bare, {"int8/repo", "lora/repo"}), (with_int8, {"lora/repo"})):
            _files, downloads = self._resolve(tmp_path, monkeypatch, folder)
            assert {target.repo_id for target in h3_mlx_download_plan(str(folder), PRESET, LORA)} == set(downloads) == loader_downloads
        # The loader refuses a bf16 transformer, so the plan offers no stock transformer for it.
        assert {target.repo_id for target in h3_mlx_download_plan(str(with_bf16), PRESET, LORA)} == {"lora/repo"}
        with pytest.raises(ValueError, match="INT8 layout"):
            self._resolve(tmp_path, monkeypatch, with_bf16)

    def test_a_local_folder_without_the_release_is_refused(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="FL2VA/model_index.json"):
            resolve_mlx_files(str(tmp_path), PRESET, lora=LORA, snapshot_download=lambda **_k: str(tmp_path))

    def test_the_lora_must_be_one_file(self):
        with pytest.raises(ValueError, match="one file"):
            resolve_mlx_files(MODEL_REF, PRESET, lora=HubFiles("a/b", "r", ("x", "y")), snapshot_download=lambda **_k: "/nowhere")


# ---- The text-encoder copy -------------------------------------------------------------------------------------------


class TestTextEncoderCopy:
    def test_converts_once_and_adds_the_vision_tensors_and_the_index(self, env):
        models = env.tmp / "models"
        copy = ensure_text_encoder_copy(models, "h3", env.files, PRESET)

        assert copy == models / "h3@mlx-te4"
        assert len(env.converts) == 1
        assert env.converts[0][2:] == (4, 64, 50)
        vision = load_file(str(copy / "model-visual.safetensors"))
        assert set(vision) == {"model.visual.blocks.0.w", "model.visual.merger.b"}
        assert all(tensor.dtype == torch.bfloat16 for tensor in vision.values())
        index = json.loads((copy / "model.safetensors.index.json").read_text(encoding="utf-8"))
        assert index["weight_map"]["model.visual.blocks.0.w"] == "model-visual.safetensors"
        assert index["weight_map"]["model.language_model.layers.0.w"] == "model-00001-of-00014.safetensors"
        assert index["metadata"]["total_size"] == 16 + sum(tensor.nbytes for tensor in vision.values())

    def test_the_manifest_is_json_native_and_names_the_fork(self, env):
        copy = ensure_text_encoder_copy(env.tmp / "models", "h3", env.files, PRESET)
        text = (copy / "ziv-quant.json").read_text(encoding="utf-8")
        manifest = json.loads(text)
        assert manifest["fork"] == H3_MLX_COMMIT
        assert manifest["bits"] == 4
        assert manifest["family"] == "h3"
        assert all(isinstance(entry, dict) and set(entry) == {"name", "bytes", "mtime_ns", "inode"} for entry in manifest["sources"])
        assert json.dumps(manifest, indent=2) + "\n" == text

    def test_a_second_call_writes_nothing(self, env):
        first = ensure_text_encoder_copy(env.tmp / "models", "h3", env.files, PRESET)
        marker = first / "marker"
        marker.write_text("kept", encoding="utf-8")
        assert ensure_text_encoder_copy(env.tmp / "models", "h3", env.files, PRESET) == first
        assert marker.exists()
        assert len(env.converts) == 1

    def test_a_changed_source_rebuilds_the_copy(self, env):
        ensure_text_encoder_copy(env.tmp / "models", "h3", env.files, PRESET)
        shard = env.files.text_encoder_source / "model-00001-of-00014.safetensors"
        save_file({"model.language_model.layers.0.w": torch.ones(4, 4)}, str(shard))
        ensure_text_encoder_copy(env.tmp / "models", "h3", env.files, PRESET)
        assert len(env.converts) == 2

    def test_a_release_without_vision_tensors_leaves_no_copy(self, env):
        index = env.files.text_encoder_source / "model.safetensors.index.json"
        index.write_text(json.dumps({"weight_map": {"model.language_model.layers.0.w": "model-00001-of-00014.safetensors"}}), encoding="utf-8")
        with pytest.raises(ValueError, match="model.visual"):
            ensure_text_encoder_copy(env.tmp / "models", "h3", env.files, PRESET)
        assert not (env.tmp / "models" / "h3@mlx-te4").exists()

    def test_a_missing_index_is_reported(self, env):
        (env.files.text_encoder_source / "model.safetensors.index.json").unlink()
        with pytest.raises(FileNotFoundError, match="index"):
            ensure_text_encoder_copy(env.tmp / "models", "h3", env.files, PRESET)


# ---- load_model -------------------------------------------------------------------------------------------------------


class TestLoadModel:
    def test_returns_the_h3_model_info(self, env):
        _, info = H3MlxVideoBackend().load_model(MODEL_REF, preset=PRESET, lora=LORA, lora_scale=TURBO_SCALE, models_dir=env.tmp / "models")
        assert (info.family, info.backend, info.supports_i2v, info.default_fps, info.frame_alignment, info.resolution_alignment) == ("h3", "h3", True, 24, 17, 32)

    def test_also_extend_is_a_load_key_and_off_by_default(self, env):
        assert _load(env, mode="t2v", also_extend=True).also_extend is True
        assert _load(env, mode="t2v").also_extend is False

    def test_the_handle_is_still_built_positionally_with_the_flag_last(self):
        fields = [field.name for field in dataclasses.fields(h3_video._H3MlxModel)]
        assert fields[-1] == "also_extend"
        assert dataclasses.fields(h3_video._H3MlxModel)[-1].default is False

    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            ({"quantize": 4}, "quantize"),
            ({"upscale": True}, "upscale"),
            ({"mode": "fl2va"}, "mode"),
            ({"preset": None}, "preset"),
            ({"lora_scale": None}, "lora_scale"),
        ],
    )
    def test_refuses_what_it_cannot_do(self, env, kwargs, message):
        options = {"preset": PRESET, "lora": LORA, "lora_scale": TURBO_SCALE, "models_dir": env.tmp / "models", **kwargs}
        with pytest.raises(ValueError, match=message):
            H3MlxVideoBackend().load_model(MODEL_REF, **options)


class TestDirectTurbo:
    def test_the_turbo_file_goes_through_with_alpha_sixteenth_of_its_rank_times_one(self, env, written, tmp_path):
        model = _load(env)
        H3MlxVideoBackend().text_to_video(model, "a fox", 64, 32, 22, 7, 8, str(tmp_path / "out.mp4"))

        kwargs = env.loads[0]
        assert kwargs["turbo_lora_path"] == env.files.lora_file
        assert kwargs["turbo_lora_alpha"] == 0.0625 * TURBO_RANK
        assert kwargs["turbo_lora_scale"] == 1.0
        # What the fork's provider computes: scale * alpha / rank.
        assert kwargs["turbo_lora_scale"] * kwargs["turbo_lora_alpha"] / TURBO_RANK == 0.0625

    def test_the_files_own_alpha_is_not_used(self, env, written, tmp_path):
        _write_turbo(env.files.lora_file, rank=8, metadata={"alpha": "8"})
        H3MlxVideoBackend().text_to_video(_load(env), "a fox", 64, 32, 22, 7, 8, str(tmp_path / "out.mp4"))
        assert env.loads[0]["turbo_lora_alpha"] == 0.0625 * 8

    def test_the_scale_can_be_given(self, env, written, tmp_path):
        H3MlxVideoBackend().text_to_video(_load(env, lora_scale=0.125), "a fox", 64, 32, 22, 7, 8, str(tmp_path / "out.mp4"))
        assert env.loads[0]["turbo_lora_alpha"] == 0.125 * TURBO_RANK


class TestConvertedFolder:
    @staticmethod
    def _converted(tmp_path: Path, storage: str = "mlx-int8") -> str:
        from zvisiongenerator.utils.h3_converted import write_converted_h3

        folder = tmp_path / "myh3"
        folder.mkdir()
        write_converted_h3(folder, {"storage": storage, "turbo": "merged"})
        return str(folder)

    def test_gets_no_turbo_lora_and_shares_stocks_text_encoder_copy(self, env, written, tmp_path, monkeypatch):
        stock = _make_files(tmp_path / "stock")
        monkeypatch.setattr(h3_video, "snapshot_with", lambda files, download: stock.fl2va_dir.parent)
        model, _ = H3MlxVideoBackend().load_model(self._converted(tmp_path), preset=PRESET, lora=LORA, lora_scale=TURBO_SCALE, models_dir=env.tmp / "models", model_name="myh3")
        H3MlxVideoBackend().text_to_video(model, "a fox", 64, 32, 22, 7, 8, str(tmp_path / "out.mp4"))

        assert env.loads[0]["turbo_lora_path"] is None
        assert model.text_encoder_dir.name == "h3@mlx-te4"
        assert model.files.text_encoder_source == stock.text_encoder_source  # stock's files, so stock's copy stays current

    def test_the_staged_image_path_passes_no_adapter(self, env, written, tmp_path, monkeypatch):
        stock = _make_files(tmp_path / "stock")
        monkeypatch.setattr(h3_video, "snapshot_with", lambda files, download: stock.fl2va_dir.parent)
        model, _ = H3MlxVideoBackend().load_model(self._converted(tmp_path), mode="i2v", preset=PRESET, lora=LORA, lora_scale=TURBO_SCALE, models_dir=env.tmp / "models")
        H3MlxVideoBackend().image_to_video(model, _image(tmp_path / "a.png", (64, 32)), "a fox", 64, 32, 22, 7, 8, str(tmp_path / "out.mp4"))

        call = env.staged[0]
        assert (call["turbo_lora_path"], call["turbo_lora_alpha"], call["turbo_lora_scale"]) == (None, None, 1.0)
        assert call["text_encoder_dir"].name == "h3@mlx-te4"

    def test_a_folder_converted_on_windows_or_linux_is_refused(self, env, tmp_path):
        with pytest.raises(RuntimeError):
            H3MlxVideoBackend().load_model(self._converted(tmp_path, "nf4-folded"), preset=PRESET, lora=LORA, lora_scale=TURBO_SCALE, models_dir=env.tmp / "models")


class TestTextToVideo:
    def test_verbose_defaults_to_the_cli_setting_and_can_be_turned_off(self, env, written, tmp_path):
        H3MlxVideoBackend().text_to_video(_load(env), "a fox", 64, 32, 22, 7, 8, str(tmp_path / "out.mp4"))
        H3MlxVideoBackend().text_to_video(_load(env, verbose=False), "a fox", 64, 32, 22, 7, 8, str(tmp_path / "out.mp4"))
        assert [kwargs["verbose"] for kwargs in env.loads] == [True, False]

    def test_calls_the_pipeline_with_the_clip_geometry(self, env, written, tmp_path):
        H3MlxVideoBackend().text_to_video(_load(env), "a fox", 64, 32, 124, 7, 8, str(tmp_path / "out.mp4"))

        call = env.calls[0]
        assert call["prompt"] == "a fox"
        assert call["duration_seconds"] == pytest.approx(124 / 24)
        assert call["num_inference_steps"] == 9
        assert (call["seed"], call["height"], call["width"]) == (7, 32, 64)

    def test_writes_the_frames_and_muxes_the_audio_at_the_models_rate(self, env, written, tmp_path):
        output = tmp_path / "videos" / "out.mp4"
        result = H3MlxVideoBackend().text_to_video(_load(env), "a fox", 64, 32, 22, 7, 8, str(output))

        assert result == output
        assert output.read_bytes().startswith(_STUB_MP4)
        assert written.frames.shape == (22, 32, 64, 3)
        assert "24/1" in written.commands[0] and "64x32" in written.commands[0]
        assert written.wav == (2, 32000, round(22 / 24 * 32000))
        assert [p.name for p in output.parent.iterdir()] == ["out.mp4"]

    def test_the_clip_is_converted_and_tagged_bt709(self, env, written, tmp_path):
        H3MlxVideoBackend().text_to_video(_load(env), "a fox", 64, 32, 22, 7, 8, str(tmp_path / "out.mp4"))

        command = written.commands[0]
        assert command[command.index("-vf") + 1] == "scale=out_color_matrix=bt709,setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709"

    def test_progress_fires_at_the_start_and_the_end(self, env, written, tmp_path):
        events = []
        H3MlxVideoBackend().text_to_video(_load(env), "a fox", 64, 32, 22, 7, 8, str(tmp_path / "out.mp4"), step_callback=events.append)
        assert events == [{"phase": "video_generate", "current_step": 0, "total_steps": 1}, {"phase": "video_generate", "current_step": 1, "total_steps": 1}]

    def test_the_cache_and_memory_limits_are_set_for_the_run_and_restored(self, env, written, tmp_path):
        H3MlxVideoBackend().text_to_video(_load(env), "a fox", 64, 32, 22, 7, 8, str(tmp_path / "out.mp4"))
        assert [limit for limit in env.limits if limit[0] in ("cache", "memory")] == [("cache", 0), ("memory", 16_000_000_000), ("cache", 111), ("memory", 222)]

    @pytest.mark.parametrize("option", ["stage1_steps", "review"])
    def test_upscale_is_refused(self, env, written, tmp_path, option):
        with pytest.raises(ValueError, match="upscale"):
            H3MlxVideoBackend().text_to_video(_load(env), "a fox", 64, 32, 22, 7, 8, str(tmp_path / "out.mp4"), **{option: 4 if option == "stage1_steps" else print})
        assert env.loads == []

    def test_releases_memory_in_finally_and_still_raises(self, env, written, tmp_path):
        env.fail_in_call = True
        events = []
        with pytest.raises(RuntimeError, match="out of memory"):
            H3MlxVideoBackend().text_to_video(_load(env), "a fox", 64, 32, 22, 7, 8, str(tmp_path / "out.mp4"), step_callback=events.append)
        assert env.released == 1
        assert [event["current_step"] for event in events] == [0]
        assert env.limits[-2:] == [("cache", 111), ("memory", 222)]
        assert not (tmp_path / "out.mp4").exists()


class TestSavedTail:
    """Every clip ends with the last 7 latent frames of its window, stored in the file with the file's final frame count."""

    def test_text_to_video_stores_the_tail_of_the_rows_the_pipelines_decode_was_given(self, env, written, tmp_path):
        output = tmp_path / "out.mp4"
        H3MlxVideoBackend().text_to_video(_load(env), "a fox", 64, 32, 124, 7, 8, str(output))

        stored = _stored(output, width=64, height=32, frame_count=124)
        assert stored is not None and stored.half is None and stored.curves is None
        np.testing.assert_array_equal(stored.full, _tail_of(124, 32, 64))
        # The chunked decode ran on the same rows, once, with the pipeline's own VAE, config and patch.
        assert len(env.decoded) == 1 and env.decoded[0][1:] == (_latent_frames(124), 2, 4)
        (pipe,) = env.pipes
        assert env.decode_inputs == [(pipe.video_vae, pipe._video_config, pipe._dit_config.patch_size)]
        assert written.frames.shape[0] == 124

    def test_the_decode_releases_memory_between_chunks_through_the_backends_helper(self, env, written, tmp_path):
        H3MlxVideoBackend().text_to_video(_load(env), "a fox", 64, 32, 22, 7, 8, str(tmp_path / "out.mp4"))

        released = env.released
        env.released_by_decode()
        assert env.released == released + 1

    def test_the_decode_is_shadowed_on_the_instance_only(self, env, written, tmp_path):
        H3MlxVideoBackend().text_to_video(_load(env), "a fox", 64, 32, 22, 7, 8, str(tmp_path / "out.mp4"))

        (pipe,) = env.pipes
        assert "_decode_video" in vars(pipe), "the shadow lives on the instance"
        assert "_decode_video" in vars(_FakePipeline) and vars(pipe)["_decode_video"] is not vars(_FakePipeline)["_decode_video"], "the class keeps the original"

    def test_the_shadow_does_not_keep_the_pipeline_alive_once_the_clip_is_made(self, env, written, tmp_path, monkeypatch):
        monkeypatch.setattr(h3_video, "release_memory", gc.collect)  # the real one collects garbage too
        H3MlxVideoBackend().text_to_video(_load(env), "a fox", 64, 32, 22, 7, 8, str(tmp_path / "out.mp4"))

        pipe = weakref.ref(env.pipes.pop())
        gc.collect()
        assert pipe() is None

    def test_the_file_is_stored_under_the_frame_count_it_is_written_with(self, env, written, tmp_path):
        output = tmp_path / "out.mp4"
        H3MlxVideoBackend().text_to_video(_load(env), "a fox", 64, 32, 124, 7, 8, str(output))

        assert _stored(output, width=64, height=32, frame_count=123) is None
        assert _stored(output, width=32, height=32, frame_count=124) is None
        assert _stored(output, width=64, height=32, frame_count=124) is not None

    def test_image_to_video_stores_the_staged_clips_tail(self, env, written, tmp_path):
        output = tmp_path / "out.mp4"
        H3MlxVideoBackend().image_to_video(_load(env, mode="i2v"), _image(tmp_path / "a.png", (64, 32)), "a fox", 64, 32, 56, 7, 8, str(output))

        stored = _stored(output, width=64, height=32, frame_count=56)
        assert stored is not None
        np.testing.assert_array_equal(stored.full, _tail_of(56, 32, 64))

    def test_a_clip_that_follows_a_track_stores_it_too(self, env, written, tmp_path, monkeypatch):
        monkeypatch.setattr(h3_video, "read_track", lambda track, rate, seconds: np.zeros((2, round(seconds * rate)), dtype=np.float32))
        output = tmp_path / "out.mp4"
        H3MlxVideoBackend().text_to_video(_load(env), "a fox", 64, 32, 22, 7, 8, str(output), audio_track=AudioTrack("voice.wav", 0.0))

        assert env.calls == [] and len(env.staged) == 1
        assert _stored(output, width=64, height=32, frame_count=22) is not None

    def test_an_extension_stores_its_windows_tail_on_the_segment_for_the_joined_file(self, env, written, tmp_path, monkeypatch):
        _, segment_dir, _ = _extend(env, tmp_path, written, monkeypatch, extend_frames=51)

        # The source has 49 frames and gets 51 more: the file the segment joins into has 100.
        stored = _stored(segment_dir / "segment.mp4", width=64, height=32, frame_count=100)
        assert stored is not None
        np.testing.assert_array_equal(stored.full, _tail_of(73, 32, 64))


class TestExtendFixes:
    """An Extend uses data or a colour match, from one ``usable_h3_tail`` call; see the table in the PRD."""

    CURVES = np.stack([255 - np.arange(256), np.arange(256), np.full(256, 7)]).astype(np.uint8)

    @pytest.fixture
    def match(self, monkeypatch):
        """Replace the curve measurement with a recorder that returns known curves; ``apply_color_curves`` stays real."""
        calls = []

        def measure(given, decoded):
            calls.append((np.array(list(given)), np.array(list(decoded))))
            return self.CURVES

        monkeypatch.setattr(h3_tail, "color_curves", measure)
        return calls

    @staticmethod
    def _data(monkeypatch, curves=None, *, full=None):
        stored = H3Tail(full=_tail_of(56, 32, 64) + np.float16(1) if full is None else full, curves=curves)
        monkeypatch.setattr(h3_video, "usable_h3_tail", lambda source: stored)
        return stored

    def test_no_data_encodes_the_tail_measures_a_curve_on_the_first_17_frames_and_applies_it_to_the_new_ones(self, env, written, match, tmp_path, monkeypatch):
        _, segment_dir, tail = _extend(env, tmp_path, written, monkeypatch, extend_frames=51)

        call = env.staged[0]
        assert np.array_equal(call["tail_frames"], tail) and call["tail_latents"] is None
        ((given, decoded),) = match
        assert given.shape[0] == decoded.shape[0] == 17
        assert np.array_equal(given, tail[:17])
        assert [int(frame[0, 0, 0]) for frame in decoded] == list(range(17)), "the decoded window's first 17 frames"
        # Frame k of the window is filled with k; curve 0 maps v to 255 - v, curve 1 is the identity, curve 2 is 7.
        assert [tuple(int(value) for value in frame[0, 0]) for frame in written.frames[:2]] == [(255 - 22, 22, 7), (255 - 23, 23, 7)]
        stored = _stored(segment_dir / "segment.mp4", width=64, height=32, frame_count=100)
        assert stored is not None and np.array_equal(stored.curves, self.CURVES)

    def test_data_with_a_curve_pins_the_data_encodes_nothing_and_applies_the_saved_curve_unchanged(self, env, written, match, tmp_path, monkeypatch):
        stored_tail = self._data(monkeypatch, self.CURVES)
        _, segment_dir, _ = _extend(env, tmp_path, written, monkeypatch, extend_frames=51)

        call = env.staged[0]
        assert call["tail_frames"] is None and call["tail_latents"] is stored_tail.full
        assert env.tail_reads == [("audio", 32000, 22)], "the frames are not read when the data stands in for them"
        assert match == [], "no curve is measured with data"
        assert [tuple(int(value) for value in frame[0, 0]) for frame in written.frames[:2]] == [(255 - 22, 22, 7), (255 - 23, 23, 7)]
        saved = _stored(segment_dir / "segment.mp4", width=64, height=32, frame_count=100)
        assert saved is not None and np.array_equal(saved.curves, self.CURVES)
        np.testing.assert_array_equal(saved.full, _tail_of(73, 32, 64))  # the window's own tail, not the data that was pinned

    def test_data_without_a_curve_leaves_the_new_frames_alone_and_saves_none(self, env, written, match, tmp_path, monkeypatch):
        self._data(monkeypatch)
        _, segment_dir, _ = _extend(env, tmp_path, written, monkeypatch, extend_frames=51)

        assert match == []
        assert [int(frame[0, 0, 0]) for frame in written.frames] == list(range(22, 73))
        saved = _stored(segment_dir / "segment.mp4", width=64, height=32, frame_count=100)
        assert saved is not None and saved.curves is None

    def test_a_data_extend_is_image_free_staged_work_not_plain_text_to_video(self, env, written, match, tmp_path, monkeypatch):
        self._data(monkeypatch)
        _extend(env, tmp_path, written, monkeypatch)

        assert env.calls == [] and len(env.staged) == 1
        assert list(env.staged[0]["images"]) == [] and env.staged[0]["tail_latents"] is not None

    def test_a_data_extend_with_references_gets_the_extend_tag_and_the_frames_beside_the_latents(self, env, written, match, tmp_path, monkeypatch):
        from zvisiongenerator.backends.mac import h3_converted

        folder = tmp_path / "models" / "h3@ref2va-q8"
        folder.mkdir(parents=True)
        from zvisiongenerator.utils.h3_converted import write_converted_h3

        write_converted_h3(folder, {"storage": "mlx-int8", "turbo": "merged"})
        monkeypatch.setattr(h3_converted, "ensure_ref2va_copy", lambda models_dir, preset: folder)
        monkeypatch.setattr(h3_video, "resolve_mlx_files", lambda model_ref, preset, *, lora: env.files)
        monkeypatch.setattr(h3_video, "snapshot_with", lambda files, download: env.files.fl2va_dir.parent)
        self._data(monkeypatch)

        stored = self._data(monkeypatch)

        _, _, tail = _extend(env, tmp_path, written, monkeypatch, references=[_image(tmp_path / "man.png", (100, 50))], load={"references": True})

        call = env.staged[0]
        assert call["prompt"] == f"{task_tag('extend', False)} the fox stops"
        # The data is pinned; the frames come along for the text encoder's <Video 1> block.
        assert call["tail_latents"] is stored.full and np.array_equal(call["tail_frames"], tail)
        assert env.tail_reads[0] == ("frames", 22)
        assert match == [], "no curve is measured with data, though the frames were read"

    def test_data_with_a_track_pins_the_data_and_holds_the_whole_windows_sound(self, env, written, match, tmp_path, monkeypatch):
        self._data(monkeypatch)
        monkeypatch.setattr(h3_video, "window_waveform", lambda source, track, *, carry_frames, extend_frames, rate: np.zeros((2, round((carry_frames + extend_frames) / 24 * rate)), dtype=np.float32))
        _extend(env, tmp_path, written, monkeypatch, audio_track=AudioTrack("voice.wav", 0.0))

        call = env.staged[0]
        assert call["tail_latents"] is not None and call["track_audio"] is not None and call["tail_audio"] is None

    def test_a_source_file_that_a_clip_stored_is_read_back_and_pinned(self, env, written, match, tmp_path, monkeypatch):
        """The whole chain with the real reader: a clip's file, its stored latents, the next Extend pinning them."""
        output = tmp_path / "clip.mp4"
        H3MlxVideoBackend().text_to_video(_load(env), "a fox", 64, 32, 56, 7, 8, str(output))
        source = make_extend_source(path=output, width=64, height=32, frame_count=56)

        _extend(env, tmp_path, written, monkeypatch, source=source)

        assert np.array_equal(env.staged[0]["tail_latents"], _tail_of(56, 32, 64)) and env.staged[0]["tail_frames"] is None
        assert match == []

    def test_data_that_does_not_fit_the_source_is_a_colour_match(self, env, written, match, tmp_path, monkeypatch):
        output = tmp_path / "clip.mp4"
        H3MlxVideoBackend().text_to_video(_load(env), "a fox", 64, 32, 56, 7, 8, str(output))
        source = make_extend_source(path=output, width=64, height=32, frame_count=49)  # the file was stored for 56 frames

        _extend(env, tmp_path, written, monkeypatch, source=source)

        assert env.staged[0]["tail_latents"] is None and len(match) == 1

    def test_a_second_extend_uses_the_data_the_first_one_stored_with_its_curve(self, env, written, match, tmp_path, monkeypatch):
        _, first_dir, _ = _extend(env, tmp_path, written, monkeypatch, extend_frames=51)
        joined = tmp_path / "joined.mp4"
        joined.write_bytes((first_dir / "segment.mp4").read_bytes())  # the joined file carries the segment's box
        source = make_extend_source(path=joined, width=64, height=32, frame_count=100)
        match.clear()
        env.staged.clear()

        _extend(env, tmp_path, written, monkeypatch, source=source, extend_frames=17)

        assert match == [] and env.staged[0]["tail_frames"] is None
        np.testing.assert_array_equal(env.staged[0]["tail_latents"], _tail_of(73, 32, 64))
        assert [tuple(int(value) for value in frame[0, 0]) for frame in written.frames[:1]] == [(255 - 22, 22, 7)], "the curve measured the first time is applied again"


class TestImageToVideo:
    def test_runs_the_staged_path_with_the_models_files_and_the_clip_settings(self, env, written, tmp_path):
        model = _load(env, mode="i2v")
        H3MlxVideoBackend().image_to_video(model, _image(tmp_path / "a.png", (100, 50)), "a fox", 64, 32, 22, 7, 8, str(tmp_path / "out.mp4"))

        assert env.loads == []
        call = env.staged[0]
        assert call["fl2va_dir"] == env.files.fl2va_dir
        assert call["transformer_dir"] == env.files.transformer_dir
        assert call["text_encoder_dir"] == env.tmp / "models" / "h3@mlx-te4"
        assert (call["turbo_lora_path"], call["turbo_lora_alpha"], call["turbo_lora_scale"]) == (env.files.lora_file, TURBO_SCALE * TURBO_RANK, 1.0)
        assert call["schedule"] == PRESET.schedules[8]
        assert (call["prompt"], call["width"], call["height"], call["frames"], call["seed"], call["verbose"]) == ("a fox", 64, 32, 22, 7, True)

    def test_passes_one_fitted_first_frame_with_its_anchor(self, env, written, tmp_path):
        model = _load(env, mode="i2v")
        H3MlxVideoBackend().image_to_video(model, _image(tmp_path / "a.png", (100, 50)), "a fox", 64, 32, 22, 7, 8, str(tmp_path / "out.mp4"))

        call = env.staged[0]
        assert [image.size for image in call["images"]] == [(64, 32)]
        assert list(call["anchors"]) == ["first"]

    def test_the_image_is_centre_cropped_not_stretched(self, env, written, tmp_path):
        wide = Image.new("RGB", (128, 32), (0, 0, 255))
        wide.paste((255, 0, 0), (48, 0, 80, 32))  # a red centre column, 32 px wide
        wide.save(tmp_path / "wide.png")
        H3MlxVideoBackend().image_to_video(_load(env, mode="i2v"), str(tmp_path / "wide.png"), "a fox", 32, 32, 22, 7, 8, str(tmp_path / "out.mp4"))

        fitted = np.asarray(env.staged[0]["images"][0])
        assert fitted.shape == (32, 32, 3)
        assert (fitted[:, 4:28, 0] > 200).all() and (fitted[:, 4:28, 2] < 60).all()

    def test_the_first_and_last_frames_are_opened_upright_and_on_white(self, env, written, tmp_path):
        first = write_sideways_photo(tmp_path / "phone.jpg")
        last = write_cutout(tmp_path / "cutout.png")

        H3MlxVideoBackend().image_to_video(_load(env, mode="i2v"), first, "a fox", 20, 40, 22, 7, 8, str(tmp_path / "out.mp4"), end_image=last)

        upright, flattened = (np.asarray(image) for image in env.staged[0]["images"])
        assert upright.shape == (40, 20, 3)
        assert is_reddish(tuple(upright[2, 10])) and is_bluish(tuple(upright[37, 10]))
        assert flattened.shape == (40, 20, 3)
        assert tuple(flattened[20, 18]) == (255, 255, 255)

    def test_an_end_image_adds_a_last_anchor(self, env, written, tmp_path):
        model = _load(env, mode="i2v")
        H3MlxVideoBackend().image_to_video(
            model, _image(tmp_path / "a.png", (64, 32)), "a fox", 64, 32, 22, 7, 8, str(tmp_path / "out.mp4"), end_image=_image(tmp_path / "b.png", (32, 64), (0, 0, 255))
        )

        call = env.staged[0]
        assert list(call["anchors"]) == ["first", "last"]
        assert [image.size for image in call["images"]] == [(64, 32), (64, 32)]

    def test_progress_runs_from_zero_to_the_forward_count_in_every_image_mode_step(self, env, written, tmp_path):
        events = []
        H3MlxVideoBackend().image_to_video(_load(env, mode="i2v"), _image(tmp_path / "a.png", (64, 32)), "a fox", 64, 32, 22, 7, 4, str(tmp_path / "out.mp4"), step_callback=events.append)

        assert events == [{"phase": "video_generate", "current_step": step, "total_steps": 4} for step in range(5)]

    def test_a_model_loaded_for_text_to_video_refuses_images(self, env, written, tmp_path):
        with pytest.raises(ValueError, match="text-to-video"):
            H3MlxVideoBackend().image_to_video(_load(env, mode="t2v"), _image(tmp_path / "a.png", (64, 32)), "a fox", 64, 32, 22, 7, 8, str(tmp_path / "out.mp4"))
        assert env.loads == [] and env.staged == []

    def test_a_text_to_video_handle_loaded_with_also_extend_takes_images(self, env, written, tmp_path):
        H3MlxVideoBackend().image_to_video(_load(env, mode="t2v", also_extend=True), _image(tmp_path / "a.png", (64, 32)), "a fox", 64, 32, 22, 7, 8, str(tmp_path / "out.mp4"))
        assert len(env.staged) == 1

    def test_upscale_is_refused(self, env, written, tmp_path):
        with pytest.raises(ValueError, match="upscale"):
            H3MlxVideoBackend().image_to_video(_load(env, mode="i2v"), _image(tmp_path / "a.png", (64, 32)), "a fox", 64, 32, 22, 7, 8, str(tmp_path / "out.mp4"), stage1_steps=4)

    def test_a_failure_restores_the_limits_releases_memory_and_still_raises(self, env, written, tmp_path):
        env.fail_in_call = True
        with pytest.raises(RuntimeError, match="out of memory"):
            H3MlxVideoBackend().image_to_video(_load(env, mode="i2v"), _image(tmp_path / "a.png", (64, 32)), "a fox", 64, 32, 22, 7, 8, str(tmp_path / "out.mp4"))
        assert env.limits[-2:] == [("cache", 111), ("memory", 222)]
        assert env.released == 1


# ---- Extend ----------------------------------------------------------------------------------------------------------


def _extend(env, tmp_path, written, monkeypatch, *, extend_frames=51, audio_output=None, source=None, mode="extend", callback=None, audio_track=None, load=None, **extra):
    """Run an Extend with the source's tail and its sound faked; ``env.tail_reads`` records what was asked of the source."""
    source = source or make_extend_source(path=tmp_path / "clip.mp4", width=64, height=32, frame_count=49)
    tail = np.zeros((22, 32, 64, 3), dtype=np.uint8)
    tail[-1] = (10, 120, 230)
    env.tail_reads = []
    monkeypatch.setattr(h3_video, "read_source_tail", lambda _source, frames: env.tail_reads.append(("frames", frames)) or tail)
    monkeypatch.setattr(
        h3_video, "read_source_tail_audio", lambda _source, rate, frames: env.tail_reads.append(("audio", rate, frames)) or np.full((2, round(frames / 24 * rate)), 0.3, dtype=np.float32)
    )
    segment_dir = tmp_path / "segment"
    segment_dir.mkdir(exist_ok=True)
    segment = H3MlxVideoBackend().extend_video(
        _load(env, mode=mode, **(load or {})),
        source,
        "the fox stops",
        extend_frames=extend_frames,
        seed=3,
        steps=8,
        segment_dir=segment_dir,
        # The workflow asks for no sound of the model's own when a track is the clip's sound.
        audio_output=audio_track is None if audio_output is None else audio_output,
        step_callback=callback,
        audio_track=audio_track,
        **extra,
    )
    return segment, segment_dir, tail


class TestExtend:
    def test_returns_exactly_the_extend_frames_after_the_carried_tail(self, env, written, tmp_path, monkeypatch):
        monkeypatch.setattr(h3_tail, "color_curves", lambda given, decoded: np.tile(np.arange(256, dtype=np.uint8), (3, 1)))  # the identity: the frames stay as made
        segment, segment_dir, _ = _extend(env, tmp_path, written, monkeypatch, extend_frames=51)

        # The window is the 22 carried frames and the 51 new ones; the carried frames are dropped.
        assert env.staged[0]["frames"] == 73
        assert written.frames.shape == (51, 32, 64, 3)
        assert [int(frame[0, 0, 0]) for frame in written.frames] == list(range(22, 73))
        assert segment == ExtendSegment(video_path=segment_dir / "segment.mp4", audio_path=segment_dir / "segment.wav", lead_samples=0)

    @pytest.mark.parametrize(("extend", "window"), [(17, 39), (34, 56), (51, 73), (68, 90)])
    def test_the_window_is_the_carried_tail_plus_the_new_frames(self, env, written, tmp_path, monkeypatch, extend, window):
        _extend(env, tmp_path, written, monkeypatch, extend_frames=extend)
        assert env.staged[0]["frames"] == window
        assert written.frames.shape[0] == extend

    def test_pins_the_last_22_frames_as_the_tail_and_no_keyframe_on_the_staged_path(self, env, written, tmp_path, monkeypatch):
        _, _, tail = _extend(env, tmp_path, written, monkeypatch)

        call = env.staged[0]
        assert (list(call["images"]), list(call["anchors"])) == ([], [])
        assert np.array_equal(call["tail_frames"], tail) and call["tail_frames"].shape == (22, 32, 64, 3)
        assert (call["height"], call["width"], call["seed"]) == (32, 64, 3)
        assert call["prompt"] == "the fox stops" and list(call["references"]) == []
        assert env.loads == []

    def test_reads_the_tail_and_the_sound_under_it_at_the_audio_vaes_rate(self, env, written, tmp_path, monkeypatch):
        _extend(env, tmp_path, written, monkeypatch)

        assert env.tail_reads == [("frames", 22), ("audio", 32000, 22)]
        assert env.staged[0]["tail_audio"].shape == (2, round(22 / 24 * 32000))
        assert env.staged[0]["track_audio"] is None

    def test_a_silent_source_holds_no_sound(self, env, written, tmp_path, monkeypatch):
        silent = make_extend_source(path=tmp_path / "silent.mp4", width=64, height=32, has_audio=False)
        segment, _, _ = _extend(env, tmp_path, written, monkeypatch, source=silent)

        assert env.tail_reads == [("frames", 22)]
        assert env.staged[0]["tail_audio"] is None
        assert segment.audio_path is None

    def test_the_audio_is_cut_to_the_new_frames_and_written_at_the_joins_rate(self, env, written, tmp_path, monkeypatch):
        _, segment_dir, _ = _extend(env, tmp_path, written, monkeypatch, extend_frames=51)

        with wave.open(str(segment_dir / "segment.wav")) as reader:
            assert (reader.getnchannels(), reader.getframerate(), reader.getnframes()) == (2, 48000, 51 * 2000)
            samples = np.frombuffer(reader.readframes(reader.getnframes()), dtype=np.int16).reshape(-1, 2).astype(np.float32) / 32767
        # The model's audio is a ramp of k / 100000 at 32 kHz; the wav starts at frame 22 (sample 29333) and runs at 48 kHz.
        position = 1000
        assert samples[position, 0] == pytest.approx((round(22 * 32000 / 24) + position * 32000 / 48000) / 100000, abs=2e-4)

    def test_no_wav_without_audio_output_or_for_a_silent_source(self, env, written, tmp_path, monkeypatch):
        segment, segment_dir, _ = _extend(env, tmp_path, written, monkeypatch, audio_output=False)
        assert segment.audio_path is None and not (segment_dir / "segment.wav").exists()
        silent = make_extend_source(path=tmp_path / "silent.mp4", width=64, height=32, has_audio=False)
        segment, _, _ = _extend(env, tmp_path, written, monkeypatch, source=silent)
        assert segment.audio_path is None

    def test_the_segment_video_takes_the_sources_size_rate_and_colour_tags(self, env, written, tmp_path, monkeypatch):
        source = make_extend_source(path=tmp_path / "clip.mp4", width=64, height=32, fps_text="24/1", color_space="bt709", color_primaries="bt709", color_trc="bt709")
        _extend(env, tmp_path, written, monkeypatch, source=source)
        command = written.commands[0]
        assert "64x32" in command and "24/1" in command
        assert any("setparams=colorspace=bt709" in part for part in command)

    def test_progress_fires_at_the_start_and_after_every_step(self, env, written, tmp_path, monkeypatch):
        events = []
        _extend(env, tmp_path, written, monkeypatch, callback=events.append)
        assert [(event["current_step"], event["total_steps"]) for event in events] == [(step, 8) for step in range(9)]

    @pytest.mark.parametrize("extend", [0, 18])
    def test_extend_frames_must_be_a_positive_multiple_of_17(self, env, written, tmp_path, monkeypatch, extend):
        with pytest.raises(ValueError, match="multiple of 17"):
            _extend(env, tmp_path, written, monkeypatch, extend_frames=extend)

    def test_the_source_must_be_24_fps_and_32_aligned(self, env, written, tmp_path, monkeypatch):
        with pytest.raises(ValueError, match="24 fps"):
            _extend(env, tmp_path, written, monkeypatch, source=make_extend_source(path=tmp_path / "a.mp4", width=64, height=32, fps=30.0, fps_text="30/1"))
        with pytest.raises(ValueError, match="multiple of 32"):
            _extend(env, tmp_path, written, monkeypatch, source=make_extend_source(path=tmp_path / "b.mp4", width=100, height=32))

    @pytest.mark.parametrize("option", [{"stage1_steps": 4}, {"review": print}])
    def test_upscale_is_refused(self, env, written, tmp_path, monkeypatch, option):
        with pytest.raises(ValueError, match="does not support upscale"):
            _extend(env, tmp_path, written, monkeypatch, **option)
        assert env.loads == [] and env.staged == []

    def test_a_model_loaded_for_text_to_video_cannot_extend(self, env, written, tmp_path, monkeypatch):
        with pytest.raises(ValueError, match="text-to-video"):
            _extend(env, tmp_path, written, monkeypatch, mode="t2v")

    def test_a_text_to_video_handle_loaded_with_also_extend_extends_from_the_tail(self, env, written, tmp_path, monkeypatch):
        _, _, tail = _extend(env, tmp_path, written, monkeypatch, mode="t2v", load={"also_extend": True})
        call = env.staged[0]
        assert list(call["images"]) == [] and np.array_equal(call["tail_frames"], tail)
        assert written.frames.shape[0] == 51

    def test_an_i2v_handle_extends_with_or_without_the_flag(self, env, written, tmp_path, monkeypatch):
        _extend(env, tmp_path, written, monkeypatch, mode="i2v")
        assert len(env.staged) == 1

    def test_a_short_pipeline_result_is_an_error(self, env, written, tmp_path, monkeypatch):
        def short(**kwargs: Any) -> StagedClip:
            video, audio = _clip(env, 56, kwargs["height"], kwargs["width"])
            return StagedClip(video, audio, env.sample_rate)

        monkeypatch.setattr(h3_video, "generate_conditioned", short)
        with pytest.raises(RuntimeError, match="expected at least 73"):
            _extend(env, tmp_path, written, monkeypatch, extend_frames=51)


class TestAudioTrack:
    """A track is held on the staged path as the clip's whole sound; the clip is written with silence for the remux stage to replace."""

    TRACK = AudioTrack("voice.wav", 1.5)

    @pytest.fixture
    def window(self, monkeypatch):
        """Replace the ffmpeg track reader: record what is asked and return a constant stereo window of that length."""
        reads = []

        def read(track, rate, seconds):
            reads.append((track.path, rate, track.start, seconds))
            return np.full((2, round(seconds * rate)), 0.25, dtype=np.float32)

        monkeypatch.setattr(h3_video, "read_track", read)
        return reads

    def test_text_to_video_with_a_track_takes_the_staged_path_without_images(self, env, written, window, tmp_path):
        H3MlxVideoBackend().text_to_video(_load(env), "a fox", 64, 32, 22, 7, 8, str(tmp_path / "out.mp4"), audio_track=self.TRACK)

        assert env.loads == [] and env.calls == []
        call = env.staged[0]
        assert (list(call["images"]), list(call["anchors"])) == ([], [])
        assert (call["prompt"], call["width"], call["height"], call["frames"], call["seed"]) == ("a fox", 64, 32, 22, 7)
        assert call["track_audio"].shape == (2, round(22 / 24 * 32000))
        assert window == [("voice.wav", 32000, 1.5, pytest.approx(22 / 24))]

    def test_text_to_video_without_a_track_keeps_the_low_memory_pipeline(self, env, written, window, tmp_path):
        H3MlxVideoBackend().text_to_video(_load(env), "a fox", 64, 32, 22, 7, 8, str(tmp_path / "out.mp4"))

        assert env.staged == [] and len(env.calls) == 1 and window == []

    def test_text_to_video_with_a_track_reports_every_denoise_step(self, env, written, window, tmp_path):
        events = []
        H3MlxVideoBackend().text_to_video(_load(env), "a fox", 64, 32, 22, 7, 8, str(tmp_path / "out.mp4"), audio_track=self.TRACK, step_callback=events.append)

        assert [(event["current_step"], event["total_steps"]) for event in events] == [(step, 8) for step in range(9)]

    def test_image_to_video_passes_the_track_with_the_keyframes(self, env, written, window, tmp_path):
        H3MlxVideoBackend().image_to_video(_load(env, mode="i2v"), _image(tmp_path / "a.png", (64, 32)), "a fox", 64, 32, 22, 7, 8, str(tmp_path / "out.mp4"), audio_track=self.TRACK)

        call = env.staged[0]
        assert (len(call["images"]), list(call["anchors"])) == (1, ["first"])
        assert call["track_audio"].shape == (2, round(22 / 24 * 32000))

    def test_extend_holds_the_tails_sound_then_the_track_and_writes_no_wav(self, env, written, tmp_path, monkeypatch):
        asked = []

        def waveform(source, track, *, carry_frames, extend_frames, rate):
            asked.append((track, carry_frames, extend_frames, rate))
            return np.full((2, round((carry_frames + extend_frames) / 24 * rate)), 0.5, dtype=np.float32)

        monkeypatch.setattr(h3_video, "window_waveform", waveform)
        segment, segment_dir, _ = _extend(env, tmp_path, written, monkeypatch, extend_frames=51, audio_track=self.TRACK)

        assert asked == [(self.TRACK, 22, 51, 32000)]
        assert env.staged[0]["track_audio"].shape == (2, round(73 / 24 * 32000))
        assert env.staged[0]["tail_audio"] is None  # the window's waveform already holds the sound under the tail
        assert env.tail_reads == [("frames", 22)]
        assert (segment.audio_path, segment.lead_samples) == (None, 0)
        assert not (segment_dir / "segment.wav").exists()
        assert written.frames.shape == (51, 32, 64, 3)

    def test_extend_without_a_track_still_writes_the_models_sound(self, env, written, tmp_path, monkeypatch):
        segment, segment_dir, _ = _extend(env, tmp_path, written, monkeypatch)

        assert env.staged[0]["track_audio"] is None
        assert segment.audio_path == segment_dir / "segment.wav"


class TestReferences:
    """Reference images: the load picks the Ref2VA copy, every clip with them runs staged with the task tag and the references first."""

    TRACK = AudioTrack("voice.wav", 0.0)

    @pytest.fixture
    def copy(self, env, tmp_path, monkeypatch):
        """Replace the Ref2VA writer with a converted folder; record the arguments it gets and what the loader resolves."""
        from zvisiongenerator.backends.mac import h3_converted
        from zvisiongenerator.utils.h3_converted import write_converted_h3

        folder = tmp_path / "models" / "h3@ref2va-q8"
        folder.mkdir(parents=True)
        write_converted_h3(folder, {"storage": "mlx-int8", "turbo": "merged"})
        stock = _make_files(tmp_path / "stock")
        record = SimpleNamespace(folder=folder, builds=[], resolved=[])
        monkeypatch.setattr(h3_converted, "ensure_ref2va_copy", lambda models_dir, preset: record.builds.append((models_dir, preset)) or folder)
        monkeypatch.setattr(h3_video, "resolve_mlx_files", lambda model_ref, preset, *, lora: record.resolved.append((model_ref, lora)) or env.files)
        monkeypatch.setattr(h3_video, "snapshot_with", lambda files, download: stock.fl2va_dir.parent)
        return record

    @staticmethod
    def _references(tmp_path: Path) -> list[str]:
        return [_image(tmp_path / "man.png", (100, 50)), _image(tmp_path / "bag.png", (50, 100), (0, 0, 255))]

    def test_the_load_builds_the_ref2va_copy_and_takes_the_converted_route(self, env, copy, tmp_path):
        model = _load(env, references=True)

        assert copy.builds == [(env.tmp / "models", reference_preset(PRESET))]
        assert copy.resolved == [(str(copy.folder), None)]  # a converted folder gets no turbo LoRA
        assert (model.turbo_lora_path, model.turbo_lora_alpha, model.turbo_lora_scale) == (None, None, 1.0)
        assert model.text_encoder_dir.name == "h3@mlx-te4"

    @staticmethod
    def _own(tmp_path: Path, **manifest: Any) -> str:
        from zvisiongenerator.utils.h3_converted import write_converted_h3

        own = tmp_path / "myh3"
        own.mkdir()
        write_converted_h3(own, {"storage": "mlx-int8", "turbo": "merged", **manifest})
        return str(own)

    def test_a_converted_normal_model_with_pictures_runs_itself_with_the_normal_schedules(self, env, copy, tmp_path):
        own = self._own(tmp_path)
        model, _ = H3MlxVideoBackend().load_model(own, preset=PRESET, lora=LORA, lora_scale=TURBO_SCALE, models_dir=env.tmp / "models", model_name="myh3", references=True)

        assert copy.builds == []  # stock's Ref2VA copy is never built
        assert copy.resolved == [(own, None)]
        assert model.schedules == PRESET.schedules

    @pytest.mark.parametrize("references", [True, False])
    def test_a_converted_reference_model_runs_itself_with_the_reference_schedules_with_or_without_pictures(self, env, copy, tmp_path, references):
        own = self._own(tmp_path, partition="reference")
        model, _ = H3MlxVideoBackend().load_model(own, preset=PRESET, lora=LORA, lora_scale=TURBO_SCALE, models_dir=env.tmp / "models", model_name="myh3", references=references)

        assert copy.builds == []
        assert copy.resolved == [(own, None)]
        assert model.schedules == PRESET.reference_schedules

    @pytest.mark.parametrize("steps", [4, 8])
    def test_a_converted_reference_model_without_pictures_samples_the_reference_schedule(self, env, copy, written, tmp_path, steps):
        model, _ = H3MlxVideoBackend().load_model(self._own(tmp_path, partition="reference"), mode="i2v", preset=PRESET, lora=LORA, lora_scale=TURBO_SCALE, models_dir=env.tmp / "models")
        H3MlxVideoBackend().image_to_video(model, _image(tmp_path / "a.png", (64, 32)), "a fox", 64, 32, 22, 7, steps, str(tmp_path / "out.mp4"))

        assert env.staged[0]["schedule"] == PRESET.reference_schedules[steps]
        assert list(env.staged[0]["references"]) == []

    def test_without_references_nothing_is_built_and_the_model_is_the_one_asked_for(self, env, copy):
        _load(env)

        assert copy.builds == [] and copy.resolved == [(MODEL_REF, LORA)]

    def test_the_reference_load_merges_the_reference_strength_and_runs_the_reference_schedules(self, env, copy):
        model = _load(env, references=True)

        assert PRESET.reference_lora_scale != TURBO_SCALE  # the copy is built from the preset, not the lora_scale argument
        assert model.schedules == PRESET.reference_schedules

    def test_a_load_without_references_keeps_the_family_schedules_and_strength(self, env, copy):
        model = _load(env)

        assert model.schedules == PRESET.schedules
        assert model.turbo_lora_alpha == TURBO_SCALE * TURBO_RANK

    @pytest.mark.parametrize("steps", [4, 8])
    def test_a_clip_with_references_samples_the_reference_schedule(self, env, copy, written, tmp_path, steps):
        H3MlxVideoBackend().text_to_video(_load(env, references=True), "a fox", 64, 32, 22, 7, steps, str(tmp_path / "out.mp4"), references=self._references(tmp_path))

        assert env.staged[0]["schedule"] == PRESET.reference_schedules[steps]

    def test_text_to_video_with_references_runs_staged_with_the_text_to_video_tag(self, env, copy, written, tmp_path):
        H3MlxVideoBackend().text_to_video(_load(env, references=True), "a fox", 64, 32, 22, 7, 8, str(tmp_path / "out.mp4"), references=self._references(tmp_path))

        assert env.loads == [] and env.calls == []
        call = env.staged[0]
        assert call["prompt"] == "[reference generation] a fox"
        assert (list(call["images"]), list(call["anchors"])) == ([], [])

    def test_the_references_are_prepared_at_their_own_size_in_order(self, env, copy, written, tmp_path):
        H3MlxVideoBackend().text_to_video(_load(env, references=True), "a fox", 64, 32, 22, 7, 8, str(tmp_path / "out.mp4"), references=self._references(tmp_path))

        # Short edge 1024, in the references' own proportions; the clip's canvas is not theirs.
        assert [reference.size for reference in env.staged[0]["references"]] == [(2048, 1024), (1024, 2048)]

    def test_image_to_video_puts_the_first_frame_after_the_references_with_the_keyframe_tag(self, env, copy, written, tmp_path):
        H3MlxVideoBackend().image_to_video(
            _load(env, mode="i2v", references=True), _image(tmp_path / "a.png", (64, 32)), "a fox", 64, 32, 22, 7, 8, str(tmp_path / "out.mp4"), references=self._references(tmp_path)
        )

        call = env.staged[0]
        assert call["prompt"] == "[reference generation + keyframe completion] a fox"
        assert ([image.size for image in call["images"]], list(call["anchors"])) == ([(64, 32)], ["first"])
        assert len(call["references"]) == 2

    def test_a_last_frame_follows_the_first_after_the_references_as_the_last_anchor(self, env, copy, written, tmp_path):
        H3MlxVideoBackend().image_to_video(
            _load(env, mode="i2v", references=True),
            _image(tmp_path / "a.png", (64, 32)),
            "a fox",
            64,
            32,
            22,
            7,
            8,
            str(tmp_path / "out.mp4"),
            references=self._references(tmp_path),
            end_image=_image(tmp_path / "b.png", (64, 32)),
        )

        call = env.staged[0]
        assert call["prompt"] == "[reference generation + keyframe completion] a fox"
        assert ([image.size for image in call["images"]], list(call["anchors"])) == ([(64, 32), (64, 32)], ["first", "last"])
        assert len(call["references"]) == 2

    def test_a_track_adds_the_audio_reuse_clause_to_the_tag(self, env, copy, written, tmp_path, monkeypatch):
        monkeypatch.setattr(h3_video, "read_track", lambda track, rate, seconds: np.zeros((2, round(seconds * rate)), dtype=np.float32))
        H3MlxVideoBackend().text_to_video(_load(env, references=True), "a fox", 64, 32, 22, 7, 8, str(tmp_path / "out.mp4"), audio_track=self.TRACK, references=self._references(tmp_path))
        H3MlxVideoBackend().image_to_video(
            _load(env, mode="i2v", references=True),
            _image(tmp_path / "a.png", (64, 32)),
            "a fox",
            64,
            32,
            22,
            7,
            8,
            str(tmp_path / "out.mp4"),
            audio_track=self.TRACK,
            references=self._references(tmp_path),
        )

        assert [call["prompt"] for call in env.staged] == ["[reference generation + audio reuse] a fox", "[reference generation + keyframe completion + audio reuse] a fox"]
        assert all(call["track_audio"] is not None for call in env.staged)

    def test_extend_passes_the_references_with_the_tail_and_gets_the_extend_tag(self, env, copy, written, tmp_path, monkeypatch):
        _, _, tail = _extend(env, tmp_path, written, monkeypatch, references=self._references(tmp_path))

        call = env.staged[0]
        assert call["prompt"] == f"{task_tag('extend', False)} the fox stops"
        assert np.array_equal(call["tail_frames"], tail) and (list(call["images"]), list(call["anchors"])) == ([], [])
        assert [reference.size for reference in call["references"]] == [(2048, 1024), (1024, 2048)]
        assert written.frames.shape == (51, 32, 64, 3)

    def test_extend_with_a_track_adds_the_audio_reuse_clause(self, env, copy, written, tmp_path, monkeypatch):
        monkeypatch.setattr(h3_video, "window_waveform", lambda source, track, *, carry_frames, extend_frames, rate: np.zeros((2, round((carry_frames + extend_frames) / 24 * rate)), dtype=np.float32))
        _extend(env, tmp_path, written, monkeypatch, audio_track=self.TRACK, references=self._references(tmp_path))

        assert env.staged[0]["prompt"] == f"{task_tag('extend', True)} the fox stops"

    def test_without_references_the_prompt_is_the_users_text_and_none_are_passed(self, env, written, tmp_path):
        H3MlxVideoBackend().image_to_video(_load(env, mode="i2v"), _image(tmp_path / "a.png", (64, 32)), "a fox", 64, 32, 22, 7, 8, str(tmp_path / "out.mp4"))

        assert (env.staged[0]["prompt"], list(env.staged[0]["references"])) == ("a fox", [])


# ---- LoRAs -----------------------------------------------------------------------------------------------------------

# Original-checkpoint names of the user files; diffusers converts them to the block and refiner projections.
USER_MODULES = {
    "blocks.0.attn.out_proj": (HIDDEN, HIDDEN),  # -> transformer_blocks.0.attn.to_out.0
    "blocks.0.mlp.fc2": (HIDDEN, FF),  # -> transformer_blocks.0.ff.net.2
    "token_refiner.blocks.0.attn.out_proj": (HIDDEN, HIDDEN),  # -> token_refiner.refiner_blocks.0.attn.to_out.0
}
USER_SLOTS = ["transformer_blocks.0.attn.to_out.0", "transformer_blocks.0.ff.net.2", "token_refiner.refiner_blocks.0.attn.to_out.0"]


class TestCombineLoras:
    def test_a_kohya_file_covering_some_blocks_is_rank_concatenated_with_the_turbo(self, tmp_path):
        from zvisiongenerator.utils.h3_lora import load_lora, pairs_from_state

        turbo = _write_turbo(tmp_path / "turbo.safetensors")
        user = _write_kohya(tmp_path / "user.safetensors", USER_MODULES, rank=2, alpha=1.0)
        converted = pairs_from_state(load_lora(user).state)
        turbo_raw = load_file(str(turbo))

        combined = combine_loras(turbo, 0.0625, [(user, 0.5)], tmp_path / "out" / "adapter.safetensors")

        tensors = load_file(str(combined))
        # The turbo's slots, none added or lost.
        assert {key.removeprefix("base_model.model.") for key in turbo_raw} == set(tensors)
        total = TURBO_RANK + 2
        for slot in sorted({key.rsplit(".lora_", 1)[0] for key in tensors}):
            rows, columns = TARGET_SHAPES[next(target for target in TARGET_SHAPES if slot.endswith(target))]
            assert tensors[f"{slot}.lora_A.default.weight"].shape == (total, columns)
            assert tensors[f"{slot}.lora_B.default.weight"].shape == (rows, total)
            expected = _raw_delta(turbo_raw, slot, 0.0625)
            if slot in USER_SLOTS:
                down, up = converted[slot]
                expected = expected + 0.5 * (up.float() @ down.float())
                torch.testing.assert_close(_delta(tensors, slot), expected, rtol=0, atol=0.02 * float(expected.abs().max()))
            else:
                # Not covered by the user file: the turbo alone, with the user's columns zero-padded.
                torch.testing.assert_close(_delta(tensors, slot), expected, rtol=1e-5, atol=1e-6)
                assert not tensors[f"{slot}.lora_A.default.weight"][TURBO_RANK:].any()
                assert not tensors[f"{slot}.lora_B.default.weight"][:, TURBO_RANK:].any()

    def test_the_metadata_alpha_is_the_total_rank_so_the_provider_multiplies_by_one(self, tmp_path):
        turbo = _write_turbo(tmp_path / "turbo.safetensors")
        user = _write_peft(tmp_path / "user.safetensors", {"blocks.0.attn.out_proj": (HIDDEN, HIDDEN)}, rank=2, metadata={"alpha": "2"})
        combined = combine_loras(turbo, 0.0625, [(user, 1.0)], tmp_path / "adapter.safetensors")

        with safe_open(str(combined), framework="pt") as reader:
            alpha = float(reader.metadata()["alpha"])
            rank = reader.get_slice("transformer_blocks.0.attn.to_q.lora_A.default.weight").get_shape()[0]
        assert alpha == rank == TURBO_RANK + 2
        assert 1.0 * alpha / rank == 1.0  # the provider's multiplier with turbo_lora_scale=1.0

    def test_the_turbo_factor_is_exactly_the_scale_and_ignores_the_files_alpha(self, tmp_path):
        for alpha in ("8", "128"):
            turbo = _write_turbo(tmp_path / f"turbo-{alpha}.safetensors", metadata={"alpha": alpha})
            combined = combine_loras(turbo, 0.0625, [], tmp_path / f"adapter-{alpha}.safetensors")
            tensors, raw = load_file(str(combined)), load_file(str(turbo))
            slot = "transformer_blocks.0.attn.to_q"
            assert tensors[f"{slot}.lora_B.default.weight"].float().equal(raw[f"base_model.model.{slot}.lora_B.default.weight"].float() * 0.0625)
            assert tensors[f"{slot}.lora_A.default.weight"].shape[0] == TURBO_RANK

    def test_a_user_files_scale_is_weight_times_alpha_over_rank_and_the_deltas_add_exactly(self, tmp_path):
        turbo = _write_turbo(tmp_path / "turbo.safetensors")
        first = _write_peft(tmp_path / "first.safetensors", {"blocks.0.attn.out_proj": (HIDDEN, HIDDEN)}, rank=4, metadata={"alpha": "2"})  # alpha / rank = 0.5
        second = _write_peft(
            tmp_path / "second.safetensors", {"blocks.0.attn.out_proj": (HIDDEN, HIDDEN), "blocks.0.mlp.fc2": (HIDDEN, FF)}, rank=2, metadata={"alpha": "2"}, seed=9
        )  # alpha / rank = 1
        slot = "transformer_blocks.0.attn.to_out.0"

        combined = load_file(str(combine_loras(turbo, 0.0625, [(first, 0.5), (second, 0.25)], tmp_path / "adapter.safetensors")))

        assert combined[f"{slot}.lora_A.default.weight"].shape[0] == TURBO_RANK + 4 + 2
        raw_first, raw_second = load_file(str(first)), load_file(str(second))
        turbo_part = _raw_delta(load_file(str(turbo)), slot, 0.0625)
        first_part = 0.5 * 0.5 * (raw_first["diffusion_model.blocks.0.attn.out_proj.lora_B.weight"] @ raw_first["diffusion_model.blocks.0.attn.out_proj.lora_A.weight"])
        second_part = 0.25 * 1.0 * (raw_second["diffusion_model.blocks.0.attn.out_proj.lora_B.weight"] @ raw_second["diffusion_model.blocks.0.attn.out_proj.lora_A.weight"])
        torch.testing.assert_close(_delta(combined, slot), turbo_part + first_part + second_part, rtol=1e-5, atol=1e-5)
        # The second file alone covers the feed-forward: the first's columns there stay zero.
        ff_slot = "transformer_blocks.0.ff.net.2"
        assert not combined[f"{ff_slot}.lora_B.default.weight"][:, TURBO_RANK : TURBO_RANK + 4].any()

    def test_every_key_is_one_the_vendored_provider_accepts(self, tmp_path):
        turbo = _write_turbo(tmp_path / "turbo.safetensors")
        user = _write_kohya(tmp_path / "user.safetensors", USER_MODULES, rank=2, alpha=1.0)
        pattern = _provider_key_pattern()
        for key in load_file(str(combine_loras(turbo, 0.0625, [(user, 1.0)], tmp_path / "adapter.safetensors"))):
            assert pattern.fullmatch(key), key

    @pytest.mark.parametrize("module", ["blocks.1.adaln_proj.linear", "final_layer.adaln_proj.linear", "time_embedder.proj_in"])
    def test_other_targets_are_refused(self, tmp_path, module):
        turbo = _write_turbo(tmp_path / "turbo.safetensors")
        shapes = {"blocks.0.attn.out_proj": (HIDDEN, HIDDEN), module: (6 * HIDDEN, HIDDEN) if "adaln" in module else (HIDDEN, 4)}
        user = _write_kohya(tmp_path / "user.safetensors", shapes, rank=2, alpha=1.0)
        with pytest.raises(ValueError):
            combine_loras(turbo, 0.0625, [(user, 1.0)], tmp_path / "adapter.safetensors")
        assert not (tmp_path / "adapter.safetensors").exists()

    def test_a_block_the_turbo_does_not_have_is_refused(self, tmp_path):
        turbo = _write_turbo(tmp_path / "turbo.safetensors", blocks=2)
        user = _write_peft(tmp_path / "user.safetensors", {"blocks.7.attn.out_proj": (HIDDEN, HIDDEN)}, rank=2, metadata={"alpha": "2"})
        with pytest.raises(ValueError, match="transformer_blocks.7.attn.to_out.0.*does not have"):
            combine_loras(turbo, 0.0625, [(user, 1.0)], tmp_path / "adapter.safetensors")

    def test_factors_of_the_wrong_size_are_refused(self, tmp_path):
        turbo = _write_turbo(tmp_path / "turbo.safetensors")
        user = _write_peft(tmp_path / "user.safetensors", {"blocks.0.attn.out_proj": (HIDDEN + 8, HIDDEN)}, rank=2, metadata={"alpha": "2"})
        with pytest.raises(ValueError, match="do not fit"):
            combine_loras(turbo, 0.0625, [(user, 1.0)], tmp_path / "adapter.safetensors")


def _tiny_slot_shapes() -> dict:
    """Return the slots of a two-block, one-refiner model with the test's projection shapes, as ``(inputs, outputs)``."""
    counts = {"transformer_blocks": 2, "token_refiner.refiner_blocks": 1}
    return {(family, index, target): (columns, rows) for family, count in counts.items() for index in range(count) for target, (rows, columns) in TARGET_SHAPES.items()}


class TestCombineWithoutTurbo:
    def test_covers_every_projection_at_the_users_rank(self, tmp_path, monkeypatch):
        from zvisiongenerator.utils.h3_lora import load_lora, pairs_from_state

        monkeypatch.setattr(h3_video, "_slot_shapes", _tiny_slot_shapes)
        user = _write_kohya(tmp_path / "user.safetensors", USER_MODULES, rank=2, alpha=1.0)
        converted = pairs_from_state(load_lora(user).state)

        tensors = load_file(str(combine_loras(None, 0.0625, [(user, 0.5)], tmp_path / "adapter.safetensors")))

        assert {key.rsplit(".lora_", 1)[0] for key in tensors} == {f"{family}.{index}.{target}" for family, index, target in _tiny_slot_shapes()}
        for slot in {key.rsplit(".lora_", 1)[0] for key in tensors}:
            assert tensors[f"{slot}.lora_A.default.weight"].shape[0] == 2
            if slot in USER_SLOTS:
                down, up = converted[slot]
                expected = 0.5 * (up.float() @ down.float())
                torch.testing.assert_close(_delta(tensors, slot), expected, rtol=0, atol=0.02 * float(expected.abs().max()))
            else:
                assert not tensors[f"{slot}.lora_A.default.weight"].any()

    def test_a_converted_folder_with_user_loras_gets_an_adapter_without_the_turbo(self, env, written, tmp_path, monkeypatch):
        monkeypatch.setattr(h3_video, "_slot_shapes", _tiny_slot_shapes)
        stock = _make_files(tmp_path / "stock")
        monkeypatch.setattr(h3_video, "snapshot_with", lambda files, download: stock.fl2va_dir.parent)
        user = _write_kohya(tmp_path / "user.safetensors", USER_MODULES, rank=2, alpha=1.0)
        folder = TestConvertedFolder._converted(tmp_path)

        model, _ = H3MlxVideoBackend().load_model(folder, preset=PRESET, lora=LORA, lora_scale=TURBO_SCALE, models_dir=env.tmp / "models", model_name="myh3", loras=[(str(user), 1.0)])
        H3MlxVideoBackend().text_to_video(model, "a fox", 64, 32, 22, 7, 8, str(tmp_path / "out.mp4"))

        adapter = load_file(str(env.loads[0]["turbo_lora_path"]))
        assert all(tensor.shape[0] == 2 for key, tensor in adapter.items() if key.endswith("lora_A.default.weight"))


class TestLoadWithUserLoras:
    def test_the_combined_adapter_is_passed_with_unit_scale_and_no_alpha_override(self, env, written, tmp_path):
        user = _write_kohya(tmp_path / "user.safetensors", USER_MODULES, rank=2, alpha=1.0)
        model = _load(env, loras=[(str(user), 0.5)])
        H3MlxVideoBackend().text_to_video(model, "a fox", 64, 32, 22, 7, 8, str(tmp_path / "out.mp4"))

        kwargs = env.loads[0]
        assert kwargs["turbo_lora_path"] != env.files.lora_file
        assert kwargs["turbo_lora_path"].is_file()
        assert kwargs["turbo_lora_alpha"] is None
        assert kwargs["turbo_lora_scale"] == 1.0

    def test_the_adapter_lives_as_long_as_the_model(self, env, tmp_path):
        user = _write_kohya(tmp_path / "user.safetensors", USER_MODULES, rank=2, alpha=1.0)
        model = _load(env, loras=[(str(user), 1.0)])
        adapter = model.turbo_lora_path
        assert adapter.is_file()
        del model
        gc.collect()
        assert not adapter.exists()

    def test_a_refused_lora_fails_before_the_encoder_is_converted_and_leaves_no_temporary_folder(self, env, tmp_path, monkeypatch):
        made = []
        real = h3_video.tempfile.mkdtemp
        monkeypatch.setattr(h3_video.tempfile, "mkdtemp", lambda **kwargs: made.append(real(**kwargs)) or made[-1])
        user = _write_kohya(tmp_path / "user.safetensors", {"blocks.1.adaln_proj.linear": (6 * HIDDEN, HIDDEN)}, rank=2, alpha=1.0)
        with pytest.raises(ValueError, match="transformer blocks and the token refiner only"):
            _load(env, loras=[(str(user), 1.0)])
        assert env.converts == []
        assert len(made) == 1 and not Path(made[0]).exists()


# ---- Settings from the preset ----------------------------------------------------------------------------------------

# What the pipeline got before the settings moved into the config: the fork's fps, shifts and LoRA strength, 17n + 5 frames.
SHIPPED_LOAD_ARGUMENTS = {"sigma_shift_video": 6.0, "sigma_shift_audio": 3.0, "turbo_lora_scale": 1.0, "stream_blocks": True, "memory_limit_gb": 16.0}


def _shipped_schedules() -> dict[int, H3Schedule]:
    from zvisiongenerator.utils.h3_preset import h3_mlx_load_options

    return h3_mlx_load_options("h3")["preset"].schedules


SHIPPED_SCHEDULES = _shipped_schedules()


def _shipped_load(env: SimpleNamespace, mode: str) -> Any:
    """Load the model from the options the packaged config produces on macOS, as a real run does."""
    from zvisiongenerator.utils.h3_preset import h3_mlx_load_options

    options = h3_mlx_load_options("h3")
    model, _ = H3MlxVideoBackend().load_model(MODEL_REF, mode=mode, models_dir=env.tmp / "models", **options)
    return model


class TestSettingsFromThePreset:
    def test_text_to_video_gets_the_shipped_arguments(self, env, written, tmp_path):
        H3MlxVideoBackend().text_to_video(_shipped_load(env, "t2v"), "a fox", 64, 32, 124, 7, 8, str(tmp_path / "out.mp4"))

        loaded = env.loads[0]
        assert loaded["checkpoint_dir"] == env.files.fl2va_dir
        assert loaded["transformer_dir"] == env.files.transformer_dir
        assert loaded["text_encoder_dir"] == env.tmp / "models" / "h3@mlx-te4"
        assert {key: loaded[key] for key in SHIPPED_LOAD_ARGUMENTS} == SHIPPED_LOAD_ARGUMENTS
        assert loaded["turbo_lora_alpha"] == 0.0625 * TURBO_RANK
        assert (loaded["low_memory"], loaded["load_vision"]) == (True, False)
        assert env.calls[0] == {
            "prompt": "a fox",
            "duration_seconds": 124 / 24,
            "num_inference_steps": 9,
            "seed": 7,
            "height": 32,
            "width": 64,
            "verbose": True,
        }

    def test_image_to_video_gets_the_shipped_arguments(self, env, written, tmp_path):
        H3MlxVideoBackend().image_to_video(_shipped_load(env, "i2v"), _image(tmp_path / "a.png", (64, 32)), "a fox", 64, 32, 124, 7, 4, str(tmp_path / "out.mp4"))

        call = env.staged[0]
        assert (call["frames"], call["schedule"], call["turbo_lora_scale"], list(call["anchors"])) == (124, SHIPPED_SCHEDULES[4], 1.0, ["first"])
        assert [image.size for image in call["images"]] == [(64, 32)]

    def test_extend_gets_the_shipped_arguments(self, env, written, tmp_path, monkeypatch):
        source = make_extend_source(path=tmp_path / "clip.mp4", width=64, height=32, frame_count=49)
        monkeypatch.setattr(h3_video, "read_source_tail", lambda _source, frames: np.zeros((frames, 32, 64, 3), dtype=np.uint8))
        monkeypatch.setattr(h3_video, "read_source_tail_audio", lambda _source, rate, frames: np.zeros((2, round(frames / 24 * rate)), dtype=np.float32))
        segment_dir = tmp_path / "segment"
        segment_dir.mkdir()

        H3MlxVideoBackend().extend_video(_shipped_load(env, "extend"), source, "the fox stops", extend_frames=51, seed=3, steps=8, segment_dir=segment_dir, audio_output=False)

        call = env.staged[0]
        assert (call["frames"], call["schedule"], call["turbo_lora_scale"], list(call["anchors"])) == (73, SHIPPED_SCHEDULES[8], 1.0, [])
        assert (call["seed"], call["height"], call["width"]) == (3, 32, 64)

    def test_a_changed_shift_reaches_the_pipeline(self, env, written, tmp_path):
        schedules = {4: H3Schedule(4, 6.0, 3.0), 8: H3Schedule(8, 5.0, 2.5)}
        model = _load(env, preset=dataclasses.replace(PRESET, schedules=schedules))

        H3MlxVideoBackend().text_to_video(model, "a fox", 64, 32, 22, 7, 8, str(tmp_path / "out.mp4"))
        H3MlxVideoBackend().text_to_video(model, "a fox", 64, 32, 22, 7, 4, str(tmp_path / "out.mp4"))

        assert [(kwargs["sigma_shift_video"], kwargs["sigma_shift_audio"]) for kwargs in env.loads] == [(5.0, 2.5), (6.0, 3.0)]

    def test_a_changed_forward_count_sets_the_sigma_grid(self, env, written, tmp_path):
        model = _load(env, preset=dataclasses.replace(PRESET, schedules={6: H3Schedule(10, 6.0, 3.0)}))

        H3MlxVideoBackend().text_to_video(model, "a fox", 64, 32, 22, 7, 6, str(tmp_path / "out.mp4"))

        assert env.calls[0]["num_inference_steps"] == 11

    @pytest.mark.parametrize("steps", [0, 1, 6, 12])
    def test_steps_outside_the_schedules_are_refused_before_a_pipeline_is_built(self, env, written, tmp_path, steps):
        with pytest.raises(ValueError, match=rf"MiniMax H3 runs 4 or 8 steps, got {steps}\."):
            H3MlxVideoBackend().text_to_video(_load(env), "a fox", 64, 32, 22, 7, steps, str(tmp_path / "out.mp4"))
        assert env.loads == []

    def test_steps_outside_the_schedules_are_refused_for_images_and_extension(self, env, written, tmp_path, monkeypatch):
        with pytest.raises(ValueError, match="runs 4 or 8 steps, got 6"):
            H3MlxVideoBackend().image_to_video(_load(env, mode="i2v"), _image(tmp_path / "a.png", (64, 32)), "a fox", 64, 32, 22, 7, 6, str(tmp_path / "out.mp4"))
        source = make_extend_source(path=tmp_path / "clip.mp4", width=64, height=32, frame_count=49)
        read = []
        monkeypatch.setattr(h3_video, "read_source_tail", lambda _source, frames: read.append(True))
        with pytest.raises(ValueError, match="runs 4 or 8 steps, got 6"):
            H3MlxVideoBackend().extend_video(_load(env, mode="extend"), source, "p", extend_frames=17, seed=3, steps=6, segment_dir=tmp_path, audio_output=False)
        assert env.loads == [] and read == []
