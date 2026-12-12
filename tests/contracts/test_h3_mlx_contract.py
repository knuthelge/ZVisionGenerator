"""Pin the vendored MiniMax H3 MLX fork that the macOS H3 backend calls.

The fork needs MLX, which Linux does not have, so almost everything here reads the vendored source as a syntax tree
without importing it. A failure after ``make update-h3-mlx`` means the fork changed a name, a signature or a behaviour
the backend relies on. The import checks at the end run only where MLX is installed.
"""

from __future__ import annotations

import ast
import re
import tomllib
from pathlib import Path

import pytest

from tests._paths import REPO_ROOT

ROOT = REPO_ROOT
PACKAGE = ROOT / "packages" / "minimax_h3_mlx"
MAKEFILE = ROOT / "Makefile"
BACKEND = ROOT / "zvisiongenerator" / "backends" / "mac" / "h3_video.py"

REMOVED_ENTRY_POINTS = ("generate_cli", "doctor", "cleanroom_smoke")


def _tree(name: str) -> ast.Module:
    return ast.parse((PACKAGE / name).read_text(encoding="utf-8"))


def _class(tree: ast.Module, name: str) -> ast.ClassDef:
    return next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == name)


def _function(scope: ast.Module | ast.ClassDef, name: str) -> ast.FunctionDef:
    return next(node for node in scope.body if isinstance(node, ast.FunctionDef) and node.name == name)


def _parameters(function: ast.FunctionDef) -> dict[str, ast.expr | None]:
    """Map every parameter name (``self`` and ``cls`` excluded) to its default node, or ``None`` when it has none."""
    args = function.args
    positional = [*args.posonlyargs, *args.args]
    defaults: list[ast.expr | None] = [None] * (len(positional) - len(args.defaults)) + list(args.defaults)
    result = {arg.arg: default for arg, default in zip(positional, defaults, strict=True)}
    result.update({arg.arg: default for arg, default in zip(args.kwonlyargs, args.kw_defaults, strict=True)})
    result.pop("self", None)
    result.pop("cls", None)
    return result


def _default(function: ast.FunctionDef, name: str) -> object:
    node = _parameters(function)[name]
    assert node is not None, f"{name} has no default"
    return ast.literal_eval(node)


def _assigned(tree: ast.Module, name: str) -> ast.expr:
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == name for target in node.targets):
            return node.value
    raise AssertionError(f"{name} is not assigned at module level")


def _makefile_commit() -> str:
    match = re.search(r"^H3_MLX_COMMIT\s*\?=\s*(\S+)\s*$", MAKEFILE.read_text(encoding="utf-8"), re.MULTILINE)
    assert match is not None, "Makefile defines no H3_MLX_COMMIT"
    return match.group(1)


def _pipeline_class() -> ast.ClassDef:
    return _class(_tree("pipeline.py"), "MiniMaxH3Pipeline")


# ---- Pipeline surface ------------------------------------------------------------------------------------------------


def test_from_pretrained_takes_the_arguments_the_backend_passes() -> None:
    parameters = _parameters(_function(_pipeline_class(), "from_pretrained"))
    expected = {
        "checkpoint_dir",
        "transformer_dir",
        "text_encoder_dir",
        "turbo_lora_path",
        "turbo_lora_alpha",
        "turbo_lora_scale",
        "sigma_shift_video",
        "sigma_shift_audio",
        "stream_blocks",
        "low_memory",
        "load_vision",
        "memory_limit_gb",
        "verbose",
    }
    assert expected <= set(parameters)
    assert parameters["checkpoint_dir"] is None, "checkpoint_dir is required"


def test_call_takes_the_arguments_the_backend_passes() -> None:
    parameters = _parameters(_function(_pipeline_class(), "__call__"))
    expected = {"prompt", "duration_seconds", "num_inference_steps", "seed", "height", "width", "verbose"}
    assert expected <= set(parameters)
    assert parameters["prompt"] is None, "prompt is required"


def test_low_memory_mode_refuses_images() -> None:
    """The reason image modes run through the staged path in ``h3_staged`` instead of the low-memory pipeline."""
    call = _function(_pipeline_class(), "__call__")
    guards = [
        node
        for node in ast.walk(call)
        if isinstance(node, ast.If)
        and any(
            isinstance(statement, ast.Raise) and isinstance(statement.exc, ast.Call) and isinstance(statement.exc.func, ast.Name) and statement.exc.func.id == "NotImplementedError"
            for statement in node.body
        )
    ]
    assert len(guards) == 1
    guard = ast.unparse(guards[0].test)
    assert "self._low_memory" in guard
    assert "images" in guard


def test_generation_result_fields() -> None:
    result = _class(_tree("pipeline.py"), "GenerationResult")
    fields = [node.target.id for node in result.body if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)]
    assert fields == ["video", "audio", "sample_rate", "fps", "seconds_per_step", "total_seconds", "block_cache_stats"]


# ---- Staged image path -----------------------------------------------------------------------------------------------
# ``h3_staged`` composes these pieces of the fork; each pin is a name, a signature or a ``self`` read it depends on.


def _self_reads(function: ast.FunctionDef) -> set[str]:
    """Return the attributes *function* reads from ``self``."""
    return {node.attr for node in ast.walk(function) if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "self" and isinstance(node.ctx, ast.Load)}


def _self_writes(function: ast.FunctionDef) -> set[str]:
    return {node.attr for node in ast.walk(function) if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "self" and isinstance(node.ctx, ast.Store)}


@pytest.mark.parametrize(
    ("name", "reads"),
    [
        ("_row_timestep_plan", set()),
        ("_encode_keyframes", {"_dit_config", "_video_config", "video_vae"}),
        ("_decode_video", {"_dit_config", "_video_config", "video_vae"}),
        ("_decode_audio", {"_audio_config", "audio_vae"}),
    ],
)
def test_the_pipeline_methods_the_staged_path_calls_read_only_the_attributes_it_supplies(name: str, reads: set[str]) -> None:
    assert _self_reads(_function(_pipeline_class(), name)) == reads


@pytest.mark.parametrize(
    ("name", "parameters"),
    [
        ("_row_timestep_plan", ["layout", "video_timesteps", "audio_timesteps"]),
        ("_encode_keyframes", ["images", "height", "width"]),
        ("_decode_video", ["rows", "num_latent_frames", "latent_height", "latent_width"]),
        ("_decode_audio", ["rows", "num_audio_latents"]),
    ],
)
def test_the_pipeline_methods_the_staged_path_calls_keep_their_signatures(name: str, parameters: list[str]) -> None:
    assert list(_parameters(_function(_pipeline_class(), name))) == parameters


def test_the_keyframe_constants() -> None:
    packing = _tree("packing.py")
    assert ast.literal_eval(_assigned(packing, "KEYFRAME_ENCODE_SEED")) == 42
    assert ast.literal_eval(_assigned(packing, "KEYFRAME_NOISE_AUG")) == 0.999


def _module_function(module: str, name: str) -> ast.FunctionDef:
    return _function(_tree(module), name)


@pytest.mark.parametrize(
    ("module", "name", "parameters"),
    [
        ("packing.py", "build_packed_sequence", ["text_token_tags", "num_latent_frames", "latent_height", "latent_width", "num_audio_latents", "patch_size", "keyframe_anchors"]),
        ("packing.py", "patchify_video_latents", ["latents", "patch_size"]),
        ("packing.py", "align_num_frames", ["num_frames"]),
        ("packing.py", "video_latent_num_frames", ["num_frames"]),
        ("packing.py", "audio_latent_num_frames", ["num_frames"]),
        ("load.py", "load_video_vae", ["model_dir", "strict"]),
        ("load.py", "load_audio_vae", ["model_dir", "strict"]),
        ("load.py", "read_video_vae_config", ["model_dir"]),
        ("load.py", "read_audio_vae_config", ["model_dir"]),
        (
            "streaming.py",
            "load_streaming_dit",
            ["model_dir", "turbo_lora_path", "turbo_lora_alpha", "turbo_lora_scale", "block_load_mode", "stream_block_group_size", "verbose"],
        ),
    ],
)
def test_the_functions_the_staged_path_calls_keep_their_signatures(module: str, name: str, parameters: list[str]) -> None:
    assert list(_parameters(_module_function(module, name))) == parameters


def test_the_modulation_cache_builds_from_a_block_provider() -> None:
    cache = _class(_tree("adaln.py"), "ModulationCache")
    assert list(_parameters(_function(cache, "build_streaming"))) == ["dit", "block_provider", "timesteps", "dtype"]


def test_the_scheduler_surface() -> None:
    scheduler = _class(_tree("scheduler.py"), "MiniMaxH3Scheduler")
    assert list(_parameters(_function(scheduler, "__init__"))) == ["shift"]
    assert list(_parameters(_function(scheduler, "set_timesteps"))) == ["num_inference_steps", "sigmas"]
    assert list(_parameters(_function(scheduler, "scale_noise"))) == ["sample", "timestep", "noise"]
    assert list(_parameters(_function(scheduler, "step"))) == ["model_output", "timestep", "sample"]


def test_the_transformer_call_takes_the_packed_arguments_in_order() -> None:
    call = _function(_class(_tree("dit.py"), "MiniMaxH3DiT"), "__call__")
    parameters = list(_parameters(call))
    assert parameters[:10] == ["video_latents", "audio_latents", "text_embeds", "timestep", "timestep_indices", "token_tags", "position_ids", "video_indices", "audio_indices", "text_indices"]
    assert {"modulation_cache", "block_provider"} <= set(parameters)


def test_the_text_encoder_surface() -> None:
    encoder = _class(_tree("text_encoder.py"), "MiniMaxH3TextEncoder")
    assert {"model_dir", "load_vision", "tokenizer_dir", "processor_dir", "stream_layers"} <= set(_parameters(_function(encoder, "__init__")))
    assert list(_parameters(_function(encoder, "build_request"))) == ["prompt", "images"]
    assert list(_parameters(_function(encoder, "_hidden_states"))) == ["input_ids", "position_ids", "inputs_embeds", "visual_pos_masks", "deepstack_visual_embeds"]
    assert {"language", "image_token_id", "_processor"} <= _self_writes(_function(encoder, "__init__"))


# ---- Audio track -----------------------------------------------------------------------------------------------------
# ``h3_staged`` encodes a track window with the audio VAE and holds it as clean conditioning audio rows.


def _audio_config_fields() -> dict[str, ast.expr | None]:
    config = _class(_tree("audio_vae.py"), "AudioVAEConfig")
    return {node.target.id: node.value for node in config.body if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)}


def test_the_audio_vae_encodes_a_mono_batch_to_the_posterior_mean_and_logs() -> None:
    encode = _function(_class(_tree("audio_vae.py"), "AudioVAE"), "encode")
    assert list(_parameters(encode)) == ["sample"]
    returned = [node.value for node in ast.walk(encode) if isinstance(node, ast.Return)]
    # (batch, latent_channels, frames), the layout `decode` takes back.
    assert [ast.unparse(value) for value in returned] == ["(mean.transpose(0, 2, 1), logs.transpose(0, 2, 1))"]
    assert "sample.shape[1] != 1" in ast.unparse(encode)


def test_the_audio_vae_config_carries_the_rate_and_the_latent_statistics() -> None:
    fields = _audio_config_fields()
    assert {"sampling_rate", "latents_mean", "latents_std", "latent_channels"} <= set(fields)
    assert ast.literal_eval(fields["sampling_rate"]) == 32000, "the track window is read at this rate"


def test_the_loaders_fill_the_audio_config_statistics_from_the_wrapper_config() -> None:
    for name in ("read_audio_vae_config", "load_audio_vae"):
        source = ast.unparse(_module_function("load.py", name))
        assert "latents_mean=tuple(wrapper.get('latents_mean', ()))" in source, name
        assert "latents_std=tuple(wrapper.get('latents_std', ()))" in source, name


def test_the_decode_undoes_the_normalisation_the_track_rows_apply() -> None:
    decode = ast.unparse(_function(_pipeline_class(), "_decode_audio"))
    assert "latents * std + mean" in decode
    assert "unpack_audio_tokens(rows, num_audio_latents)" in decode


def test_audio_rows_are_channel_major_with_one_batch_item_per_stereo_channel() -> None:
    packing = _tree("packing.py")
    assert ast.literal_eval(_assigned(packing, "AUDIO_CHANNELS")) == 2
    unpack = _function(packing, "unpack_audio_tokens")
    assert list(_parameters(unpack)) == ["rows", "num_audio_latents"]
    assert "rows.reshape(AUDIO_CHANNELS, num_audio_latents, rows.shape[-1])" in ast.unparse(unpack)


def test_the_packed_sequence_is_a_plain_dataclass_with_a_condition_audio_row_count() -> None:
    sequence = _class(_tree("packing.py"), "PackedSequence")
    assert [ast.unparse(decorator) for decorator in sequence.decorator_list] == ["dataclass"], "dataclasses.replace needs a dataclass that is not frozen"
    fields = {node.target.id: ast.unparse(node.annotation) for node in sequence.body if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)}
    assert fields["num_condition_audio_rows"] == "int"
    assert fields["num_condition_video_rows"] == "int"


# ---- Reference images ------------------------------------------------------------------------------------------------
# ``h3_staged`` builds the fork's ``PackedSequence`` itself for a clip with references, and relies on the encoder
# labelling each picture, references first, ``<Picture i>``.


def test_the_packed_sequence_fields_the_reference_layout_fills() -> None:
    sequence = _class(_tree("packing.py"), "PackedSequence")
    fields = [node.target.id for node in sequence.body if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)]
    assert fields == [
        "sequence_length",
        "position_ids",
        "token_tags",
        "video_indices",
        "audio_indices",
        "text_indices",
        "num_condition_video_rows",
        "num_condition_audio_rows",
    ]


def test_the_modality_tags_the_reference_layout_passes() -> None:
    config = _tree("config.py")
    assert (ast.literal_eval(_assigned(config, "TAG_VIDEO")), ast.literal_eval(_assigned(config, "TAG_AUDIO"))) == (0, 2)


def test_the_request_labels_every_picture_in_order_and_tags_its_block_as_video() -> None:
    build = ast.unparse(_function(_class(_tree("text_encoder.py"), "MiniMaxH3TextEncoder"), "build_request"))
    assert "for index in range(len(images))" in build
    assert "f'<Picture {index + 1}>: '" in build
    assert "token_tags += [TAG_TEXT] * len(label_ids) + [TAG_VIDEO] * len(vision_ids)" in build


def test_condition_audio_rows_run_at_timestep_one_and_are_not_stepped() -> None:
    plan = _function(_pipeline_class(), "_row_timestep_plan")
    (call,) = [node for node in ast.walk(plan) if isinstance(node, ast.Call) and ast.unparse(node.func) == "build_row_timesteps"]
    assert ast.unparse(call.args[-1]) == "1.0"
    rows = ast.unparse(_module_function("packing.py", "build_row_timesteps"))
    assert "rows[audio_idx[:n_cond_a]] = float(condition_audio_timestep)" in rows
    assert "rows[audio_idx[n_cond_a:]] = float(audio_timestep)" in rows


# ---- Turbo LoRA ------------------------------------------------------------------------------------------------------


def test_turbo_lora_targets() -> None:
    targets = ast.literal_eval(_assigned(_tree("turbo_lora.py"), "TARGETS"))
    assert targets == ("attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0", "ff.net.0.proj", "ff.net.2")


def test_turbo_lora_provider_signature() -> None:
    provider = _class(_tree("turbo_lora.py"), "TurboLoRAProvider")
    parameters = _parameters(_function(provider, "__init__"))
    assert list(parameters) == ["path", "num_blocks", "num_refiner_blocks", "hidden_size", "inner_dim", "ffn_hidden_size", "alpha", "scale"]


# ---- Text encoder converter ------------------------------------------------------------------------------------------


def test_quantize_text_encoder_convert_signature() -> None:
    function = _function(_tree("quantize_text_encoder.py"), "convert")
    assert list(_parameters(function)) == ["source", "output", "bits", "group_size", "num_layers"]
    assert [arg.arg for arg in function.args.args] == ["source", "output"]


# ---- Layout ----------------------------------------------------------------------------------------------------------


def _imports_of_the_package() -> list[tuple[str, str, int]]:
    """List ``(file, module, level)`` for each import of the package's own modules."""
    found: list[tuple[str, str, int]] = []
    for path in sorted(PACKAGE.glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom):
                if node.level == 1 and node.module:
                    found.append((path.name, node.module, 1))
                elif node.level == 0 and node.module and node.module.split(".")[0] == "minimax_h3_mlx":
                    found.append((path.name, node.module.removeprefix("minimax_h3_mlx.") if "." in node.module else "", 0))
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0] == "minimax_h3_mlx":
                        found.append((path.name, alias.name.removeprefix("minimax_h3_mlx.") if "." in alias.name else "", 0))
    return found


def test_package_imports_resolve_inside_the_vendored_copy() -> None:
    """The fork's absolute imports use ``minimax_h3_mlx``, so the files, the removed entry points and the license stay as vendored."""
    for name in ("__init__.py", "pipeline.py", "turbo_lora.py", "quantize_text_encoder.py", "release_assets.json", "LICENSE"):
        assert (PACKAGE / name).is_file(), name
    for name in REMOVED_ENTRY_POINTS:
        assert not (PACKAGE / f"{name}.py").exists(), name
    assert "Apache License" in (PACKAGE / "LICENSE").read_text(encoding="utf-8")
    imports = _imports_of_the_package()
    assert any(level == 0 for _file, _module, level in imports), "the fork imports itself under the vendored name"
    assert imports, "the fork imports its own modules"
    for file, module, _level in imports:
        if not module:
            continue
        head = module.split(".")[0]
        assert (PACKAGE / f"{head}.py").is_file() or (PACKAGE / head).is_dir(), f"{file} imports {module}"
        assert head not in REMOVED_ENTRY_POINTS, f"{file} imports the removed {head}"


# ---- Pin and packaging -----------------------------------------------------------------------------------------------


def _backend_commit() -> str:
    for node in ast.parse(BACKEND.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == "H3_MLX_COMMIT" and node.value is not None:
            return ast.literal_eval(node.value)
        if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "H3_MLX_COMMIT" for target in node.targets):
            return ast.literal_eval(node.value)
    raise AssertionError("the macOS backend defines no H3_MLX_COMMIT")


def test_makefile_commit_matches_the_pin() -> None:
    commit = _makefile_commit()
    assert re.fullmatch(r"[0-9a-f]{40}", commit)
    assert commit == _backend_commit()


def test_packaging_declares_the_vendored_package_and_its_dependency() -> None:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert "packages/minimax_h3_mlx" in pyproject["tool"]["hatch"]["build"]["targets"]["wheel"]["packages"]
    assert "mlx-vlm==0.6.10; sys_platform == 'darwin'" in pyproject["project"]["dependencies"]


# ---- Import checks (macOS only) --------------------------------------------------------------------------------------


def test_imported_staged_path_dependencies() -> None:
    pytest.importorskip("mlx.core")
    import inspect

    from minimax_h3_mlx.load import load_audio_vae, load_video_vae, read_audio_vae_config, read_video_vae_config
    from minimax_h3_mlx.packing import KEYFRAME_ENCODE_SEED, KEYFRAME_NOISE_AUG, build_packed_sequence
    from minimax_h3_mlx.pipeline import MiniMaxH3Pipeline
    from minimax_h3_mlx.streaming import load_streaming_dit

    assert (KEYFRAME_ENCODE_SEED, KEYFRAME_NOISE_AUG) == (42, 0.999)
    for function, module, name in (
        (load_video_vae, "load.py", "load_video_vae"),
        (load_audio_vae, "load.py", "load_audio_vae"),
        (read_video_vae_config, "load.py", "read_video_vae_config"),
        (read_audio_vae_config, "load.py", "read_audio_vae_config"),
        (build_packed_sequence, "packing.py", "build_packed_sequence"),
        (load_streaming_dit, "streaming.py", "load_streaming_dit"),
    ):
        assert list(inspect.signature(function).parameters) == list(_parameters(_module_function(module, name)))
    for name in ("_row_timestep_plan", "_encode_keyframes", "_decode_video", "_decode_audio"):
        assert list(inspect.signature(getattr(MiniMaxH3Pipeline, name)).parameters)[1:] == list(_parameters(_function(_pipeline_class(), name)))


def test_mlx_vlm_vision_sanitize_moves_the_patch_embedding_to_the_mlx_layout_and_keeps_that_layout() -> None:
    """The text-encoder copy holds the checkpoint's PyTorch conv layout; ``VisionModel.sanitize`` converts it at load time."""
    mx = pytest.importorskip("mlx.core")
    pytest.importorskip("mlx_vlm")
    import inspect

    from mlx_vlm.models.qwen3_vl.config import VisionConfig
    from mlx_vlm.models.qwen3_vl.vision import VisionModel

    assert list(inspect.signature(VisionModel.sanitize).parameters) == ["self", "weights"]
    assert isinstance(inspect.getattr_static(VisionConfig, "from_dict"), classmethod)
    # sanitize reads no model state.
    torch_layout = mx.zeros((8, 3, 2, 16, 16))
    key = "patch_embed.proj.weight"
    (moved,) = VisionModel.sanitize(None, {key: torch_layout}).values()
    assert moved.shape == (8, 2, 16, 16, 3)
    (kept,) = VisionModel.sanitize(None, {key: moved}).values()
    assert kept.shape == (8, 2, 16, 16, 3)


def test_mlx_vlm_rope_index_and_vision_call_signatures() -> None:
    pytest.importorskip("mlx.core")
    pytest.importorskip("mlx_vlm")
    import inspect

    from mlx_vlm.models.qwen3_vl.language import LanguageModel
    from mlx_vlm.models.qwen3_vl.vision import VisionModel

    assert list(inspect.signature(LanguageModel.get_rope_index).parameters) == ["self", "input_ids", "image_grid_thw", "video_grid_thw", "attention_mask"]
    assert list(inspect.signature(VisionModel.__call__).parameters)[:3] == ["self", "hidden_states", "grid_thw"]


def test_the_pil_image_processor_loads_without_torchvision_and_reads_keyframes(tmp_path: Path) -> None:
    """The release's processor config names the fast class, which needs torchvision; ``backend="pil"`` picks the PIL class."""
    pytest.importorskip("transformers")
    pytest.importorskip("PIL")
    import json

    from PIL import Image
    from transformers import AutoImageProcessor

    config = {
        "size": {"longest_edge": 16777216, "shortest_edge": 65536},
        "patch_size": 16,
        "temporal_patch_size": 2,
        "merge_size": 2,
        "image_mean": [0.5, 0.5, 0.5],
        "image_std": [0.5, 0.5, 0.5],
        "processor_class": "Qwen3VLProcessor",
        "image_processor_type": "Qwen2VLImageProcessorFast",
    }
    (tmp_path / "preprocessor_config.json").write_text(json.dumps(config), encoding="utf-8")

    processor = AutoImageProcessor.from_pretrained(str(tmp_path), backend="pil")
    processed = processor(images=[Image.new("RGB", (576, 320), (10, 20, 30))], return_tensors="np")

    assert processor.merge_size == 2
    assert processed["image_grid_thw"].tolist() == [[1, 20, 36]]
    assert processed["pixel_values"].shape == (20 * 36, 3 * 2 * 16 * 16)


def test_imported_audio_track_dependencies() -> None:
    pytest.importorskip("mlx.core")
    import dataclasses
    import inspect

    import numpy as np
    from minimax_h3_mlx.audio_vae import AudioVAE, AudioVAEConfig
    from minimax_h3_mlx.packing import AUDIO_CHANNELS, PackedSequence, build_packed_sequence
    from minimax_h3_mlx.pipeline import MiniMaxH3Pipeline
    from minimax_h3_mlx.scheduler import MiniMaxH3Scheduler
    from minimax_h3_mlx.text_encoder import MiniMaxH3TextEncoder

    assert AUDIO_CHANNELS == 2
    assert list(inspect.signature(AudioVAE.encode).parameters) == ["self", "sample"]
    assert list(inspect.signature(MiniMaxH3TextEncoder.encode).parameters) == ["self", "prompt", "images"]
    config_fields = {field.name for field in dataclasses.fields(AudioVAEConfig)}
    assert {"sampling_rate", "latents_mean", "latents_std", "latent_channels"} <= config_fields
    assert AudioVAEConfig().sampling_rate == 32000
    assert dataclasses.is_dataclass(PackedSequence) and not PackedSequence.__dataclass_params__.frozen

    # A layout whose audio rows are all held: `replace` keeps the rest, and the timestep table gains the held level 1.0.
    layout = build_packed_sequence(np.array([1, 1]), 2, 4, 4, 3, (1, 2, 2), ())
    held = dataclasses.replace(layout, num_condition_audio_rows=AUDIO_CHANNELS * 3)
    assert (held.num_condition_audio_rows, held.sequence_length) == (6, layout.sequence_length)
    scheduler = MiniMaxH3Scheduler(shift=6.0)
    scheduler.set_timesteps(4)
    table, _plan = MiniMaxH3Pipeline._row_timestep_plan(None, held, scheduler.timesteps, scheduler.timesteps)
    assert 1.0 in table.tolist()
    assert 1.0 not in MiniMaxH3Pipeline._row_timestep_plan(None, layout, scheduler.timesteps, scheduler.timesteps)[0].tolist()


# ---- Extend tail -----------------------------------------------------------------------------------------------------
# ``h3_staged`` encodes an Extend's 22 frames with the video VAE, pins the 7 latent frames in the window's first rows, and holds the
# first 37 audio latents of each channel; the fork's timestep plan treats the leading rows of each block as the held ones.


def test_the_video_vae_encodes_a_clip_to_moments_with_the_latent_frames_on_axis_two() -> None:
    encode = _function(_class(_tree("video_vae.py"), "VideoVAE"), "encode")
    assert list(_parameters(encode)) == ["x"]
    returned = [node.value for node in ast.walk(encode) if isinstance(node, ast.Return)]
    assert [ast.unparse(value) for value in returned] == ["moments.transpose(0, 4, 1, 2, 3)"]


def test_the_pixel_statistics_the_tail_encode_normalises_with() -> None:
    packing = _tree("packing.py")
    assert ast.literal_eval(_assigned(packing, "PIXEL_MEAN")) == (0.485, 0.456, 0.406)
    assert ast.literal_eval(_assigned(packing, "PIXEL_STD")) == (0.229, 0.224, 0.225)


def test_the_timestep_plan_pins_the_leading_rows_of_each_block_as_conditioning() -> None:
    rows = ast.unparse(_module_function("packing.py", "build_row_timesteps"))
    assert "rows[video_idx[:n_cond_v]] = float(condition_video_timestep)" in rows
    assert "n_cond_v = layout.num_condition_video_rows" in rows
    assert "n_cond_a = layout.num_condition_audio_rows" in rows
    plan = ast.unparse(_function(_pipeline_class(), "_row_timestep_plan"))
    assert "max(float(t), KEYFRAME_NOISE_AUG)" in plan


def test_the_scheduler_mixes_a_conditioning_sample_with_noise_as_t_times_the_sample() -> None:
    scale = ast.unparse(_function(_class(_tree("scheduler.py"), "MiniMaxH3Scheduler"), "scale_noise"))
    assert "float(t32) * sample + float(np.float32(1.0) - t32) * noise" in scale


def test_the_tail_is_22_frames_and_the_fork_counts_7_latent_frames_and_37_audio_latents_for_it() -> None:
    pytest.importorskip("mlx.core")
    import numpy as np
    from minimax_h3_mlx.packing import align_num_frames, audio_latent_num_frames, video_latent_num_frames

    from zvisiongenerator.backends.mac.h3_staged import TAIL_AUDIO_LATENTS, TAIL_LATENT_FRAMES
    from zvisiongenerator.utils.h3_memory import H3_TAIL_FRAMES

    assert (H3_TAIL_FRAMES, TAIL_LATENT_FRAMES, TAIL_AUDIO_LATENTS) == (22, 7, 37)
    assert (align_num_frames(22), video_latent_num_frames(22), audio_latent_num_frames(22)) == (22, 7, 37)
    # An Extend's window of 22 + 17k frames is already on the grid.
    assert [align_num_frames(22 + 17 * count) for count in range(1, 4)] == [39, 56, 73]
    assert np.array_equal([video_latent_num_frames(39), audio_latent_num_frames(39)], [12, 65])


def _decode_calls(statements: list[ast.stmt]) -> list[str]:
    """Return the arguments of every ``self._decode_video(...)`` call inside *statements*, one source line each."""
    return [
        ", ".join(ast.unparse(arg) for arg in node.args) for statement in statements for node in ast.walk(statement) if isinstance(node, ast.Call) and ast.unparse(node.func) == "self._decode_video"
    ]


def test_the_low_memory_pipeline_the_app_runs_ends_in_the_decode_the_backend_shadows() -> None:
    """The backend keeps the last 7 latent frames of a text-to-video clip by shadowing ``_decode_video`` on the pipeline instance.

    Text to video without a track or pictures runs the fork's low-memory pipeline, which returns no latents. Its decode is
    called through ``self`` with the whole clip's normalised rows (the conditioning rows of an image mode already cut off), so a
    wrapper set on the instance sees them. The decode reads the channel count and the patch from the instance's configs.
    """
    call = _function(_pipeline_class(), "__call__")
    (branch,) = [node for node in ast.walk(call) if isinstance(node, ast.If) and ast.unparse(node.test) == "self._low_memory" and _decode_calls(node.body)]
    assert "video_rows = mx.array(np.array(video_rows[n_cond_v:]), dtype=mx.float32)" in [ast.unparse(statement) for statement in branch.body]
    assert _decode_calls(branch.body) == ["video_rows, num_latent_frames, latent_height, latent_width"]
    assert _decode_calls(branch.orelse) == ["video_rows[n_cond_v:], num_latent_frames, latent_height, latent_width"]
    decode = _function(_pipeline_class(), "_decode_video")
    assert list(_parameters(decode)) == ["rows", "num_latent_frames", "latent_height", "latent_width"]
    assert "unpatchify_video_tokens(rows, num_latent_frames, latent_height, latent_width, cfg.latent_channels, self._dit_config.patch_size)" in ast.unparse(decode)


# ---- Encoder-only video VAE ------------------------------------------------------------------------------------------
# ``h3_video_encoder`` builds the fork's ``VideoVAE``, drops its decoder and loads only the encoder tensors. It mirrors ``load_video_vae``
# (the config, the layout change of 5-D conv weights on the CPU stream, float32 weights, default tiling), so each piece it relies on is pinned.


def _video_vae() -> ast.ClassDef:
    return _class(_tree("video_vae.py"), "VideoVAE")


def test_the_video_vae_is_built_from_its_config_and_holds_the_four_parts_the_encoder_load_splits() -> None:
    init = _function(_video_vae(), "__init__")
    assert list(_parameters(init)) == ["config"]
    assert {"config", "encoder", "decoder", "quant_conv", "post_quant_conv"} <= _self_writes(init)


def test_encoding_never_reads_the_decoder_or_its_post_quant_conv() -> None:
    video_vae = _video_vae()
    for name in ("encode", "_encode_clip"):
        assert not {"decoder", "post_quant_conv"} & _self_reads(_function(video_vae, name)), name
    assert list(_parameters(_function(video_vae, "encode"))) == ["x"]
    assert list(_parameters(_function(video_vae, "_encode_clip"))) == ["x"]


def test_the_video_vae_tiles_its_encode_by_default() -> None:
    """The encoder-only load changes no tiling setting, so the defaults are what encodes run under."""
    defaults = {
        node.targets[0].attr: ast.literal_eval(node.value)
        for node in ast.walk(_function(_video_vae(), "__init__"))
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Attribute) and node.targets[0].attr.startswith(("use_tiling", "tile_sample_min"))
    }
    assert defaults == {"use_tiling": True, "tile_sample_min_height": 256, "tile_sample_min_width": 256, "tile_sample_min_overlap_height": 64, "tile_sample_min_overlap_width": 64}


def test_the_chunked_decode_mirrors_the_forks_chunk_loop_and_picture_arithmetic() -> None:
    """``h3_decode`` copies ``VideoVAE.decode``'s chunk loop and the pipeline's post-process, so each piece it relies on is pinned.

    It calls the VAE's ``_decode_clip`` and ``_blend`` itself and reads the chunking attributes the fork derives in ``__init__``;
    the frames are only bit for bit the fork's while the loop and the arithmetic stay as they are.
    """
    video_vae = _video_vae()
    decode = _function(video_vae, "decode")
    assert list(_parameters(decode)) == ["z"]
    assert {"config", "tokens_chunk_size", "token_overlap", "frame_pre_padding", "frame_overlap", "_decode_clip", "_blend"} <= _self_reads(decode)
    assert {"tokens_chunk_size", "token_overlap", "frame_overlap", "frame_pre_padding"} <= _self_writes(_function(video_vae, "__init__"))
    assert list(_parameters(_function(video_vae, "_decode_clip"))) == ["z"]
    assert list(_parameters(_function(video_vae, "_blend"))) == ["a", "b", "blend_extent", "axis"]
    source = ast.unparse(decode)
    assert "self._blend(overlap, chunk, self.frame_overlap, axis=1)" in source
    assert "self._decode_clip(z[:, start:start + chunk_tokens + self.token_overlap])" in source
    assert "chunk[:, self.frame_pre_padding:]" in source
    assert "(num_tokens + pad_tokens) // chunk_tokens - int(token_drop > 0)" in source
    # The rest of the plan the copy repeats: channels-last latents, the pad with repeats of the last latent frame, the two parts of a clip, the overlap that is carried on, the minimum and the trailing trim.
    for statement in (
        "z = z.transpose(0, 2, 3, 4, 1)",
        "token_drop = self.config.token_drop",
        "ratio_t = self.config.temporal_compression_ratio",
        "num_tokens = z.shape[1] + token_drop",
        "pad_tokens = -num_tokens % chunk_tokens",
        "minimum = 2 * chunk_tokens - token_drop",
        "mx.broadcast_to(z[:, -1:], (z.shape[0], pad_tokens, *z.shape[2:]))",
        "for j in range(int(token_drop > 0) + 1):",
        "chunk = clip[:, frame_start:frame_start + chunk_num_frames]",
        "overlap = chunk",
        "decoded.append(overlap)",
        "intra_tail = self.config.clip_length % ratio_t",
        "before_pad = z.shape[1] - pad_tokens",
        "intra_tail if intra_tail and (before_pad + k) % chunk_tokens == 0 else ratio_t",
        "out = out[:, :-pad_frames]",
    ):
        assert statement in source, statement

    pipeline = ast.unparse(_function(_pipeline_class(), "_decode_video"))
    for statement in (
        "latents = latents * std + mean",
        "latents.astype(mx.float32)",
        "frames = frames * pixel_std + pixel_mean",
        "np.clip(frames, 0.0, 1.0)",
        "(frames * 255.0 + 0.5).astype(np.uint8)",
        "np.array(PIXEL_MEAN, np.float32).reshape(1, 3, 1, 1, 1)",
        "np.array(PIXEL_STD, np.float32).reshape(1, 3, 1, 1, 1)",
        "np.clip(frames, 0.0, 1.0)[0].transpose(1, 2, 3, 0)",
        "np.array(self.video_vae.decode(latents.astype(mx.float32)))",
    ):
        assert statement in pipeline, statement


def test_video_vae_weights_load_the_way_the_encoder_only_load_mirrors() -> None:
    source = ast.unparse(_module_function("load.py", "load_video_vae"))
    # 5-D conv weights move from torch's (C_out, C_in, kD, kH, kW) to channels-last, one at a time on the CPU stream.
    assert "tensor.ndim == 5" in source
    assert "tensor.transpose(0, 2, 3, 4, 1)" in source
    assert "mx.stream(mx.cpu)" in source
    # The weights keep the checkpoint's dtype (float32), and the module's own parameter names are the checkpoint's.
    assert ".astype(" not in source
    assert "tree_flatten(model.parameters())" in source
    assert "model.update(tree_unflatten(" in source


def test_load_video_vae_and_read_video_vae_config_build_the_same_config() -> None:
    """The encoder-only load takes its config from ``read_video_vae_config``; ``load_video_vae`` builds the same one inline."""

    def config_keywords(function: ast.FunctionDef) -> list[str | None]:
        (call,) = [node for node in ast.walk(function) if isinstance(node, ast.Call) and ast.unparse(node.func) == "VideoVAEConfig"]
        return [keyword.arg for keyword in call.keywords]

    assert config_keywords(_module_function("load.py", "load_video_vae")) == config_keywords(_module_function("load.py", "read_video_vae_config"))


def test_imported_encoder_only_load_dependencies() -> None:
    pytest.importorskip("mlx.core")
    import inspect

    from minimax_h3_mlx.video_vae import VideoVAE

    assert list(inspect.signature(VideoVAE.__init__).parameters)[1:] == ["config"]
    assert list(inspect.signature(VideoVAE.encode).parameters)[1:] == ["x"]
