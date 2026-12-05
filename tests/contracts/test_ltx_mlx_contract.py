"""Pin the vendored LTX MLX internals that ``backends/mac/video.py`` relies on.

Introspection, plus a few tiny-array shape checks: no weights are loaded, and a pipeline is only constructed from an empty folder. A failure here after
``make update-ltx`` means upstream changed a name or signature the macOS video backend calls.
"""

from __future__ import annotations

import sys
import dataclasses
import inspect
import re
from types import SimpleNamespace

import pytest

if sys.platform != "darwin":
    pytest.skip("MLX is only available on macOS", allow_module_level=True)

from ltx_core_mlx.components.patchifiers import AudioPatchifier, VideoLatentPatchifier, compute_video_latent_shape, snap_output_dimensions  # noqa: E402
from ltx_core_mlx.conditioning.types import VideoConditionByKeyframeIndex, VideoConditionByLatentIndex  # noqa: E402
from ltx_core_mlx.model.audio_vae import encode_audio  # noqa: E402
from ltx_core_mlx.text_encoders.gemma.encoders import encoder_configurator  # noqa: E402
from ltx_core_mlx.model.transformer.model import X0Model  # noqa: E402
from ltx_core_mlx.model.video_vae.video_vae import (  # noqa: E402
    VideoDecoder as VaeVideoDecoder,
    VideoEncoder as VaeVideoEncoder,
    _compute_decode_tiling,
    _ffmpeg_sink,
    decode_cache_limit,
    stream_chunks_to_ffmpeg,
)
from ltx_core_mlx.utils.audio import AudioData, load_audio  # noqa: E402
from ltx_core_mlx.utils.positions import compute_audio_positions, compute_audio_token_count, compute_video_positions  # noqa: E402
from ltx_pipelines_mlx import A2VidDistilledPipeline, BasePipeline, DistilledPipeline  # noqa: E402
from ltx_pipelines_mlx.distilled import ANCESTRAL_ETA, ANCESTRAL_NOISE_SEED_OFFSET, ANCESTRAL_S_NOISE, Stage1Result  # noqa: E402
from ltx_pipelines_mlx.extend_distilled import carry_audio_tokens, fit_audio_latent  # noqa: E402
from ltx_pipelines_mlx.retake import encode_video_tensor  # noqa: E402
from ltx_pipelines_mlx.scheduler import DISTILLED_SIGMAS, LTX_2_5_DISTILLED_SIGMAS, LTX_2_5_STAGE_2_DISTILLED_SIGMAS, STAGE_2_SIGMAS, shorten_schedule  # noqa: E402
from ltx_pipelines_mlx.utils._orchestration import combined_image_conditionings  # noqa: E402
from ltx_pipelines_mlx.utils.args import ImageConditioningInput, resolve_frame_indices  # noqa: E402
from ltx_pipelines_mlx.utils.blocks import AudioConditioner, AudioDecoder, ImageConditioner, PromptEncoder, VideoDecoder as VideoDecoderBlock, _video_vae_names  # noqa: E402
from ltx_pipelines_mlx.utils.generation import is_ltx25_pack  # noqa: E402
from ltx_pipelines_mlx.utils.helpers import create_noised_state  # noqa: E402
from ltx_pipelines_mlx.utils.media_io import video_preprocess  # noqa: E402
from ltx_pipelines_mlx.utils.samplers import _ancestral_euler_denoising_loop, denoise_loop, euler_ancestral_denoising_loop  # noqa: E402
from ltx_pipelines_mlx.utils.stepwise import StepwisePreview  # noqa: E402


from ltx_pipelines_mlx.ti2vid_two_stages import TI2VidTwoStagesPipeline  # noqa: E402
from zvisiongenerator.utils.model_metadata import builtin_aliases
from zvisiongenerator.utils.ltx_facts import ltx_gemma_repo_id, ltx_load_options  # noqa: E402
from zvisiongenerator.backends.mac.video import _encoder_tiling, _upscale_stage1  # noqa: E402
from zvisiongenerator.utils.video_upscale import MAX_LTX_UPSCALE_STEPS  # noqa: E402
from zvisiongenerator.utils.model_files import ltx_mlx_bundled_text_encoder, ltx_mlx_transformer_file, ltx_mlx_upsampler_file, ltx_mlx_video_decoder_file  # noqa: E402


def _params(fn) -> dict[str, inspect.Parameter]:
    return dict(inspect.signature(fn).parameters)


def _assert_params(fn, *names: str) -> None:
    missing = [name for name in names if name not in _params(fn)]
    assert not missing, f"{fn.__qualname__} does not accept {missing}"


def _assert_keyword_only(fn, *names: str) -> None:
    params = _params(fn)
    for name in names:
        assert name in params, f"{fn.__qualname__} does not accept {name}"
        assert params[name].kind is inspect.Parameter.KEYWORD_ONLY, f"{fn.__qualname__} takes {name} positionally"


# Signature pins, one row per callable. Each row is what ``backends/mac/video.py`` or ``utils/model_files`` passes or reads.

# (callable, names it must accept)
ACCEPTED_PARAMS = [
    (BasePipeline.__init__, ("model_dir", "low_memory", "low_ram_streaming", "gemma_model_id")),
    (DistilledPipeline.__init__, ("model_dir", "low_memory", "low_ram_streaming", "gemma_model_id")),
    (DistilledPipeline.generate_and_save, ("prompt", "output_path", "height", "width", "num_frames", "frame_rate", "seed", "stage1_steps", "image", "images")),
    (A2VidDistilledPipeline.__init__, ("model_dir", "low_memory", "low_ram_streaming", "gemma_model_id")),
    (DistilledPipeline._stage1, ("prompt", "height", "width", "num_frames", "frame_rate", "seed", "stage1_steps", "image", "resume")),
    (DistilledPipeline.generate_two_stage, ("prompt", "height", "width", "num_frames", "frame_rate", "seed", "stage1_steps")),
    (DistilledPipeline._stage2, ("stage1", "video_upscaled", "num_frames", "frame_rate", "seed", "stage2_steps", "extra_conditionings")),
    (ImageConditioner.resolve_crf, ("images",)),
    (denoise_loop, ("model", "video_state", "audio_state", "video_text_embeds", "audio_text_embeds", "sigmas", "on_step")),
    (create_noised_state, ("base_shape", "conditionings", "spatial_dims", "positions", "seed", "sigma", "initial_latent", "legacy_scalar_blend", "frozen")),
    (euler_ancestral_denoising_loop, ("sigmas", "video_state", "audio_state", "stepper", "transformer", "video_text_embeds", "audio_text_embeds")),
    (compute_video_latent_shape, ("num_frames", "height", "width")),
    (compute_video_positions, ("num_frames", "height", "width", "frame_rate")),
    (compute_audio_token_count, ("num_video_frames", "frame_rate")),
    (compute_audio_positions, ("num_tokens",)),
    (load_audio, ("path", "target_sample_rate", "start_time", "max_duration", "mono")),
]

# (callable, names that must be keyword-only)
KEYWORD_ONLY_PARAMS = [
    (BasePipeline._decode_and_save_video, ("frame_rate", "seed")),
    (BasePipeline._stepwise_hook, ("stage",)),
    (DistilledPipeline.generate_and_save, ("frame_rate", "seed", "stage1_steps", "image", "images")),
    (DistilledPipeline.generate_two_stage, ("frame_rate", "seed", "stage1_steps", "stage2_steps", "stage1")),
    (DistilledPipeline._stage2, ("num_frames", "frame_rate", "seed", "stage2_steps", "extra_conditionings")),
    (PromptEncoder.__call__, ("free_after",)),
    (ImageConditioner.__call__, ("free_after",)),
    (AudioConditioner.__call__, ("free_after",)),
    (StepwisePreview.bind, ("stage",)),
    (combined_image_conditionings, ("enc_h", "enc_w", "spatial_dims", "video_encoder", "frame_rate")),
    (shorten_schedule, ("keep",)),
    (euler_ancestral_denoising_loop, ("noise_seed", "on_step")),
    (snap_output_dimensions, ("two_stage",)),
]

# (callable, slice of its parameter names, the names there)
EXACT_PARAMS = [
    (BasePipeline._pre_denoise_flush, slice(None), ("video_state", "audio_state")),
    (BasePipeline._decode_and_save_video, slice(1, 4), ("video_latent", "audio_latent", "output_path")),
    (BasePipeline._load_decoders, slice(None), ("self",)),
    (DistilledPipeline._stage1_video_conditionings, slice(None), ("self", "spatial_dims")),
    (DistilledPipeline._stage1_audio_state, slice(None), ("self", "audio_shape", "audio_positions", "spatial_dims", "seed")),
    (DistilledPipeline._stage2_audio_state, slice(None), ("self", "audio_tokens", "audio_positions", "spatial_dims", "seed", "sigma")),
    (DistilledPipeline._stage2, slice(None, 3), ("self", "stage1", "video_upscaled")),
    (is_ltx25_pack, slice(None), ("model_dir",)),
    (VideoConditionByLatentIndex.__init__, slice(1, 4), ("frame_indices", "clean_latent", "strength")),
    (encode_video_tensor, slice(None), ("encoder", "video_tensor")),
    (video_preprocess, slice(None, 3), ("frames", "height", "width")),
    (encode_audio, slice(None, 4), ("waveform", "sample_rate", "encoder", "processor")),
    (fit_audio_latent, slice(None), ("audio_latent", "audio_tokens")),
    (carry_audio_tokens, slice(None, 2), ("frame_rate", "carry_pixel_frames")),
    (VideoDecoderBlock.load, slice(None), ("self",)),
    (AudioDecoder.__call__, slice(None), ("self", "audio_latent")),
    (AudioPatchifier.patchify, slice(None), ("self", "latent")),
    (VaeVideoDecoder.tiled_decode, slice(None), ("self", "latent", "tiling_config")),
    (VaeVideoEncoder.tiled_encode, slice(None), ("self", "video", "tiling_config")),
    (_compute_decode_tiling, slice(None), ("latent_shape", "frame_rate", "budget_bytes")),
    (decode_cache_limit, slice(None), ()),
    (stream_chunks_to_ffmpeg, slice(None), ("chunks", "proc")),
    (_ffmpeg_sink, slice(None), ("cmd",)),
]


def _row_id(value: object) -> str | None:
    return getattr(value, "__qualname__", None) if callable(value) else None


@pytest.mark.parametrize(("fn", "names"), ACCEPTED_PARAMS, ids=_row_id)
def test_the_callable_accepts_the_names_the_backend_passes(fn, names):
    _assert_params(fn, *names)


@pytest.mark.parametrize(("fn", "names"), KEYWORD_ONLY_PARAMS, ids=_row_id)
def test_the_callable_takes_these_names_as_keywords_only(fn, names):
    _assert_keyword_only(fn, *names)


@pytest.mark.parametrize(("fn", "where", "names"), EXACT_PARAMS, ids=_row_id)
def test_the_callable_keeps_its_parameter_order(fn, where, names):
    assert list(_params(fn))[where] == list(names)


class TestBasePipelineContract:
    def test_instance_slots_are_assigned_by_the_constructor(self):
        source = inspect.getsource(BasePipeline.__init__)
        for attr in ("self.stepwise", "self.dit", "self.video_patchifier", "self.audio_patchifier", "self.prompt_encoder", "self.image_conditioner"):
            assert attr in source, f"BasePipeline.__init__ does not assign {attr}"

    def test_decoder_properties_are_settable(self):
        for name in ("vae_decoder", "audio_decoder", "vocoder"):
            prop = getattr(BasePipeline, name, None)
            assert isinstance(prop, property) and prop.fset is not None, f"BasePipeline.{name} is not a settable property"

    def test_pending_loras_is_read_when_the_transformer_loads(self):
        source = inspect.getsource(BasePipeline._load_transformer_with_optional_streaming)
        assert "_pending_loras" in source


class TestReviewContract:
    """What the review before upscaling relies on: it shadows ``_stage1`` and decodes its half-size result.

    ``test_mac_video_review_orchestration`` runs the real vendored orchestration for the rest.
    """

    def test_two_stage_generation_calls_stage1_through_the_instance(self):
        source = inspect.getsource(DistilledPipeline.generate_two_stage)
        assert "self._stage1(" in source

    def test_stage1_returns_the_result_first(self):
        assert str(inspect.signature(DistilledPipeline._stage1).return_annotation).startswith("tuple[Stage1Result")

    def test_stage1_result_fields_used_for_the_preview(self):
        fields = {field.name for field in dataclasses.fields(Stage1Result)}
        assert {"video_tokens", "audio_tokens", "latent_dims"} <= fields


class TestFileUpscaleContract:
    """What upscaling a video file relies on: the encoded clip resumes stage 2 in place of a stage-1 render."""

    def test_two_stage_generation_hands_the_stage1_result_to_stage1_as_its_resume(self):
        # generate_two_stage takes **_unused_kwargs, so a renamed resume keyword would be dropped silently and run stage 1 from noise.
        assert "resume=stage1" in inspect.getsource(DistilledPipeline.generate_two_stage)

    def test_the_stage1_result_is_built_from_the_encoded_clip(self):
        import mlx.core as mx

        result = _upscale_stage1(mx.zeros((1, 24, 128)), mx.zeros((1, 26, 128)), (2, 3, 4))

        assert isinstance(result, Stage1Result)
        assert result.latent_dims == (2, 3, 4)

    def test_the_upscale_encoder_tiles_pass_the_tilings_own_checks(self):
        tiling = _encoder_tiling()

        assert (tiling.spatial_config.tile_size_in_pixels, tiling.temporal_config.tile_size_in_frames) == (512, 48)

    def test_the_most_refine_steps_are_the_stage2_schedule(self):
        # shorten_schedule returns the whole table when asked for more steps than it has.
        assert len(STAGE_2_SIGMAS) - 1 == MAX_LTX_UPSCALE_STEPS

    def test_the_audio_to_video_pipeline_holds_source_audio_tokens_in_stage2(self):
        assert "_source_audio_tokens" in inspect.getsource(A2VidDistilledPipeline._stage2_audio_state)


class TestExtendUpscaleContract:
    """What an upscaled extension relies on: the stage hooks of the two-stage pipeline, shadowed on the instance to pin the tail.

    The tail is pinned at half size through ``_stage1_video_conditionings``, at full size through the ``extra_conditionings``
    that ``generate_two_stage`` hands ``_stage2``, and its sound through the two audio-state hooks. A rename, or a call that
    stops going through ``self``, would leave the tail unpinned without an error.
    """

    def test_two_stage_generation_calls_stage_2_through_the_instance_with_extra_conditionings_by_keyword(self):
        source = inspect.getsource(DistilledPipeline.generate_two_stage)

        assert re.search(r"self\._stage2\([^)]*extra_conditionings=", source, re.DOTALL)

    def test_two_stage_generation_returns_the_unpatchified_window_latents(self):
        assert re.search(r"return video, audio\b", inspect.getsource(DistilledPipeline.generate_two_stage))
        assert "return video_latent, audio_latent" in inspect.getsource(DistilledPipeline._stage2)

    def test_stage_1_builds_its_states_through_the_hooks(self):
        source = inspect.getsource(DistilledPipeline._stage1)

        assert "self._stage1_video_conditionings(" in source
        assert "self._stage1_audio_state(" in source

    def test_stage_2_builds_its_audio_state_through_the_hook_and_appends_the_extra_conditionings_to_the_anchors(self):
        source = inspect.getsource(DistilledPipeline._stage2)

        assert "self._stage2_audio_state(" in source
        assert "*extra_conditionings" in source

    def test_the_audio_to_video_pipeline_inherits_the_video_hooks_the_tail_shadows(self):
        assert A2VidDistilledPipeline._stage2 is DistilledPipeline._stage2
        assert A2VidDistilledPipeline._stage1_video_conditionings is DistilledPipeline._stage1_video_conditionings


class TestBlockContract:
    def test_image_conditioning_input_is_built_with_at_and_exposes_its_frame_and_path(self):
        _assert_params(ImageConditioningInput.at, "path", "frame_idx", "strength")
        image = ImageConditioningInput.at("a.png", 0, 1.0)
        assert (image.path, image.frame_idx, image.strength) == ("a.png", 0, 1.0)

    def test_a_last_frame_index_of_minus_one_resolves_to_the_last_pixel_frame(self):
        resolved = resolve_frame_indices([ImageConditioningInput.at("a", 0, 1.0), ImageConditioningInput.at("b", -1, 1.0)], 49)
        assert [image.frame_idx for image in resolved] == [0, 48]

    def test_a_keyframe_conditioning_holds_its_latent_as_keyframe_latent(self):
        keyframe = VideoConditionByKeyframeIndex(frame_idx=48, keyframe_latent="latent", spatial_dims=(7, 15, 22), frame_rate=24.0)
        assert keyframe.keyframe_latent == "latent"
        assert not hasattr(keyframe, "clean_latent")


class TestLoadTimeContract:
    """The vendored behaviour ``load_model`` and ``utils/model_files`` mirror."""

    def test_base_pipeline_assigns_model_dir_in_its_constructor(self):
        source = inspect.getsource(BasePipeline.__init__)
        assert "self.model_dir" in source

    def test_text_encoder_file_names_match_the_bundled_encoder_rule(self):
        assert encoder_configurator._TEXT_ENCODER_WEIGHTS == "text_encoder.safetensors"
        assert encoder_configurator._TEXT_ENCODER_CONFIG == "text_encoder_config.json"

    @pytest.mark.parametrize(("weights", "config"), [(True, True), (True, False), (False, True), (False, False)])
    def test_bundled_encoder_rule_agrees_with_select_text_encoder(self, tmp_path, weights, config):
        if weights:
            (tmp_path / "text_encoder.safetensors").write_bytes(b"")
        if config:
            (tmp_path / "text_encoder_config.json").write_text("{}")

        bundled = ltx_mlx_bundled_text_encoder(tmp_path) is not None
        assert (encoder_configurator.select_text_encoder(tmp_path) == "gemma4") is bundled

    @pytest.mark.parametrize("conv", [True, False])
    def test_decoder_rule_agrees_with_the_video_vae_names(self, tmp_path, conv):
        (tmp_path / "vae_decoder.safetensors").write_bytes(b"")
        if conv:
            (tmp_path / "vae_decoder_conv.safetensors").write_bytes(b"")

        decoder_name, _ = _video_vae_names(tmp_path)
        chosen = ltx_mlx_video_decoder_file(tmp_path)
        assert chosen is not None
        assert chosen.name == f"{decoder_name}.safetensors"


class TestSamplingContract:
    def test_shorten_schedule_keeps_the_end_of_the_table(self):
        assert shorten_schedule(DISTILLED_SIGMAS, 3, keep="start")[-1] == DISTILLED_SIGMAS[-1]

    def test_ancestral_constants(self):
        assert (ANCESTRAL_ETA, ANCESTRAL_S_NOISE, ANCESTRAL_NOISE_SEED_OFFSET) == (1.0, 1.0, 10000)

    def test_ltx_2_5_tables_have_the_lengths_of_the_2_3_tables(self):
        # The progress totals (_TwoStageProgress, the one-stage step count) are derived from the 2.3 tables.
        assert len(LTX_2_5_DISTILLED_SIGMAS) == len(DISTILLED_SIGMAS)
        assert len(LTX_2_5_STAGE_2_DISTILLED_SIGMAS) == len(STAGE_2_SIGMAS)

    def test_x0_model_wraps_a_transformer_positionally(self):
        assert len(_params(X0Model.__init__)) == 2


class TestExtendContract:
    """Internals the macOS backend uses to continue a clip from its tail."""

    def test_pipeline_assigns_the_blocks_and_flags_the_extension_relies_on(self):
        source = inspect.getsource(BasePipeline.__init__)
        for attr in ("self._loaded", "self.audio_conditioner", "self.video_decoder_block", "self.audio_decoder_block", "self.audio_patchifier"):
            assert attr in source, f"BasePipeline.__init__ does not assign {attr}"

    def test_video_decoder_block_names_its_decoder(self):
        assert "self.video_decoder" in inspect.getsource(VideoDecoderBlock.__init__)


class TestExtendShapes:
    """Tail-carry shapes the backend builds, checked on tiny arrays (no weights are loaded)."""

    def test_loaded_audio_exposes_its_waveform_and_rate(self):
        assert {"waveform", "sample_rate"} <= set(inspect.signature(AudioData).parameters)

    def test_audio_tail_pin_is_one_token_per_carry_step(self):
        import mlx.core as mx

        tokens = carry_audio_tokens(24.0, 25)
        fitted = fit_audio_latent(mx.zeros((1, 8, tokens + 3, 16)), tokens)
        padded = fit_audio_latent(mx.zeros((1, 8, tokens - 2, 16)), tokens)

        assert tokens == 26
        assert AudioPatchifier().patchify(fitted)[0].shape == (1, 26, 128)
        assert AudioPatchifier().patchify(padded)[0].shape == (1, 26, 128)

    def test_video_tail_pin_patchifies_to_one_token_per_latent_cell(self):
        import mlx.core as mx

        tokens, dims = VideoLatentPatchifier().patchify(mx.zeros((1, 128, 4, 14, 22)))

        assert tokens.shape == (1, 4 * 14 * 22, 128)
        assert dims == (4, 14, 22)


class TestAudioTrackContract:
    """Internals the macOS backend uses to follow an audio track: the audio-to-video pipeline and a frozen audio state."""

    def test_the_audio_to_video_pipeline_keeps_the_stage_one_call_the_review_shim_wraps(self):
        assert A2VidDistilledPipeline._stage1 is DistilledPipeline._stage1
        assert A2VidDistilledPipeline.generate_two_stage is DistilledPipeline.generate_two_stage
        assert "self._stage1(" in inspect.getsource(DistilledPipeline.generate_two_stage)

    def test_the_audio_to_video_pipeline_replaces_the_audio_state_of_both_stages(self):
        for name in ("_stage1_audio_state", "_stage2_audio_state"):
            assert getattr(A2VidDistilledPipeline, name) is not getattr(DistilledPipeline, name)

    def test_the_audio_to_video_pipeline_holds_the_track_as_source_audio_tokens_set_by_the_caller(self):
        # The backend sets ``_source_audio_tokens`` itself and calls the parent ``generate_and_save``, which the audio-to-video one overrides.
        assert "_source_audio_tokens" in vars(A2VidDistilledPipeline)
        assert A2VidDistilledPipeline._source_audio_tokens is None
        assert DistilledPipeline.generate_and_save is TI2VidTwoStagesPipeline.generate_and_save
        assert A2VidDistilledPipeline.generate_and_save is not DistilledPipeline.generate_and_save

    def test_both_stages_fall_back_to_the_generated_audio_without_source_tokens(self):
        # ``ziv`` builds this pipeline for every upscale, so without a track it must behave as the distilled pipeline does.
        for name in ("_stage1_audio_state", "_stage2_audio_state"):
            source = inspect.getsource(getattr(A2VidDistilledPipeline, name))
            assert "self._source_audio_tokens is None" in source
            assert f"super().{name}(" in source

    def test_the_frozen_state_takes_the_tokens_as_they_are_fitted_to_the_clips_audio_shape(self):
        source = inspect.getsource(A2VidDistilledPipeline._frozen_audio_state)
        assert "tuple(tokens.shape) != tuple(shape)" in source

    def test_both_loops_condition_the_model_on_a_frozen_stream(self):
        # The public ancestral loop hands its states to ``_ancestral_euler_denoising_loop``.
        assert "_ancestral_euler_denoising_loop(" in inspect.getsource(euler_ancestral_denoising_loop)
        for loop in (denoise_loop, _ancestral_euler_denoising_loop):
            assert "_frozen_sigma_kwargs" in inspect.getsource(loop)

    def test_a_frozen_audio_state_holds_its_tokens_and_denoises_nothing(self):
        import mlx.core as mx

        count = compute_audio_token_count(49, frame_rate=24.0)
        tokens = mx.random.normal((1, count, 128))

        state = create_noised_state(
            base_shape=tokens.shape,
            conditionings=[],
            spatial_dims=(count, 1, 1),
            positions=compute_audio_positions(count),
            seed=43,
            initial_latent=tokens,
            frozen=True,
        )

        assert state.frozen is True
        assert state.latent.shape == (1, count, 128)
        assert mx.allclose(state.latent, tokens).item()
        assert mx.allclose(state.clean_latent, tokens).item()
        assert mx.max(mx.abs(state.denoise_mask)).item() == 0.0

    def test_a_window_waveform_becomes_one_token_per_audio_step(self):
        import mlx.core as mx

        count = compute_audio_token_count(73, frame_rate=24.0)
        for have in (count - 3, count, count + 4):
            fitted = fit_audio_latent(mx.zeros((1, 8, have, 16)), count)
            assert AudioPatchifier().patchify(fitted)[0].shape == (1, count, 128)


class TestPinnedPackFilesContract:
    """Every file-selection decision of the vendored loader, taken on a folder of exactly a pack's listed files, lands on a listed file.

    The packs are downloaded as just those files, so a name the loader picks that is not listed would be a missing file at run time.
    """

    @pytest.fixture
    def packs(self):
        return ltx_load_options(None, "darwin", upscale=False)["mlx_packs"]

    @staticmethod
    def _folder(root, files):
        for name in files:
            (root / name).write_text("{}" if name.endswith(".json") else "")
        return root

    @pytest.fixture(params=["ltx-4", "ltx-8", "ltx25-4"])
    def pack(self, request, tmp_path, packs):
        reference = builtin_aliases()[request.param]["darwin"]
        files = packs[reference].files
        return SimpleNamespace(alias=request.param, files=files, folder=self._folder(tmp_path, files), bundled=request.param == "ltx25-4")

    def test_the_transformer_is_a_listed_file(self, pack):
        folder = pack.folder
        plain = folder / "transformer.safetensors"
        chosen = plain if plain.exists() else BasePipeline._resolve_safetensors(folder, "transformer-distilled")  # the choice _base.py's load makes

        assert chosen.name in pack.files
        assert ltx_mlx_transformer_file(folder) == chosen
        assert sum(name.startswith("transformer") for name in pack.files) == 1

    def test_the_video_decoder_and_encoder_are_listed_files(self, pack):
        decoder, encoder = _video_vae_names(pack.folder)

        assert {f"{decoder}.safetensors", f"{encoder}.safetensors"} <= set(pack.files)
        assert ltx_mlx_video_decoder_file(pack.folder).name == f"{decoder}.safetensors"
        assert ImageConditioner(pack.folder).encoder_path.name == f"{encoder}.safetensors"

    def test_the_audio_and_connector_files_are_listed(self, pack):
        assert {"audio_vae.safetensors", "vocoder.safetensors", "connector.safetensors"} <= set(pack.files)

    def test_the_spatial_upsampler_and_its_config_are_listed_files(self, pack):
        pipeline = SimpleNamespace(model_dir=pack.folder, _is_25=pack.bundled, _resolve_safetensors=BasePipeline._resolve_safetensors)

        weights = TI2VidTwoStagesPipeline._resolve_upsampler_path(pipeline)

        assert weights.name in pack.files
        assert f"{weights.stem}_config.json" in pack.files
        assert ltx_mlx_upsampler_file(pack.folder) == weights

    def test_the_text_encoder_is_bundled_exactly_for_the_ltx25_pack(self, pack):
        kind = encoder_configurator.select_text_encoder(pack.folder)

        assert kind == ("gemma4" if pack.bundled else "gemma3")
        assert (ltx_mlx_bundled_text_encoder(pack.folder) is not None) is pack.bundled
        if pack.bundled:
            assert {"text_encoder.safetensors", "text_encoder_config.json", "tokenizer.json", "tokenizer_config.json"} <= set(pack.files)

    def test_the_model_config_is_a_listed_file(self, pack):
        assert "embedded_config.json" in pack.files  # LTXModelConfig reads it before config.json

    def test_the_ltx25_pack_lists_its_duration_head(self, pack):
        assert ("duration_head.safetensors" in pack.files) is pack.bundled

    def test_the_configured_gemma_3_is_the_pipelines_default(self):
        default = inspect.signature(BasePipeline.__init__).parameters["gemma_model_id"].default

        assert ltx_gemma_repo_id() == default
        assert inspect.signature(DistilledPipeline.__init__).parameters["gemma_model_id"].default == default


class TestEnvironmentSettings:
    """The variables ``backends/mac/video.py`` defaults are read where it sets them: the LoRA mode at construction, the compute dtype at load."""

    @pytest.mark.parametrize("pipeline_class", [BasePipeline, DistilledPipeline])
    @pytest.mark.parametrize(("value", "mode"), [("unfused", "unfused"), ("fused", "fused"), (None, "fused")])
    def test_the_pipeline_reads_the_lora_mode_when_constructed(self, monkeypatch, tmp_path, pipeline_class, value, mode):
        if value is None:
            monkeypatch.delenv("LTX2_LORA_MODE", raising=False)
        else:
            monkeypatch.setenv("LTX2_LORA_MODE", value)

        pipeline = pipeline_class(model_dir=str(tmp_path), low_memory=True, low_ram_streaming=False)

        assert pipeline.lora_mode == mode

    def test_the_compute_dtype_is_applied_to_a_loaded_transformer(self, monkeypatch):
        import mlx.core as mx

        from ltx_pipelines_mlx._base import apply_compute_dtype_from_env

        monkeypatch.setenv("LTX2_COMPUTE_DTYPE", "float16")
        dit = SimpleNamespace(set_compute_dtype=lambda dtype: setattr(dit, "dtype", dtype))

        assert apply_compute_dtype_from_env(dit) is dit
        assert dit.dtype == mx.float16
