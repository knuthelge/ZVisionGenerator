"""Tests for the H3 chunk-by-chunk video decode and the stereo audio decode, against diffusers' own decode steps."""

from __future__ import annotations

import gc
import weakref
import warnings
from unittest.mock import patch

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")
np = pytest.importorskip("numpy")

from diffusers import AutoencoderKLMiniMaxH3, AutoencoderKLMiniMaxH3Audio  # noqa: E402

from tests.backends.cuda._h3_helpers import AUDIO_CONFIG, VAE_CONFIG, write_vae_dir  # noqa: E402

from zvisiongenerator.backends.cuda.video.h3.audio import AUDIO_SAMPLE_RATE, decode_audio, load_audio_vae  # noqa: E402
from zvisiongenerator.backends.cuda.video.h3.decode import (  # noqa: E402
    PIXEL_MEAN,
    PIXEL_STD,
    decode_chunked,
    decode_video,
    denormalise,
    iter_decoded_chunks,
    load_video_vae,
    to_uint8,
)


def _tiny_vae() -> AutoencoderKLMiniMaxH3:
    """Return a seeded tiny video VAE in fp32 whose output spans the whole [0, 1] pixel range (so the clamp matters)."""
    torch.manual_seed(0)
    vae = AutoencoderKLMiniMaxH3(**VAE_CONFIG)
    with torch.no_grad():
        vae.decoder.proj_out.weight.mul_(40)
        vae.decoder.proj_out.bias.normal_()
    return vae.eval().requires_grad_(False)


def _latents(frames: int, size: int = 2, seed: int = 1) -> torch.Tensor:
    return torch.randn(1, 4, frames, size, size, generator=torch.Generator().manual_seed(seed))


def _decode_step_reference(vae, latents: torch.Tensor) -> np.ndarray:
    """Return the frames diffusers' ``MiniMaxH3VideoDecodeStep`` (decoders.py:188-193) produces, as ``(T, H, W, 3)`` uint8."""
    mean = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1)
    std = torch.tensor(vae.config.latents_std).view(1, -1, 1, 1, 1)
    video = vae.decode(latents * std + mean, return_dict=False)[0]
    pixel_mean = torch.tensor(PIXEL_MEAN).view(1, -1, 1, 1, 1)
    pixel_std = torch.tensor(PIXEL_STD).view(1, -1, 1, 1, 1)
    video = (video.float() * pixel_std + pixel_mean).clamp(0, 1)
    return (video * 255).round().to(torch.uint8)[0].permute(1, 2, 3, 0).numpy()


@pytest.fixture(scope="module")
def vae():
    return _tiny_vae()


@pytest.fixture(scope="module")
def tiled_vae():
    """A tiny VAE whose 64 px frames split into overlapping 32 px tiles."""
    tiny = _tiny_vae()
    tiny.enable_tiling(tile_sample_min_height=32, tile_sample_min_width=32, tile_sample_min_overlap_height=16, tile_sample_min_overlap_width=16)
    return tiny


# --- contract against diffusers' decode step (0.42.0) ------------------------------------------------------------


class TestAgainstTheDiffusersDecodeStep:
    @pytest.mark.parametrize("frames", [7, 12, 4])  # two pad-free lengths (2 and 3 chunks) and a padded one
    def test_the_frames_equal_the_decode_step_bitwise(self, vae, frames):
        latents = _latents(frames)
        with torch.no_grad():
            expected = _decode_step_reference(vae, latents)
        assert np.array_equal(np.stack(decode_video(vae, latents)), expected)

    def test_spatial_tiling_is_followed(self, tiled_vae):
        latents = _latents(7, size=4)
        with torch.no_grad():
            expected = _decode_step_reference(tiled_vae, latents)
        assert expected.shape[1:3] == (64, 64)
        assert np.array_equal(np.stack(decode_video(tiled_vae, latents)), expected)

    def test_the_test_vae_exercises_the_whole_range_and_the_clamp(self, vae):
        frames = np.stack(decode_video(vae, _latents(7)))
        assert frames.min() == 0 and frames.max() == 255
        assert len(np.unique(frames)) > 100

    def test_to_uint8_reverts_the_imagenet_normalisation_then_clamps_and_rounds(self):
        decoded = torch.zeros(1, 3, 1, 1, 2)
        decoded[0, :, 0, 0, 1] = 100.0  # far above range: clamps to 255
        frame = to_uint8(decoded)
        assert frame.dtype == torch.uint8
        assert frame.shape == (1, 1, 2, 3)  # (T, H, W, 3)
        assert frame[0, 0, 0].tolist() == [round(value * 255) for value in PIXEL_MEAN]  # zero decodes to the pixel mean
        assert frame[0, 0, 1].tolist() == [255, 255, 255]


class TestChunkedDecode:
    def test_chunks_are_produced_one_at_a_time(self, vae, monkeypatch):
        calls = []
        decode_clip = vae._decode_clip
        monkeypatch.setattr(vae, "_decode_clip", lambda z: calls.append(1) or decode_clip(z))
        with torch.no_grad():
            chunks = iter_decoded_chunks(vae, _latents(12))
            next(chunks)
            assert len(calls) == 1
            list(chunks)
        assert len(calls) == 2


def _whole_tensor_to_uint8(video: torch.Tensor) -> torch.Tensor:
    """Return what ``to_uint8`` produced before it worked in slices: three whole-tensor fp32 temporaries."""
    mean = torch.tensor(PIXEL_MEAN).view(1, -1, 1, 1, 1)
    std = torch.tensor(PIXEL_STD).view(1, -1, 1, 1, 1)
    pixels = (video.float() * std + mean).clamp(0, 1)
    return (pixels * 255).round().to(torch.uint8)[0].permute(1, 2, 3, 0)


def _view_overlap_chunks(vae, z: torch.Tensor):
    """Yield the chunks as ``iter_decoded_chunks`` did before the overlap was copied: the overlap is a view of its clip."""
    tokens_chunk_size = vae.tokens_chunk_size
    token_drop = vae.config.token_drop
    chunk_num_frames = tokens_chunk_size * vae.temporal_compression_ratio
    num_tokens = z.shape[2] + token_drop
    pad_tokens = (-num_tokens) % tokens_chunk_size
    num_chunks = (num_tokens + pad_tokens) // tokens_chunk_size - int(token_drop > 0)
    if pad_tokens > 0:
        z = torch.cat([z, z[:, :, -1:].repeat(1, 1, pad_tokens, 1, 1)], dim=2)
    overlap = None
    for index in range(num_chunks):
        start = index * tokens_chunk_size
        clip = vae._decode_clip(z[:, :, start : start + tokens_chunk_size + vae.token_overlap])
        for part in range(int(token_drop > 0) + 1):
            frame_start = part * chunk_num_frames
            chunk = clip[:, :, frame_start : frame_start + chunk_num_frames][:, :, vae.frame_pre_padding :]
            if part == 0:
                if overlap is not None:
                    chunk = vae._blend(overlap, chunk, vae.frame_overlap, dim=-3)
                yield chunk
            else:
                overlap = chunk
    if overlap is not None:
        yield overlap


class TestMemorySavingsKeepTheFramesIdentical:
    @pytest.mark.parametrize("frames", [3, 4, 7, 9, 12, 17, 22])  # one, two, three and four clips; padded and pad-free lengths
    def test_the_chunks_equal_the_ones_with_a_view_overlap_bitwise(self, vae, frames):
        z = denormalise(vae, _latents(frames))
        with torch.no_grad():
            expected = [chunk.clone() for chunk in _view_overlap_chunks(vae, z)]
            chunks = list(iter_decoded_chunks(vae, z))
        assert len(chunks) == len(expected)
        assert all(torch.equal(chunk, reference) for chunk, reference in zip(chunks, expected, strict=True))

    @pytest.mark.parametrize("frames", [3, 4, 7, 9, 12, 17, 22])
    def test_the_frames_equal_the_whole_tensor_conversion_of_the_old_chunks_bitwise(self, vae, frames):
        latents = _latents(frames)
        z = denormalise(vae, latents)
        with torch.no_grad():
            expected = np.concatenate([_whole_tensor_to_uint8(chunk).numpy() for chunk in _view_overlap_chunks(vae, z)])
            decoded = np.stack(decode_chunked(vae, latents))
        assert 0 <= expected.shape[0] - decoded.shape[0] < 17  # the trailing pad frames are cut
        assert np.array_equal(decoded, expected[: decoded.shape[0]])

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
    @pytest.mark.parametrize("slice_frames", [1, 2, 3, 4, 100])
    def test_to_uint8_slices_give_the_whole_tensor_output_whatever_their_size(self, slice_frames, dtype):
        video = (torch.randn(1, 3, 7, 5, 6, generator=torch.Generator().manual_seed(3)) * 1.5).to(dtype)
        assert torch.equal(to_uint8(video, slice_frames), _whole_tensor_to_uint8(video))

    def test_to_uint8_leaves_an_fp32_input_unchanged(self):
        video = torch.randn(1, 3, 5, 4, 4, generator=torch.Generator().manual_seed(4))
        before = video.clone()
        to_uint8(video, 2)
        assert torch.equal(video, before)

    def test_to_uint8_returns_one_contiguous_frame_batch(self):
        out = to_uint8(torch.zeros(1, 3, 5, 4, 6), 2)
        assert out.shape == (5, 4, 6, 3) and out.is_contiguous()


class TestMemorySavingsFreeWhatIsDone:
    def test_the_overlap_does_not_share_storage_with_its_clip(self, vae):
        clips = []
        decode_clip = vae._decode_clip
        monkey_clip = lambda z: clips.append(decode_clip(z)) or clips[-1]  # noqa: E731
        with patch.object(vae, "_decode_clip", monkey_clip), torch.no_grad():
            chunks = list(iter_decoded_chunks(vae, denormalise(vae, _latents(17))))
        clip_storages = {clip.untyped_storage().data_ptr() for clip in clips}
        assert len(chunks) == 4 and len(clips) == 3
        assert chunks[-1].untyped_storage().data_ptr() not in clip_storages  # the last chunk is the final overlap
        assert not any(chunk.untyped_storage().data_ptr() in clip_storages for chunk in chunks[1:])  # blended chunks are new tensors

    def test_each_clip_and_chunk_is_freed_before_the_next_clip_is_decoded(self, vae):
        clip_refs, chunk_refs, alive_at_decode = [], [], []
        decode_clip = vae._decode_clip

        def recording_clip(z):
            gc.collect()
            alive_at_decode.append(sum(ref() is not None for ref in clip_refs + chunk_refs))
            clip = decode_clip(z)
            clip_refs.append(weakref.ref(clip))
            return clip

        def recording_to_uint8(chunk, *args):
            chunk_refs.append(weakref.ref(chunk))
            return to_uint8(chunk, *args)

        with patch.object(vae, "_decode_clip", recording_clip), patch("zvisiongenerator.backends.cuda.video.h3.decode.to_uint8", recording_to_uint8):
            decode_video(vae, _latents(22))  # four clips
        assert alive_at_decode == [0, 0, 0, 0]


# --- the public decode -------------------------------------------------------------------------------------------


class TestDecodeVideo:
    def test_it_returns_a_list_of_contiguous_height_width_3_uint8_arrays(self, vae):
        frames = decode_video(vae, _latents(9))
        assert isinstance(frames, list)
        assert all(isinstance(frame, np.ndarray) and frame.dtype == np.uint8 and frame.shape == (32, 32, 3) and frame.flags["C_CONTIGUOUS"] for frame in frames)

    def test_it_decodes_without_gradients(self, vae, monkeypatch):
        seen = []
        decode_clip = vae._decode_clip
        monkeypatch.setattr(vae, "_decode_clip", lambda z: seen.append(torch.is_grad_enabled()) or decode_clip(z))
        latents = _latents(7).requires_grad_(True)
        assert torch.is_grad_enabled()
        decode_video(vae, latents)
        assert seen == [False] and torch.is_grad_enabled()

    @pytest.mark.parametrize("shape", [(4, 2, 2), (2, 4, 7, 2, 2)])
    def test_it_refuses_latents_that_are_not_one_clip(self, vae, shape):
        with pytest.raises(ValueError, match="Expected latents"):
            decode_video(vae, torch.zeros(shape))


# --- loading the decoder side ------------------------------------------------------------------------------------


_KEPT_IN_FP32 = ("norm1", "norm2", "norm_out", "scale1", "scale2")


def _decoder_side(name: str) -> bool:
    """Tell whether a VAE weight belongs to the decoder side (the saved file has no encoder tensors)."""
    return not name.startswith(("encoder.", "quant_conv."))


class TestLoadVideoVae:
    @pytest.mark.parametrize("shards", [False, True])
    def test_it_loads_the_decoder_side_without_the_encoder_weights(self, vae, tmp_path, shards):
        write_vae_dir(tmp_path, vae, keep=_decoder_side, shards=shards)
        loaded = load_video_vae(tmp_path, torch.device("cpu"))
        assert isinstance(loaded.encoder, torch.nn.Identity) and isinstance(loaded.quant_conv, torch.nn.Identity)
        assert not loaded.training
        assert not any(parameter.requires_grad for parameter in loaded.parameters())
        assert torch.equal(loaded.decoder.proj_out.weight, vae.decoder.proj_out.weight.to(torch.bfloat16))

    def test_the_fp32_keep_list_is_matched_by_name_part_and_everything_else_is_bf16(self, vae, tmp_path):
        write_vae_dir(tmp_path, vae, keep=_decoder_side)
        loaded = load_video_vae(tmp_path, torch.device("cpu"))
        kept = {name for name, _ in loaded.named_parameters() if any(part in _KEPT_IN_FP32 for part in name.split("."))}
        assert any(name.endswith(".scale1") for name in kept)  # bare parameters count, not only the modules
        assert any(name.endswith(".norm1.weight") for name in kept) and any(name.startswith("decoder.norm_out.") for name in kept)
        for name, parameter in loaded.named_parameters():
            assert parameter.dtype == (torch.float32 if name in kept else torch.bfloat16), name
        assert torch.equal(loaded.decoder.transformer_blocks[0].scale1, vae.decoder.transformer_blocks[0].scale1)  # fp32 values are not rounded

    def test_the_rotary_frequencies_stay_exactly_the_constructors(self, vae, tmp_path):
        write_vae_dir(tmp_path, vae, keep=_decoder_side)
        loaded = load_video_vae(tmp_path, torch.device("cpu"))
        assert loaded.decoder.rope.inv_freq.dtype == torch.float32
        assert torch.equal(loaded.decoder.rope.inv_freq, vae.decoder.rope.inv_freq)

    def test_it_asks_to_load_the_vae_when_used_on_the_given_device(self, vae, tmp_path, monkeypatch):
        write_vae_dir(tmp_path, vae, keep=_decoder_side)
        calls = []
        monkeypatch.setattr("zvisiongenerator.backends.cuda.block_streaming.load_when_used", lambda component, entry_points, device: calls.append((component, entry_points, device)) or [])
        loaded = load_video_vae(tmp_path, "the-device")
        assert calls == [(loaded, [loaded.post_quant_conv], "the-device")]

    def test_a_decoder_missing_tensors_is_refused(self, vae, tmp_path):
        write_vae_dir(tmp_path, vae, keep=lambda name: _decoder_side(name) and not name.startswith("decoder.proj_out."))
        with pytest.raises(RuntimeError, match="do not cover the model"):
            load_video_vae(tmp_path, torch.device("cpu"))

    def test_the_loaded_vae_decodes_close_to_the_fp32_one(self, vae, tmp_path):
        write_vae_dir(tmp_path, vae, keep=_decoder_side)
        loaded = load_video_vae(tmp_path, torch.device("cpu"))
        latents = _latents(7)
        reference = np.stack(decode_video(vae, latents)).astype(np.int16)
        frames = decode_video(loaded, latents)
        assert len(frames) == 22
        assert float(np.abs(np.stack(frames).astype(np.int16) - reference).mean()) < 40  # bf16 weights: same picture, not the same bits


# --- audio -------------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def audio_vae():
    torch.manual_seed(0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # torch's weight_norm deprecation, raised inside diffusers
        return AutoencoderKLMiniMaxH3Audio(**AUDIO_CONFIG).eval().requires_grad_(False)


def _audio_latents(frames: int = 5) -> torch.Tensor:
    return torch.randn(2, 4, frames, generator=torch.Generator().manual_seed(2))


class TestDecodeAudio:
    def test_the_sample_rate_is_the_audio_vaes(self, audio_vae):
        assert AUDIO_SAMPLE_RATE == 32000 == audio_vae.config.sampling_rate

    def test_it_returns_a_stereo_float32_waveform_channels_first(self, audio_vae):
        waveform = decode_audio(audio_vae, _audio_latents(5))
        assert waveform.dtype == torch.float32
        assert waveform.shape == (2, 5 * audio_vae.hop_length)
        assert waveform.device.type == "cpu"
        assert float(waveform.abs().max()) > 0

    def test_it_matches_the_audio_decode_step_of_diffusers(self, audio_vae):
        latents = _audio_latents()
        mean = torch.tensor(audio_vae.config.latents_mean).view(1, -1, 1)
        std = torch.tensor(audio_vae.config.latents_std).view(1, -1, 1)
        with torch.no_grad():
            expected = audio_vae.decode(latents * std + mean, return_dict=False)[0].float().permute(1, 0, 2)  # decoders.py: (1, 2, samples)
        assert expected.shape[0] == 1
        assert torch.equal(decode_audio(audio_vae, latents), expected[0])

    def test_the_two_channels_are_decoded_independently(self, audio_vae):
        latents = _audio_latents()
        both = decode_audio(audio_vae, latents)
        first = decode_audio(audio_vae, torch.cat([latents[:1], latents[:1]]))
        assert torch.allclose(both[0], first[0], atol=1e-6)
        assert torch.equal(first[0], first[1])

    def test_it_decodes_without_gradients(self, audio_vae):
        latents = _audio_latents().requires_grad_(True)
        assert not decode_audio(audio_vae, latents).requires_grad

    def test_it_decodes_with_cudnn_enabled_and_its_autotune_off_then_restores_the_runtime_flags(self, audio_vae):
        seen = {}
        real_decode = audio_vae.decode

        def decode(*args, **kwargs):
            seen["enabled"], seen["benchmark"] = torch.backends.cudnn.enabled, torch.backends.cudnn.benchmark
            return real_decode(*args, **kwargs)

        was = torch.backends.cudnn.benchmark
        torch.backends.cudnn.benchmark = True  # what configure_torch_runtime sets for the video
        try:
            with patch.object(audio_vae, "decode", side_effect=decode):
                decode_audio(audio_vae, _audio_latents())
            restored = torch.backends.cudnn.benchmark
        finally:
            torch.backends.cudnn.benchmark = was

        assert seen == {"enabled": True, "benchmark": False}
        assert restored is True

    @pytest.mark.parametrize("shape", [(4, 5), (3, 4, 5)])
    def test_it_refuses_latents_that_are_not_two_channels(self, audio_vae, shape):
        with pytest.raises(ValueError, match="Expected audio latents"):
            decode_audio(audio_vae, torch.zeros(shape))


class TestLoadAudioVae:
    def test_it_loads_the_vae_in_eval_mode_with_the_decoder_in_fp32(self, audio_vae, tmp_path):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            audio_vae.save_pretrained(str(tmp_path))
            loaded = load_audio_vae(tmp_path, torch.device("cpu"))
        assert not loaded.training
        assert not any(parameter.requires_grad for parameter in loaded.parameters())
        assert {parameter.dtype for parameter in loaded.parameters()} == {torch.float32}
        latents = _audio_latents()
        assert torch.allclose(decode_audio(loaded, latents), decode_audio(audio_vae, latents), atol=1e-5)
