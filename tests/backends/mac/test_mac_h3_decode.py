"""Tests for the chunked MiniMax H3 video decode on macOS: the fork's VAE chunking and MLX run for real on tiny arrays, the decoder body is tiny or fake."""

from __future__ import annotations

import gc
import weakref
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from minimax_h3_mlx.packing import patchify_video_latents  # noqa: E402
from minimax_h3_mlx.pipeline import MiniMaxH3Pipeline  # noqa: E402
from minimax_h3_mlx.video_vae import VideoVAE, VideoVAEConfig  # noqa: E402

from zvisiongenerator.backends.mac import h3_decode  # noqa: E402

CHANNELS = 24
PATCH = (1, 2, 2)
LATENT_SIZE = 4  # latents are LATENT_SIZE x LATENT_SIZE; the VAE's spatial ratio of 16 makes a 64 px frame
# The fork's defaults: chunks of 5 latent frames, 3 dropped, so 5 * n + 2 latent frames are n chunks and 17 * n + 5 frames.
CONFIG = VideoVAEConfig(
    block_out_channels=(4, 4, 4, 4, 4, 4),
    layers_per_block=1,
    norm_num_groups=2,
    decoder_num_layers=1,
    decoder_num_attention_heads=1,
    decoder_attention_head_dim=8,
    decoder_num_register_tokens=1,
    latents_mean=tuple(0.1 * index for index in range(CHANNELS)),
    latents_std=tuple(1.0 + 0.05 * index for index in range(CHANNELS)),
)


class _PatternVae(VideoVAE):
    """The fork's chunking and blending over a stand-in decoder: each latent frame becomes 4 pixel frames of its first three channels, spread over 16 x 16 pixels.

    The values run well outside [0, 1] after the ImageNet revert, so the clamp and the rounding both bite. The calls are recorded.
    """

    def __init__(self, config: VideoVAEConfig, *, gain: float = 1.5) -> None:
        super().__init__(config)
        self.gain = gain
        self.clips: list[Any] = []
        self.entry_memory: list[int] = []

    def _decode_clip(self, z: mx.array) -> mx.array:
        self.entry_memory.append(mx.get_active_memory())
        ratio_t, ratio_s = self.config.temporal_compression_ratio, self.config.spatial_compression_ratio
        pixels = mx.repeat(mx.repeat(mx.repeat(z[..., :3], ratio_t, axis=1), ratio_s, axis=2), ratio_s, axis=3) * self.gain
        # A little structure across time, so a wrong blend or a wrong cut shows.
        pixels = pixels + mx.sin(mx.arange(pixels.shape[1], dtype=mx.float32)).reshape(1, -1, 1, 1, 1) * 0.2
        mx.eval(pixels)  # the fork evaluates every tile as it is decoded and stitches the tiles lazily
        clip = mx.concatenate([pixels[:, :1], pixels[:, 1:]], axis=1)
        self.clips.append(weakref.ref(clip))
        return clip


def _rows(latent_frames: int, seed: int = 0) -> mx.array:
    """Return random normalised video rows for *latent_frames* frames of a ``LATENT_SIZE`` square, packed as the pipeline packs them."""
    latents = np.random.default_rng(seed).standard_normal((1, CHANNELS, latent_frames, LATENT_SIZE, LATENT_SIZE)).astype(np.float32)
    return patchify_video_latents(mx.array(latents), PATCH)


def _vendored(vae: VideoVAE, rows: mx.array, latent_frames: int) -> np.ndarray:
    """Return what the fork's own whole-clip decode and post-process make of *rows*."""
    host = SimpleNamespace(video_vae=vae, _video_config=CONFIG, _dit_config=SimpleNamespace(patch_size=PATCH))
    return MiniMaxH3Pipeline._decode_video(host, rows, latent_frames, LATENT_SIZE, LATENT_SIZE)


def _chunked(vae: VideoVAE, rows: mx.array, latent_frames: int, **kwargs: Any) -> np.ndarray:
    kwargs.setdefault("release", gc.collect)  # the real release also empties torch's MPS cache, which only a Mac has
    return h3_decode.decode_video_rows(vae, CONFIG, PATCH, rows, latent_frames, LATENT_SIZE, LATENT_SIZE, **kwargs)


@pytest.fixture(params=["pattern", "decoder", "decoder-tiled"])
def vae(request: pytest.FixtureRequest) -> VideoVAE:
    """The fork's VAE with a stand-in decoder body, the fork's with a tiny random one (its own tiling, blending and attention), and that one cut into a 3 x 3 grid of overlapping tiles."""
    if request.param == "pattern":
        return _PatternVae(CONFIG)
    mx.random.seed(3)
    real = VideoVAE(CONFIG)
    # The blocks' output scales start at zero (and so does the register token), which would make the decoder act on every latent voxel alone: no tile or chunk would depend on its neighbours.
    for block in real.decoder.transformer_blocks:
        block.scale1, block.scale2 = mx.random.normal((CONFIG.decoder_dim,)), mx.random.normal((CONFIG.decoder_dim,))
    real.decoder.register_tokens = mx.random.normal(real.decoder.register_tokens.shape)
    if request.param == "decoder-tiled":
        real.tile_sample_min_height = real.tile_sample_min_width = 32  # a 64 px frame needs three 32 px tiles overlapping by 16 px
        real.tile_sample_min_overlap_height = real.tile_sample_min_overlap_width = 16
        assert len(real._split_tiles(LATENT_SIZE * 16, 32, 16)[0]) == 3
    return real


# 7: one chunk. 12, 17, 22: two, three and four. 6, 8, 9, 10, 14: a last chunk padded with repeats of the final latent frame.
@pytest.mark.parametrize("latent_frames", [7, 12, 17, 22, 6, 8, 9, 10, 14])
def test_the_frames_are_the_forks_bit_for_bit(vae, latent_frames):
    rows = _rows(latent_frames, seed=latent_frames)

    expected = _vendored(vae, rows, latent_frames)
    frames = _chunked(vae, rows, latent_frames)

    assert (frames.dtype, frames.shape[1:]) == (np.uint8, (64, 64, 3))
    assert frames.shape[0] == expected.shape[0]
    np.testing.assert_array_equal(frames, expected)
    assert len(np.unique(frames)) > 8, "a constant picture would match anything"


def test_the_pattern_decoder_uses_the_whole_range_of_the_arithmetic():
    vae = _PatternVae(CONFIG)
    frames = _chunked(vae, _rows(12), 12)

    assert (frames == 0).any() and (frames == 255).any() and ((frames > 0) & (frames < 255)).any()


@pytest.mark.parametrize(("latent_frames", "expected_frames"), [(7, 22), (12, 39), (17, 56), (6, 18)])
def test_the_frame_count_is_17_per_chunk_and_5_over_and_a_padded_last_chunk_is_trimmed(latent_frames, expected_frames):
    frames = _chunked(_PatternVae(CONFIG), _rows(latent_frames), latent_frames)

    assert frames.shape[0] == expected_frames


@pytest.mark.parametrize("latent_frames", [1, 2])
def test_too_few_latent_frames_to_fill_a_chunk_say_so_as_the_fork_does(latent_frames):
    with pytest.raises(ValueError, match="Too few latent frames to decode"):
        _chunked(_PatternVae(CONFIG), _rows(latent_frames), latent_frames)


@pytest.mark.parametrize("slice_frames", [1, 3, 4, 64])
def test_the_slice_size_does_not_change_the_frames(slice_frames):
    pixels = mx.array(np.random.default_rng(1).uniform(-1.0, 2.0, (1, 10, 8, 8, 3)).astype(np.float32))
    reference = np.empty((10, 8, 8, 3), dtype=np.uint8)
    sliced = np.empty_like(reference)

    h3_decode._to_uint8(pixels, reference, 10)
    assert h3_decode._to_uint8(pixels, sliced, slice_frames) == 10

    np.testing.assert_array_equal(sliced, reference)


class TestOneChunkAtATime:
    LATENT_FRAMES = 27  # five chunks

    def test_each_chunk_is_evaluated_and_freed_before_the_next_is_decoded(self):
        vae = _PatternVae(CONFIG)
        rows = _rows(self.LATENT_FRAMES)
        released: list[int] = []

        def release() -> None:
            gc.collect()
            released.append(len(vae.entry_memory))

        _chunked(vae, rows, self.LATENT_FRAMES, release=release)

        clip_bytes = 28 * 64 * 64 * 3 * 4  # a clip of 7 latent frames
        assert len(vae.entry_memory) == 5
        # What is alive when a clip starts: the latents and the overlap kept for the cross-fade. It does not grow with the chunk count.
        assert max(vae.entry_memory[1:]) - min(vae.entry_memory[1:]) < clip_bytes // 8
        assert max(vae.entry_memory[1:]) < vae.entry_memory[0] + clip_bytes // 2
        # Memory is released before every chunk, after the one before has been converted.
        assert released == [0, 1, 2, 3, 4]

    def test_every_chunk_is_evaluated_before_it_is_handed_on_and_before_the_next_clip_is_decoded(self, monkeypatch):
        vae = _PatternVae(CONFIG)
        events: list[str] = []
        evaluated: list[Any] = []
        real_eval, decode_clip = mx.eval, vae._decode_clip

        def spy_eval(*arrays: Any) -> None:
            events.append("eval")
            evaluated.extend(arrays)
            real_eval(*arrays)

        def spying(z: mx.array) -> mx.array:
            events.append("decode")
            monkeypatch.setattr(mx, "eval", real_eval)  # the stand-in decoder's own tile evaluation is not the unit under test
            try:
                return decode_clip(z)
            finally:
                monkeypatch.setattr(mx, "eval", spy_eval)

        vae._decode_clip = spying
        z = mx.random.normal((1, 27, LATENT_SIZE, LATENT_SIZE, CHANNELS))
        real_eval(z)
        monkeypatch.setattr(mx, "eval", spy_eval)
        for chunk in h3_decode._iter_decoded_chunks(vae, z, 5, release=lambda: None):
            events.append("yield")
            assert any(array is chunk for array in evaluated), "a chunk reaches the consumer evaluated"
        monkeypatch.setattr(mx, "eval", real_eval)

        # Every decode is followed by an evaluation (the clip's overlap copy, then the chunk) before the chunk is yielded.
        assert [event for event in events if event != "eval"] == ["decode", "yield"] * 5 + ["yield"]
        assert all(events[index + 1] == "eval" for index, event in enumerate(events) if event == "decode")

    def test_every_clip_is_gone_before_the_next_chunk_is_decoded(self):
        vae = _PatternVae(CONFIG)
        alive_at_entry: list[int] = []
        decode_clip = vae._decode_clip

        def spying(z: mx.array) -> mx.array:
            gc.collect()
            alive_at_entry.append(sum(ref() is not None for ref in vae.clips))
            return decode_clip(z)

        vae._decode_clip = spying
        _chunked(vae, _rows(self.LATENT_FRAMES), self.LATENT_FRAMES, release=gc.collect)

        assert alive_at_entry == [0, 0, 0, 0, 0]

    def test_the_fork_keeps_every_chunk_so_the_same_measure_would_grow(self):
        """The measure above discriminates: the fork's own decode holds the earlier chunks while it decodes the later ones."""
        vae = _PatternVae(CONFIG)

        _vendored(vae, _rows(self.LATENT_FRAMES), self.LATENT_FRAMES)

        assert vae.entry_memory[-1] - vae.entry_memory[1] > 3 * 28 * 64 * 64 * 3 * 4 // 4

    def test_the_overlap_is_its_own_buffer_not_a_slice_of_the_clip_it_came_from(self):
        vae = _PatternVae(CONFIG)

        _chunked(vae, _rows(12), 12, release=gc.collect)

        # When the second clip starts, the first (28 pixel frames) is gone and only the 5 overlap frames it left stay alive.
        assert vae.entry_memory[1] - vae.entry_memory[0] == 5 * 64 * 64 * 3 * 4


def test_nothing_the_decode_made_stays_alive_in_mlx_once_it_returns():
    vae = _PatternVae(CONFIG)
    rows = _rows(9)
    mx.eval(rows)
    gc.collect()
    before = mx.get_active_memory()

    frames = _chunked(vae, rows, 9, release=gc.collect)
    gc.collect()

    assert mx.get_active_memory() == before and frames.size
