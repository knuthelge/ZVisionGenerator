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


# 7: one chunk. 12 and 22: two and four. 6 and 9: a last chunk padded with repeats of the final latent frame.
@pytest.mark.parametrize("latent_frames", [7, 12, 22, 6, 9])
def test_the_frames_are_the_forks_bit_for_bit(vae, latent_frames):
    rows = _rows(latent_frames, seed=latent_frames)

    expected = _vendored(vae, rows, latent_frames)
    frames = _chunked(vae, rows, latent_frames)

    assert (frames.dtype, frames.shape[1:]) == (np.uint8, (64, 64, 3))
    assert frames.shape[0] == expected.shape[0]
    np.testing.assert_array_equal(frames, expected)
    assert len(np.unique(frames)) > 8, "a constant picture would match anything"
    if isinstance(vae, _PatternVae):  # the stand-in's values run well outside [0, 1], so the clamp and the rounding both bite
        assert (frames == 0).any() and (frames == 255).any() and ((frames > 0) & (frames < 255)).any()


class TestOneChunkAtATime:
    LATENT_FRAMES = 27  # five chunks

    def test_each_chunk_is_evaluated_and_freed_before_the_next_is_decoded(self):
        vae = _PatternVae(CONFIG)
        rows = _rows(self.LATENT_FRAMES)
        released: list[int] = []
        clips_alive_at_entry: list[int] = []
        decode_clip = vae._decode_clip

        def spying(z: mx.array) -> mx.array:
            gc.collect()
            clips_alive_at_entry.append(sum(ref() is not None for ref in vae.clips))
            return decode_clip(z)

        vae._decode_clip = spying

        def release() -> None:
            gc.collect()
            released.append(len(vae.entry_memory))

        _chunked(vae, rows, self.LATENT_FRAMES, release=release)

        clip_bytes = 28 * 64 * 64 * 3 * 4  # a clip of 7 latent frames
        assert len(vae.entry_memory) == 5
        # What is alive when a clip starts: the latents and the overlap kept for the cross-fade. It does not grow with the chunk count.
        assert max(vae.entry_memory[1:]) - min(vae.entry_memory[1:]) < clip_bytes // 8
        assert max(vae.entry_memory[1:]) < vae.entry_memory[0] + clip_bytes // 2
        # Memory is released before every chunk, after the one before has been converted, and no earlier clip is alive when the next starts.
        assert released == [0, 1, 2, 3, 4]
        assert clips_alive_at_entry == [0, 0, 0, 0, 0]


def test_nothing_the_decode_made_stays_alive_in_mlx_once_it_returns():
    vae = _PatternVae(CONFIG)
    rows = _rows(9)
    mx.eval(rows)
    gc.collect()
    before = mx.get_active_memory()

    frames = _chunked(vae, rows, 9, release=gc.collect)
    gc.collect()

    assert mx.get_active_memory() == before and frames.size
