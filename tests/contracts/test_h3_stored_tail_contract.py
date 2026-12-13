"""Pin the stored tail latents that let a MiniMax H3 clip made on CUDA be extended on a Mac, and the other way round.

A clip's file carries the last 7 latent frames of its window, normalised, as float16 ``(channels, 7, height / 16, width / 16)``.
The CUDA backend takes them from the sampler's ``(1, channels, frames, h, w)`` latents; the Mac backend unpatchifies the fork's
packed video rows. An Extend pins them on either side. The test runs without MLX: the fork's ``patchify_video_latents`` is
reproduced in NumPy here, and the Mac backend's own inverse of it is checked against the real fork in ``tests/backends/mac``.
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from zvisiongenerator.backends.cuda.video.h3 import backend as cuda_backend  # noqa: E402
from zvisiongenerator.backends.mac.h3_staged import latent_tail  # noqa: E402
from zvisiongenerator.utils.h3_memory import H3_TAIL_LATENT_FRAMES  # noqa: E402

CHANNELS = 24
FRAMES = 12  # an Extend window of 22 carried and 17 new frames
HEIGHT, WIDTH = 4, 6  # latent grid of a 64 x 96 clip
PATCH = (1, 2, 2)  # the transformer's patch: frame by frame, 2 x 2 latents a row


def _patchify(latents: np.ndarray) -> np.ndarray:
    """Return *latents* ``(1, C, F, H, W)`` as the fork's packed video rows: ``patchify_video_latents`` in NumPy."""
    pt, ph, pw = PATCH
    b, c, f, h, w = latents.shape
    x = latents.reshape(b, c, f // pt, pt, h // ph, ph, w // pw, pw)
    return x.transpose(0, 2, 4, 6, 1, 3, 5, 7).reshape(-1, c * pt * ph * pw)


def _mac_tail(rows: np.ndarray, frames: int) -> np.ndarray:
    return latent_tail(rows, latent_frames=frames, latent_height=HEIGHT, latent_width=WIDTH, channels=CHANNELS, patch=PATCH)


def test_a_clip_stores_the_same_tail_on_cuda_and_on_a_mac_and_either_side_pins_the_other_sides() -> None:
    # The same normalised latent video; its values are random, so any reordering of channels, frames, rows or columns shows.
    latents = np.random.default_rng(11).standard_normal((1, CHANNELS, FRAMES, HEIGHT, WIDTH)).astype(np.float32)

    cuda = cuda_backend._latent_tail(torch.from_numpy(latents))
    mac = _mac_tail(_patchify(latents), FRAMES)

    expected = latents[0, :, -H3_TAIL_LATENT_FRAMES:].astype(np.float16)
    for stored in (cuda, mac):
        assert (stored.dtype, stored.shape, stored.flags.c_contiguous) == (np.float16, (CHANNELS, H3_TAIL_LATENT_FRAMES, HEIGHT, WIDTH), True)
    np.testing.assert_array_equal(cuda, expected)  # channels, then frames, then rows, then columns
    np.testing.assert_array_equal(mac, cuda)

    # A tail stored on either side is pinned to the same latents on the other: CUDA takes it as float32 (1, C, 7, h, w), the Mac packs
    # it into rows, and the Mac's inverse of that packing gives the stored tail back.
    pinned = cuda_backend._pinned(mac)
    assert (pinned.dtype, tuple(pinned.shape)) == (torch.float32, (1, CHANNELS, H3_TAIL_LATENT_FRAMES, HEIGHT, WIDTH))
    np.testing.assert_array_equal(pinned.numpy(), cuda.astype(np.float32)[None])
    rows = _patchify(cuda.astype(np.float32)[None])
    assert rows.shape == (H3_TAIL_LATENT_FRAMES * (HEIGHT // PATCH[1]) * (WIDTH // PATCH[2]), CHANNELS * PATCH[0] * PATCH[1] * PATCH[2])
    np.testing.assert_array_equal(_mac_tail(rows, H3_TAIL_LATENT_FRAMES), cuda)
