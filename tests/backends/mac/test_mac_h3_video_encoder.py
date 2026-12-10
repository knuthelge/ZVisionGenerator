"""Tests for the encoder-only load of the MiniMax H3 video VAE on macOS: which checkpoint tensors are wanted.

Which phases use the encoder-only load is covered in ``test_mac_h3_staged.py``.
"""

from __future__ import annotations

import pytest

from zvisiongenerator.backends.mac.h3_video_encoder import _is_encoder_key


@pytest.mark.parametrize(
    ("key", "expected"),
    [
        ("encoder.conv_in.weight", True),
        ("encoder.down.0.block.0.conv1.bias", True),
        ("quant_conv.weight", True),
        ("decoder.layers.0.attn.q.weight", False),
        ("decoder.mask_token", False),
        ("post_quant_conv.weight", False),
    ],
)
def test_only_the_encoder_side_of_the_checkpoint_is_wanted(key: str, expected: bool) -> None:
    assert _is_encoder_key(key) is expected
