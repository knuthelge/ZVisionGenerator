"""Tests for the encoder-only load of the MiniMax H3 video VAE on macOS: which checkpoint tensors are wanted and which phases use it."""

from __future__ import annotations

import ast

import pytest

from tests._paths import REPO_ROOT
from zvisiongenerator.backends.mac.h3_video_encoder import is_encoder_key

STAGED = REPO_ROOT / "zvisiongenerator" / "backends" / "mac" / "h3_staged.py"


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
    assert is_encoder_key(key) is expected


def test_the_encode_phases_load_the_encoder_and_the_decode_phase_loads_the_whole_vae() -> None:
    """Which VAE loader each phase of ``h3_staged`` calls: the two encodes the encoder-only one, the decode alone the fork's."""
    tree = ast.parse(STAGED.read_text(encoding="utf-8"))
    uses: dict[str, set[str]] = {}
    for function in (node for node in tree.body if isinstance(node, ast.FunctionDef)):
        called = {call.func.id for call in ast.walk(function) if isinstance(call, ast.Call) and isinstance(call.func, ast.Name)}
        uses[function.name] = called & {"load_video_vae", "load_video_vae_encoder"}
    assert uses["_encode_tail"] == {"load_video_vae_encoder"}
    assert uses["_keyframe_rows"] == {"load_video_vae_encoder"}
    assert uses["_decode_video"] == {"load_video_vae"}
