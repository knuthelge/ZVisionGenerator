"""Tests for the built-in prompt-enhancer facts read from the packaged metadata."""

from __future__ import annotations

import pytest

from zvisiongenerator.utils.enhance_record import enhancer_tier
from zvisiongenerator.utils.enhancer_models import enhancer_tier_models
from zvisiongenerator.utils.paths import join_huggingface_revision

_FAST_CUDA = ("coder3101/Qwen3.5-4B-heretic", "dc69b95668662490d2f84db1cf0bb61f8743f806")
_FAST_MAC = ("TheCluster/Qwen3.5-4B-Heretic-MLX-mxfp4", "e4b5f5774588676976564333a9a9bb68e4888ef1")
_SMART_CUDA = ("coder3101/Qwen3.5-9B-heretic", "554c40af4aef30991d9de3f2e692457f49c28691")


@pytest.mark.parametrize("platform_key", ["linux", "win32"])
def test_the_cuda_tier_models_are_the_pinned_coder3101_repos(platform_key: str) -> None:
    assert enhancer_tier_models(platform_key=platform_key) == {"fast": _FAST_CUDA, "smart": _SMART_CUDA}


def test_the_macos_fast_pin_is_the_mxfp4_model_and_reads_as_fast() -> None:
    assert enhancer_tier_models(platform_key="darwin")["fast"] == _FAST_MAC
    assert enhancer_tier({}, platform_key="darwin", model=join_huggingface_revision(*_FAST_MAC)) == "fast"
