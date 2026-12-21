"""Tests for the built-in prompt-enhancer facts read from the packaged metadata."""

from __future__ import annotations

import pytest

from zvisiongenerator.utils.enhance_record import enhancer_tier
from zvisiongenerator.utils.enhancer_models import enhancer_tier_models
from zvisiongenerator.utils.paths import join_huggingface_revision

_FAST_CUDA = ("coder3101/Qwen3.5-4B-heretic", "dc69b95668662490d2f84db1cf0bb61f8743f806")
_FAST_MAC = ("TheCluster/Qwen3.5-4B-Heretic-MLX-mxfp4", "e4b5f5774588676976564333a9a9bb68e4888ef1")
_SMART_CUDA = ("coder3101/gemma-4-12B-it-qat-q4_0-unquantized-heretic", "87e953323d9ae3940299c5a1303e1716de0ddc88")
_SMART_MAC = ("ailexleon/gemma-4-12B-it-qat-uncensored-heretic-mlx-4Bit", "99ec021f001f8ef0d66e265159893be766f44406")


@pytest.mark.parametrize("platform_key", ["linux", "win32"])
def test_the_cuda_tier_models_are_the_pinned_coder3101_repos(platform_key: str) -> None:
    assert enhancer_tier_models(platform_key=platform_key) == {"fast": _FAST_CUDA, "smart": _SMART_CUDA}


def test_the_macos_smart_pin_is_the_gemma_4_mlx_model_and_reads_as_smart() -> None:
    assert enhancer_tier_models(platform_key="darwin")["smart"] == _SMART_MAC
    assert enhancer_tier({}, platform_key="darwin", model=join_huggingface_revision(*_SMART_MAC)) == "smart"


def test_the_macos_fast_pin_is_the_mxfp4_model_and_reads_as_fast() -> None:
    assert enhancer_tier_models(platform_key="darwin")["fast"] == _FAST_MAC
    assert enhancer_tier({}, platform_key="darwin", model=join_huggingface_revision(*_FAST_MAC)) == "fast"
