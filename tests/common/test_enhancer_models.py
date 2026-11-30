"""Tests for the built-in prompt-enhancer facts read from the packaged metadata."""

from __future__ import annotations

import pytest

from zvisiongenerator.utils.enhance_record import enhancer_tier
from zvisiongenerator.utils.enhancer_models import enhancer_processor_target, enhancer_tier_models
from zvisiongenerator.utils.paths import join_huggingface_revision

_FAST_CUDA = ("coder3101/Qwen3.5-4B-heretic", "dc69b95668662490d2f84db1cf0bb61f8743f806")
_FAST_MAC = ("TheCluster/Qwen3.5-4B-Heretic-MLX-mxfp4", "e4b5f5774588676976564333a9a9bb68e4888ef1")
_SMART_CUDA = ("coder3101/Qwen3.5-9B-heretic", "554c40af4aef30991d9de3f2e692457f49c28691")


@pytest.mark.parametrize("platform_key", ["linux", "win32"])
def test_the_cuda_fast_model_carries_the_two_processor_files_of_the_base_model(platform_key: str) -> None:
    target = enhancer_processor_target(*_FAST_CUDA, platform_key=platform_key)

    assert target is not None
    assert (target.repo_id, target.revision) == ("Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a")
    assert target.allow_patterns == ("preprocessor_config.json", "video_preprocessor_config.json")


@pytest.mark.parametrize(
    ("repo", "revision", "platform_key"),
    [
        (*_SMART_CUDA, "linux"),
        ("someone/custom-llm", None, "linux"),
        ("coder3101/Qwen3.5-4B-heretic", "main", "linux"),
        ("coder3101/Qwen3.5-4B-heretic", None, "win32"),
        (*_FAST_MAC, "darwin"),
        (*_FAST_CUDA, "darwin"),
    ],
)
def test_only_the_cuda_fast_model_has_a_processor_target(repo: str, revision: str | None, platform_key: str) -> None:
    assert enhancer_processor_target(repo, revision, platform_key=platform_key) is None


@pytest.mark.parametrize("platform_key", ["linux", "win32"])
def test_the_cuda_tier_models_stay_the_first_target_of_each_tier(platform_key: str) -> None:
    assert enhancer_tier_models(platform_key=platform_key) == {"fast": _FAST_CUDA, "smart": _SMART_CUDA}


def test_the_macos_fast_pin_is_the_mxfp4_model_and_reads_as_fast() -> None:
    assert enhancer_tier_models(platform_key="darwin")["fast"] == _FAST_MAC
    assert enhancer_tier({}, platform_key="darwin", model=join_huggingface_revision(*_FAST_MAC)) == "fast"
