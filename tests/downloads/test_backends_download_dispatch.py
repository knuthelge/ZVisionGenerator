"""Tests for the platform dispatch of the download planners in ``zvisiongenerator.backends``."""

from __future__ import annotations

from typing import Any

import pytest

import zvisiongenerator.backends as backends
from zvisiongenerator.backends.cuda import download_plan as cuda_plan
from zvisiongenerator.backends.mac import download_plan as mac_plan
from zvisiongenerator.downloads.target import DownloadTarget
from zvisiongenerator.utils.enhancer_models import enhancer_tier_models
from zvisiongenerator.downloads.target import HubFiles
from zvisiongenerator.utils.ltx_facts import SEPARATE_TRANSFORMER_IGNORE


@pytest.mark.parametrize("platform", ["linux", "win32"])
def test_cuda_platforms_dispatch_to_the_cuda_planner(monkeypatch: pytest.MonkeyPatch, platform: str) -> None:
    monkeypatch.setattr(backends.sys, "platform", platform)
    index = {"vae": ["diffusers", "AutoencoderKL"]}

    (image,) = backends.image_download_plan("owner/repo", family="zimage", read_index=lambda repo, revision: index)
    video = backends.video_download_plan("owner/ltx", family="ltx", transformer_source=("a/b", "t.safetensors"), upscale=False, repo_ignore=SEPARATE_TRANSFORMER_IGNORE)
    enhancer = backends.enhancer_download_plan("owner/llm", "rev")

    assert image.ignore_patterns == cuda_plan.DIFFUSERS_IGNORE
    assert video == (DownloadTarget("owner/ltx", ignore_patterns=SEPARATE_TRANSFORMER_IGNORE), DownloadTarget("a/b", allow_patterns=("t.safetensors",)))
    assert enhancer == (DownloadTarget("owner/llm", "rev", cuda_plan.TRANSFORMERS_ALLOW_PATTERNS),)


@pytest.mark.parametrize("platform", ["linux", "win32"])
def test_the_cuda_fast_enhancer_plan_lists_the_model_and_its_processor_files(monkeypatch: pytest.MonkeyPatch, platform: str) -> None:
    monkeypatch.setattr(backends.sys, "platform", platform)
    repo, revision = enhancer_tier_models(platform_key=platform)["fast"]
    smart_repo, smart_revision = enhancer_tier_models(platform_key=platform)["smart"]

    fast = backends.enhancer_download_plan(repo, revision)
    smart = backends.enhancer_download_plan(smart_repo, smart_revision)

    assert [target.repo_id for target in fast] == [repo, "Qwen/Qwen3.5-4B"]
    assert fast[1].allow_patterns == ("preprocessor_config.json", "video_preprocessor_config.json")
    assert [target.repo_id for target in smart] == [smart_repo]


def test_cuda_dispatch_forwards_the_repo_ignore_and_keeps_the_revision(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(backends.sys, "platform", "linux")
    ignore = ("LTX-2.5-*.safetensors", "samples/*")

    plan = backends.video_download_plan("owner/ltx@abc", family="ltx", repo_ignore=ignore)

    assert plan == (DownloadTarget("owner/ltx", "abc", ignore_patterns=ignore),)


def test_macos_dispatch_forwards_text_encoder_bundled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(backends.sys, "platform", "darwin")

    assert backends.video_download_plan("owner/ltx@abc", family="ltx", text_encoder_bundled=True) == (DownloadTarget("owner/ltx", "abc"),)


def test_macos_dispatch_plans_a_pinned_pack_as_its_files(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(backends.sys, "platform", "darwin")
    pack = HubFiles("owner/ltx", "abc", ("t.safetensors", "c.json"))

    plan = backends.video_download_plan("owner/ltx@abc", family="ltx", mlx_packs={"owner/ltx@abc": pack}, mlx_text_encoder="owner/gemma@def")

    assert plan == (DownloadTarget("owner/ltx", "abc", ("t.safetensors", "c.json")), DownloadTarget("owner/gemma", "def", mac_plan.MLX_LM_ALLOW_PATTERNS))


def test_cuda_dispatch_ignores_text_encoder_bundled_and_the_mlx_arguments(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(backends.sys, "platform", "linux")
    pack = HubFiles("owner/ltx", "abc", ("t.safetensors",))

    plan = backends.video_download_plan("owner/ltx", family="ltx", text_encoder_bundled=True, mlx_packs={"owner/ltx": pack}, mlx_text_encoder="owner/gemma")

    assert plan == backends.video_download_plan("owner/ltx", family="ltx")


def test_macos_dispatches_to_the_mac_planner(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(backends.sys, "platform", "darwin")
    monkeypatch.setattr(mac_plan, "_mflux_patterns", lambda family: ["a/*"])
    monkeypatch.setattr(mac_plan, "_mflux_revision", lambda repo_id: None)

    assert backends.image_download_plan("owner/repo", family="zimage") == (DownloadTarget("owner/repo", None, ("a/*",)),)
    assert backends.video_download_plan("owner/ltx", family="ltx", repo_ignore=("x/*",), mlx_text_encoder="owner/gemma") == (
        DownloadTarget("owner/ltx"),
        DownloadTarget("owner/gemma", allow_patterns=mac_plan.MLX_LM_ALLOW_PATTERNS),
    )
    assert backends.enhancer_download_plan("owner/llm", None) == (DownloadTarget("owner/llm", None, mac_plan.MLX_ENHANCER_ALLOW_PATTERNS),)


def test_macos_image_dispatch_ignores_the_index_reader(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(backends.sys, "platform", "darwin")
    monkeypatch.setattr(mac_plan, "_mflux_patterns", lambda family: ["a/*"])
    monkeypatch.setattr(mac_plan, "_mflux_revision", lambda repo_id: None)

    def reader(repo_id: str, revision: str | None) -> dict[str, Any]:
        raise AssertionError("macOS does not read model_index.json")

    assert backends.image_download_plan("owner/repo", family="zimage", read_index=reader)


def test_unsupported_platform_raises_runtime_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(backends.sys, "platform", "freebsd")

    with pytest.raises(RuntimeError, match="freebsd"):
        backends.image_download_plan("owner/repo", family="zimage")
    with pytest.raises(RuntimeError, match="freebsd"):
        backends.video_download_plan("owner/ltx", family="ltx")
    with pytest.raises(RuntimeError, match="freebsd"):
        backends.enhancer_download_plan("owner/llm", None)


@pytest.mark.parametrize("platform", ["linux", "win32"])
def test_cuda_platforms_dispatch_h3_to_the_cuda_h3_planner(monkeypatch: pytest.MonkeyPatch, platform: str) -> None:
    monkeypatch.setattr(backends.sys, "platform", platform)
    seen: list[tuple[str, object, bool, bool]] = []
    monkeypatch.setattr(cuda_plan, "h3_download_plan", lambda model_ref, preset, *, upscale=False, references=False: (seen.append((model_ref, preset, upscale, references)), ())[1])
    preset = object()

    assert backends.h3_download_plan("owner/h3", preset, upscale=True) == ()
    assert backends.h3_download_plan("owner/h3", preset, references=True) == ()
    assert seen == [("owner/h3", preset, True, False), ("owner/h3", preset, False, True)]


def test_a_platform_without_an_h3_backend_has_no_h3_plan(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(backends.sys, "platform", "freebsd")

    with pytest.raises(RuntimeError, match="MiniMax H3"):
        backends.h3_download_plan("owner/h3", object())


def test_macos_dispatches_h3_to_the_mlx_planner_with_the_lora(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(backends.sys, "platform", "darwin")
    seen: list[tuple[str, object, object, bool]] = []
    sentinel = (DownloadTarget("o/r"),)
    monkeypatch.setattr(mac_plan, "h3_mlx_download_plan", lambda model_ref, preset, lora, *, references=False: (seen.append((model_ref, preset, lora, references)), sentinel)[1])
    preset, lora = object(), object()

    assert backends.h3_download_plan("owner/h3", preset, upscale=True, lora=lora) == sentinel
    assert backends.h3_download_plan("owner/h3", preset, lora=lora, references=True) == sentinel
    assert seen == [("owner/h3", preset, lora, False), ("owner/h3", preset, lora, True)]


def test_macos_h3_plan_needs_the_lora(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(backends.sys, "platform", "darwin")

    with pytest.raises(ValueError, match="turbo LoRA"):
        backends.h3_download_plan("owner/h3", object())
