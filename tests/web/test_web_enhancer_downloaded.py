"""Tests for the enhancer's download state, which follows the whole download plan (the weights and the processor files)."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from zvisiongenerator.utils.enhancer_models import enhancer_tier_models
from zvisiongenerator.web import model_download_plan as plan_module
from zvisiongenerator.web import workspace_api as workspace_api_module

_PROCESSOR_REPO = "Qwen/Qwen3.5-4B"


@pytest.fixture
def linux(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "linux")


def test_fast_needs_a_download_when_only_its_processor_files_are_missing(linux: None) -> None:
    repo, revision = enhancer_tier_models(platform_key="linux")["fast"]

    missing_processor = plan_module.enhancer_download_needed(repo, revision, unavailable=None, present=lambda target: target.repo_id == repo)
    everything = plan_module.enhancer_download_needed(repo, revision, unavailable=None, present=lambda target: True)

    assert (missing_processor, everything) == (True, False)


def test_smart_needs_only_its_own_weights(linux: None) -> None:
    repo, revision = enhancer_tier_models(platform_key="linux")["smart"]

    assert plan_module.enhancer_download_needed(repo, revision, unavailable=None, present=lambda target: target.repo_id != _PROCESSOR_REPO) is False


@pytest.mark.parametrize("needed", [True, False])
def test_the_workspace_contract_downloaded_follows_the_plan_for_fast_and_smart(monkeypatch: pytest.MonkeyPatch, linux: None, needed: bool) -> None:
    asked: list[str] = []

    def fake_needed(repo: str, revision: str | None, *, unavailable: str | None) -> bool:
        asked.append(repo)
        return needed

    monkeypatch.setattr(workspace_api_module, "enhancer_download_needed", fake_needed)

    contract = workspace_api_module.build_prompt_enhancer_contract(SimpleNamespace(app_config={}), budget_bytes=lambda: 16 * 2**30)

    fast, smart = (repo for repo, _ in enhancer_tier_models(platform_key="linux").values())
    assert asked == [fast, smart]
    assert contract["downloaded"] is (not needed)
    assert contract["smart"]["downloaded"] is (not needed)


def test_weights_on_disk_with_processor_files_missing_is_not_downloaded_and_shows_no_size(linux: None) -> None:
    fast_repo = enhancer_tier_models(platform_key="linux")["fast"][0]

    contract = workspace_api_module.build_prompt_enhancer_contract(
        SimpleNamespace(app_config={}),
        downloaded=lambda repo, revision: False,
        weights_present=lambda repo, revision: repo == fast_repo,
        budget_bytes=lambda: 16 * 2**30,
    )

    assert contract["downloaded"] is False
    assert contract["download_size_label"] is None
    assert contract["smart"]["download_size_label"] is not None


def test_nothing_on_disk_keeps_the_size_labels(linux: None) -> None:
    contract = workspace_api_module.build_prompt_enhancer_contract(
        SimpleNamespace(app_config={}),
        downloaded=lambda repo, revision: False,
        weights_present=lambda repo, revision: False,
        budget_bytes=lambda: 16 * 2**30,
    )

    assert contract["download_size_label"] == "9 GB"
    assert contract["smart"]["download_size_label"] == "19 GB"


def test_the_models_page_rows_hide_the_size_of_a_tier_whose_weights_are_on_disk(linux: None) -> None:
    fast_repo = enhancer_tier_models(platform_key="linux")["fast"][0]

    rows = workspace_api_module._enhancer_model_rows(
        {},
        weights_present=lambda repo, revision: repo == fast_repo,
        budget_bytes=lambda: 16 * 2**30,
        present=lambda target: False,
    )

    by_tier = {row["tier"]: row for row in rows}
    assert (by_tier["fast"]["downloaded"], by_tier["fast"]["download_size_label"]) == (False, None)
    assert by_tier["smart"]["download_size_label"] == "19 GB"
