"""Tests for the Idea prompt source in the Web UI API: its contract, submission, refusals, recent prompts and stored settings."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from tests._factories import load_packaged_config
from tests.web._helpers import make_resolved_image_defaults, make_web_config, patch_image_submit_dependencies

import zvisiongenerator.backends as backends_module
from zvisiongenerator.utils.image_model_detect import ImageModelInfo
from zvisiongenerator.utils.prompt_enhance import EnhanceSettings
from zvisiongenerator.utils.prompt_idea import IDEA_KEEP_DESCRIPTION, idea_contract
from zvisiongenerator.web import server as web_server
from zvisiongenerator.web import workspace_api as workspace_api_module
from zvisiongenerator.web.config import WebUiDefaultModels
from zvisiongenerator.web.workspace_contract import CANONICAL_WORKFLOW_VALUES, IDEA_CONTROL, PROMPT_SOURCE_VALUES, WORKFLOW_DEFINITIONS

_SETTINGS = json.dumps({"style": "film", "length": "longer"})


@pytest.fixture(autouse=True)
def _linux(monkeypatch):
    monkeypatch.setattr(backends_module.sys, "platform", "linux")


@pytest.fixture
def image_jobs(monkeypatch, tmp_path) -> list[dict[str, Any]]:
    """Accept image submits on a model without loading anything; each queued job's keyword arguments are collected."""
    web_config = make_web_config()
    web_config.output_dir = str(tmp_path)
    web_config.default_models = WebUiDefaultModels(image="zit", video="ltx-8")
    jobs: list[dict[str, Any]] = []
    patch_image_submit_dependencies(
        monkeypatch,
        model_info=ImageModelInfo(family="zimage", is_distilled=False, size=None),
        defaults=make_resolved_image_defaults(),
        submitted=jobs,
    )
    monkeypatch.setattr(web_server, "load_web_config", lambda: web_config)
    return jobs


@pytest.fixture
def video_jobs(monkeypatch) -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []
    monkeypatch.setattr(web_server, "require_ffmpeg", lambda: None)
    monkeypatch.setattr(web_server.web_runner, "submit_video_request_job", lambda **kwargs: jobs.append(kwargs) or "job-1")
    return jobs


def _video_config(tmp_path) -> SimpleNamespace:
    return SimpleNamespace(
        app_config=load_packaged_config(),
        output_dir=str(tmp_path),
        default_models=WebUiDefaultModels(image="zit", video="ltx-8"),
        video_model_options=("ltx-8",),
        video_ratios=("16:9",),
        video_size_options={"16:9": ("xs", "s")},
        video_size_dimensions={"16:9": {"xs": (576, 320), "s": (768, 448)}},
    )


def _post_image(**data):
    with TestClient(web_server.app) as client:
        return client.post("/api/generate", data={"mode": "image", "model": "zit", "workflow": "txt2img", "prompt_source": "idea", "prompt": "a fox in the snow", **data})


class TestContract:
    def test_idea_is_a_prompt_source(self):
        assert "idea" in PROMPT_SOURCE_VALUES

    @pytest.mark.parametrize("workflow", ["txt2img", "img2img", "txt2vid", "img2vid"])
    def test_the_workflows_that_write_a_prompt_offer_the_control(self, workflow):
        assert IDEA_CONTROL in WORKFLOW_DEFINITIONS[workflow]["visible_controls"]

    def test_no_other_workflow_offers_it(self):
        offering = {name for name in CANONICAL_WORKFLOW_VALUES if IDEA_CONTROL in WORKFLOW_DEFINITIONS[name]["visible_controls"]}
        assert offering == {"txt2img", "img2img", "txt2vid", "img2vid"}

    def test_the_enhancer_contract_describes_the_idea_options(self):
        config = SimpleNamespace(app_config={"prompt_enhancer": {}})

        contract = workspace_api_module.build_prompt_enhancer_contract(config, downloaded=lambda repo, rev: False)

        assert contract["idea"] == idea_contract(config.app_config)
        descriptions = contract["idea"]["descriptions"]
        assert descriptions["style"] == {"keep": IDEA_KEEP_DESCRIPTION}
        assert set(descriptions["length"]) == {"shorter", "same", "longer", "extra"}

    def test_the_idea_options_match_the_matrix_axes(self):
        config = SimpleNamespace(app_config={"prompt_enhancer": {}})

        contract = workspace_api_module.build_prompt_enhancer_contract(config, downloaded=lambda repo, rev: False)

        axes = {axis["key"] for axis in contract["matrix"]["axes"]}
        assert set(contract["idea"]["descriptions"]) <= axes
        for axis in contract["matrix"]["axes"]:
            keys = set(contract["idea"]["descriptions"].get(axis["key"], {}))
            assert keys <= {option["slug"] for option in axis["options"]}

    def test_the_idea_options_are_listed_without_an_enhancer_model(self):
        config = SimpleNamespace(app_config={"prompt_enhancer": {"user_model": "a/b@"}})

        contract = workspace_api_module.build_prompt_enhancer_contract(config, downloaded=lambda repo, rev: False)

        assert contract["error"] is not None and "descriptions" in contract["idea"]


class TestSubmission:
    def test_an_image_idea_reaches_the_args(self, image_jobs):
        response = _post_image(enhance_settings=_SETTINGS, runs="3")

        assert response.status_code == 200
        (job,) = image_jobs
        args = job["args"]
        assert args.idea is True and args.no_enhance is False
        assert args.enhance == EnhanceSettings(style="film", length="longer")
        assert (args.enhance_model, args.enhance_format, args.runs) == (None, None, 3)
        assert job["prompts_data"] == {"web": [("a fox in the snow", None)]}
        assert job["enhance_by_set"] is None

    def test_no_settings_write_with_the_defaults(self, image_jobs):
        _post_image()

        assert image_jobs[0]["args"].enhance == EnhanceSettings()

    @pytest.mark.filterwarnings("ignore:The Smart enhancer is unavailable")
    def test_smart_is_honoured(self, image_jobs):
        _post_image(enhance_model="smart")

        assert image_jobs[0]["args"].enhance_model == "smart"

    def test_an_unknown_enhancer_is_refused(self, image_jobs):
        response = _post_image(enhance_model="someone/repo")

        assert response.status_code == 422 and "enhance_model" in response.json()["detail"]

    def test_a_negative_prompt_is_kept(self, image_jobs):
        _post_image(negative_prompt="blurry")

        assert image_jobs[0]["prompts_data"] == {"web": [("a fox in the snow", "blurry")]}

    def test_the_stored_settings_keep_the_idea_source_for_reuse(self, image_jobs):
        _post_image(enhance_settings=_SETTINGS)

        settings = image_jobs[0]["context"]["settings"]
        assert settings["prompt_source"] == "idea" and settings["prompt"] == "a fox in the snow"
        assert settings["enhance_settings"] == _SETTINGS

    @pytest.mark.filterwarnings("ignore:The Smart enhancer is unavailable")
    def test_a_video_idea_reaches_the_args(self, video_jobs, tmp_path):
        form = {"model": "ltx-8", "prompt_source": "idea", "prompt": "a fox runs", "enhance_settings": _SETTINGS, "enhance_model": "smart", "runs": "2"}

        response = web_server._submit_video_job(form, _video_config(tmp_path))

        (job,) = video_jobs
        args = job["args"]
        assert args.idea is True and args.no_enhance is False
        assert args.enhance == EnhanceSettings(style="film", length="longer")
        assert (args.enhance_model, args.enhance_format, args.runs) == ("smart", None, 2)
        assert args.scene is None and args.prompt == "a fox runs"
        assert job["prompts_data"] == {"web": [("a fox runs", None)]}
        assert response["context"]["settings"]["prompt_source"] == "idea"

    def test_other_sources_do_not_set_the_idea_flag(self, image_jobs):
        _post_image(prompt_source="inline", enhance_auto="true", enhance_settings=_SETTINGS)

        args = image_jobs[0]["args"]
        assert not getattr(args, "idea", False) and args.enhance == EnhanceSettings(style="film", length="longer")


class TestRefusals:
    @pytest.mark.parametrize(
        ("data", "message"),
        [
            ({"prompt": ""}, "Write an idea first."),
            ({"prompt": "   "}, "Write an idea first."),
            ({"scene": "A pier."}, "scene can't be combined with an idea"),
            ({"json_prompt": '{"high_level_description": "a fox"}'}, "json_prompt can't be combined with an idea"),
            ({"enhance_auto": "true"}, "enhance_auto can't be combined with an idea"),
            ({"enhance_format": "json"}, "enhance_format=json can't be combined with an idea"),
            ({"enhance_settings": json.dumps({"parts": "action"})}, "Rewrite doesn't apply to an idea."),
            ({"workflow": "edit"}, "Idea isn't available for edit."),
            ({"enhance_settings": "not json"}, "enhance_settings must be a JSON object"),
            ({"enhance_settings": "[]"}, "must be a mapping"),
        ],
    )
    def test_an_image_idea_that_cannot_be_written_is_refused(self, image_jobs, data, message):
        response = _post_image(**data)

        assert response.status_code == 422
        assert message in response.json()["detail"]
        assert image_jobs == []

    @pytest.mark.parametrize(
        ("extra", "message"),
        [
            ({"prompt": ""}, "Write an idea first."),
            ({"scene": "A pier."}, "scene can't be combined with an idea"),
            ({"next_part": ["", "She waves."]}, "next_part can't be combined with an idea"),
            ({"enhance_auto": "true"}, "enhance_auto can't be combined with an idea"),
            ({"enhance_settings": json.dumps({"parts": "both"})}, "Rewrite doesn't apply to an idea."),
            ({"workflow": "extend"}, "Idea isn't available for extend."),
        ],
    )
    def test_a_video_idea_that_cannot_be_written_is_refused(self, video_jobs, tmp_path, extra, message):
        form = {"model": "ltx-8", "prompt_source": "idea", "prompt": "a fox runs", **extra}

        with pytest.raises(ValueError, match=message):
            web_server._submit_video_job(form, _video_config(tmp_path))

        assert video_jobs == []

    def test_a_prompt_that_is_not_an_idea_is_not_checked_for_one(self, image_jobs):
        response = _post_image(prompt_source="inline", scene="ignored for images")

        assert response.status_code == 200


class TestRecentPrompts:
    def test_an_idea_is_not_remembered(self, image_jobs):
        web_server.recent_prompts.clear("image")

        response = _post_image()

        assert response.status_code == 200
        assert web_server.recent_prompts.search("", "image") == []

    def test_an_inline_prompt_still_is(self, image_jobs):
        web_server.recent_prompts.clear("image")

        _post_image(prompt_source="inline", prompt="a red fox")

        assert [entry["prompt"] for entry in web_server.recent_prompts.search("", "image")] == ["a red fox"]


# What the Web UI's Idea mode posts: `buildFormData` drops scene, json_prompt and enhance_auto, a blank scene is no field, and the
# Idea variant of PromptEnhancer adds `enhance_settings` (`ideaSettingsPayload`: every axis, no `parts`) and `enhance_model` for Smart.
_IMAGE_PAYLOAD = {"style": "film", "mood": "keep", "theme": "keep", "shot": "keep", "angle": "keep", "palette": "keep", "colors": [], "details": [], "length": "longer", "note": "at dusk"}
_VIDEO_PAYLOAD = {**_IMAGE_PAYLOAD, "camera": "keep", "pace": "keep", "motion": ["action"]}


class TestFrontendForm:
    def test_the_image_form_the_page_builds_is_accepted(self, image_jobs):
        response = _post_image(
            negative_prompt="",
            enhance_settings=json.dumps(_IMAGE_PAYLOAD),
            lora="",
            runs="2",
        )

        assert response.status_code == 200
        (job,) = image_jobs
        assert job["args"].idea is True
        assert job["args"].enhance == EnhanceSettings(style="film", length="longer", note="at dusk")
        assert job["prompts_data"] == {"web": [("a fox in the snow", None)]}

    @pytest.mark.filterwarnings("ignore:The Smart enhancer is unavailable")
    def test_the_video_form_the_page_builds_is_accepted(self, video_jobs, tmp_path):
        form = {
            "model": "ltx-8",
            "workflow": "txt2vid",
            "prompt_source": "idea",
            "prompt": "a fox runs",
            "enhance_settings": json.dumps(_VIDEO_PAYLOAD),
            "enhance_model": "smart",
        }

        web_server._submit_video_job(form, _video_config(tmp_path))

        (job,) = video_jobs
        assert job["args"].idea is True and job["args"].enhance_model == "smart"
        assert job["args"].enhance == EnhanceSettings(style="film", length="longer", note="at dusk", motion=("action",))
        assert job["args"].enhance.parts is None

    def test_video_only_options_in_an_image_idea_are_ignored_with_a_warning(self, image_jobs):
        with pytest.warns(UserWarning, match="only applies to video"):
            response = _post_image(enhance_settings=json.dumps(_VIDEO_PAYLOAD))

        assert response.status_code == 200


class TestPartsNull:
    @pytest.mark.filterwarnings("ignore:'parts' only applies")
    def test_a_null_parts_is_no_parts(self, image_jobs):
        response = _post_image(enhance_settings=json.dumps({"style": "film", "parts": None}))

        assert response.status_code == 200
        assert image_jobs[0]["args"].enhance.parts is None


class TestRecentPromptEntry:
    def test_an_idea_has_no_entry_and_an_inline_prompt_has(self):
        from zvisiongenerator.web.recent_prompts import recent_prompt_entry

        kwargs = {"prompt": "a fox", "json_prompt": None, "scene": None, "negative_prompt": None, "mode": "image", "used_at": 1.0}
        assert recent_prompt_entry(prompt_source="idea", **kwargs) is None
        assert recent_prompt_entry(prompt_source="inline", **kwargs) is not None
