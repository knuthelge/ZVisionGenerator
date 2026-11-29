"""Tests for the ``enhance`` record of an asset: building it, validating it, and writing and reading it in provenance."""

from __future__ import annotations

import warnings

import pytest

from tests._factories import use_enhancer_models
from zvisiongenerator.core.image_types import ImageGenerationRequest, ImageWorkingArtifacts
from zvisiongenerator.core.job_plan import EnhancerUsed, EnhanceStatus, IterationPlan
from zvisiongenerator.core.video_types import VideoGenerationRequest, VideoWorkingArtifacts
from zvisiongenerator.utils.enhance_record import (
    IDEA_TASK,
    build_audio_enhance_record,
    build_enhance_record,
    enhance_record_summary,
    enhance_reuse_param,
    enhancer_tier,
    is_idea_record,
    parse_enhance_record,
    planned_enhance_record,
)
from zvisiongenerator.utils.prompt_enhance import EnhanceSettings
from zvisiongenerator.utils.prompt_enhance_audio import AudioEnhanceSettings, audio_settings_from_mapping
from zvisiongenerator.utils.provenance import build_image_config_payload, build_video_config_payload, recorded_settings

_CONFIG: dict = {}


@pytest.fixture(autouse=True)
def _enhancer_models(monkeypatch, tmp_path):
    """Declare the Fast enhancer as ``org/fast@r1`` and the Smart one as ``org/smart``."""
    use_enhancer_models(monkeypatch, tmp_path, fast="org/fast@r1", smart="org/smart")


class TestTier:
    @pytest.mark.parametrize(("model", "tier"), [("org/fast@r1", "fast"), ("org/smart", "smart"), ("someone/else", "custom"), ("org/fast@other", "custom")])
    def test_tier_comes_from_the_configured_models(self, model, tier):
        assert enhancer_tier(_CONFIG, platform_key="linux", model=model) == tier

    @pytest.mark.parametrize("configured", ["~/models/mine", "{home}/models/mine"])
    @pytest.mark.parametrize("recorded", ["~/models/mine", "{home}/models/mine"])
    def test_a_local_custom_folder_matches_however_home_is_written(self, tmp_path, monkeypatch, configured, recorded):
        monkeypatch.setenv("HOME", str(tmp_path))
        (tmp_path / "models" / "mine").mkdir(parents=True)
        config = {"prompt_enhancer": {"user_model": configured.format(home=tmp_path)}}
        assert enhancer_tier(config, platform_key="linux", model=recorded.format(home=tmp_path)) == "custom"


class TestBuild:
    def test_a_local_model_folder_is_recorded_under_home_as_tilde(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HOME", str(tmp_path))
        folder = tmp_path / "models" / "enhancer"
        folder.mkdir(parents=True)
        record = build_enhance_record(EnhanceSettings(), mode="image", repo=str(folder), revision=None, tier="custom", fmt="text")
        assert record["model"] == "~/models/enhancer"
        config = {"prompt_enhancer": {"user_model": str(folder)}}
        parsed = parse_enhance_record(record, mode="image", config=config, platform_key="linux")
        assert (parsed["model"], parsed["tier"]) == ("~/models/enhancer", "custom")

    def test_image_record_leaves_out_video_options_and_an_empty_direction(self):
        record = build_enhance_record(EnhanceSettings(style="photo"), mode="image", repo="org/fast", revision="r1", tier="fast", fmt="text")
        assert record["model"] == "org/fast@r1" and record["tier"] == "fast" and record["format"] == "text"
        assert record["settings"]["style"] == "photo"
        assert not {"camera", "pace", "motion", "sound", "parts", "note"} & set(record["settings"])

    def test_video_record_keeps_motion_sound_and_parts(self):
        settings = EnhanceSettings(motion=("action",), sound=("ambient",), parts="action", note="at dusk")
        record = build_enhance_record(settings, mode="video", repo="org/fast", revision=None, tier="fast", fmt="text")
        assert record["settings"]["motion"] == ["action"] and record["settings"]["sound"] == ["ambient"]
        assert record["settings"]["parts"] == "action" and record["settings"]["note"] == "at dusk"
        assert record["model"] == "org/fast"

    def test_planned_record_only_for_an_enhanced_iteration(self):
        used = EnhancerUsed("org/smart", None, tier="smart", format="json")
        base = dict(run_index=0, set_name="a", prompt_index=0, prompt="a fox", seed=12345678, resolved_prompt="a fox", enhance=EnhanceSettings())
        enhanced = IterationPlan(**base, enhanced_prompt="A fox.", enhance_status=EnhanceStatus.ENHANCED)
        failed = IterationPlan(**base, enhance_status=EnhanceStatus.FAILED)
        assert planned_enhance_record(enhanced, used, mode="image")["format"] == "json"
        assert planned_enhance_record(failed, used, mode="image") is None
        assert planned_enhance_record(enhanced, None, mode="image") is None


class TestIdeaRecord:
    _USED = EnhancerUsed("org/fast", "r1", tier="fast", format="text")

    @staticmethod
    def _iteration(enhance=None):
        enhance = enhance or EnhanceSettings(style="photo")
        return IterationPlan(
            run_index=0, set_name="a", prompt_index=0, prompt="a fox", seed=12345678, resolved_prompt="a fox", enhance=enhance, enhanced_prompt="A fox.", enhance_status=EnhanceStatus.ENHANCED
        )

    def test_an_enhance_record_has_no_task_key(self):
        record = build_enhance_record(EnhanceSettings(), mode="image", repo="org/fast", revision=None, tier="fast", fmt="text")
        assert "task" not in record
        assert "task" not in planned_enhance_record(self._iteration(), self._USED, mode="image")

    @pytest.mark.parametrize("mode", ["image", "video"])
    def test_a_planned_idea_record_is_plain_text_with_the_idea_task(self, mode):
        record = planned_enhance_record(self._iteration(), self._USED, mode=mode, idea=True)
        assert (record["model"], record["tier"], record["format"], record["task"]) == ("org/fast@r1", "fast", "text", IDEA_TASK)
        assert record["settings"]["style"] == "photo"

    def test_an_idea_record_is_written_only_for_a_written_iteration(self):
        failed = IterationPlan(run_index=0, set_name="a", prompt_index=0, prompt="a fox", seed=12345678, resolved_prompt="a fox", enhance=EnhanceSettings(), enhance_status=EnhanceStatus.FAILED)
        assert planned_enhance_record(failed, self._USED, mode="image", idea=True) is None
        assert planned_enhance_record(self._iteration(), None, mode="image", idea=True) is None

    def test_only_a_record_with_the_idea_task_is_an_idea_record(self):
        record = planned_enhance_record(self._iteration(), self._USED, mode="image", idea=True)
        assert is_idea_record(record)
        assert not is_idea_record(planned_enhance_record(self._iteration(), self._USED, mode="image"))
        assert not is_idea_record({**record, "task": "style"})
        assert not is_idea_record(None) and not is_idea_record({})

    @pytest.mark.parametrize("mode", ["image", "video"])
    def test_parsing_keeps_the_idea_task(self, mode):
        record = planned_enhance_record(self._iteration(), self._USED, mode=mode, idea=True)
        assert parse_enhance_record(record, mode=mode) == record

    @pytest.mark.parametrize("task", ["style", "script", "", None, 7])
    def test_parsing_drops_any_other_task_without_an_error(self, task):
        raw = {"settings": {"style": "photo"}, "model": "org/fast@r1", "tier": "fast", "format": "text", "task": task}
        parsed = parse_enhance_record(raw, mode="image")
        assert "task" not in parsed and parsed["settings"]["style"] == "photo"

    def test_the_summary_says_from_an_idea_with_the_picked_options(self):
        record = planned_enhance_record(self._iteration(EnhanceSettings(style="film", note="wet")), self._USED, mode="image", idea=True)
        assert enhance_record_summary(record) == 'Fast · From an idea · Analog film, "wet"'

    def test_the_summary_without_options_never_says_general_rewrite(self):
        record = planned_enhance_record(self._iteration(EnhanceSettings()), EnhancerUsed("org/smart", None, tier="smart", format="text"), mode="video", idea=True)
        assert enhance_record_summary(record) == "Smart · From an idea"

    def test_the_idea_line_comes_before_the_audio_task_line(self):
        record = {"settings": {}, "model": "org/fast", "tier": "custom", "format": "text", "task": IDEA_TASK}
        assert enhance_record_summary(record) == "Custom model · From an idea"


class TestReadBack:
    def test_an_image_record_reads_back_without_warnings(self):
        record = build_enhance_record(EnhanceSettings(style="film"), mode="image", repo="org/fast", revision=None, tier="fast", fmt="text")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert parse_enhance_record(record, mode="image")["settings"]["style"] == "film"


class TestCameraAndColours:
    _SETTINGS = EnhanceSettings(palette="custom", colors=("#1B3A4B", "#E07A5F"), shot="wide", angle="low")

    @pytest.mark.parametrize("mode", ["image", "video"])
    def test_shot_angle_palette_and_colours_survive_a_round_trip(self, mode):
        record = build_enhance_record(self._SETTINGS, mode=mode, repo="org/fast", revision=None, tier="fast", fmt="text")
        assert {key: record["settings"][key] for key in ("palette", "colors", "shot", "angle")} == {"palette": "custom", "colors": ["#1B3A4B", "#E07A5F"], "shot": "wide", "angle": "low"}
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            parsed = parse_enhance_record(record, mode=mode)
        assert {key: parsed["settings"][key] for key in ("palette", "colors", "shot", "angle")} == {"palette": "custom", "colors": ["#1B3A4B", "#E07A5F"], "shot": "wide", "angle": "low"}

    def test_the_summary_names_shot_angle_and_palette_but_not_the_colours(self):
        record = build_enhance_record(self._SETTINGS, mode="image", repo="org/fast", revision=None, tier="fast", fmt="text")
        assert enhance_record_summary(record) == "Fast · Wide, Low angle, Custom"


class TestParse:
    def test_tier_is_worked_out_not_trusted(self):
        record = parse_enhance_record({"settings": {"style": "film"}, "model": "org/smart", "tier": "fast"}, mode="image", config=_CONFIG, platform_key="linux")
        assert record["tier"] == "smart"

    def test_absent_record_is_none(self):
        assert parse_enhance_record(None, mode="image") is None

    @pytest.mark.parametrize(
        "raw",
        [
            "not a mapping",
            {"settings": {}},
            {"settings": {"style": "nope"}, "model": "org/fast"},
            {"settings": {}, "model": "org/fast", "format": "yaml"},
            {"settings": {}, "model": "org/fast", "tier": "turbo"},
        ],
    )
    def test_malformed_record_is_rejected(self, raw):
        with pytest.raises(ValueError):
            parse_enhance_record(raw, mode="image")


class TestAudioRecord:
    def test_a_record_holds_the_task_and_only_the_audio_options_that_are_not_defaults(self):
        settings = audio_settings_from_mapping({"genre": "folk", "instruments": ["piano"], "note": "sparse"}, task="style")

        record = build_audio_enhance_record(settings, task="style", repo="org/fast", revision="r1", tier="fast")

        assert record == {"settings": {"genre": "folk", "instruments": ["piano"], "note": "sparse"}, "model": "org/fast@r1", "tier": "fast", "format": "text", "task": "style"}
        assert build_audio_enhance_record(AudioEnhanceSettings(), task="sound", repo="org/fast", revision=None, tier="fast")["settings"] == {}

    def test_a_local_model_folder_is_recorded_under_home_as_tilde(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HOME", str(tmp_path))

        record = build_audio_enhance_record(AudioEnhanceSettings(), task="style", repo=str(tmp_path / "models" / "fast"), revision=None, tier="custom")

        assert record["model"] == "~/models/fast"

    def test_parsing_normalizes_a_record_and_works_out_the_tier(self):
        raw = {"settings": {"genre": "folk", "note": ""}, "model": "org/smart", "tier": "fast", "format": "text", "task": "style"}

        record = parse_enhance_record(raw, mode="audio", config=_CONFIG, platform_key="linux")

        assert record == {"settings": {"genre": "folk"}, "model": "org/smart", "tier": "smart", "format": "text", "task": "style"}
        assert parse_enhance_record(record, mode="audio") == record

    def test_the_task_decides_which_options_a_record_may_hold(self):
        with pytest.raises(ValueError, match="only applies to music"):
            parse_enhance_record({"settings": {"genre": "folk"}, "model": "org/fast", "task": "sound"}, mode="audio")

    @pytest.mark.parametrize(
        "raw",
        [
            {"settings": {}, "model": "org/fast"},
            {"settings": {}, "model": "org/fast", "task": "poem"},
            {"settings": {}, "model": "org/fast", "task": "fill"},
            {"settings": {}, "model": "org/fast", "task": "style", "format": "json"},
            {"settings": {"genre": "nope"}, "model": "org/fast", "task": "style"},
            {"settings": {}, "model": "org/fast", "task": "style", "tier": "turbo"},
            {"settings": {}, "task": "style"},
        ],
    )
    def test_a_malformed_audio_record_is_rejected(self, raw):
        with pytest.raises(ValueError):
            parse_enhance_record(raw, mode="audio")

    def test_a_script_record_holds_what_the_helper_did_and_reads_back_unchanged(self):
        raw = {"settings": {"actions": ["fit"], "seconds": 20, "pace": "slow"}, "model": "org/fast@r1", "format": "text", "task": "script"}

        record = parse_enhance_record(raw, mode="audio", config=_CONFIG, platform_key="linux")

        assert record == {**raw, "tier": "fast"}
        assert parse_enhance_record(record, mode="audio") == record
        assert parse_enhance_record({**raw, "settings": {"actions": ["delivery"]}}, mode="audio")["settings"] == {"actions": ["delivery"]}

    def test_a_script_record_of_both_actions_lists_them_in_the_order_they_ran(self):
        raw = {"settings": {"actions": ["delivery", "fit"], "seconds": 20}, "model": "org/fast@r1", "format": "text", "task": "script"}

        record = parse_enhance_record(raw, mode="audio", config=_CONFIG, platform_key="linux")

        assert record["settings"] == {"actions": ["fit", "delivery"], "seconds": 20}
        assert enhance_record_summary(record) == "Fast · Script · Fit to 20 s, Add delivery"

    @pytest.mark.parametrize(
        "settings",
        [
            {},
            {"actions": ["poem"]},
            {"action": "fit", "seconds": 20},
            {"actions": ["fit"]},
            {"actions": ["fit"], "seconds": 2},
            {"actions": ["delivery"], "seconds": 20},
            {"actions": ["fit"], "seconds": 20, "genre": "folk"},
        ],
    )
    def test_a_script_record_with_settings_the_helper_cannot_make_is_rejected(self, settings):
        with pytest.raises(ValueError):
            parse_enhance_record({"settings": settings, "model": "org/fast", "task": "script"}, mode="audio")

    def test_the_summary_says_what_the_script_helper_did(self):
        record = {"model": "org/fast", "tier": "fast", "format": "text", "task": "script"}

        assert enhance_record_summary({**record, "settings": {"actions": ["delivery"]}}) == "Fast · Script · Add delivery"
        assert enhance_record_summary({**record, "settings": {"actions": ["fit"], "seconds": 20}}) == "Fast · Script · Fit to 20 s"
        assert enhance_record_summary({**record, "settings": {"actions": ["fit"], "seconds": 90, "pace": "very-slow"}, "tier": "smart"}) == "Smart · Script · Fit to 90 s, very slow pace"

    def test_an_image_record_is_not_read_as_an_audio_one(self):
        with pytest.raises(ValueError, match="task must be one of"):
            parse_enhance_record({"settings": {"style": "film"}, "model": "org/fast"}, mode="audio")
        assert "task" not in parse_enhance_record({"settings": {"style": "film"}, "model": "org/fast"}, mode="image")

    def test_the_summary_names_the_enhancer_the_task_and_the_audio_options(self):
        record = {"settings": {"music_mood": "melancholic", "genre": "folk"}, "model": "org/fast", "tier": "fast", "format": "text", "task": "style"}

        assert enhance_record_summary(record) == "Fast · Style · Folk, Melancholic"
        assert enhance_record_summary({**record, "settings": {}, "tier": "smart", "task": "sound"}) == "Smart · Sound · General rewrite"
        assert enhance_record_summary({**record, "settings": {"space": "forest", "note": "wet"}, "task": "sound", "tier": "custom"}) == 'Custom model · Sound · Forest, "wet"'

    def test_an_image_summary_has_no_task(self):
        assert enhance_record_summary({"settings": {"style": "film"}, "model": "org/fast", "tier": "fast"}) == "Fast · Analog film"

    def test_the_reuse_param_is_the_record_as_compact_json(self):
        record = {"settings": {}, "model": "org/fast", "tier": "fast", "format": "text", "task": "sound"}

        assert enhance_reuse_param(record) == {"enhance": '{"settings":{},"model":"org/fast","tier":"fast","format":"text","task":"sound"}'}
        assert enhance_reuse_param(None) == {} and enhance_reuse_param({}) == {}


def _image_request(**overrides):
    values = dict(backend=None, model=None, prompt="a fox in snow", model_name="zit", model_family="zimage", width=512, height=512, seed=12345678, steps=8, guidance=1.0)
    values.update(overrides)
    return ImageGenerationRequest(**values)


_RECORD = {"settings": {"style": "photo", "mood": "keep", "details": [], "length": "same"}, "model": "org/fast@r1", "tier": "fast", "format": "text"}


class TestProvenance:
    def test_job_rewrite_records_the_template_and_the_record(self):
        artifacts = ImageWorkingArtifacts(metadata={"enhanced_prompt": "A red fox curls up in deep snow."})
        payload = build_image_config_payload(_image_request(enhance_record=_RECORD), artifacts)
        assert payload["prompt"] == "A red fox curls up in deep snow."
        assert payload["prompt_input"] == "a fox in snow"
        assert payload["enhance"] == _RECORD

    def test_web_rewrite_records_the_users_own_text(self):
        request = _image_request(prompt="A red fox curls up in deep snow.", prompt_input="a fox in snow", enhance_record=_RECORD)
        payload = build_image_config_payload(request, ImageWorkingArtifacts())
        assert payload["prompt"] == "A red fox curls up in deep snow." and payload["prompt_input"] == "a fox in snow"

    def test_an_idea_image_records_the_written_prompt_and_no_input(self):
        """SC-6: the file's prompt is the written text, the idea is not saved, and the record names the idea task."""
        record = {**_RECORD, "task": IDEA_TASK}
        request = _image_request(prompt="a fox in snow", enhance_record=record)
        payload = build_image_config_payload(request, ImageWorkingArtifacts(metadata={"enhanced_prompt": "A red fox curls up in deep snow."}))
        assert payload["prompt"] == "A red fox curls up in deep snow."
        assert "prompt_input" not in payload and "scene_input" not in payload
        assert payload["enhance"]["task"] == IDEA_TASK
        assert recorded_settings(payload).enhance["task"] == IDEA_TASK

    def test_plain_image_records_neither(self):
        payload = build_image_config_payload(_image_request(), ImageWorkingArtifacts())
        assert "prompt_input" not in payload and "enhance" not in payload

    def test_video_records_the_record(self):
        record = {**_RECORD, "settings": {**_RECORD["settings"], "motion": ["action"], "sound": []}}
        request = VideoGenerationRequest(backend=None, model=None, prompt="a fox runs", enhance_record=record)
        payload = build_video_config_payload(request, VideoWorkingArtifacts(metadata={"enhanced_prompt": "A fox sprints."}))
        assert payload["enhance"] == record

    def test_an_idea_video_records_the_written_scene_and_prompt_and_no_inputs(self):
        """SC-6 for video: ``scene`` and ``prompt`` are the written texts; no ``scene_input`` or ``prompt_input``."""
        record = {**_RECORD, "task": IDEA_TASK, "settings": {**_RECORD["settings"], "motion": [], "sound": []}}
        request = VideoGenerationRequest(backend=None, model=None, prompt="a knight at a castle", scene="", enhance_record=record)
        artifacts = VideoWorkingArtifacts(metadata={"enhanced_prompt": "A knight rides in.", "enhanced_scene": "A grey castle at dusk."})
        payload = build_video_config_payload(request, artifacts)
        assert (payload["prompt"], payload["scene"]) == ("A knight rides in.", "A grey castle at dusk.")
        assert "prompt_input" not in payload and "scene_input" not in payload
        assert payload["enhance"]["task"] == IDEA_TASK

    def test_record_reads_back(self):
        payload = build_image_config_payload(_image_request(enhance_record=_RECORD), ImageWorkingArtifacts(metadata={"enhanced_prompt": "A fox."}))
        recorded = recorded_settings(payload)
        assert recorded.enhance["settings"]["style"] == "photo" and recorded.enhance["tier"] == "fast"
        assert recorded.prompt_input == "a fox in snow"

    def test_malformed_recorded_block_reads_as_none(self):
        assert recorded_settings({"prompt": "x", "enhance": {"model": "", "settings": {}}}).enhance is None
        assert recorded_settings({"prompt": "x"}).enhance is None
