"""Tests for zvisiongenerator.utils.prompt_idea — length plans, variation rules, messages and the writer."""

from __future__ import annotations

import warnings
from dataclasses import replace

import pytest

from zvisiongenerator.utils.prompt_enhance import (
    ENHANCE_AXES,
    KEEP,
    LENGTH_AXIS,
    PRESERVATION_RULES,
    QUOTES_CHANGED_WARNING,
    STYLE_AXIS,
    EnhanceContext,
    EnhanceSettings,
    context_rules,
    plan_length,
    resolve_enhance_ceiling,
)
from zvisiongenerator.utils.prompt_enhance_video import FIRST_FRAME_PAIR_RULE, PAIR_REPLY_FORMAT, SCENE_ROLE_RULE, action_role_rule, plan_pair_length
from zvisiongenerator.utils.prompt_idea import (
    IDEA_BASE_WORDS,
    IDEA_FAILED_MESSAGE,
    IDEA_KEEP_DESCRIPTION,
    IDEA_PAIR_FALLBACK_WARNING,
    IdeaResult,
    build_idea_messages,
    build_idea_pair_messages,
    idea_contract,
    plan_idea_length,
    plan_idea_pair_length,
    write_from_idea,
)

_CEILING = 300
_IDEA = "cosy cabins in the snow at dusk"
_PAIR = "SCENE: A cabin in deep snow, warm windows.\nACTION: Smoke curls from the chimney as snow falls."
_START_IMAGE = EnhanceContext(reference_image=True)
_REFERENCES = EnhanceContext(references=2)


class _FakeEnhancer:
    """Yield scripted outputs, one per generate() call."""

    repo = "fake/repo"
    revision = None

    def __init__(self, outputs: list[str]):
        self.outputs = list(outputs)
        self.calls: list[dict] = []

    def generate(self, messages, *, seed, max_tokens, temperature, cancelled=None):
        self.calls.append({"messages": messages, "seed": seed})
        text = self.outputs.pop(0)
        for index in range(0, len(text), 4):
            yield text[index : index + 4]

    def close(self) -> None:
        pass


def _plan(idea: str = _IDEA, length: str = "same", **kwargs):
    return plan_idea_length(idea, length, ceiling=kwargs.pop("ceiling", _CEILING), **kwargs)


def _system(settings: EnhanceSettings | None = None, *, idea: str = _IDEA, context: EnhanceContext | None = None) -> str:
    settings = settings or EnhanceSettings()
    plan = _plan(idea, settings.length)
    return build_idea_messages(idea, settings, plan=plan, context=context)[0]["content"]


def _pair_system(settings: EnhanceSettings | None = None, *, idea: str = _IDEA, context: EnhanceContext | None = None) -> str:
    settings = settings or EnhanceSettings()
    plan = plan_idea_pair_length(idea, settings.length, ceiling=_CEILING)
    return build_idea_pair_messages(idea, settings, plan=plan, context=context)[0]["content"]


def _words(count: int) -> str:
    return " ".join(f"w{index}" for index in range(count))


class TestLengthPlans:
    def test_same_targets_the_base_words(self):
        assert _plan(length="same").target == IDEA_BASE_WORDS

    @pytest.mark.parametrize("length", ["shorter", "longer", "extra"])
    def test_other_lengths_scale_the_base_words(self, length):
        assert _plan(length=length) == plan_length(IDEA_BASE_WORDS, length, ceiling=_CEILING)

    def test_extra_is_capped_by_the_ceiling(self):
        uncapped = plan_length(IDEA_BASE_WORDS, "extra", ceiling=10_000).target
        ceiling = IDEA_BASE_WORDS + (uncapped - IDEA_BASE_WORDS) // 2
        assert IDEA_BASE_WORDS < ceiling < uncapped
        assert _plan(length="extra", ceiling=ceiling).target == ceiling

    def test_a_long_idea_is_not_cut(self):
        assert _plan(_words(IDEA_BASE_WORDS + 20), "same").target == IDEA_BASE_WORDS + 20

    def test_the_pair_plan_splits_the_same_budget_with_no_scene(self):
        assert plan_idea_pair_length(_IDEA, "longer", ceiling=_CEILING) == plan_pair_length(0, IDEA_BASE_WORDS, "longer", ceiling=_CEILING)

    def test_the_pair_plan_of_a_long_idea_follows_its_length(self):
        idea = _words(IDEA_BASE_WORDS + 20)
        assert plan_idea_pair_length(idea, "same", ceiling=_CEILING) == plan_pair_length(0, IDEA_BASE_WORDS + 20, "same", ceiling=_CEILING)


class TestImageMessages:
    def test_the_roles_and_the_idea_label(self):
        messages = build_idea_messages("  a fox  ", EnhanceSettings(), plan=_plan("a fox"))
        assert [m["role"] for m in messages] == ["system", "user"]
        assert messages[1]["content"] == "Idea: a fox"

    def test_the_enhance_preservation_text_is_absent(self):
        system = _system()
        assert not any(rule in system for rule in PRESERVATION_RULES)
        assert "never answer it" not in system and "Prompt:" not in system and "existing" not in system

    def test_a_fresh_idea_may_invent_subject_details_and_setting(self):
        system = _system()
        assert "Invent the subject's details, the setting, the composition and the light" in system
        assert "Copy names and quoted words" in system and "in English" in system

    def test_keep_adds_no_style_or_mood_rule(self):
        system = _system()
        assert "Style:" not in system and "Mood:" not in system

    def test_a_picked_style_adds_its_instruction(self):
        system = _system(EnhanceSettings(style="film"))
        assert STYLE_AXIS.option("film").instruction in system

    def test_quotes_are_copied_exactly(self):
        system = _system(idea='a sign saying "OPEN 24H" on a door')
        assert '"OPEN 24H"' in system and "copy it exactly" in system

    def test_the_frame_shape_is_applied(self):
        assert "landscape frame" in _system(context=EnhanceContext(orientation="landscape"))

    def test_references_are_named_and_the_subjects_come_from_them(self):
        system = _system(context=_REFERENCES)
        assert '"image 1" and "image 2"' in system
        assert "The reference images supply the subjects" in system
        assert "another subject" not in system and "setting" not in system

    def test_a_start_image_fixes_subjects_and_layout(self):
        system = _system(context=_START_IMAGE)
        assert "The start image fixes the subjects and layout" in system
        assert "; invent the style, mood, light and detail" in system
        assert "another subject" not in system and "setting" not in system

    def test_a_direction_note_is_carried(self):
        assert "Direction from the user (follow it): wet streets" in _system(EnhanceSettings(note="wet streets"))

    def test_the_length_rule_comes_last_and_follows_the_plan(self):
        plan = _plan(length="longer")
        system = build_idea_messages(_IDEA, EnhanceSettings(length="longer"), plan=plan)[0]["content"]
        assert f"- Length: {plan.lo}-{plan.hi} words." in system.splitlines()[-2]

    def test_no_detail_rule_without_a_picked_detail(self):
        assert "concrete visual detail" not in _system(context=_START_IMAGE)
        assert "Add detail on:" in _system(EnhanceSettings(details=("lighting",)))


class TestVideoMessages:
    def test_the_roles_and_the_idea_label(self):
        messages = build_idea_pair_messages(_IDEA, EnhanceSettings(), plan=plan_idea_pair_length(_IDEA, "same", ceiling=_CEILING))
        assert [m["role"] for m in messages] == ["system", "user"]
        assert messages[1]["content"] == f"Idea: {_IDEA}"

    def test_the_pair_format_and_role_lines(self):
        system = _pair_system()
        assert SCENE_ROLE_RULE in system and action_role_rule(EnhanceContext()) in system
        assert system.endswith(PAIR_REPLY_FORMAT)

    def test_the_enhance_preservation_text_is_absent(self):
        system = _pair_system()
        assert not any(rule in system for rule in PRESERVATION_RULES)
        assert "never answer it" not in system

    def test_a_fresh_idea_invents_who_where_and_what_happens(self):
        assert "Invent who and where, what happens" in _pair_system()

    def test_sound_only_with_audio(self):
        settings = EnhanceSettings(sound=("ambient",))
        assert "For the ACTION: describe" not in _pair_system(settings, context=EnhanceContext(audio=False))
        assert "For the ACTION: describe" in _pair_system(settings, context=EnhanceContext(audio=True))

    def test_the_start_image_variant_varies_the_action(self):
        system = _pair_system(context=_START_IMAGE)
        assert "The first frame fixes who and where" in system
        assert "; invent the action, the camera move and the moment" in system
        assert FIRST_FRAME_PAIR_RULE in system
        assert "another subject" not in system

    def test_a_start_image_keeps_the_scene_short_as_enhance_does(self):
        with_frame = _pair_system(context=_START_IMAGE)
        assert FIRST_FRAME_PAIR_RULE in with_frame and SCENE_ROLE_RULE not in with_frame
        without = _pair_system()
        assert SCENE_ROLE_RULE in without and FIRST_FRAME_PAIR_RULE not in without

    def test_the_references_variant(self):
        system = _pair_system(context=_REFERENCES)
        assert "The reference images supply who appears" in system
        assert '"<Picture 1>" and "<Picture 2>"' in system
        assert "another subject" not in system

    def test_the_first_frame_rule_is_stated_once(self):
        context = EnhanceContext(reference_image=True)
        duplicate = set(context_rules("video", context)) - set(context_rules("video", replace(context, reference_image=False)))
        assert duplicate
        system = _pair_system(context=context)
        assert FIRST_FRAME_PAIR_RULE in system
        assert not any(rule in system for rule in duplicate)

    def test_the_last_frame_rule_is_kept(self):
        context = EnhanceContext(reference_image=True, end_image=True)
        (last_frame_rule,) = set(context_rules("video", context)) - set(context_rules("video", replace(context, reference_image=False)))
        assert last_frame_rule in _pair_system(context=context)

    def test_scene_guidance_is_led_and_the_direction_covers_both_parts(self):
        system = _pair_system(EnhanceSettings(style="film", note="rain"))
        assert "For the SCENE: Style:" in system
        assert "Direction from the user (follow it in both parts): rain" in system

    def test_both_parts_get_a_length(self):
        system = _pair_system()
        assert "SCENE length:" in system and "ACTION length:" in system


def _write(outputs: list[str], *, idea: str = _IDEA, mode: str = "image", settings: EnhanceSettings | None = None, **kwargs):
    enhancer = _FakeEnhancer(outputs)
    result = write_from_idea(enhancer, idea, settings or EnhanceSettings(), mode=mode, seed=10, ceiling=_CEILING, **kwargs)
    return result, enhancer


class TestWriteImage:
    def test_a_clean_reply_is_the_prompt(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result, enhancer = _write(["Snow-covered cabins glow at dusk, smoke rising from each chimney."])
        assert result == IdeaResult(scene="", prompt="Snow-covered cabins glow at dusk, smoke rising from each chimney.")
        assert len(enhancer.calls) == 1 and enhancer.calls[0]["seed"] == 10
        assert enhancer.calls[0]["messages"][1]["content"] == f"Idea: {_IDEA}"

    def test_an_echo_is_retried_with_the_next_seed(self):
        result, enhancer = _write([_IDEA, "Snow-covered cabins glow at dusk."])
        assert result.prompt == "Snow-covered cabins glow at dusk."
        assert [call["seed"] for call in enhancer.calls] == [10, 11]

    def test_two_unusable_replies_fail_without_returning_the_idea(self):
        with pytest.raises(RuntimeError) as raised:
            _write(["", _IDEA])
        assert str(raised.value) == IDEA_FAILED_MESSAGE

    def test_a_changed_quote_is_kept_with_a_warning_at_the_caller(self):
        idea = 'a door with a sign "OPEN"'
        with pytest.warns(UserWarning, match=QUOTES_CHANGED_WARNING) as record:
            result, _ = _write(["A door with a sign that says open.", "A door with a sign that says shut."], idea=idea)
        assert result.prompt == "A door with a sign that says shut."
        assert record[0].filename == __file__

    def test_the_context_shapes_the_messages(self):
        _, enhancer = _write(["Snow-covered cabins glow at dusk."], context=_START_IMAGE)
        assert "The start image fixes the subjects and layout" in enhancer.calls[0]["messages"][0]["content"]

    @pytest.mark.parametrize("idea", ["", "   \n"])
    def test_a_blank_idea_is_refused(self, idea):
        with pytest.raises(ValueError, match="Enter an idea"):
            _write([], idea=idea)

    def test_parts_are_refused(self):
        with pytest.raises(ValueError, match="Rewrite"):
            _write([], settings=EnhanceSettings(parts="both"))

    def test_invalid_settings_are_refused(self):
        with pytest.raises(ValueError, match="Unknown style"):
            _write([], settings=EnhanceSettings(style="nope"))

    def test_extending_is_refused(self):
        with pytest.raises(ValueError, match="extend"):
            _write([], context=EnhanceContext(extends=True))

    def test_cancellation_raises(self):
        with pytest.raises(RuntimeError, match="cancelled"):
            _write(["Snow-covered cabins glow at dusk."], cancelled=lambda: True)


class TestWriteVideo:
    def test_a_valid_pair_is_parsed(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result, enhancer = _write([_PAIR], mode="video")
        assert result == IdeaResult(scene="A cabin in deep snow, warm windows.", prompt="Smoke curls from the chimney as snow falls.")
        assert len(enhancer.calls) == 1
        assert "SCENE:" in enhancer.calls[0]["messages"][0]["content"]

    def test_two_replies_without_a_pair_fall_back_to_the_action_with_a_warning(self):
        with pytest.warns(UserWarning, match=IDEA_PAIR_FALLBACK_WARNING) as record:
            result, enhancer = _write(["Smoke curls from the chimney.", "Smoke curls from the cabin chimney."], mode="video")
        assert result == IdeaResult(scene="", prompt="Smoke curls from the cabin chimney.")
        assert len(enhancer.calls) == 2
        assert record[0].filename == __file__

    def test_an_unusable_fallback_raises_the_idea_failure(self):
        with pytest.raises(RuntimeError) as raised:
            _write(["", ""], mode="video")
        assert str(raised.value) == IDEA_FAILED_MESSAGE

    def test_a_scene_with_invented_lettering_is_accepted_on_the_first_attempt(self):
        reply = 'SCENE: A diner at night, a neon sign reading "EAT" over the door.\nACTION: Rain falls as a car pulls up.'
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result, enhancer = _write([reply], mode="video")
        assert result == IdeaResult(scene='A diner at night, a neon sign reading "EAT" over the door.', prompt="Rain falls as a car pulls up.")
        assert len(enhancer.calls) == 1

    def test_invented_lettering_does_not_excuse_a_changed_quote_of_the_idea(self):
        idea = 'a man shouts "STOP" at a gate'
        reply = 'SCENE: A gate at night, a sign reading "EAT".\nACTION: A man shouts halt at the gate.'
        with pytest.warns(UserWarning, match=QUOTES_CHANGED_WARNING):
            result, _ = _write([reply, reply], idea=idea, mode="video", context=EnhanceContext(audio=True))
        assert result.scene == 'A gate at night, a sign reading "EAT".'

    def test_a_changed_quote_is_kept_with_a_warning(self):
        idea = 'a man shouts "STOP" at a gate'
        reply = "SCENE: A gate at night.\nACTION: A man shouts halt at the gate."
        with pytest.warns(UserWarning, match=QUOTES_CHANGED_WARNING):
            result, _ = _write([reply, reply], idea=idea, mode="video", context=EnhanceContext(audio=True))
        assert result.scene == "A gate at night."

    def test_a_flawed_pair_warns_at_the_caller_of_the_writer(self):
        idea = 'a man shouts "STOP" at a gate'
        reply = "SCENE: A gate at night.\nACTION: A man shouts halt at the gate."
        with pytest.warns(UserWarning, match=QUOTES_CHANGED_WARNING) as record:
            _write([reply, reply], idea=idea, mode="video", context=EnhanceContext(audio=True))
        assert record[0].filename == __file__

    def test_a_reply_that_only_repeats_the_idea_fails_instead_of_returning_it(self):
        with pytest.raises(RuntimeError) as raised:
            _write([_IDEA, _IDEA], mode="video")
        assert str(raised.value) == IDEA_FAILED_MESSAGE

    def test_extending_is_refused(self):
        with pytest.raises(ValueError, match="extend"):
            _write([], mode="video", context=EnhanceContext(extends=True))

    def test_parts_are_refused(self):
        with pytest.raises(ValueError, match="Rewrite"):
            _write([], mode="video", settings=EnhanceSettings(parts="action"))


class TestIdeaContract:
    def test_every_keep_option_is_described_as_left_to_the_idea(self):
        descriptions = idea_contract({})["descriptions"]
        keep_axes = {axis.key for axis in ENHANCE_AXES if KEEP in axis.slugs()}
        assert keep_axes and keep_axes <= set(descriptions)
        assert all(descriptions[key][KEEP] == IDEA_KEEP_DESCRIPTION for key in keep_axes)

    def test_each_length_names_its_word_target(self):
        ceiling = resolve_enhance_ceiling({}, family=None, mode="image")
        lengths = idea_contract({})["descriptions"]["length"]
        assert set(lengths) == set(LENGTH_AXIS.slugs())
        for slug, text in lengths.items():
            assert text == f"About {plan_idea_length('', slug, ceiling=ceiling).target} words"

    def test_the_configured_ceiling_caps_the_targets(self):
        config = {"prompt_enhancer": {"length": {"max_words": IDEA_BASE_WORDS}}}
        assert idea_contract(config)["descriptions"]["length"]["extra"] == f"About {IDEA_BASE_WORDS} words"
