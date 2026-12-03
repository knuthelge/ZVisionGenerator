"""Tests for zvisiongenerator.utils.prompt_idea — length plans, variation rules, messages and the writer."""

from __future__ import annotations

import warnings

import pytest

from zvisiongenerator.utils.prompt_enhance import (
    ENHANCE_AXES,
    FIRST_FRAME_RULES,
    FIRST_LAST_FRAME_RULES,
    FORM_PAIR,
    FORM_PARTS,
    KEEP,
    LENGTH_AXIS,
    PRESERVATION_RULES,
    QUOTES_CHANGED_WARNING,
    START_PICTURE_RULE,
    STYLE_AXIS,
    EnhanceContext,
    EnhanceSettings,
    ImageNotes,
    frame_rule,
    plan_length,
    references_rule,
    resolve_enhance_ceiling,
)
from zvisiongenerator.utils.prompt_enhance_video import PAIR_REPLY_FORMAT, REFERENCE_SCENE_ROLE_RULE, SCENE_ROLE_RULE, action_role_rule, plan_pair_length
from zvisiongenerator.utils.prompt_idea import (
    _COPY_NAMES_RULE,
    _ENGLISH_RULE,
    _freedom_rule,
    _variation,
    IDEA_BASE_WORDS,
    IDEA_BEAT_FLOOR_WORDS,
    IDEA_CAMERA_MAX_WORDS,
    IDEA_FAILED_MESSAGE,
    IDEA_PARTS_FAILED_MESSAGE,
    IDEA_KEEP_DESCRIPTION,
    IDEA_PAIR_FALLBACK_WARNING,
    IdeaResult,
    build_idea_messages,
    build_idea_pair_messages,
    build_idea_parts_messages,
    idea_contract,
    idea_triggers,
    move_speech_to_part_one,
    parse_idea_parts,
    plan_idea_length,
    plan_idea_pair_length,
    plan_idea_parts_length,
    with_idea_triggers,
    write_from_idea,
)

_CEILING = 300
_MAX_TOKENS = 700
_SPEECH_IDEA = 'a street musician starts a song and says "Thank you all"'
_IDEA = "cosy cabins in the snow at dusk"
_PAIR = "SCENE: A cabin in deep snow, warm windows.\nACTION: Smoke curls from the chimney as snow falls."
_PARTS_SCENE = "SCENE: who and where, the look, the style and the light. No actions, no events, no camera."
_PARTS_CAMERA = "CAMERA: the camera's setup and its one move through the whole video, sent with every part; no people, no actions, no events."
_START_IMAGE = EnhanceContext(reference_image=True, notes=ImageNotes(start="A snowy street."))
_REFERENCES = EnhanceContext(references=2, notes=ImageNotes(references=("A woman.", "A street.")))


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
        assert _COPY_NAMES_RULE in system and _ENGLISH_RULE in system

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
        assert frame_rule("landscape") in _system(context=EnhanceContext(orientation="landscape"))

    def test_references_are_named_and_the_subjects_come_from_them(self):
        system = _system(context=_REFERENCES)
        assert references_rule(2, video=False, text="idea", seen=True) in system
        assert _freedom_rule(_variation("image", _REFERENCES)) in system
        assert "another subject" not in system and "setting" not in system

    def test_a_start_picture_has_one_rule_for_what_stays_and_the_idea_invents_the_rest(self):
        system = _system(context=_START_IMAGE)
        assert START_PICTURE_RULE.format(text="idea") in system
        assert _freedom_rule(_variation("image", _START_IMAGE)) in system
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
        assert _freedom_rule(_variation("video", _START_IMAGE)) in system
        assert FIRST_FRAME_RULES[FORM_PAIR] in system
        assert "another subject" not in system

    def test_a_first_frame_says_who_and_where_in_a_few_words_as_enhance_does(self):
        with_frame = _pair_system(context=_START_IMAGE)
        assert FIRST_FRAME_RULES[FORM_PAIR] in with_frame and SCENE_ROLE_RULE not in with_frame
        without = _pair_system()
        assert SCENE_ROLE_RULE in without and FIRST_FRAME_RULES[FORM_PAIR] not in without

    def test_the_references_variant(self):
        system = _pair_system(context=_REFERENCES)
        assert _freedom_rule(_variation("video", _REFERENCES)) in system
        assert references_rule(2, video=True, text="idea", seen=True) in system and "<Picture" not in system
        assert REFERENCE_SCENE_ROLE_RULE in system and SCENE_ROLE_RULE not in system
        assert "another subject" not in system

    def test_the_first_frame_rule_is_stated_once(self):
        system = _pair_system(context=EnhanceContext(reference_image=True, notes=ImageNotes(start="A cafe.")))
        assert system.count(FIRST_FRAME_RULES[FORM_PAIR]) == 1

    def test_the_first_and_last_frame_rule_is_one_rule(self):
        context = EnhanceContext(reference_image=True, end_image=True, notes=ImageNotes(start="A cafe.", end="An empty cafe."))
        system = _pair_system(context=context)
        assert system.count(FIRST_LAST_FRAME_RULES[FORM_PAIR]) == 1 and FIRST_FRAME_RULES[FORM_PAIR] not in system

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
        assert START_PICTURE_RULE.format(text="idea") in enhancer.calls[0]["messages"][0]["content"]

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


_SECONDS = (5.0, 4.0, 4.0)


def _parts_reply(count: int = 3, *, scene: str = "A busker on a cobbled square.", camera: str = "A slow push-in on a steady tripod.") -> str:
    beats = "\n".join(f"PART {number}: Beat {number} follows on." for number in range(1, count + 1))
    return f"SCENE: {scene}\nCAMERA: {camera}\n{beats}"


def _parts_plan(length: str = "same", seconds: tuple[float, ...] = _SECONDS, idea: str = _IDEA):
    return plan_idea_parts_length(idea, length, part_seconds=seconds, ceiling=_CEILING, max_tokens=_MAX_TOKENS)


def _parts_system(settings: EnhanceSettings | None = None, *, seconds: tuple[float, ...] = _SECONDS, idea: str = _IDEA, context: EnhanceContext | None = None) -> str:
    settings = settings or EnhanceSettings()
    plan = _parts_plan(settings.length, seconds, idea)
    return build_idea_parts_messages(idea, settings, plan=plan, part_seconds=seconds, context=context)[0]["content"]


class TestPartsLengthPlan:
    def test_one_parts_prompt_aims_at_a_one_clip_total(self):
        idea = _words(IDEA_BASE_WORDS)
        plan = _parts_plan("same", (4.0, 4.0, 4.0), idea)
        pair = plan_idea_pair_length(idea, "same", ceiling=_CEILING)
        assert plan.total == pair.total
        assert plan.scene == pair.scene
        assert plan.scene.target + plan.camera.target + plan.beats[0].target == pair.total.target

    def test_the_camera_gets_a_third_of_a_one_clip_actions_share(self):
        plan = _parts_plan()
        pair = plan_idea_pair_length(_IDEA, "same", ceiling=_CEILING)
        assert plan.camera.target == round(pair.action.target / 3)
        assert IDEA_BEAT_FLOOR_WORDS <= plan.camera.target <= IDEA_CAMERA_MAX_WORDS

    @pytest.mark.parametrize("length", ["shorter", "same", "longer", "extra"])
    def test_the_camera_stays_small_and_the_beats_get_the_rest(self, length):
        plan = _parts_plan(length, (5.0, 5.0, 5.0), _words(120))
        assert IDEA_BEAT_FLOOR_WORDS <= plan.camera.target <= IDEA_CAMERA_MAX_WORDS
        assert plan.beats[0].target > plan.camera.target

    def test_a_shorter_part_gets_a_shorter_beat(self):
        beats = _parts_plan().beats
        assert beats[0].target > beats[1].target == beats[2].target >= IDEA_BEAT_FLOOR_WORDS

    def test_a_beat_never_goes_below_the_floor(self):
        plan = _parts_plan("shorter", (8.0, 1.0, 1.0))
        assert IDEA_BEAT_FLOOR_WORDS == 8
        assert all(beat.target >= 8 for beat in plan.beats)

    @pytest.mark.parametrize("length", ["same", "longer", "extra"])
    def test_each_parts_upper_bounds_stay_within_the_ceiling(self, length):
        plan = _parts_plan(length, (5.0,) * 7)
        assert all(plan.scene.hi + plan.camera.hi + beat.hi <= _CEILING for beat in plan.beats)

    @pytest.mark.parametrize("count", [5, 6, 7])
    def test_the_whole_replys_upper_bounds_fit_the_token_budget(self, count):
        plan = _parts_plan("extra", (5.0,) * count)
        assert plan.scene.hi + plan.camera.hi + sum(beat.hi for beat in plan.beats) <= int(_MAX_TOKENS * 0.7)

    def test_the_budget_caps_the_beats_only_for_five_extra_parts_and_more(self):
        four, five = _parts_plan("extra", (5.0,) * 4), _parts_plan("extra", (5.0,) * 5)
        assert all(beat.hi == beat.target + max(3, round(beat.target * 0.15)) for beat in four.beats)
        assert all(beat.hi < beat.target + max(3, round(beat.target * 0.15)) for beat in five.beats)

    def test_a_longer_parts_beat_gets_a_larger_share_of_the_cap(self):
        plan = _parts_plan("extra", (8.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0))
        assert plan.beats[0].hi > plan.beats[1].hi


class TestPartsMessages:
    def test_the_roles_and_the_idea_label(self):
        plan = _parts_plan()
        messages = build_idea_parts_messages(_IDEA, EnhanceSettings(), plan=plan, part_seconds=_SECONDS)
        assert [m["role"] for m in messages] == ["system", "user"]
        assert messages[1]["content"] == f"Idea: {_IDEA}"

    def test_the_intro_names_the_part_count(self):
        assert "one video in 3 parts" in _parts_system()
        assert "a SCENE, a CAMERA and one PART for each part" in _parts_system()
        assert "one video in 6 parts" in _parts_system(seconds=(4.0,) * 6)

    def test_the_closing_names_every_part_label(self):
        system = _parts_system(seconds=(4.0,) * 4)
        assert system.endswith("`PART 1:` to `PART 4:`, each on a new line and followed by plain prose: no preamble, no headings, no quotes around a part.")
        assert "`SCENE:`, then `CAMERA:`" in system.splitlines()[-1]

    def test_each_part_has_its_own_duration_line(self):
        system = _parts_system()
        for number, seconds in enumerate((5, 4, 4), start=1):
            assert f"Part {number} lasts about {seconds} seconds:" in system
            assert f"Part {number} length:" in system
        assert "Part 4 lasts" not in system

    def test_the_job_wide_duration_rule_is_dropped(self):
        assert "Duration:" not in _parts_system(context=EnhanceContext(seconds=5.0))

    def test_the_camera_is_the_shared_slot_with_no_story(self):
        system = _parts_system()
        assert _PARTS_CAMERA in system
        assert "its one move through the whole video, sent with every part; no people, no actions, no events." in system
        assert "ACTION" not in system
        assert "no single events" not in system.lower()

    def test_the_scene_has_no_actions_and_no_camera(self):
        system = _parts_system()
        assert _PARTS_SCENE in system
        assert "No actions, no events, no camera." in system
        assert SCENE_ROLE_RULE not in system

    def test_the_scene_holds_the_voices_and_ambient_sound_only_with_audio(self):
        assert "steady ambient sound" not in _parts_system(context=EnhanceContext(audio=False))
        with_audio = _parts_system(context=EnhanceContext(audio=True))
        assert "the voices and the steady ambient sound" in with_audio
        assert "No actions, no events, no camera." in with_audio

    def test_a_part_keeps_the_scenes_light_and_time_of_day(self):
        assert "keeping the SCENE's light and time of day" in _parts_system()

    def test_the_speech_rule_appears_only_with_audio(self):
        assert "Put each line of quoted speech in the PART where it is said" not in _parts_system(idea=_SPEECH_IDEA, context=EnhanceContext(audio=False))
        with_audio = _parts_system(idea=_SPEECH_IDEA, context=EnhanceContext(audio=True))
        assert "Put each line of quoted speech in the PART where it is said" in with_audio
        assert "never in the SCENE or the CAMERA" in with_audio
        assert "Describe each speaker's voice and the steady ambient sound in the SCENE." in with_audio
        assert "ACTION" not in with_audio

    def test_a_start_image_uses_the_first_frame_parts_rule(self):
        with_frame = _parts_system(context=_START_IMAGE)
        assert FIRST_FRAME_RULES[FORM_PARTS] in with_frame
        assert SCENE_ROLE_RULE not in with_frame and _PARTS_SCENE not in with_frame
        assert "The first frame fixes who and where" in with_frame
        assert _PARTS_SCENE in _parts_system()

    def test_the_length_labels_name_the_scene_and_the_camera(self):
        system = _parts_system()
        assert "SCENE length:" in system and "CAMERA length:" in system
        assert "ACTION length:" not in system

    def test_the_one_clip_reply_format_is_absent(self):
        assert PAIR_REPLY_FORMAT not in _parts_system()

    def test_the_direction_does_not_say_both_parts(self):
        system = _parts_system(EnhanceSettings(note="rain"))
        assert "Direction from the user (follow it): rain" in system
        assert "both parts" not in system

    def test_the_action_rules_use_neutral_leads(self):
        system = _parts_system(EnhanceSettings(camera="push-in", motion=("action",)), context=EnhanceContext(audio=True))
        assert "Camera:" in system and "Motion:" in system
        assert "For the ACTION" not in system

    def test_the_one_clip_messages_are_unchanged(self):
        system = _pair_system()
        assert system.endswith(PAIR_REPLY_FORMAT)
        assert "PART" not in system and "CAMERA" not in system
        assert SCENE_ROLE_RULE in system and action_role_rule(EnhanceContext()) in system
        assert "ACTION length:" in system


class TestParseIdeaParts:
    def test_a_valid_reply_parses(self):
        assert parse_idea_parts(_parts_reply(), 3) == (
            "A busker on a cobbled square.",
            "A slow push-in on a steady tripod.",
            ("Beat 1 follows on.", "Beat 2 follows on.", "Beat 3 follows on."),
        )

    def test_bold_and_heading_markers_parse(self):
        reply = "**SCENE:** A square.\n**CAMERA:** She plays.\n**PART 1:** One.\n## PART 2:\nTwo.\n- **Part 3**: Three."
        assert parse_idea_parts(reply, 3) == ("A square.", "She plays.", ("One.", "Two.", "Three."))

    def test_action_names_the_shared_slot_too(self):
        reply = "SCENE: A square.\nACTION: She plays on.\nPART 1: One.\nPART 2: Two."
        assert parse_idea_parts(reply, 2) == ("A square.", "She plays on.", ("One.", "Two."))
        assert parse_idea_parts("**SCENE:** A square.\n**Action:** She plays on.\nPART 1: One.\nPART 2: Two.", 2) == ("A square.", "She plays on.", ("One.", "Two."))

    def test_the_camera_text_may_follow_the_scene_on_the_same_line(self):
        assert parse_idea_parts("SCENE: A square. CAMERA: Tripod, static.\nPART 1: One.\nPART 2: Two.", 2) == ("A square.", "Tripod, static.", ("One.", "Two."))

    def test_a_short_parenthetical_before_the_colon_parses(self):
        reply = "SCENE: A square.\nCAMERA: Static.\nPART 1 (5 seconds): One.\nPART 2 (4 seconds): Two."
        assert parse_idea_parts(reply, 2) == ("A square.", "Static.", ("One.", "Two."))

    def test_a_long_parenthetical_fails(self):
        reply = f"SCENE: A square.\nCAMERA: She plays.\nPART 1 ({'x' * 31}): One.\nPART 2: Two."
        assert parse_idea_parts(reply, 2) is None

    @pytest.mark.parametrize(
        "reply",
        [
            "SCENE: A square.\nCAMERA: She plays.\nPART 1: One.",
            "SCENE: A square.\nCAMERA: She plays.\nPART 1: One.\nPART 2: Two.\nPART 3: Three.",
            "SCENE: A square.\nCAMERA: She plays.\nPART 2: Two.\nPART 1: One.",
            "SCENE: A square.\nCAMERA: She plays.\nPART 2: Two.\nPART 3: Three.",
            "SCENE: A square.\nCAMERA: She plays.\nPART 1: One.\nPART 1: Again.",
        ],
        ids=["missing", "extra", "out-of-order", "renumbered", "repeated"],
    )
    def test_a_wrong_set_of_labels_fails(self, reply):
        assert parse_idea_parts(reply, 2) is None

    def test_an_empty_beat_fails(self):
        assert parse_idea_parts("SCENE: A square.\nCAMERA: She plays.\nPART 1:\nPART 2: Two.", 2) is None

    def test_a_part_before_the_camera_fails(self):
        assert parse_idea_parts("SCENE: A square.\nPART 1: One.\nCAMERA: She plays.\nPART 2: Two.", 2) is None

    def test_a_missing_scene_or_camera_fails(self):
        assert parse_idea_parts("CAMERA: She plays.\nPART 1: One.\nPART 2: Two.", 2) is None
        assert parse_idea_parts("SCENE: A square.\nPART 1: One.\nPART 2: Two.", 2) is None

    def test_a_think_block_is_dropped(self):
        reply = "<think>PART 9: nonsense</think>" + _parts_reply(2)
        assert parse_idea_parts(reply, 2) is not None

    def test_a_word_that_only_starts_with_part_is_text(self):
        reply = "SCENE: A square.\nCAMERA: She plays, partly hidden.\nPART 1: Part of the crowd claps.\nPART 2: Two."
        assert parse_idea_parts(reply, 2) == ("A square.", "She plays, partly hidden.", ("Part of the crowd claps.", "Two."))


def _write_parts(outputs: list[str], *, idea: str = _IDEA, seconds: tuple[float, ...] = _SECONDS, **kwargs):
    return _write(outputs, idea=idea, mode="video", part_seconds=seconds, **kwargs)


class TestWriteVideoParts:
    def test_a_clean_first_reply_is_one_call(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result, enhancer = _write_parts([_parts_reply()])
        assert result == IdeaResult(
            scene="A busker on a cobbled square.",
            prompt="A slow push-in on a steady tripod.",
            next_parts=("Beat 1 follows on.", "Beat 2 follows on.", "Beat 3 follows on."),
        )
        assert len(enhancer.calls) == 1
        assert "one video in 3 parts" in enhancer.calls[0]["messages"][0]["content"]

    def test_an_action_label_is_taken_as_the_camera_text(self):
        reply = _parts_reply().replace("CAMERA:", "ACTION:")
        result, enhancer = _write_parts([reply])
        assert result.prompt == "A slow push-in on a steady tripod."
        assert len(enhancer.calls) == 1

    def test_a_wrong_part_count_is_retried_with_the_next_seed(self):
        result, enhancer = _write_parts([_parts_reply(2), _parts_reply(3)])
        assert len(result.next_parts) == 3
        assert [call["seed"] for call in enhancer.calls] == [10, 11]

    def test_two_wrong_replies_fail_with_no_fallback(self):
        with pytest.raises(RuntimeError) as raised:
            _write_parts([_parts_reply(2), _PAIR])
        assert str(raised.value) == IDEA_PARTS_FAILED_MESSAGE

    def test_a_reply_that_repeats_the_idea_as_its_camera_text_is_not_usable(self):
        echo = _parts_reply(camera=_IDEA)
        with pytest.raises(RuntimeError) as raised:
            _write_parts([echo, echo])
        assert str(raised.value) == IDEA_PARTS_FAILED_MESSAGE

    def test_a_refused_camera_text_is_not_usable(self):
        refusal = _parts_reply(camera="I'm sorry, but I can't help with that.")
        with pytest.raises(RuntimeError) as raised:
            _write_parts([refusal, refusal])
        assert str(raised.value) == IDEA_PARTS_FAILED_MESSAGE

    def test_an_empty_beat_is_retried(self):
        broken = "SCENE: A square.\nCAMERA: She plays.\nPART 1:\nPART 2: Two.\nPART 3: Three."
        result, enhancer = _write_parts([broken, _parts_reply()])
        assert len(enhancer.calls) == 2
        assert result.next_parts[0] == "Beat 1 follows on."

    def test_a_changed_required_quote_is_kept_with_a_warning(self):
        flawed = _parts_reply(camera="Static tripod.").replace("Beat 2 follows on.", "She says thanks.")
        with pytest.warns(UserWarning, match=QUOTES_CHANGED_WARNING) as record:
            result, enhancer = _write_parts([flawed, flawed], idea=_SPEECH_IDEA, context=EnhanceContext(audio=True))
        assert result.next_parts[1] == "She says thanks."
        assert len(enhancer.calls) == 2
        assert record[0].filename == __file__

    def test_a_clean_second_reply_beats_a_flawed_first(self):
        flawed = _parts_reply()
        clean = _parts_reply().replace("Beat 2 follows on.", 'She says "Thank you all".')
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result, _ = _write_parts([flawed, clean], idea=_SPEECH_IDEA, context=EnhanceContext(audio=True))
        assert result.next_parts[1] == 'She says "Thank you all".'

    def test_a_flawed_attempt_is_not_lost_to_an_unusable_one(self):
        flawed = _parts_reply()
        with pytest.warns(UserWarning, match=QUOTES_CHANGED_WARNING):
            result, _ = _write_parts([flawed, _parts_reply(2)], idea=_SPEECH_IDEA, context=EnhanceContext(audio=True))
        assert len(result.next_parts) == 3

    @pytest.mark.parametrize("seconds", [(), (5.0,)])
    def test_fewer_than_two_parts_take_the_one_clip_path(self, seconds):
        result, enhancer = _write([_PAIR], mode="video", part_seconds=seconds)
        assert result == IdeaResult(scene="A cabin in deep snow, warm windows.", prompt="Smoke curls from the chimney as snow falls.")
        assert result.next_parts == ()
        assert enhancer.calls[0]["messages"][0]["content"].endswith(PAIR_REPLY_FORMAT)

    def test_cancellation_raises_in_parts(self):
        with pytest.raises(RuntimeError, match="cancelled"):
            _write_parts([_parts_reply()], cancelled=lambda: True)

    def test_an_image_ignores_the_parts(self):
        result, enhancer = _write(["A cabin in the snow at dusk, lit windows."], part_seconds=_SECONDS)
        assert result.next_parts == ()
        assert len(enhancer.calls) == 1

    def test_the_writer_budgets_the_reply_with_its_own_token_limit(self):
        enhancer = _FakeEnhancer([_parts_reply(6)])
        seconds = (5.0,) * 6
        write_from_idea(enhancer, _IDEA, EnhanceSettings(length="extra"), mode="video", seed=10, ceiling=_CEILING, part_seconds=seconds, max_tokens=300)
        plan = plan_idea_parts_length(_IDEA, "extra", part_seconds=seconds, ceiling=_CEILING, max_tokens=300)
        assert f"Part 1 length: {plan.beats[0].lo}-{plan.beats[0].hi} words." in enhancer.calls[0]["messages"][0]["content"]


_ASK = 'He asks "Will you marry me?"'
_YES = 'She says "Yes!"'
_ASK_IDEA = 'a man kneels and asks "Will you marry me?"'
_PROPOSAL_IDEA = 'a man kneels and asks "Will you marry me?", she covers her mouth, then says "Yes!" and they hug'
_AUDIO = EnhanceContext(audio=True)


def _chain(scene: str, camera: str, *beats: str) -> str:
    """Return a chain reply with the given scene, camera text and one PART per beat."""
    lines = "\n".join(f"PART {number}: {beat}" for number, beat in enumerate(beats, 1))
    return f"SCENE: {scene}\nCAMERA: {camera}\n{lines}"


class TestMoveSpeechToPartOne:
    def test_text_without_a_quote_comes_back_as_it_is(self):
        beats = ("One.", "Two.")
        assert move_speech_to_part_one("A park.", "A static shot.", beats) == ("A park.", "A static shot.", beats)

    def test_a_line_a_beat_holds_is_dropped_from_the_scene(self):
        result = move_speech_to_part_one(f"A park at dusk. {_ASK}", "A static shot.", (f"He kneels. {_ASK}", "They hug."))
        assert result == ("A park at dusk.", "A static shot.", (f"He kneels. {_ASK}", "They hug."))

    def test_a_line_only_the_scene_holds_goes_in_front_of_part_one(self):
        result = move_speech_to_part_one(f"A park at dusk. {_ASK}", "A static shot.", ("He kneels.", "They hug."))
        assert result == ("A park at dusk.", "A static shot.", (f"{_ASK} He kneels.", "They hug."))

    def test_a_line_in_the_camera_text_moves_the_same_way(self):
        result = move_speech_to_part_one("A park at dusk.", f"A static shot. {_YES}", ("He kneels.", "They hug."))
        assert result == ("A park at dusk.", "A static shot.", (f"{_YES} He kneels.", "They hug."))

    def test_the_comparison_ignores_case_and_a_line_in_both_slots_moves_once(self):
        result = move_speech_to_part_one(f"A park. {_ASK}", f"A static shot. {_ASK}", ("He kneels.", 'He says "will you marry me?"'))
        assert result == ("A park.", "A static shot.", ("He kneels.", 'He says "will you marry me?"'))
        result = move_speech_to_part_one(f"A park. {_ASK}", f"A static shot. {_ASK}", ("He kneels.", "They hug."))
        assert result == ("A park.", "A static shot.", (f"{_ASK} He kneels.", "They hug."))

    def test_lines_that_move_keep_their_order(self):
        result = move_speech_to_part_one(f"A park. {_YES}", f"A static shot. {_ASK}", ("He kneels.",))
        assert result == ("A park.", "A static shot.", (f"{_YES} {_ASK} He kneels.",))

    @pytest.mark.parametrize(("scene", "camera"), [(_ASK, "A static shot."), ("A park.", _YES)])
    def test_a_slot_left_empty_makes_the_reply_unusable(self, scene, camera):
        assert move_speech_to_part_one(scene, camera, ("He kneels.", "They hug.")) is None


class TestSpeechInTheSharedSlots:
    def test_a_line_in_the_scene_that_a_part_holds_is_removed(self):
        reply = _chain(f"A park at dusk. {_ASK}", "A static shot.", f"He kneels. {_ASK}", "They hug.", "The end.")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result, enhancer = _write_parts([reply], idea=_ASK_IDEA, context=_AUDIO)
        assert result == IdeaResult(scene="A park at dusk.", prompt="A static shot.", next_parts=(f"He kneels. {_ASK}", "They hug.", "The end."))
        assert len(enhancer.calls) == 1

    def test_a_line_only_in_the_scene_moves_to_part_one(self):
        reply = _chain(f"A park at dusk. {_ASK}", "A static shot.", "He kneels.", "They hug.", "The end.")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result, enhancer = _write_parts([reply], idea=_ASK_IDEA, context=_AUDIO)
        assert result.scene == "A park at dusk."
        assert result.next_parts == (f"{_ASK} He kneels.", "They hug.", "The end.")
        assert len(enhancer.calls) == 1

    def test_a_line_in_the_camera_text_moves_to_part_one(self):
        reply = _chain("A park at dusk.", f"A static shot. {_ASK}", "He kneels.", "They hug.", "The end.")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result, _ = _write_parts([reply], idea=_ASK_IDEA, context=_AUDIO)
        assert result.prompt == "A static shot."
        assert result.next_parts[0] == f"{_ASK} He kneels."

    def test_a_scene_that_is_only_a_line_is_not_usable(self):
        broken = _chain(_ASK, "A static shot.", "He kneels.", "They hug.", "The end.")
        good = _chain("A park at dusk.", "A static shot.", f"He kneels. {_ASK}", "They hug.", "The end.")
        result, enhancer = _write_parts([broken, good], idea=_ASK_IDEA, context=_AUDIO)
        assert result.scene == "A park at dusk."
        assert [call["seed"] for call in enhancer.calls] == [10, 11]

    def test_a_silent_idea_is_left_alone(self):
        idea = 'a shop with a sign reading "OPEN"'
        reply = _chain('A shop with a sign reading "OPEN".', "A static shot.", "A man walks by.", "He waves.", "The end.")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result, enhancer = _write_parts([reply], idea=idea, context=EnhanceContext(audio=False))
        assert result.scene == 'A shop with a sign reading "OPEN".'
        assert result.next_parts[0] == "A man walks by."
        assert len(enhancer.calls) == 1

    def test_a_dropped_line_is_retried_and_the_second_try_is_used(self):
        dropped = _chain("A park at dusk.", "A static shot.", f"He kneels. {_ASK}", "They hug.", "The end.")
        kept = _chain("A park at dusk.", "A static shot.", f"He kneels. {_ASK}", f"She covers her mouth. {_YES}", "They hug.")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result, enhancer = _write_parts([dropped, kept], idea=_PROPOSAL_IDEA, context=_AUDIO)
        assert result.next_parts[1] == f"She covers her mouth. {_YES}"
        assert [call["seed"] for call in enhancer.calls] == [10, 11]

    def test_a_line_that_stayed_in_the_scene_still_counts_as_kept_after_it_moves(self):
        first = _chain(f"A park at dusk. {_YES}", "A static shot.", f"He kneels. {_ASK}", "They hug.", "The end.")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result, enhancer = _write_parts([first], idea=_PROPOSAL_IDEA, context=_AUDIO)
        assert result.next_parts[0] == f"{_YES} He kneels. {_ASK}"
        assert len(enhancer.calls) == 1

    def test_when_both_tries_drop_a_line_the_one_that_lost_fewer_is_used_with_the_warning(self):
        lost_both = _chain("A park at dusk.", "A static shot.", "He kneels.", "They hug.", "The end.")
        lost_one = _chain("A park at dusk.", "A static shot.", f"He kneels. {_ASK}", "They hug.", "The end.")
        with pytest.warns(UserWarning, match=QUOTES_CHANGED_WARNING):
            result, enhancer = _write_parts([lost_both, lost_one], idea=_PROPOSAL_IDEA, context=_AUDIO)
        assert result.next_parts[0] == f"He kneels. {_ASK}"
        assert len(enhancer.calls) == 2
        with pytest.warns(UserWarning, match=QUOTES_CHANGED_WARNING):
            result, _ = _write_parts([lost_one, lost_both], idea=_PROPOSAL_IDEA, context=_AUDIO)
        assert result.next_parts[0] == f"He kneels. {_ASK}"

    def test_with_the_same_loss_the_later_try_is_used(self):
        first = _chain("A park at dusk.", "A static shot.", f"He kneels. {_ASK}", "They hug.", "The end.")
        second = first.replace("A park at dusk.", "A park at dawn.")
        with pytest.warns(UserWarning, match=QUOTES_CHANGED_WARNING):
            result, _ = _write_parts([first, second], idea=_PROPOSAL_IDEA, context=_AUDIO)
        assert result.scene == "A park at dawn."

    def test_the_one_clip_path_keeps_a_line_in_its_scene(self):
        reply = f"SCENE: A park at dusk. {_ASK}\nACTION: He kneels."
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result, enhancer = _write([reply], idea=_ASK_IDEA, mode="video", context=_AUDIO)
        assert result == IdeaResult(scene=f"A park at dusk. {_ASK}", prompt="He kneels.")
        assert len(enhancer.calls) == 1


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


class TestIdeaTriggers:
    def test_only_the_words_the_idea_holds_stay_in_order(self):
        assert idea_triggers("a Red Dress and ohwx on the beach", ("ohwx", "other", "red dress")) == ("ohwx", "red dress")

    def test_a_word_inside_another_word_is_not_held(self):
        assert idea_triggers("the ohwxes gather", ("ohwx",)) == ()

    def test_a_phrase_matches_across_any_whitespace(self):
        assert idea_triggers("a red\n dress", ("red dress",)) == ("red dress",)

    def test_no_words_give_none(self):
        assert idea_triggers("a fox", ()) == ()


class TestWithIdeaTriggers:
    def test_an_image_prompt_has_the_word_at_its_start(self):
        result = with_idea_triggers(IdeaResult(scene="", prompt="A woman on a beach."), ("ohwx",))

        assert (result.scene, result.prompt) == ("", "ohwx, A woman on a beach.")

    def test_a_video_has_it_at_the_start_of_the_scene(self):
        result = with_idea_triggers(IdeaResult(scene="A beach.", prompt="She walks.", next_parts=("a", "b")), ("ohwx",))

        assert (result.scene, result.prompt, result.next_parts) == ("ohwx, A beach.", "She walks.", ("a", "b"))

    def test_a_video_without_a_scene_has_it_at_the_start_of_the_action(self):
        result = with_idea_triggers(IdeaResult(scene="", prompt="She walks."), ("ohwx",))

        assert (result.scene, result.prompt) == ("", "ohwx, She walks.")

    def test_a_word_in_the_action_is_held_for_every_part_and_not_added_again(self):
        result = IdeaResult(scene="A beach.", prompt="ohwx walks.", next_parts=("a", "b"))

        assert with_idea_triggers(result, ("ohwx",)) == result

    def test_several_words_keep_their_order(self):
        result = with_idea_triggers(IdeaResult(scene="", prompt="A woman walks."), ("ohwx", "red dress"))

        assert result.prompt == "ohwx, red dress, A woman walks."

    def test_a_word_is_not_doubled_in_any_case_or_across_whitespace(self):
        result = IdeaResult(scene="", prompt="An OHWX woman in a red\ndress.")

        assert with_idea_triggers(result, ("ohwx", "red dress")) == result

    def test_part_of_another_word_does_not_count(self):
        result = with_idea_triggers(IdeaResult(scene="", prompt="The ohwxes gather."), ("ohwx",))

        assert result.prompt == "ohwx, The ohwxes gather."

    def test_a_word_only_in_a_beat_is_still_added(self):
        result = with_idea_triggers(IdeaResult(scene="A beach.", prompt="She walks.", next_parts=("ohwx waves.", "b")), ("ohwx",))

        assert result.scene == "ohwx, A beach."
