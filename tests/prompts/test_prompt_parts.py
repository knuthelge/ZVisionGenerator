"""Tests for zvisiongenerator.utils.prompt_parts — the reading of the boxes, word plans, messages, parsing and the parts writer for Idea and Enhance."""

from __future__ import annotations

import warnings

import pytest

from zvisiongenerator.utils.prompt_enhance import (
    FIRST_FRAME_RULES,
    FORM_ACTION,
    FORM_PARTS,
    QUOTES_CHANGED_WARNING,
    EnhanceContext,
    EnhanceSettings,
    ImageNotes,
    plan_length,
    references_rule,
    with_notes,
)
from zvisiongenerator.utils.prompt_enhance_video import PAIR_REPLY_FORMAT, PARTS_FALLBACK_WARNING, SCENE_ROLE_RULE, plan_pair_length, previous_rule
from zvisiongenerator.utils.prompt_parts import (
    _KEPT_SCENE_RULE,
    _READING_RULES,
    _SCENE_WORDS,
    PART_FLOOR_WORDS,
    PARTS_BASE_WORDS,
    PARTS_FAILED_MESSAGE,
    PartsInput,
    PartsResult,
    _reading_rule,
    asked_parts,
    build_parts_messages,
    enhance_parts,
    move_speech_to_first,
    parse_parts,
    parts_reading,
    plan_parts_length,
    write_parts,
)

_CEILING = 300
_MAX_TOKENS = 700
_SECONDS = (5.0, 4.0, 4.0)
_IDEA = "cosy cabins in the snow at dusk"
_SPEECH_IDEA = 'a street musician starts a song and says "Thank you all"'
_FAILED = "no text for each part"
_ASK = 'He asks "Will you marry me?"'
_YES = 'She says "Yes!"'
_ASK_IDEA = 'a man kneels and asks "Will you marry me?"'
_PROPOSAL_IDEA = 'a man kneels and asks "Will you marry me?", she covers her mouth, then says "Yes!" and they hug'
_AUDIO = EnhanceContext(audio=True)
_START_IMAGE = EnhanceContext(reference_image=True, notes=ImageNotes(start="A snowy street."))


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


def _words(count: int) -> str:
    return " ".join(f"w{index}" for index in range(count))


def _reply(count: int = 3, *, scene: str = "A busker on a cobbled square.") -> str:
    parts = "\n".join(f"PART {number}: Part {number} follows on." for number in range(1, count + 1))
    return f"SCENE: {scene}\n{parts}"


def _chain(scene: str, *actions: str) -> str:
    """Return a reply with the given scene and one PART per action."""
    lines = "\n".join(f"PART {number}: {action}" for number, action in enumerate(actions, 1))
    return f"SCENE: {scene}\n{lines}"


def _plan(source_words: int = PARTS_BASE_WORDS, length: str = "same", seconds: tuple[float, ...] = _SECONDS, *, max_tokens: int = _MAX_TOKENS):
    return plan_parts_length(source_words, length, part_seconds=seconds, ceiling=_CEILING, max_tokens=max_tokens)


def _messages(source: PartsInput, settings: EnhanceSettings | None = None, *, seconds: tuple[float, ...] = _SECONDS, context: EnhanceContext | None = None) -> list[dict[str, str]]:
    settings = settings or EnhanceSettings()
    return build_parts_messages(source, settings, plan=_plan(length=settings.length, seconds=seconds), part_seconds=seconds, context=context)


def _system(source: PartsInput, settings: EnhanceSettings | None = None, **kwargs) -> str:
    return _messages(source, settings, **kwargs)[0]["content"]


def _idea_system(settings: EnhanceSettings | None = None, *, idea: str = _IDEA, **kwargs) -> str:
    return _system(PartsInput(idea=idea), settings, **kwargs)


def _write(outputs: list[str], source: PartsInput | None = None, *, seconds: tuple[float, ...] = _SECONDS, context: EnhanceContext | None = None, settings: EnhanceSettings | None = None, **kwargs):
    enhancer = _FakeEnhancer(outputs)
    result = write_parts(
        enhancer,
        source or PartsInput(idea=_IDEA),
        settings or EnhanceSettings(),
        part_seconds=seconds,
        seed=10,
        ceiling=_CEILING,
        context=context or EnhanceContext(),
        length_cfg=None,
        temperature=0.7,
        max_tokens=kwargs.pop("max_tokens", _MAX_TOKENS),
        cancelled=kwargs.pop("cancelled", None),
        failure=_FAILED,
    )
    return result, enhancer


def _enhance(outputs: list[str], scene: str, actions: tuple[str, ...], *, settings: EnhanceSettings | None = None, context: EnhanceContext | None = None, seconds: tuple[float, ...] | None = None):
    seconds = seconds or (_SECONDS if len(actions) == len(_SECONDS) else (4.0,) * len(actions))
    enhancer = _FakeEnhancer(outputs)
    result = enhance_parts(enhancer, scene, actions, settings or EnhanceSettings(), part_seconds=seconds, seed=10, ceiling=_CEILING, context=context)
    return result, enhancer


class TestReading:
    @pytest.mark.parametrize(
        ("actions", "reading"),
        [
            ((), "scene"),
            (("", "", ""), "scene"),
            (("  ", "\n"), "scene"),
            (("Walk.", "", ""), "story"),
            (("Walk.",), "story"),
            (("Walk.", "Run.", ""), "parts"),
            (("", "Run.", ""), "parts"),
            (("", "", "Fly."), "parts"),
        ],
    )
    def test_the_boxes_are_read_as_scene_only_a_lone_action_or_parts(self, actions, reading):
        assert parts_reading(actions) == reading

    def test_every_part_is_asked_for_in_the_scene_and_story_readings(self):
        assert asked_parts(("", "", ""), "scene") == (1, 2, 3)
        assert asked_parts(("Walk.", "", ""), "story") == (1, 2, 3)

    def test_only_the_filled_parts_are_asked_for_in_the_parts_reading(self):
        assert asked_parts(("Walk.", "", "Fly.", ""), "parts") == (1, 3)
        assert asked_parts(("", "Run.", ""), "parts") == (2,)


class TestPartsLengthPlan:
    def test_the_total_is_a_one_clip_total(self):
        assert _plan().total == plan_pair_length(0, PARTS_BASE_WORDS, "same", ceiling=_CEILING).total

    def test_the_scene_is_a_short_look_of_a_fixed_size(self):
        for length in ("shorter", "same", "longer", "extra"):
            assert _plan(120, length).scene.target == _SCENE_WORDS

    def test_the_first_part_gets_the_whole_action_budget(self):
        pair = plan_pair_length(0, PARTS_BASE_WORDS, "same", ceiling=_CEILING)
        assert _plan().beats[0].target == pair.action.target

    def test_a_shorter_part_gets_a_shorter_action(self):
        beats = _plan().beats
        assert beats[0].target > beats[1].target == beats[2].target >= PART_FLOOR_WORDS

    def test_an_action_never_goes_below_the_floor(self):
        plan = _plan(length="shorter", seconds=(8.0, 1.0, 1.0))
        assert all(beat.target >= PART_FLOOR_WORDS for beat in plan.beats)

    @pytest.mark.parametrize("length", ["same", "longer", "extra"])
    def test_each_parts_upper_bounds_stay_within_the_ceiling(self, length):
        plan = _plan(length=length, seconds=(5.0,) * 7)
        assert all(plan.scene.hi + beat.hi <= _CEILING for beat in plan.beats)

    @pytest.mark.parametrize("count", [5, 6, 7])
    def test_the_whole_replys_upper_bounds_fit_the_token_budget(self, count):
        plan = _plan(length="extra", seconds=(5.0,) * count)
        assert plan.scene.hi + sum(beat.hi for beat in plan.beats) <= int(_MAX_TOKENS * 0.7)

    def test_a_longer_source_gets_longer_actions(self):
        assert _plan(200, "same").beats[0].target > _plan().beats[0].target

    def test_a_longer_part_gets_a_larger_share_of_a_capped_reply(self):
        plan = _plan(length="extra", seconds=(8.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0))
        assert plan.beats[0].hi > plan.beats[1].hi

    def test_the_plan_measures_every_length_with_the_one_clip_rules(self):
        assert _plan(length="longer").total == plan_pair_length(0, PARTS_BASE_WORDS, "longer", ceiling=_CEILING).total
        assert plan_length(PARTS_BASE_WORDS, "longer", ceiling=_CEILING).target == _plan(length="longer").total.target


class TestIdeaMessages:
    def test_the_roles_and_the_idea_label(self):
        messages = _messages(PartsInput(idea=_IDEA))
        assert [m["role"] for m in messages] == ["system", "user"]
        assert messages[1]["content"] == f"Idea: {_IDEA}"

    def test_the_reply_asks_for_a_scene_and_every_part_and_never_a_camera_text(self):
        system = _idea_system(seconds=(4.0,) * 4)
        closing = system.splitlines()[-1]
        assert "`SCENE:`" in closing and "`PART 1:` to `PART 4:`" in closing
        assert "CAMERA" not in system
        assert "ACTION" not in system

    def test_each_part_has_its_own_duration_and_length_line(self):
        system = _idea_system()
        for number, seconds in enumerate((5, 4, 4), start=1):
            assert f"Part {number} lasts about {seconds} seconds:" in system
            assert f"Part {number} length:" in system
        assert "Part 4 lasts" not in system

    def test_the_scene_has_a_length_line_and_the_job_wide_duration_rule_is_dropped(self):
        system = _idea_system(context=EnhanceContext(seconds=5.0))
        assert "SCENE length:" in system
        assert "Duration:" not in system

    def test_the_scene_slot_is_the_look_only_rule_not_the_one_clip_one(self):
        system = _idea_system()
        assert "SCENE: how things look" in system
        assert SCENE_ROLE_RULE not in system

    def test_the_scene_holds_the_voices_and_ambient_sound_only_with_audio(self):
        assert "steady ambient sound" not in _idea_system(context=EnhanceContext(audio=False))
        assert "the voices and the steady ambient sound" in _idea_system(context=_AUDIO)

    def test_the_speech_rule_appears_only_with_audio(self):
        marker = "Put each line of quoted speech in the PART where it is said"
        assert marker not in _idea_system(idea=_SPEECH_IDEA, context=EnhanceContext(audio=False))
        assert marker in _idea_system(idea=_SPEECH_IDEA, context=_AUDIO)

    def test_a_start_image_uses_the_first_frame_parts_rule_instead_of_the_scene_rule(self):
        system = _idea_system(context=_START_IMAGE)
        assert FIRST_FRAME_RULES[FORM_PARTS] in system
        assert "SCENE: how things look" not in system

    def test_the_one_clip_reply_format_is_absent(self):
        assert PAIR_REPLY_FORMAT not in _idea_system()

    def test_the_direction_does_not_say_both_parts(self):
        system = _idea_system(EnhanceSettings(note="rain"))
        assert "Direction from the user (follow it): rain" in system
        assert "both parts" not in system

    def test_the_notes_lead_the_user_message(self):
        context = EnhanceContext(reference_image=True, notes=ImageNotes(start="A snowy street."))
        user = _messages(PartsInput(idea=_IDEA), context=context)[1]["content"]
        assert user == with_notes(f"Idea: {_IDEA}", context, mode="video")


class TestEnhanceMessages:
    _ACTIONS = ("A man walks.", "", "He sits.")

    def _source(self, actions: tuple[str, ...] = _ACTIONS, *, scene: str = "A man in a coat.", keep: bool = False) -> PartsInput:
        return PartsInput(scene=scene, actions=actions, keep_scene=keep)

    def test_the_user_message_is_the_scene_and_one_line_per_part_with_blanks_marked(self):
        user = _messages(self._source())[1]["content"]
        assert user == "Scene: A man in a coat.\nPart 1: A man walks.\nPart 2: (empty)\nPart 3: He sits."

    def test_the_story_reading_gives_the_text_as_a_story_line_and_no_part_lines(self):
        user = _messages(self._source(("A man walks.", "", "")))[1]["content"]
        assert user == "Scene: A man in a coat.\nStory: A man walks."
        assert "Part " not in user

    def test_a_blank_scene_is_written_none(self):
        assert _messages(self._source(scene=""))[1]["content"].startswith("Scene: (none)\n")

    def test_the_notes_lead_the_user_message(self):
        context = EnhanceContext(reference_image=True, notes=ImageNotes(start="A snowy street."))
        source = self._source(keep=True)
        user = _messages(source, context=context)[1]["content"]
        assert user.endswith("Scene: A man in a coat.\nPart 1: A man walks.\nPart 2: (empty)\nPart 3: He sits.")
        assert user.startswith(with_notes("", context, mode="video").strip())

    @pytest.mark.parametrize(
        ("actions", "reading"),
        [(("", "", ""), "scene"), (("A man walks.", "", ""), "story"), (("A man walks.", "", "He sits."), "parts")],
    )
    def test_the_rule_of_the_selected_reading_is_the_only_one_in_the_message(self, actions, reading):
        system = _system(self._source(actions))
        numbers = asked_parts(actions, reading)
        selected = _reading_rule(reading, actions, numbers)
        assert selected in system
        assert [rule in system for rule in _READING_RULES.values() if rule != selected].count(True) == 0

    def test_the_parts_reading_names_the_parts_it_leaves_empty(self):
        rule = _reading_rule("parts", ("A", "", "C", ""), (1, 3))
        assert "2" in rule and "4" in rule and "1" not in rule and "3" not in rule
        assert rule != _reading_rule("parts", ("A", "B", "C", ""), (1, 2, 3))
        assert "empty" not in _reading_rule("parts", ("A", "B", "C"), (1, 2, 3))

    def test_a_reply_asks_for_a_scene_and_every_part_in_the_scene_and_story_readings(self):
        closing = _system(self._source(("A man walks.", "", ""))).splitlines()[-1]
        assert "`SCENE:`" in closing and "`PART 1:` to `PART 3:`" in closing

    def test_a_reply_asks_only_for_the_filled_parts_in_the_parts_reading(self):
        system = _system(self._source())
        closing = system.splitlines()[-1]
        assert "`SCENE:`" in closing and "`PART 1:`, `PART 3:`" in closing and "`PART 2:`" not in closing
        assert "Part 1 lasts" in system and "Part 3 lasts" in system and "Part 2 lasts" not in system

    def test_a_kept_scene_is_not_asked_for(self):
        system = _system(self._source(keep=True))
        closing = system.splitlines()[-1]
        assert "`SCENE:`" not in closing and "`PART 1:`" in closing
        assert _KEPT_SCENE_RULE in system
        assert "SCENE length:" not in system

    def test_a_written_scene_has_its_look_rule_and_length_and_no_kept_rule(self):
        system = _system(self._source())
        assert "SCENE: how things look" in system and "SCENE length:" in system
        assert _KEPT_SCENE_RULE not in system

    def test_a_kept_scene_beside_a_first_frame_uses_the_action_form(self):
        system = _system(self._source(keep=True), context=_START_IMAGE)
        assert FIRST_FRAME_RULES[FORM_ACTION] in system
        assert FIRST_FRAME_RULES[FORM_PARTS] not in system

    def test_an_extension_adds_what_just_happened(self):
        context = EnhanceContext(extends=True, previous="She waves goodbye.")
        assert previous_rule(context) in _system(self._source(), context=context)
        assert "She waves goodbye." not in _system(self._source())

    @pytest.mark.parametrize("described", [True, False])
    def test_an_extension_with_references_has_the_references_rule(self, described):
        notes = ImageNotes(references=("A terrier with a red bow tie.", "")) if described else ImageNotes()
        context = EnhanceContext(extends=True, previous="She waves goodbye.", references=2, notes=notes)
        system = _system(self._source(), context=context)
        assert f"- {references_rule(2, video=True, text='prompt', seen=described)}" in system
        assert references_rule(2, video=True, text="prompt", seen=not described) not in system

    def test_an_extension_user_message_leads_with_the_clip_end_note(self):
        context = EnhanceContext(extends=True, previous="She waves goodbye.", notes=ImageNotes(clip_end="She stands at the door."))
        assert _messages(self._source(), context=context)[1]["content"].startswith("The clip so far ends on: She stands at the door.")

    def test_a_job_that_does_not_extend_keeps_the_references_rule(self):
        context = EnhanceContext(references=2)
        assert f"- {references_rule(2, video=True, text='prompt', seen=False)}" in _system(self._source(), context=context)

    def test_the_message_has_no_camera_slot_and_no_one_clip_format(self):
        system = _system(self._source())
        assert "CAMERA" not in system
        assert PAIR_REPLY_FORMAT not in system

    def test_each_asked_part_has_its_own_length_line(self):
        system = _system(self._source())
        assert "Part 1 length:" in system and "Part 3 length:" in system and "Part 2 length:" not in system


class TestParseParts:
    def test_a_valid_reply_parses(self):
        assert parse_parts(_reply(), (1, 2, 3), 3) == ("A busker on a cobbled square.", ("Part 1 follows on.", "Part 2 follows on.", "Part 3 follows on."))

    def test_bold_and_heading_markers_parse(self):
        reply = "**SCENE:** A square.\n**PART 1:** One.\n## PART 2:\nTwo.\n- **Part 3**: Three."
        assert parse_parts(reply, (1, 2, 3), 3) == ("A square.", ("One.", "Two.", "Three."))

    def test_a_short_parenthetical_before_the_colon_parses_and_a_long_one_fails(self):
        assert parse_parts("SCENE: A square.\nPART 1 (5 seconds): One.\nPART 2 (4 seconds): Two.", (1, 2), 2) == ("A square.", ("One.", "Two."))
        assert parse_parts(f"SCENE: A square.\nPART 1 ({'x' * 31}): One.\nPART 2: Two.", (1, 2), 2) is None

    @pytest.mark.parametrize(
        "reply",
        [
            "SCENE: A square.\nPART 1: One.",
            "SCENE: A square.\nPART 1: One.\nPART 2: Two.\nPART 3: Three.",
            "SCENE: A square.\nPART 2: Two.\nPART 1: One.",
            "SCENE: A square.\nPART 2: Two.\nPART 3: Three.",
            "SCENE: A square.\nPART 1: One.\nPART 1: Again.",
        ],
        ids=["missing", "extra", "out-of-order", "renumbered", "repeated"],
    )
    def test_a_wrong_set_of_labels_fails(self, reply):
        assert parse_parts(reply, (1, 2), 2) is None

    def test_an_empty_part_fails(self):
        assert parse_parts("SCENE: A square.\nPART 1:\nPART 2: Two.", (1, 2), 2) is None

    def test_a_missing_scene_fails_and_a_part_before_it_does_not_count(self):
        assert parse_parts("PART 1: One.\nPART 2: Two.", (1, 2), 2) is None
        assert parse_parts("PART 1: One.\nSCENE: A square.\nPART 2: Two.", (1, 2), 2) is None
        assert parse_parts("SCENE:\nPART 1: One.\nPART 2: Two.", (1, 2), 2) is None

    def test_a_camera_label_is_part_of_the_scene_text_not_a_slot(self):
        parsed = parse_parts("SCENE: A square.\nCAMERA: Static.\nPART 1: One.\nPART 2: Two.", (1, 2), 2)
        assert parsed is not None and parsed[1] == ("One.", "Two.")

    def test_a_think_block_is_dropped(self):
        assert parse_parts("<think>PART 9: nonsense</think>" + _reply(2), (1, 2), 2) is not None

    def test_a_word_that_only_starts_with_part_is_text(self):
        reply = "SCENE: A square.\nPART 1: Part of the crowd claps.\nPART 2: Two."
        assert parse_parts(reply, (1, 2), 2) == ("A square.", ("Part of the crowd claps.", "Two."))

    def test_parts_that_were_not_asked_for_come_back_empty(self):
        reply = "SCENE: A square.\nPART 1: One.\nPART 3: Three."
        assert parse_parts(reply, (1, 3), 4) == ("A square.", ("One.", "", "Three.", ""))

    def test_a_label_that_was_not_asked_for_fails(self):
        assert parse_parts("SCENE: A square.\nPART 1: One.\nPART 2: Two.\nPART 3: Three.", (1, 3), 3) is None

    def test_a_label_outside_the_part_count_fails(self):
        assert parse_parts("SCENE: A square.\nPART 1: One.\nPART 4: Four.", (1, 4), 3) is None

    def test_with_a_kept_scene_only_the_parts_are_read(self):
        assert parse_parts("PART 1: One.\nPART 2: Two.", (1, 2), 2, with_scene=False) == ("", ("One.", "Two."))

    def test_a_scene_without_end_punctuation_gets_a_period(self):
        assert parse_parts("SCENE: a harbour; cold light\nPART 1: One.", (1,), 1) == ("a harbour; cold light.", ("One.",))

    @pytest.mark.parametrize("end", [".", "!", "?", "…"])
    def test_a_scene_that_ends_a_sentence_is_left_alone(self, end):
        assert parse_parts(f"SCENE: A harbour{end}\nPART 1: One.", (1,), 1) == (f"A harbour{end}", ("One.",))

    def test_a_scene_that_ends_with_a_closing_quote_after_a_sentence_end_gets_no_period(self):
        assert parse_parts('SCENE: A man asks "Why?"\nPART 1: One.', (1,), 1) == ('A man asks "Why?"', ("One.",))

    def test_no_numbers_asked_fails(self):
        assert parse_parts("SCENE: A square.", (), 2) is None


class TestMoveSpeechToFirst:
    def test_a_scene_without_a_quote_comes_back_as_it_is(self):
        actions = ("One.", "Two.")
        assert move_speech_to_first("A park.", actions) == ("A park.", actions)

    def test_a_line_an_action_holds_is_dropped_from_the_scene(self):
        result = move_speech_to_first(f"A park at dusk. {_ASK}", (f"He kneels. {_ASK}", "They hug."))
        assert result == ("A park at dusk.", (f"He kneels. {_ASK}", "They hug."))

    def test_a_line_only_the_scene_holds_goes_in_front_of_the_first_action(self):
        result = move_speech_to_first(f"A park at dusk. {_ASK}", ("He kneels.", "They hug."))
        assert result == ("A park at dusk.", (f"{_ASK} He kneels.", "They hug."))

    def test_the_comparison_ignores_case(self):
        actions = ("He kneels.", 'He says "will you marry me?"')
        assert move_speech_to_first(f"A park. {_ASK}", actions) == ("A park.", actions)

    def test_lines_that_move_keep_their_order(self):
        result = move_speech_to_first(f"A park. {_YES} {_ASK}", ("He kneels.",))
        assert result == ("A park.", (f"{_YES} {_ASK} He kneels.",))

    def test_the_first_non_empty_action_takes_the_lines(self):
        result = move_speech_to_first(f"A park. {_ASK}", ("", "He kneels.", "", "They hug."))
        assert result == ("A park.", ("", f"{_ASK} He kneels.", "", "They hug."))

    def test_a_scene_that_is_only_a_line_makes_the_reply_unusable(self):
        assert move_speech_to_first(_ASK, ("He kneels.", "They hug.")) is None

    def test_no_text_in_any_action_makes_the_reply_unusable(self):
        assert move_speech_to_first(f"A park. {_ASK}", ("", "")) is None


class TestWriteIdea:
    def test_a_clean_first_reply_is_one_call_with_no_warning(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result, enhancer = _write([_reply()])
        assert result == PartsResult(scene="A busker on a cobbled square.", actions=("Part 1 follows on.", "Part 2 follows on.", "Part 3 follows on."))
        assert len(enhancer.calls) == 1
        assert enhancer.calls[0]["messages"][1]["content"] == f"Idea: {_IDEA}"

    def test_a_wrong_part_count_is_retried_with_the_next_seed(self):
        result, enhancer = _write([_reply(2), _reply(3)])
        assert len(result.actions) == 3
        assert [call["seed"] for call in enhancer.calls] == [10, 11]

    def test_two_wrong_replies_fail_with_the_callers_message(self):
        with pytest.raises(RuntimeError) as raised:
            _write([_reply(2), "A cabin."])
        assert str(raised.value) == _FAILED

    @pytest.mark.parametrize("scene", [_IDEA, "I'm sorry, but I can't help with that."], ids=["echo", "refusal"])
    def test_a_scene_that_echoes_the_idea_or_refuses_is_not_usable(self, scene):
        reply = _reply(scene=scene)
        with pytest.raises(RuntimeError) as raised:
            _write([reply, reply])
        assert str(raised.value) == _FAILED

    def test_an_empty_action_is_retried(self):
        broken = "SCENE: A square.\nPART 1:\nPART 2: Two.\nPART 3: Three."
        result, enhancer = _write([broken, _reply()])
        assert len(enhancer.calls) == 2
        assert result.actions[0] == "Part 1 follows on."

    def test_the_result_carries_whether_the_length_was_clamped(self):
        result, _ = _write([_reply()], settings=EnhanceSettings(length="shorter"))
        assert result.clamped is _plan(length="shorter").total.clamped

    def test_a_changed_required_quote_is_kept_with_a_warning_in_the_result(self):
        flawed = _reply().replace("Part 2 follows on.", "She says thanks.")
        result, enhancer = _write([flawed, flawed], PartsInput(idea=_SPEECH_IDEA), context=_AUDIO)
        assert result.warning == QUOTES_CHANGED_WARNING
        assert result.actions[1] == "She says thanks."
        assert len(enhancer.calls) == 2

    def test_a_clean_second_reply_beats_a_flawed_first(self):
        clean = _reply().replace("Part 2 follows on.", 'She says "Thank you all".')
        result, _ = _write([_reply(), clean], PartsInput(idea=_SPEECH_IDEA), context=_AUDIO)
        assert result.actions[1] == 'She says "Thank you all".'
        assert result.warning is None

    def test_a_flawed_attempt_is_not_lost_to_an_unusable_one(self):
        result, _ = _write([_reply(), _reply(2)], PartsInput(idea=_SPEECH_IDEA), context=_AUDIO)
        assert len(result.actions) == 3 and result.warning == QUOTES_CHANGED_WARNING

    def test_cancellation_raises(self):
        with pytest.raises(RuntimeError, match="cancelled"):
            _write([_reply()], cancelled=lambda: True)

    def test_the_writer_budgets_the_reply_with_its_own_token_limit(self):
        seconds = (5.0,) * 6
        _, enhancer = _write([_reply(6)], seconds=seconds, settings=EnhanceSettings(length="extra"), max_tokens=300)
        plan = plan_parts_length(PARTS_BASE_WORDS, "extra", part_seconds=seconds, ceiling=_CEILING, max_tokens=300)
        assert f"Part 1 length: {plan.beats[0].lo}-{plan.beats[0].hi} words." in enhancer.calls[0]["messages"][0]["content"]


class TestSpeechInTheScene:
    def test_a_line_in_the_scene_that_a_part_holds_is_removed(self):
        reply = _chain(f"A park at dusk. {_ASK}", f"He kneels. {_ASK}", "They hug.", "The end.")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result, enhancer = _write([reply], PartsInput(idea=_ASK_IDEA), context=_AUDIO)
        assert result == PartsResult(scene="A park at dusk.", actions=(f"He kneels. {_ASK}", "They hug.", "The end."))
        assert len(enhancer.calls) == 1

    def test_a_line_only_in_the_scene_moves_to_part_one(self):
        reply = _chain(f"A park at dusk. {_ASK}", "He kneels.", "They hug.", "The end.")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result, enhancer = _write([reply], PartsInput(idea=_ASK_IDEA), context=_AUDIO)
        assert result.scene == "A park at dusk."
        assert result.actions == (f"{_ASK} He kneels.", "They hug.", "The end.")
        assert len(enhancer.calls) == 1

    def test_a_scene_that_is_only_a_line_is_not_usable(self):
        broken = _chain(_ASK, "He kneels.", "They hug.", "The end.")
        good = _chain("A park at dusk.", f"He kneels. {_ASK}", "They hug.", "The end.")
        result, enhancer = _write([broken, good], PartsInput(idea=_ASK_IDEA), context=_AUDIO)
        assert result.scene == "A park at dusk."
        assert [call["seed"] for call in enhancer.calls] == [10, 11]

    def test_a_silent_idea_is_left_alone(self):
        reply = _chain('A small shop at dusk, its window sign reading "OPEN".', "A man walks by.", "He waves.", "The end.")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result, enhancer = _write([reply], PartsInput(idea='a shop with a sign reading "OPEN"'), context=EnhanceContext(audio=False))
        assert result.scene == 'A small shop at dusk, its window sign reading "OPEN".'
        assert result.actions[0] == "A man walks by."
        assert len(enhancer.calls) == 1

    def test_a_dropped_line_is_retried_and_the_second_try_is_used(self):
        dropped = _chain("A park at dusk.", f"He kneels. {_ASK}", "They hug.", "The end.")
        kept = _chain("A park at dusk.", f"He kneels. {_ASK}", f"She covers her mouth. {_YES}", "They hug.")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result, enhancer = _write([dropped, kept], PartsInput(idea=_PROPOSAL_IDEA), context=_AUDIO)
        assert result.actions[1] == f"She covers her mouth. {_YES}"
        assert [call["seed"] for call in enhancer.calls] == [10, 11]

    def test_a_line_that_stayed_in_the_scene_still_counts_as_kept_after_it_moves(self):
        first = _chain(f"A park at dusk. {_YES}", f"He kneels. {_ASK}", "They hug.", "The end.")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result, enhancer = _write([first], PartsInput(idea=_PROPOSAL_IDEA), context=_AUDIO)
        assert result.actions[0] == f"{_YES} He kneels. {_ASK}"
        assert len(enhancer.calls) == 1

    def test_when_both_tries_drop_a_line_the_one_that_lost_fewer_is_used_with_the_warning(self):
        lost_both = _chain("A park at dusk.", "He kneels.", "They hug.", "The end.")
        lost_one = _chain("A park at dusk.", f"He kneels. {_ASK}", "They hug.", "The end.")
        for outputs in ([lost_both, lost_one], [lost_one, lost_both]):
            result, _ = _write(outputs, PartsInput(idea=_PROPOSAL_IDEA), context=_AUDIO)
            assert result.actions[0] == f"He kneels. {_ASK}"
            assert result.warning == QUOTES_CHANGED_WARNING

    def test_with_the_same_loss_the_later_try_is_used(self):
        first = _chain("A park at dusk.", f"He kneels. {_ASK}", "They hug.", "The end.")
        second = first.replace("A park at dusk.", "A park at dawn.")
        result, _ = _write([first, second], PartsInput(idea=_PROPOSAL_IDEA), context=_AUDIO)
        assert result.scene == "A park at dawn."


class TestWriteEnhance:
    def test_the_scene_story_and_parts_readings_ask_for_the_labels_they_name(self):
        scene_only = PartsInput(scene="A man.", actions=("", "", ""))
        result, enhancer = _write([_reply()], scene_only)
        assert len(result.actions) == 3 and all(result.actions)
        assert "Part 1: (empty)" in enhancer.calls[0]["messages"][1]["content"]

    def test_an_empty_box_stays_empty_in_the_parts_reading(self):
        source = PartsInput(scene="A man.", actions=("Walk.", "", "Sit."))
        result, _ = _write(["SCENE: A man in a coat.\nPART 1: He walks.\nPART 3: He sits."], source)
        assert result.actions == ("He walks.", "", "He sits.")

    def test_a_reply_that_fills_an_empty_box_is_not_usable(self):
        source = PartsInput(scene="A man.", actions=("Walk.", "", "Sit."))
        filled = "SCENE: A man in a coat.\nPART 1: He walks.\nPART 2: He stops.\nPART 3: He sits."
        good = "SCENE: A man in a coat.\nPART 1: He walks.\nPART 3: He sits."
        result, enhancer = _write([filled, good], source)
        assert result.actions[1] == ""
        assert [call["seed"] for call in enhancer.calls] == [10, 11]

    def test_a_kept_scene_is_never_returned(self):
        source = PartsInput(scene="A man.", actions=("Walk.", "", ""), keep_scene=True)
        result, enhancer = _write(["PART 1: He walks.\nPART 2: He stops.\nPART 3: He sits."], source)
        assert result.scene == "" and result.actions == ("He walks.", "He stops.", "He sits.")
        assert len(enhancer.calls) == 1

    def test_with_a_kept_scene_a_reply_that_echoes_every_asked_part_is_not_usable(self):
        source = PartsInput(scene="A man.", actions=("He walks.", "He stops.", "He sits."), keep_scene=True)
        echo = "PART 1: He walks!\nPART 2: He stops.\nPART 3: He sits."
        with pytest.raises(RuntimeError) as raised:
            _write([echo, echo], source)
        assert str(raised.value) == _FAILED

    def test_with_a_kept_scene_one_rewritten_part_is_enough(self):
        source = PartsInput(scene="A man.", actions=("He walks.", "He stops.", "He sits."), keep_scene=True)
        result, enhancer = _write(["PART 1: He walks!\nPART 2: He halts at the kerb.\nPART 3: He sits."], source)
        assert result.actions == ("He walks!", "He halts at the kerb.", "He sits.")
        assert len(enhancer.calls) == 1

    def test_an_unchanged_scene_with_rewritten_parts_is_usable(self):
        source = PartsInput(scene="A man in a coat", actions=("He walks.", "", ""))
        result, enhancer = _write([_reply(scene="A man in a coat.")], source)
        assert result.scene == "A man in a coat." and all(result.actions)
        assert len(enhancer.calls) == 1

    def test_a_reply_that_echoes_the_scene_and_every_asked_part_is_not_usable(self):
        source = PartsInput(scene="A man in a coat", actions=("He walks.", "He stops.", "He sits."))
        echo = _chain("A man in a coat.", "He walks.", "He stops.", "He sits.")
        with pytest.raises(RuntimeError) as raised:
            _write([echo, echo], source)
        assert str(raised.value) == _FAILED

    def test_a_quote_of_the_users_part_must_be_kept(self):
        source = PartsInput(scene="A man.", actions=('He says "Hello there".', "", ""))
        changed = _reply().replace("Part 1 follows on.", 'He says "Hi".')
        result, _ = _write([changed, changed], source, context=_AUDIO)
        assert result.warning == QUOTES_CHANGED_WARNING

    def test_a_quote_of_a_kept_scene_is_not_demanded_of_the_parts(self):
        source = PartsInput(scene='A man says "Hello there".', actions=("Walk.", "", ""), keep_scene=True)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result, _ = _write(["PART 1: He walks.\nPART 2: He stops.\nPART 3: He sits."], source, context=_AUDIO)
        assert result.warning is None

    def test_a_quote_in_the_users_scene_moves_to_the_first_written_part(self):
        source = PartsInput(scene=f"A man. {_ASK}", actions=("", "", ""))
        reply = _chain(f"A tall man in a coat. {_ASK}", "He kneels.", "They hug.", "The end.")
        result, _ = _write([reply], source, context=_AUDIO)
        assert result.scene == "A tall man in a coat." and result.actions[0] == f"{_ASK} He kneels."


class TestEnhanceParts:
    def test_it_returns_the_scene_and_one_action_per_part(self):
        result, _ = _enhance([_reply()], "A man.", ("Walk.", "", ""))
        assert result.scene == "A busker on a cobbled square."
        assert result.actions == ("Part 1 follows on.", "Part 2 follows on.", "Part 3 follows on.")

    def test_a_lone_action_is_read_as_the_whole_story(self):
        _, enhancer = _enhance([_reply()], "A man.", ("Walk then run then sit.", "", ""))
        closing = enhancer.calls[0]["messages"][0]["content"].splitlines()[-1]
        assert "`PART 1:` to `PART 3:`" in closing

    def test_the_parts_reading_rewrites_only_the_filled_boxes(self):
        result, enhancer = _enhance(["SCENE: A man in a coat.\nPART 1: He walks.\nPART 3: He sits."], "A man.", ("Walk.", "", "Sit."))
        assert result.actions == ("He walks.", "", "He sits.")
        assert "`PART 2:`" not in enhancer.calls[0]["messages"][0]["content"].splitlines()[-1]

    def test_the_default_rewrites_both_scene_and_parts(self):
        result, _ = _enhance([_reply()], "A man.", ("Walk.", "", ""))
        assert result.scene

    def test_rewrite_action_only_keeps_the_scene_and_returns_none_for_it(self):
        result, enhancer = _enhance(["PART 1: A.\nPART 2: B.\nPART 3: C."], "A man.", ("Walk.", "", ""), settings=EnhanceSettings(parts="action"))
        assert result.scene == "" and result.actions == ("A.", "B.", "C.")
        assert "`SCENE:`" not in enhancer.calls[0]["messages"][0]["content"].splitlines()[-1]

    def test_a_start_image_with_a_scene_keeps_the_scene_by_default(self):
        result, _ = _enhance(["PART 1: A.\nPART 2: B.\nPART 3: C."], "A man.", ("Walk.", "", ""), context=_START_IMAGE)
        assert result.scene == ""

    def test_rewrite_scene_and_action_writes_the_scene_even_with_a_start_image(self):
        result, _ = _enhance([_reply()], "A man.", ("Walk.", "", ""), settings=EnhanceSettings(parts="both"), context=_START_IMAGE)
        assert result.scene

    def test_a_blank_scene_falls_back_to_writing_it_with_the_warning(self):
        with pytest.warns(UserWarning, match="parts=action") as record:
            result, _ = _enhance([_reply()], "", ("Walk.", "", ""), settings=EnhanceSettings(parts="action"))
        assert result.scene and result.warning == PARTS_FALLBACK_WARNING
        assert record[0].filename == __file__

    def test_a_flawed_best_attempt_is_returned_with_its_warning_and_raised_as_one(self):
        flawed = _reply().replace("Part 1 follows on.", 'He says "Hi".')
        with pytest.warns(UserWarning, match=QUOTES_CHANGED_WARNING):
            result, _ = _enhance([flawed, flawed], "A man.", ('He says "Hello there".', "", ""), context=_AUDIO)
        assert result.warning == QUOTES_CHANGED_WARNING

    def test_two_unusable_replies_fail_with_the_enhance_message(self):
        with pytest.raises(RuntimeError) as raised:
            _enhance(["nothing useful", "still nothing"], "A man.", ("Walk.", "", ""))
        assert str(raised.value) == PARTS_FAILED_MESSAGE

    def test_a_job_with_no_text_is_refused_unless_it_extends(self):
        with pytest.raises(ValueError, match="scene or a prompt"):
            _enhance([], "", ("", "", ""))
        result, _ = _enhance([_reply()], "", ("", "", ""), context=EnhanceContext(extends=True))
        assert len(result.actions) == 3

    def test_a_text_count_that_is_not_the_part_count_is_refused(self):
        with pytest.raises(ValueError, match="each of its"):
            enhance_parts(_FakeEnhancer([]), "A man.", ("Walk.", ""), EnhanceSettings(), part_seconds=_SECONDS, seed=1, ceiling=_CEILING)

    def test_one_part_is_refused(self):
        with pytest.raises(ValueError, match="two or more"):
            enhance_parts(_FakeEnhancer([]), "A man.", ("Walk.",), EnhanceSettings(), part_seconds=(5.0,), seed=1, ceiling=_CEILING)

    def test_invalid_settings_are_refused(self):
        with pytest.raises(ValueError):
            _enhance([], "A man.", ("Walk.", "", ""), settings=EnhanceSettings(style="nope"))

    def test_the_writer_gets_the_users_texts_stripped(self):
        _, enhancer = _enhance([_reply()], "  A man.  ", ("  Walk.  ", "", ""))
        assert enhancer.calls[0]["messages"][1]["content"] == "Scene: A man.\nStory: Walk."
