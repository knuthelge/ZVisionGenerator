"""Pin how the writers read the notes on a job's images: the user-message block, the reference rule and the retention check."""

from __future__ import annotations

import warnings

import pytest

from zvisiongenerator.utils.prompt_enhance import (
    NOTES_HEAD,
    REFERENCES_DROPPED_WARNING,
    EnhanceContext,
    EnhanceSettings,
    ImageNotes,
    build_messages,
    context_rules,
    described_references,
    drops_reference,
    enhance_prompt,
    notes_block,
    notes_text,
    plan_length,
    references_rule,
    with_notes,
)
from zvisiongenerator.utils.prompt_enhance_caption import _messages as caption_messages
from zvisiongenerator.utils.prompt_enhance_caption import _lettering
from zvisiongenerator.utils.prompt_enhance_video import (
    _accept_pair,
    build_action_messages,
    build_extend_messages,
    build_pair_messages,
    enhance_video_prompt,
    part_plan,
    plan_pair_length,
    run_pair_rewrite,
)
from zvisiongenerator.utils.prompt_idea import (
    build_idea_messages,
    build_idea_pair_messages,
    build_idea_parts_messages,
    plan_idea_length,
    plan_idea_pair_length,
    plan_idea_parts_length,
    write_from_idea,
)

_FRAME = "A woman in a grey coat sits at a cafe table."
_LAST = "An empty table by a rain-streaked window."
_DOG = "A terrier with a red bow tie on white."
_ROOM = "A library with a green armchair."
_NOTES = ImageNotes(start=_FRAME, end=_LAST, references=(_DOG, _ROOM))
_SECONDS = (5.0, 5.0)


class _FakeEnhancer:
    """Yield scripted outputs, one per generate() call."""

    repo = "fake/repo"
    revision = None

    def __init__(self, outputs: list[str]):
        self.outputs = list(outputs)
        self.calls: list[list[dict[str, str]]] = []

    def generate(self, messages, *, seed, max_tokens, temperature, cancelled=None):
        self.calls.append(messages)
        yield self.outputs.pop(0)

    def close(self) -> None:
        pass


def _context(notes: ImageNotes = ImageNotes(), **fields) -> EnhanceContext:
    return EnhanceContext(reference_image=True, references=2, notes=notes, **fields)


class TestNotesBlock:
    def test_an_image_job_labels_the_start_image_and_each_reference_in_lowercase(self):
        block = notes_block(EnhanceContext(notes=_NOTES), mode="image")
        assert block.splitlines() == [NOTES_HEAD, f"Start image: {_FRAME}", f"image 1: {_DOG}", f"image 2: {_ROOM}"]

    def test_a_video_job_labels_the_frames_and_the_pictures(self):
        block = notes_block(EnhanceContext(notes=_NOTES), mode="video")
        assert block.splitlines() == [NOTES_HEAD, f"First frame: {_FRAME}", f"Last frame: {_LAST}", f"<Picture 1>: {_DOG}", f"<Picture 2>: {_ROOM}"]

    def test_an_empty_note_has_no_line_and_the_numbers_stay(self):
        block = notes_block(EnhanceContext(notes=ImageNotes(references=("", _ROOM))), mode="image")
        assert block.splitlines() == [NOTES_HEAD, f"image 2: {_ROOM}"]

    def test_no_notes_give_no_block_and_an_unchanged_message(self):
        assert notes_block(EnhanceContext(), mode="video") == ""
        assert with_notes("Prompt: a fox", EnhanceContext(), mode="image") == "Prompt: a fox"

    def test_a_note_is_one_line(self):
        block = notes_block(EnhanceContext(notes=ImageNotes(start="A cafe.\n  Warm light.")), mode="image")
        assert block.splitlines()[1] == "Start image: A cafe. Warm light."

    def test_the_block_comes_first_then_a_blank_line_then_the_message(self):
        message = with_notes("Prompt: a fox", EnhanceContext(notes=ImageNotes(start="A fox.")), mode="image")
        assert message == f"{NOTES_HEAD}\nStart image: A fox.\n\nPrompt: a fox"

    def test_described_references_are_named_again_after_the_message(self):
        image = with_notes("Prompt: a fox", EnhanceContext(notes=ImageNotes(references=(_DOG, _ROOM))), mode="image")
        assert image.endswith("\n\nPrompt: a fox\n\nIn your text, name the references as image 1 and image 2.")
        video = with_notes("Idea: a fox", EnhanceContext(notes=ImageNotes(references=("", _ROOM))), mode="video")
        assert video.endswith("\n\nIdea: a fox\n\nIn your text, name the references as <Picture 2>.")

    def test_frame_notes_alone_add_no_closing_line(self):
        message = with_notes("Prompt: a fox", EnhanceContext(notes=ImageNotes(start=_FRAME)), mode="image")
        assert message.endswith("Prompt: a fox")

    def test_notes_text_joins_every_note(self):
        assert notes_text(EnhanceContext(notes=_NOTES)) == "\n".join((_FRAME, _LAST, _DOG, _ROOM))
        assert notes_text(EnhanceContext()) == ""

    def test_described_references_are_the_one_based_numbers_with_a_note(self):
        assert described_references(EnhanceContext(notes=ImageNotes(references=("", _ROOM, "  ", _DOG)))) == (2, 4)
        assert described_references(EnhanceContext()) == ()


def _builders():
    """Return (name, mode, build(context) -> messages, today's user message) for every non-extend writer."""
    settings = EnhanceSettings()

    def enhance_image(context):
        return build_messages("a fox", settings, mode="image", plan=plan_length(2, "same", ceiling=300), context=context)

    def enhance_video(context):
        return build_messages("a fox", settings, mode="video", plan=plan_length(2, "same", ceiling=300), context=context)

    def caption(context):
        return caption_messages("a fox", settings, lettering=_lettering("a fox", ""), target=40, context=context)

    def pair(context):
        return build_pair_messages("a den", "a fox runs", settings, plan=plan_pair_length(2, 3, "same", ceiling=300), context=context)

    def action(context):
        return build_action_messages("a den", "a fox runs", settings, plan=part_plan("same", 30, hi_cap=60, clamped=False), context=context)

    def idea_image(context):
        return build_idea_messages("a fox", settings, plan=plan_idea_length("a fox", "same", ceiling=300), context=context)

    def idea_pair(context):
        return build_idea_pair_messages("a fox", settings, plan=plan_idea_pair_length("a fox", "same", ceiling=300), context=context)

    def idea_parts(context):
        plan = plan_idea_parts_length("a fox", "same", part_seconds=_SECONDS, ceiling=300, max_tokens=700, length_cfg=None)
        return build_idea_parts_messages("a fox", settings, plan=plan, part_seconds=_SECONDS, context=context)

    return [
        ("enhance image", "image", enhance_image, "Prompt: a fox"),
        ("enhance video", "video", enhance_video, "Prompt: a fox"),
        ("caption", "image", caption, "Prompt: a fox"),
        ("pair", "video", pair, "Scene: a den\nPrompt: a fox runs"),
        ("action", "video", action, "a fox runs"),
        ("idea image", "image", idea_image, "Idea: a fox"),
        ("idea pair", "video", idea_pair, "Idea: a fox"),
        ("idea parts", "video", idea_parts, "Idea: a fox"),
    ]


_BUILDERS = _builders()


@pytest.mark.parametrize(("name", "mode", "build", "today"), _BUILDERS, ids=[row[0] for row in _BUILDERS])
class TestWritersReadTheNotes:
    def test_without_notes_the_user_message_is_the_one_it_always_was(self, name, mode, build, today):
        messages = build(_context())
        assert [message["role"] for message in messages] == ["system", "user"]
        assert messages[1]["content"] == today
        assert NOTES_HEAD not in messages[0]["content"]

    def test_with_notes_the_block_leads_the_user_message(self, name, mode, build, today):
        messages = build(_context(_NOTES))
        assert messages[1]["content"] == with_notes(today, _context(_NOTES), mode=mode)
        assert messages[1]["content"].startswith(f"{notes_block(_context(_NOTES), mode=mode)}\n\n{today}")
        assert f"image 1: {_DOG}" in messages[1]["content"] or f"<Picture 1>: {_DOG}" in messages[1]["content"]

    def test_notes_change_nothing_but_the_user_message_and_the_reference_rule(self, name, mode, build, today):
        plain, noted = build(_context()), build(_context(_NOTES))
        assert noted[0]["content"].replace(references_rule(2, video=mode == "video", described=True), references_rule(2, video=mode == "video")) == plain[0]["content"]


class TestExtendBuildersNeverShowNotes:
    def test_the_extend_messages_ignore_notes(self):
        context = EnhanceContext(extends=True, previous="He walked.", references=1, notes=ImageNotes(references=(_DOG,)))
        plan = part_plan("same", 30, hi_cap=60, clamped=False)
        pair = build_pair_messages("A street.", "he runs", EnhanceSettings(), plan=plan_pair_length(2, 3, "same", ceiling=300), context=context)
        action = build_extend_messages("A street.", "he runs", EnhanceSettings(), plan=plan, context=context)
        for messages in (pair, action):
            assert NOTES_HEAD not in messages[1]["content"]


class TestReferencesRule:
    def test_an_undescribed_rule_is_the_old_one_word_for_word(self):
        assert references_rule(2) == (
            '2 reference images are supplied, which the prompt names "image 1" and "image 2". '
            "Keep those phrases exactly as written. You can't see the references, so don't describe what they show: "
            "describe the new scene, action and composition around them."
        )
        assert references_rule(1, video=True) == references_rule(1, video=True, described=False)
        assert "can't see" in references_rule(1, video=True)

    def test_a_described_rule_asks_for_every_exact_phrase_and_no_longer_says_the_writer_is_blind(self):
        rule = references_rule(2, described=True)
        assert rule != references_rule(2)
        assert "can't see" not in rule
        assert '"image 1" and "image 2"' in rule and "<Picture" not in rule

    def test_a_described_video_rule_asks_for_the_picture_phrases(self):
        rule = references_rule(2, video=True, described=True)
        assert '"<Picture 1>" and "<Picture 2>"' in rule and "image 1" not in rule

    def test_the_rule_counts_its_references(self):
        one, three = references_rule(1, described=True), references_rule(3, described=True)
        assert one.startswith("1 reference image is ") and '"image 1"' in one and "image 2" not in one
        assert "<Picture 2>" not in references_rule(1, video=True, described=True)
        assert three.startswith("3 reference images are ") and '"image 1", "image 2" and "image 3"' in three

    def test_the_context_picks_the_described_wording_when_any_reference_has_a_note(self):
        [rule] = [rule for rule in context_rules("image", EnhanceContext(references=2, notes=ImageNotes(references=("", _ROOM))))]
        assert rule == references_rule(2, described=True)
        [rule] = context_rules("image", EnhanceContext(references=2, notes=ImageNotes(start=_FRAME)))
        assert rule == references_rule(2)


class TestDropsReference:
    def test_it_is_unchanged_without_required_numbers(self):
        assert not drops_reference("the fox from image 1", "image 1 by a stream", 2)
        assert drops_reference("the fox from image 1", "a fox by a stream", 2)
        assert not drops_reference("a fox by a stream", "a fox", 2)

    def test_a_required_number_must_be_named_even_when_the_prompt_does_not(self):
        assert drops_reference("a fox", "a fox by a stream", 2, required=(1,))
        assert not drops_reference("a fox", "a fox next to image 1", 2, required=(1,))

    def test_a_picture_is_judged_for_video_only(self):
        assert drops_reference("a fox", "a fox next to image 1", 2, video=True, required=(1,))
        assert not drops_reference("a fox", "a fox next to <Picture 1>", 2, video=True, required=(1,))

    def test_a_number_outside_the_count_is_ignored(self):
        assert not drops_reference("a fox", "a fox", 1, required=(2,))


_DESCRIBED = EnhanceContext(references=2, notes=ImageNotes(references=(_DOG, _ROOM)))
_GOOD_IMAGE = "The dog from image 1 sits in image 2's library."


class TestEnhanceImageRetention:
    def test_a_missing_phrase_is_retried_then_accepted_with_no_warning(self):
        enhancer = _FakeEnhancer(["A terrier in a library.", _GOOD_IMAGE])
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = enhance_prompt(enhancer, "a dog in a room", EnhanceSettings(), mode="image", seed=1, ceiling=300, context=_DESCRIBED)
        assert (len(enhancer.calls), result.prompt, result.warning) == (2, _GOOD_IMAGE, None)

    def test_two_phraseless_tries_return_the_last_with_the_warning(self):
        enhancer = _FakeEnhancer(["A terrier in a library.", "A terrier in a big library."])
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            result = enhance_prompt(enhancer, "a dog in a room", EnhanceSettings(), mode="image", seed=1, ceiling=300, context=_DESCRIBED)
        assert (result.prompt, result.warning) == ("A terrier in a big library.", REFERENCES_DROPPED_WARNING)

    def test_one_missing_number_of_two_is_flawed(self):
        enhancer = _FakeEnhancer(["The dog from image 1 sits in a library.", _GOOD_IMAGE])
        result = enhance_prompt(enhancer, "a dog in a room", EnhanceSettings(), mode="image", seed=1, ceiling=300, context=_DESCRIBED)
        assert (len(enhancer.calls), result.warning) == (2, None)

    def test_without_notes_a_prompt_that_names_nothing_needs_no_phrase(self):
        enhancer = _FakeEnhancer(["A terrier in a library."])
        result = enhance_prompt(enhancer, "a dog in a room", EnhanceSettings(), mode="image", seed=1, ceiling=300, context=EnhanceContext(references=2))
        assert (len(enhancer.calls), result.warning) == (1, None)

    def test_an_idea_image_requires_the_described_phrases_too(self):
        enhancer = _FakeEnhancer(["A terrier in a library.", _GOOD_IMAGE])
        result = write_from_idea(enhancer, "a dog in a room", EnhanceSettings(), mode="image", seed=1, ceiling=300, context=_DESCRIBED)
        assert (len(enhancer.calls), result.prompt) == (2, _GOOD_IMAGE)


_VIDEO = EnhanceContext(references=2, notes=ImageNotes(references=(_DOG, _ROOM)))
_PICTURES = "<Picture 1> trots through <Picture 2>."
_PAIR = f"SCENE: A quiet hall. ACTION: {_PICTURES}"
_PAIR_NO_PHRASE = "SCENE: A quiet hall. ACTION: A terrier trots through a library."


class TestVideoRetention:
    def test_the_pair_loop_retries_a_missing_phrase(self):
        enhancer = _FakeEnhancer([_PAIR_NO_PHRASE, _PAIR])
        result = enhance_video_prompt(enhancer, "", "a dog trots", EnhanceSettings(), seed=1, ceiling=300, context=_VIDEO)
        assert (len(enhancer.calls), result.prompt, result.warning) == (2, _PICTURES, None)

    def test_the_pair_loop_returns_the_last_flawed_pair_with_the_warning(self):
        enhancer = _FakeEnhancer([_PAIR_NO_PHRASE, _PAIR_NO_PHRASE])
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            result = enhance_video_prompt(enhancer, "", "a dog trots", EnhanceSettings(), seed=1, ceiling=300, context=_VIDEO)
        assert result.warning == REFERENCES_DROPPED_WARNING

    def test_the_action_only_loop_retries_a_missing_phrase(self):
        enhancer = _FakeEnhancer(["A terrier trots through a library.", f"The terrier moves. {_PICTURES}"])
        result = enhance_video_prompt(enhancer, "A hall.", "a dog trots", EnhanceSettings(parts="action"), seed=1, ceiling=300, context=_VIDEO)
        assert (len(enhancer.calls), result.warning) == (2, None)

    def test_the_action_only_loop_accepts_a_phrase_the_kept_scene_holds(self):
        enhancer = _FakeEnhancer(["A terrier trots across the room."])
        result = enhance_video_prompt(enhancer, "<Picture 1> and <Picture 2> stand in a hall.", "a dog trots", EnhanceSettings(parts="action"), seed=1, ceiling=300, context=_VIDEO)
        assert (len(enhancer.calls), result.prompt, result.warning) == (1, "A terrier trots across the room.", None)

    def test_the_action_only_loop_still_judges_a_scene_that_misses_a_phrase(self):
        enhancer = _FakeEnhancer(["A terrier trots across the room.", "A terrier trots across the room again."])
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            result = enhance_video_prompt(enhancer, "<Picture 1> stands in a hall.", "a dog trots", EnhanceSettings(parts="action"), seed=1, ceiling=300, context=_VIDEO)
        assert result.warning == REFERENCES_DROPPED_WARNING

    def test_the_idea_pair_loop_requires_the_phrases(self):
        enhancer = _FakeEnhancer([_PAIR_NO_PHRASE, _PAIR])
        result = write_from_idea(enhancer, "a dog trots", EnhanceSettings(), mode="video", seed=1, ceiling=300, context=_VIDEO)
        assert (len(enhancer.calls), result.prompt) == (2, _PICTURES)

    def test_the_idea_parts_loop_requires_the_phrases(self):
        bare = "SCENE: A hall.\nCAMERA: A slow push-in.\nPART 1: A terrier trots.\nPART 2: It sits down."
        good = f"SCENE: A hall.\nCAMERA: A slow push-in.\nPART 1: {_PICTURES}\nPART 2: It sits down."
        enhancer = _FakeEnhancer([bare, good])
        result = write_from_idea(enhancer, "a dog trots", EnhanceSettings(), mode="video", seed=1, ceiling=300, context=_VIDEO, part_seconds=_SECONDS)
        assert (len(enhancer.calls), result.part_lines[0]) == (2, _PICTURES)

    def test_without_notes_a_phraseless_pair_is_accepted_as_before(self):
        enhancer = _FakeEnhancer([_PAIR_NO_PHRASE])
        result = enhance_video_prompt(enhancer, "", "a dog trots", EnhanceSettings(), seed=1, ceiling=300, context=EnhanceContext(references=2))
        assert (len(enhancer.calls), result.warning) == (1, None)


class TestSceneQuotesFromNotes:
    _SIGN = 'SCENE: A bakery with a neon sign reading "BAKERY OPEN". ACTION: A woman walks past.'

    def test_a_scene_quote_the_notes_hold_is_known(self):
        assert _accept_pair(self._SIGN, "", "a woman walks", notes='A neon sign reading "BAKERY OPEN" in orange.') is not None

    def test_a_scene_quote_nothing_holds_is_still_rejected(self):
        assert _accept_pair(self._SIGN, "", "a woman walks", notes="A bakery at night.") is None
        assert _accept_pair(self._SIGN, "", "a woman walks") is None

    def test_a_pair_quoting_the_first_frame_lettering_is_accepted_on_the_first_try(self):
        context = EnhanceContext(reference_image=True, notes=ImageNotes(start='A bakery at night with a neon sign reading "BAKERY OPEN".'))
        enhancer = _FakeEnhancer([self._SIGN])
        attempt = run_pair_rewrite(
            enhancer,
            [{"role": "user", "content": "u"}],
            user_scene="",
            echo="a woman walks",
            previous=None,
            spans=(),
            context=context,
            seed=1,
            max_tokens=100,
            temperature=0.5,
            on_text=None,
            cancelled=None,
        )
        assert (len(enhancer.calls), attempt.format_fallback, attempt.scene.startswith("A bakery")) == (1, False, True)
