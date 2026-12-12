"""Pin how the writers read the notes on a job's images: the user-message block, the reference rule and the retention check."""

from __future__ import annotations

import re
import warnings

import pytest

from zvisiongenerator.utils.prompt_enhance import (
    REFERENCES_DROPPED_WARNING,
    EnhanceContext,
    EnhanceSettings,
    ImageNotes,
    build_messages,
    FIRST_FRAME_RULES,
    FIRST_LAST_FRAME_RULES,
    FORM_ACTION,
    FORM_PAIR,
    PICTURE_PRESERVATION_RULES,
    PRESERVATION_RULES,
    START_PICTURE_RULE,
    UNSEEN_FIRST_FRAME_RULE,
    UNSEEN_FIRST_LAST_FRAME_RULE,
    UNSEEN_START_PICTURE_RULE,
    clean_output,
    context_rules,
    described_references,
    detail_rules,
    drops_reference,
    enhance_prompt,
    frame_rules,
    from_reference_tokens,
    length_instruction,
    missing_references,
    notes_block,
    notes_text,
    plan_length,
    prompt_rule,
    reference_closing,
    reference_restorer,
    reference_retry_messages,
    perception_rule,
    reference_token,
    references_rule,
    strip_reasoning,
    speech_rules,
    to_reference_tokens,
    with_notes,
    with_reference_length,
    word_count,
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
    plan_idea_length,
    plan_idea_pair_length,
    write_from_idea,
)
from zvisiongenerator.utils.prompt_idea_rules import COPY_NAMES_RULE, ENGLISH_RULE
from zvisiongenerator.utils.prompt_parts import PARTS_BASE_WORDS, PartsInput, build_parts_messages, plan_parts_length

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
    def test_an_image_job_says_what_the_start_picture_shows_and_which_picture_is_which(self):
        block = notes_block(EnhanceContext(notes=_NOTES), mode="image")
        assert block.splitlines() == [f"The start picture shows: {_FRAME}", "Which picture is which:", f"<Reference 1>: {_DOG}", f"<Reference 2>: {_ROOM}"]

    def test_a_video_job_says_what_the_frames_show_and_which_picture_is_which(self):
        block = notes_block(EnhanceContext(notes=_NOTES), mode="video")
        assert block.splitlines() == [f"The first frame shows: {_FRAME}", f"The last frame shows: {_LAST}", "Which picture is which:", f"<Reference 1>: {_DOG}", f"<Reference 2>: {_ROOM}"]

    def test_a_video_extension_starts_with_where_the_clip_ends(self):
        notes = ImageNotes(clip_end=_FRAME, references=(_DOG,))
        block = notes_block(EnhanceContext(extends=True, references=1, notes=notes), mode="video")
        assert block.splitlines() == [f"The clip so far ends on: {_FRAME}", "Which picture is which:", f"<Reference 1>: {_DOG}"]
        assert notes_block(EnhanceContext(notes=ImageNotes(clip_end=_FRAME, start=_LAST)), mode="video").splitlines()[0] == f"The clip so far ends on: {_FRAME}"

    def test_a_blank_clip_end_has_no_line(self):
        assert notes_block(EnhanceContext(notes=ImageNotes(clip_end="  ", start=_FRAME)), mode="video") == f"The first frame shows: {_FRAME}"

    def test_an_image_job_never_shows_the_clip_end(self):
        assert notes_block(EnhanceContext(notes=ImageNotes(clip_end=_FRAME)), mode="image") == ""

    def test_an_empty_note_has_no_line_and_the_numbers_stay(self):
        block = notes_block(EnhanceContext(notes=ImageNotes(references=("", _ROOM))), mode="image")
        assert block.splitlines() == ["Which picture is which:", f"<Reference 2>: {_ROOM}"]

    def test_frame_notes_alone_have_no_which_picture_is_which_line(self):
        assert notes_block(EnhanceContext(notes=ImageNotes(start=_FRAME)), mode="image") == f"The start picture shows: {_FRAME}"

    def test_no_notes_give_no_block_and_an_unchanged_message(self):
        assert notes_block(EnhanceContext(), mode="video") == ""
        assert with_notes("Prompt: a fox", EnhanceContext(), mode="image") == "Prompt: a fox"

    def test_a_note_is_one_line(self):
        block = notes_block(EnhanceContext(notes=ImageNotes(start="A cafe.\n  Warm light.")), mode="image")
        assert block.splitlines()[0] == "The start picture shows: A cafe. Warm light."

    def test_the_block_comes_first_then_a_blank_line_then_the_message(self):
        message = with_notes("Prompt: a fox", EnhanceContext(notes=ImageNotes(start="A fox.")), mode="image")
        assert message == "The start picture shows: A fox.\n\nPrompt: a fox"

    def test_described_references_are_asked_for_again_after_the_message(self):
        image = with_notes("Prompt: a fox", EnhanceContext(references=2, notes=ImageNotes(references=(_DOG, _ROOM))), mode="image")
        assert image.endswith("\n\nPrompt: a fox\n\nWrite <Reference 1> and <Reference 2> in your reply, with the angle brackets.")
        video = with_notes("Idea: a fox", EnhanceContext(references=2, notes=ImageNotes(references=("", _ROOM))), mode="video")
        assert video.endswith("\n\nIdea: a fox\n\nWrite <Reference 2> in your reply, with the angle brackets.")

    def test_the_users_reference_phrases_become_tokens_with_or_without_notes(self):
        context = EnhanceContext(references=2)
        assert with_notes("Prompt: the dog from image 1 in image 2", context, mode="image") == "Prompt: the dog from <Reference 1> in <Reference 2>"
        assert with_notes("Prompt: <Picture 1> walks", context, mode="video") == "Prompt: <Reference 1> walks"
        assert with_notes("Prompt: the dog from image 1", EnhanceContext(), mode="image") == "Prompt: the dog from image 1"

    def test_frame_notes_alone_add_no_closing_line(self):
        message = with_notes("Prompt: a fox", EnhanceContext(notes=ImageNotes(start=_FRAME)), mode="image")
        assert message.endswith("Prompt: a fox")

    def test_notes_text_joins_every_note(self):
        assert notes_text(EnhanceContext(notes=_NOTES)) == "\n".join((_FRAME, _LAST, _DOG, _ROOM))
        assert notes_text(EnhanceContext()) == ""

    def test_notes_text_includes_the_clip_end(self):
        assert notes_text(EnhanceContext(notes=ImageNotes(clip_end=_FRAME, references=(_DOG,)))) == "\n".join((_FRAME, _DOG))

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
        plan = plan_parts_length(PARTS_BASE_WORDS, "same", part_seconds=_SECONDS, ceiling=300, max_tokens=700, length_cfg=None)
        return build_parts_messages(PartsInput(idea="a fox"), settings, plan=plan, part_seconds=_SECONDS, context=context)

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
        assert "shows:" not in messages[1]["content"]

    def test_with_notes_the_block_leads_the_user_message(self, name, mode, build, today):
        messages = build(_context(_NOTES))
        assert messages[1]["content"] == with_notes(today, _context(_NOTES), mode=mode)
        assert messages[1]["content"].startswith(f"{notes_block(_context(_NOTES), mode=mode)}\n\n{today}")
        assert f"<Reference 1>: {_DOG}" in messages[1]["content"]

    def test_the_references_rule_follows_whether_the_writer_sees_the_pictures(self, name, mode, build, today):
        word = "idea" if name.startswith("idea") else "prompt"
        seen = references_rule(2, video=mode == "video", text=word, seen=True)
        unseen = references_rule(2, video=mode == "video", text=word, seen=False)
        plain, noted = build(_context())[0]["content"], build(_context(_NOTES))[0]["content"]
        assert unseen in plain and seen not in plain
        assert seen in noted and unseen not in noted


class TestExtendBuildersUseTheNotes:
    _END = "The man stands at the open door."

    @staticmethod
    def _writers(context: EnhanceContext, *, scene: str = "A street."):
        plan = part_plan("same", 30, hi_cap=60, clamped=False)
        pair_plan = plan_pair_length(2, 3, "same", ceiling=300)
        return {
            "pair": build_pair_messages(scene, "he runs", EnhanceSettings(), plan=pair_plan, context=context),
            "pair without scene": build_pair_messages("", "he runs", EnhanceSettings(), plan=pair_plan, context=context),
            "action only": build_extend_messages(scene, "he runs", EnhanceSettings(), plan=plan, context=context),
        }

    @pytest.mark.parametrize("references", [0, 2])
    def test_without_notes_the_user_messages_are_the_prompt_with_its_reference_tokens(self, references):
        context = EnhanceContext(extends=True, previous="He walked.", references=references)
        writers = self._writers(context)
        action = to_reference_tokens("he runs", video=True)
        assert writers["pair"][1]["content"] == f"Scene: A street.\nWhat happens next: {action}"
        assert writers["pair without scene"][1]["content"] == action
        assert writers["action only"][1]["content"] == action

    def test_the_clip_end_note_leads_every_extend_user_message(self):
        context = EnhanceContext(extends=True, previous="He walked.", notes=ImageNotes(clip_end=self._END))
        for name, messages in self._writers(context).items():
            assert messages[1]["content"].startswith(f"The clip so far ends on: {self._END}"), name
            assert messages[1]["content"].endswith("he runs"), name

    def test_a_described_reference_reaches_every_extend_user_message_with_its_closing_line(self):
        context = EnhanceContext(extends=True, previous="He walked.", references=1, notes=ImageNotes(references=(_DOG,)))
        for name, messages in self._writers(context).items():
            user = messages[1]["content"]
            assert user.startswith(notes_block(context, mode="video")), name
            assert _DOG in user and user.endswith(reference_closing((1,))), name

    @pytest.mark.parametrize("described", [True, False])
    def test_the_extend_system_message_has_the_references_rule_seen_when_a_reference_is_described(self, described):
        notes = ImageNotes(references=(_DOG, "")) if described else ImageNotes(clip_end=self._END)
        context = EnhanceContext(extends=True, previous="He walked.", references=2, notes=notes)
        expected = references_rule(2, video=True, text="prompt", seen=described)
        other = references_rule(2, video=True, text="prompt", seen=not described)
        for name, messages in self._writers(context).items():
            assert f"- {expected}" in messages[0]["content"], name
            assert other not in messages[0]["content"], name


class TestReferencesRule:
    @pytest.mark.parametrize("count", [1, 2, 3])
    @pytest.mark.parametrize("seen", [True, False])
    def test_the_rule_names_each_token_and_no_other_reference_or_phrase(self, count, seen):
        rule = references_rule(count, video=False, text="idea", seen=seen)
        assert all(reference_token(number) in rule for number in range(1, count + 1))
        assert reference_token(count + 1) not in rule
        assert "image 1" not in rule and "<Picture" not in rule

    def test_the_rule_names_the_users_text(self):
        assert "idea" in references_rule(2, video=False, text="idea", seen=True) and "prompt" not in references_rule(2, video=False, text="idea", seen=True)
        assert "prompt" in references_rule(2, video=False, text="prompt", seen=True)

    def test_the_model_kind_seen_and_the_count_each_change_the_rule(self):
        base = references_rule(2, video=False, text="idea", seen=True)
        assert (
            len({base, references_rule(2, video=True, text="idea", seen=True), references_rule(2, video=False, text="idea", seen=False), references_rule(1, video=False, text="idea", seen=True)}) == 4
        )

    def test_the_seen_rule_is_the_blind_rule_with_the_worked_example_added(self):
        assert len(references_rule(2, video=False, text="idea", seen=True)) > len(references_rule(2, video=False, text="idea", seen=False))

    def test_the_context_picks_the_seen_rule_when_any_reference_is_described(self):
        [rule] = context_rules("image", EnhanceContext(references=2, notes=ImageNotes(references=("", _ROOM))))
        assert rule == references_rule(2, video=False, text="prompt", seen=True)
        [rule] = context_rules("image", EnhanceContext(references=2, notes=ImageNotes(start=_FRAME)), text="idea")
        assert rule == references_rule(2, video=False, text="idea", seen=False)
        [rule] = context_rules("video", EnhanceContext(references=1, notes=ImageNotes(references=(_DOG,))))
        assert rule == references_rule(1, video=True, text="prompt", seen=True)


class TestReferenceTokens:
    def test_the_phrase_of_each_mode_becomes_a_token(self):
        assert to_reference_tokens("the dog from image 1 in Image 2", video=False) == "the dog from <Reference 1> in <Reference 2>"
        assert to_reference_tokens("<Picture 1> walks to <Picture 2>", video=True) == "<Reference 1> walks to <Reference 2>"

    def test_a_phrase_of_the_other_mode_stays(self):
        assert to_reference_tokens("<Picture 1> and image 2", video=False) == "<Picture 1> and <Reference 2>"
        assert to_reference_tokens("<Picture 1> and image 2", video=True) == "<Reference 1> and image 2"

    def test_a_token_becomes_the_phrase_of_its_mode(self):
        assert from_reference_tokens("<Reference 1> trots through <Reference 2>.", video=False) == "image 1 trots through image 2."
        assert from_reference_tokens("<Reference 1> trots through <Reference 2>.", video=True) == "<Picture 1> trots through <Picture 2>."

    @pytest.mark.parametrize("written", ["<Reference 1>", "<reference 1>", "<REFERENCE 1>", "< Reference 1 >", "<Reference1>", "<  reference   1  >"])
    def test_a_token_is_found_in_any_case_and_spacing(self, written):
        assert from_reference_tokens(f"the dog from {written} runs", video=False) == "the dog from image 1 runs"
        assert from_reference_tokens(f"the dog from {written} runs", video=True) == "the dog from <Picture 1> runs"

    def test_a_bare_reference_without_brackets_stays(self):
        text = "Reference 1 shows a dog; see reference 2 and <Reference>."
        assert from_reference_tokens(text, video=False) == text

    def test_a_text_without_references_is_unchanged(self):
        assert to_reference_tokens("a fox in a den", video=False) == "a fox in a den"
        assert from_reference_tokens("a fox in a den", video=True) == "a fox in a den"

    def test_the_restorer_is_the_identity_without_references(self):
        assert reference_restorer(0, video=False)("<Reference 1>") == "<Reference 1>"
        assert reference_restorer(2, video=False)("<Reference 1>") == "image 1"
        assert reference_restorer(2, video=True)("<Reference 1>") == "<Picture 1>"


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
        bare = "SCENE: A hall.\nPART 1: A terrier trots.\nPART 2: It sits down."
        good = f"SCENE: A hall.\nPART 1: {_PICTURES}\nPART 2: It sits down."
        enhancer = _FakeEnhancer([bare, good])
        result = write_from_idea(enhancer, "a dog trots", EnhanceSettings(), mode="video", seed=1, ceiling=300, context=_VIDEO, part_seconds=_SECONDS)
        assert (len(enhancer.calls), result.prompt) == (2, _PICTURES)

    def test_without_notes_a_phraseless_pair_is_accepted_as_before(self):
        enhancer = _FakeEnhancer([_PAIR_NO_PHRASE])
        result = enhance_video_prompt(enhancer, "", "a dog trots", EnhanceSettings(), seed=1, ceiling=300, context=EnhanceContext(references=2))
        assert (len(enhancer.calls), result.warning) == (1, None)


_TOKENS = "<Reference 1> trots through <Reference 2>."


class TestTokenReplies:
    """A writer answers with ``<Reference N>`` tokens; the checks, the retries and the result see the phrases of the mode."""

    def test_an_enhance_image_reply_gets_image_phrases_and_passes_the_check(self):
        enhancer = _FakeEnhancer([f"The dog: {_TOKENS}"])
        result = enhance_prompt(enhancer, "the dog from image 1 in image 2", EnhanceSettings(), mode="image", seed=1, ceiling=300, context=_DESCRIBED)
        assert (len(enhancer.calls), result.prompt, result.warning) == (1, "The dog: image 1 trots through image 2.", None)
        assert "the dog from <Reference 1> in <Reference 2>" in enhancer.calls[0][1]["content"]

    def test_a_loosely_written_token_is_found(self):
        enhancer = _FakeEnhancer(["The dog from < reference 1 > trots through <Reference2>."])
        result = enhance_prompt(enhancer, "a dog in a room", EnhanceSettings(), mode="image", seed=1, ceiling=300, context=_DESCRIBED)
        assert (len(enhancer.calls), result.prompt) == (1, "The dog from image 1 trots through image 2.")

    def test_a_reply_that_drops_a_token_is_retried(self):
        enhancer = _FakeEnhancer(["A terrier in a library.", _TOKENS])
        result = enhance_prompt(enhancer, "a dog in a room", EnhanceSettings(), mode="image", seed=1, ceiling=300, context=_DESCRIBED)
        assert (len(enhancer.calls), result.prompt, result.warning) == (2, "image 1 trots through image 2.", None)

    def test_a_streamed_text_shows_the_phrases(self):
        shown: list[str] = []
        enhance_prompt(_FakeEnhancer([_TOKENS]), "a dog in a room", EnhanceSettings(), mode="image", seed=1, ceiling=300, context=_DESCRIBED, on_text=shown.append)
        assert shown[-1] == "image 1 trots through image 2."

    def test_a_video_reply_gets_picture_phrases(self):
        enhancer = _FakeEnhancer([f"SCENE: A quiet hall. ACTION: {_TOKENS}"])
        result = enhance_video_prompt(enhancer, "", "<Picture 1> trots", EnhanceSettings(), seed=1, ceiling=300, context=_VIDEO)
        assert (len(enhancer.calls), result.prompt, result.warning) == (1, "<Picture 1> trots through <Picture 2>.", None)
        assert "<Reference 1> trots" in enhancer.calls[0][1]["content"] and "<Picture" not in enhancer.calls[0][1]["content"]

    def test_an_action_only_reply_gets_picture_phrases_and_the_kept_scene_is_told_as_tokens(self):
        enhancer = _FakeEnhancer([_TOKENS])
        result = enhance_video_prompt(enhancer, "<Picture 1> stands in a hall.", "a dog trots", EnhanceSettings(parts="action"), seed=1, ceiling=300, context=_VIDEO)
        assert (len(enhancer.calls), result.prompt, result.warning) == (1, "<Picture 1> trots through <Picture 2>.", None)
        assert "<Reference 1> stands in a hall." in enhancer.calls[0][0]["content"]

    def test_an_idea_image_reply_gets_image_phrases(self):
        enhancer = _FakeEnhancer([_TOKENS])
        result = write_from_idea(enhancer, "a dog in a room", EnhanceSettings(), mode="image", seed=1, ceiling=300, context=_DESCRIBED)
        assert result.prompt == "image 1 trots through image 2."

    def test_an_idea_pair_reply_gets_picture_phrases(self):
        enhancer = _FakeEnhancer([f"SCENE: A quiet hall. ACTION: {_TOKENS}"])
        result = write_from_idea(enhancer, "a dog trots", EnhanceSettings(), mode="video", seed=1, ceiling=300, context=_VIDEO)
        assert result.prompt == "<Picture 1> trots through <Picture 2>."

    def test_an_idea_parts_reply_gets_picture_phrases(self):
        reply = f"SCENE: A hall.\nPART 1: {_TOKENS}\nPART 2: It sits down."
        enhancer = _FakeEnhancer([reply])
        result = write_from_idea(enhancer, "a dog trots", EnhanceSettings(), mode="video", seed=1, ceiling=300, context=_VIDEO, part_seconds=_SECONDS)
        assert (len(enhancer.calls), result.prompt) == (1, "<Picture 1> trots through <Picture 2>.")

    def test_a_job_without_references_leaves_a_reply_alone(self):
        enhancer = _FakeEnhancer(["A <Reference 1> fox."])
        result = enhance_prompt(enhancer, "a fox", EnhanceSettings(), mode="image", seed=1, ceiling=300, context=EnhanceContext())
        assert result.prompt == "A <Reference 1> fox."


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


_CORRECTION = reference_retry_messages([], "", (1, 2), video=False)[1]["content"]


def _retry_tail(messages: list[dict[str, str]], first: list[dict[str, str]]) -> list[dict[str, str]]:
    """Return what a retry added after the *first* attempt's messages."""
    assert messages[: len(first)] == first
    return messages[len(first) :]


class TestReferenceRetryMessages:
    def test_the_flawed_reply_comes_back_in_tokens_followed_by_the_correction(self):
        base = [{"role": "system", "content": "rules"}, {"role": "user", "content": "idea"}]
        retry = reference_retry_messages(base, "The dog from image 1 sits.", (2,), video=False)
        assert retry[:3] == [*base, {"role": "assistant", "content": "The dog from <Reference 1> sits."}]
        assert [message["role"] for message in retry] == ["system", "user", "assistant", "user"]
        assert "<Reference 2>" in retry[3]["content"]

    def test_only_the_missing_tokens_are_named(self):
        retry = reference_retry_messages([], "<Picture 1> walks", (1, 3, 4), video=True)
        assert retry[0]["content"] == "<Reference 1> walks"
        assert [int(number) for number in re.findall(r"<Reference (\d+)>", retry[1]["content"])][:3] == [1, 3, 4]
        assert "<Reference 2>" not in retry[1]["content"]

    def test_with_nothing_missing_the_messages_are_unchanged(self):
        base = [{"role": "user", "content": "idea"}]
        assert reference_retry_messages(base, "text", (), video=False) is base


class TestInformedRetry:
    def test_an_image_retry_after_a_dropped_reference_carries_the_correction(self):
        enhancer = _FakeEnhancer(["A terrier in a library.", _TOKENS])
        enhance_prompt(enhancer, "a dog in a room", EnhanceSettings(), mode="image", seed=1, ceiling=300, context=_DESCRIBED)
        first, second = enhancer.calls
        assert _retry_tail(second, first) == [{"role": "assistant", "content": "A terrier in a library."}, {"role": "user", "content": _CORRECTION}]

    def test_only_the_dropped_token_is_named(self):
        enhancer = _FakeEnhancer(["The dog from image 1 sits in a library.", _TOKENS])
        enhance_prompt(enhancer, "a dog in a room", EnhanceSettings(), mode="image", seed=1, ceiling=300, context=_DESCRIBED)
        tail = _retry_tail(enhancer.calls[1], enhancer.calls[0])
        assert tail[0]["content"] == "The dog from <Reference 1> sits in a library."
        assert tail[1]["content"] == reference_retry_messages([], "", (2,), video=False)[1]["content"]

    def test_the_second_attempt_fixes_the_name_in_the_result(self):
        enhancer = _FakeEnhancer(["A terrier in a library.", _TOKENS])
        result = enhance_prompt(enhancer, "a dog in a room", EnhanceSettings(), mode="image", seed=1, ceiling=300, context=_DESCRIBED)
        assert (result.prompt, result.warning) == ("image 1 trots through image 2.", None)

    def test_a_clean_first_attempt_makes_one_call_with_the_messages_as_built(self):
        enhancer = _FakeEnhancer([_TOKENS])
        enhance_prompt(enhancer, "a dog in a room", EnhanceSettings(), mode="image", seed=1, ceiling=300, context=_DESCRIBED)
        assert len(enhancer.calls) == 1 and [m["role"] for m in enhancer.calls[0]] == ["system", "user"]

    def test_a_retry_for_another_cause_is_unchanged(self):
        quoted = 'A sign that says "OPEN" hangs by image 1 and image 2.'
        enhancer = _FakeEnhancer(["A sign hangs by image 1 and image 2.", quoted])
        enhance_prompt(enhancer, 'a sign that says "OPEN"', EnhanceSettings(), mode="image", seed=1, ceiling=300, context=_DESCRIBED)
        assert enhancer.calls[0] == enhancer.calls[1]

    def test_a_job_without_references_retries_with_the_same_messages(self):
        enhancer = _FakeEnhancer(["A sign hangs by a door.", 'A sign that says "OPEN" hangs by a door.'])
        enhance_prompt(enhancer, 'a sign that says "OPEN"', EnhanceSettings(), mode="image", seed=1, ceiling=300)
        assert len(enhancer.calls) == 2 and enhancer.calls[0] == enhancer.calls[1]

    def test_an_idea_image_retry_carries_the_correction(self):
        enhancer = _FakeEnhancer(["A terrier in a library.", _TOKENS])
        write_from_idea(enhancer, "a dog in a room", EnhanceSettings(), mode="image", seed=1, ceiling=300, context=_DESCRIBED)
        assert _retry_tail(enhancer.calls[1], enhancer.calls[0])[1] == {"role": "user", "content": _CORRECTION}

    def test_the_video_pair_retry_carries_the_correction_with_the_whole_reply(self):
        enhancer = _FakeEnhancer([_PAIR_NO_PHRASE, _PAIR])
        enhance_video_prompt(enhancer, "", "a dog trots", EnhanceSettings(), seed=1, ceiling=300, context=_VIDEO)
        tail = _retry_tail(enhancer.calls[1], enhancer.calls[0])
        assert tail == [{"role": "assistant", "content": _PAIR_NO_PHRASE}, {"role": "user", "content": _CORRECTION}]

    def test_the_action_only_retry_carries_the_correction(self):
        enhancer = _FakeEnhancer(["A terrier trots through a library.", f"The terrier moves. {_PICTURES}"])
        enhance_video_prompt(enhancer, "A hall.", "a dog trots", EnhanceSettings(parts="action"), seed=1, ceiling=300, context=_VIDEO)
        assert _retry_tail(enhancer.calls[1], enhancer.calls[0])[1] == {"role": "user", "content": _CORRECTION}

    def test_the_idea_pair_retry_carries_the_correction(self):
        enhancer = _FakeEnhancer([_PAIR_NO_PHRASE, _PAIR])
        write_from_idea(enhancer, "a dog trots", EnhanceSettings(), mode="video", seed=1, ceiling=300, context=_VIDEO)
        assert _retry_tail(enhancer.calls[1], enhancer.calls[0])[1] == {"role": "user", "content": _CORRECTION}

    def test_the_idea_parts_retry_carries_the_correction_for_the_missing_reference_only(self):
        bare = "SCENE: A hall.\nPART 1: <Picture 1> trots.\nPART 2: It sits down."
        good = f"SCENE: A hall.\nPART 1: {_PICTURES}\nPART 2: It sits down."
        enhancer = _FakeEnhancer([bare, good])
        write_from_idea(enhancer, "a dog trots", EnhanceSettings(), mode="video", seed=1, ceiling=300, context=_VIDEO, part_seconds=_SECONDS)
        tail = _retry_tail(enhancer.calls[1], enhancer.calls[0])
        assert tail[0]["content"] == bare.replace("<Picture 1>", "<Reference 1>")
        assert tail[1]["content"] == reference_retry_messages([], "", (2,), video=False)[1]["content"]


class TestReplyCleanup:
    def test_only_the_text_after_the_last_closing_think_tag_is_kept(self):
        assert strip_reasoning("A dog runs.\n</think>\n\nA dog runs through a hall.") == "\n\nA dog runs through a hall."
        assert strip_reasoning("<think>plan</think>one</think>two") == "two"
        assert strip_reasoning("<think>plan</think>text") == "text"

    def test_an_open_think_block_is_dropped_to_the_end(self):
        assert strip_reasoning("text <think>unfinished") == "text "

    def test_a_reply_without_reasoning_is_unchanged(self):
        assert strip_reasoning("A dog runs.") == "A dog runs."

    def test_a_trailing_note_in_parentheses_is_dropped(self):
        assert clean_output("A dog runs through image 1. (Note: your previous prompt was changed.)") == "A dog runs through image 1."
        assert clean_output("A dog runs.\n\n(Note: the first line (the dog) was kept.)") == "A dog runs."

    def test_parentheses_inside_the_text_stay(self):
        assert clean_output("A dog (a terrier) runs. (Note that it is fast.) It stops.") == "A dog (a terrier) runs. (Note that it is fast.) It stops."
        assert clean_output("A dog (a terrier) runs.") == "A dog (a terrier) runs."

    def test_a_reply_with_a_think_tail_cleans_to_the_text_after_it(self):
        assert clean_output("A dog runs.\n</think>\n\nA dog runs.") == "A dog runs."


class TestMechanismWords:
    """A reference phrase next to "token" or "label" names the mechanism, not the picture."""

    def test_an_image_phrase_next_to_token_or_label_does_not_count_as_named(self):
        for output in ("A dog runs by image 1 token.", "The image 1 label hangs there.", "A dog on the label of image 1.", "A dog from image 1 labels."):
            assert missing_references("", output, 1, required=(1,)) == (1,)

    def test_a_picture_phrase_next_to_token_or_label_does_not_count_as_named(self):
        for output in ("It stands under the <Picture 1> label.", "A <Picture 1> token blinks.", "the token of <Picture 1>"):
            assert missing_references("", output, 1, video=True, required=(1,)) == (1,)

    def test_a_properly_named_reference_still_counts(self):
        assert missing_references("", "The dog from image 1 sits by the label on a door.", 1, required=(1,)) == ()
        assert missing_references("", "The dog from image 1 sits near an image 1 label.", 1, required=(1,)) == ()

    def test_a_flawed_reply_is_retried_with_the_informed_message(self):
        enhancer = _FakeEnhancer(["The dog from image 1 token trots through image 2.", _TOKENS])
        result = enhance_prompt(enhancer, "a dog in a room", EnhanceSettings(), mode="image", seed=1, ceiling=300, context=_DESCRIBED)
        assert (len(enhancer.calls), result.prompt, result.warning) == (2, "image 1 trots through image 2.", None)
        assert "does not contain <Reference 1>" in _retry_tail(enhancer.calls[1], enhancer.calls[0])[1]["content"]


class TestReferenceClosing:
    def test_the_closing_line_names_exactly_the_given_tokens_in_order(self):
        for numbers in ((1,), (1, 2), (1, 2, 3), (2,), (1, 3)):
            closing = reference_closing(numbers)
            assert [int(number) for number in re.findall(r"<Reference (\d+)>", closing)] == list(numbers)


class TestSpeechRule:
    @pytest.mark.parametrize("word", ["idea", "prompt"])
    def test_the_rule_names_the_users_text(self, word):
        [rule] = speech_rules(word, audio=True, spans=())
        assert word in rule and ("prompt" if word == "idea" else "idea") not in rule

    def test_no_quotes_with_audio_gives_the_rule_and_quotes_or_no_audio_give_none(self):
        assert len(speech_rules("idea", audio=True, spans=())) == 1
        assert speech_rules("idea", audio=True, spans=("Will you marry me?",)) == []
        assert speech_rules("idea", audio=False, spans=()) == []
        assert speech_rules("idea", audio=False, spans=("Hi",)) == []

    def test_the_writers_follow_whether_the_text_has_quoted_words(self):
        context = _context(audio=True)
        settings = EnhanceSettings()
        rule = speech_rules("prompt", audio=True, spans=())[0]
        idea_rule = speech_rules("idea", audio=True, spans=())[0]
        for prompt, expected in (("a chef talks to the cook", True), ('a chef says "Order up!"', False)):
            pair = build_pair_messages("a kitchen", prompt, settings, plan=plan_pair_length(2, 5, "same", ceiling=300), context=context)[0]["content"]
            action = build_action_messages("a kitchen", prompt, settings, plan=part_plan("same", 30, hi_cap=60, clamped=False), context=context)[0]["content"]
            enhance = build_messages(prompt, settings, mode="video", plan=plan_length(5, "same", ceiling=300), context=context)[0]["content"]
            assert [rule in text for text in (pair, action, enhance)] == [expected] * 3
        for idea, expected in (("a chef talks to the cook", True), ('a chef says "Order up!"', False)):
            pair = build_idea_pair_messages(idea, settings, plan=plan_idea_pair_length(idea, "same", ceiling=300), context=context)[0]["content"]
            parts_plan = plan_parts_length(PARTS_BASE_WORDS, "same", part_seconds=_SECONDS, ceiling=300, max_tokens=700, length_cfg=None)
            parts = build_parts_messages(PartsInput(idea=idea), settings, plan=parts_plan, part_seconds=_SECONDS, context=context)[0]["content"]
            assert [idea_rule in text for text in (pair, parts)] == [expected] * 2

    @pytest.mark.parametrize(("name", "mode", "build", "today"), [row for row in _BUILDERS if row[0] != "caption"], ids=[row[0] for row in _BUILDERS if row[0] != "caption"])
    def test_a_writer_has_no_speech_rule_without_audio(self, name, mode, build, today):
        word = "idea" if name.startswith("idea") else "prompt"
        assert speech_rules(word, audio=True, spans=())[0] not in build(_context())[0]["content"]

    @pytest.mark.parametrize(
        ("name", "build"), [("enhance video", _BUILDERS[1][2]), ("pair", _BUILDERS[3][2]), ("action", _BUILDERS[4][2]), ("idea pair", _BUILDERS[6][2]), ("idea parts", _BUILDERS[7][2])]
    )
    def test_a_clip_with_audio_has_the_speech_rule_and_the_sound_perception_rule(self, name, build):
        word = "idea" if name.startswith("idea") else "prompt"
        context = _context(audio=True)
        system = build(context)[0]["content"]
        assert speech_rules(word, audio=True, spans=())[0] in system
        assert perception_rule("video", context) in system and perception_rule("video", context) != perception_rule("video", _context())

    def test_the_sound_perception_rule_keeps_the_users_speech_and_the_silent_one_does_not_mention_it(self):
        sound, silent = perception_rule("video", EnhanceContext(audio=True)), perception_rule("video", EnhanceContext())
        assert "quoted speech" in sound and "quoted speech" not in silent


class TestCopyRuleScope:
    """An Enhance writer lists the quoted texts to copy (``quote_rules``) and has no copy rule of its own; an idea writer always has one."""

    @pytest.mark.parametrize(("name", "mode", "build", "today"), _BUILDERS, ids=[row[0] for row in _BUILDERS])
    def test_only_the_idea_writers_carry_the_copy_and_english_rules(self, name, mode, build, today):
        system = build(_context())[0]["content"]
        assert (COPY_NAMES_RULE in system) is name.startswith("idea")
        assert (ENGLISH_RULE in system) is name.startswith("idea")


class TestPictureJobsAreNotPadded:
    _PLAN = plan_length(2, "same", ceiling=300)

    def _system(self, settings=None, context=None):
        return build_messages("a fox", settings or EnhanceSettings(), mode="image", plan=self._PLAN, context=context)[0]["content"]

    def test_an_enhance_job_with_notes_has_no_general_detail_rule_and_the_calm_preservation_rules(self):
        system = self._system(context=_context(_NOTES))
        assert detail_rules(EnhanceSettings(), shorter=False)[0] not in system
        assert all(rule in system for rule in PICTURE_PRESERVATION_RULES) and PRESERVATION_RULES[0] not in system
        assert prompt_rule("the new image") in system

    def test_a_picked_focus_on_detail_still_applies(self):
        settings = EnhanceSettings(details=("lighting",))
        assert detail_rules(settings, shorter=False)[0] in self._system(settings, _context(_NOTES))

    def test_the_pair_with_notes_has_no_general_detail_rule_either(self):
        system = build_pair_messages("a den", "a fox runs", EnhanceSettings(), plan=plan_pair_length(2, 3, "same", ceiling=300), context=_context(_NOTES))[0]["content"]
        assert detail_rules(EnhanceSettings(), shorter=False, lead="For the SCENE: ")[0] not in system and PRESERVATION_RULES[0] not in system

    def test_a_job_without_pictures_keeps_the_general_detail_rule_and_the_original_preservation_rules(self):
        system = self._system()
        assert detail_rules(EnhanceSettings(), shorter=False)[0] in system
        assert all(rule in system for rule in PRESERVATION_RULES) and prompt_rule("the image") in system


class TestFrameRules:
    def test_a_seen_start_picture_gets_the_edit_rule_with_the_users_word(self):
        context = EnhanceContext(reference_image=True, notes=ImageNotes(start=_FRAME))
        assert frame_rules("image", context, text="idea") == [START_PICTURE_RULE.format(text="idea")]
        assert frame_rules("image", context, text="idea") != frame_rules("image", context, text="prompt")

    def test_a_seen_first_frame_follows_the_layout_of_the_reply(self):
        context = EnhanceContext(reference_image=True, notes=ImageNotes(start=_FRAME))
        assert frame_rules("video", context, text="idea", form=FORM_PAIR) == [FIRST_FRAME_RULES[FORM_PAIR]]
        assert frame_rules("video", context, text="prompt", form=FORM_ACTION) == [FIRST_FRAME_RULES[FORM_ACTION]]
        assert len({FIRST_FRAME_RULES[FORM_PAIR], FIRST_FRAME_RULES[FORM_ACTION]}) == 2

    def test_both_frames_get_one_rule_for_each_layout(self):
        context = EnhanceContext(reference_image=True, end_image=True, notes=ImageNotes(start=_FRAME, end=_LAST))
        assert frame_rules("video", context, text="idea", form=FORM_PAIR) == [FIRST_LAST_FRAME_RULES[FORM_PAIR]]
        assert frame_rules("video", context, text="idea", form=FORM_ACTION) == [FIRST_LAST_FRAME_RULES[FORM_ACTION]]

    def test_a_picture_the_writer_cannot_see_gets_the_unseen_rule(self):
        assert frame_rules("image", EnhanceContext(reference_image=True), text="idea") == [UNSEEN_START_PICTURE_RULE.format(text="idea")]
        assert frame_rules("video", EnhanceContext(reference_image=True), text="idea") == [UNSEEN_FIRST_FRAME_RULE]
        assert frame_rules("video", EnhanceContext(reference_image=True, end_image=True), text="idea") == [UNSEEN_FIRST_LAST_FRAME_RULE]

    def test_a_job_without_a_start_picture_has_no_frame_rule(self):
        assert frame_rules("video", EnhanceContext(), text="idea") == []


class TestReferenceLengthDefault:
    _LONG, _SHORT = 60, 15

    @staticmethod
    def _resolve(settings, context, words):
        return with_reference_length(settings, context, in_words=words, ceiling=300)

    def test_a_long_text_of_a_reference_job_at_the_default_length_writes_the_shortest(self):
        assert self._resolve(EnhanceSettings(), EnhanceContext(references=2), self._LONG).length == "shorter"

    def test_a_short_text_keeps_the_default_length_since_shorter_would_not_cut_it(self):
        assert self._resolve(EnhanceSettings(), EnhanceContext(references=2), self._SHORT).length == "same"

    def test_shorter_applies_from_the_first_word_count_its_cap_cuts(self):
        assert plan_length(16, "shorter", ceiling=300).hi == 15
        assert self._resolve(EnhanceSettings(), EnhanceContext(references=1), 15).length == "same"
        assert self._resolve(EnhanceSettings(), EnhanceContext(references=1), 16).length == "shorter"

    def test_a_chosen_length_is_kept(self):
        assert self._resolve(EnhanceSettings(length="longer"), EnhanceContext(references=2), self._LONG).length == "longer"

    def test_a_job_without_references_or_extending_a_clip_is_unchanged(self):
        assert self._resolve(EnhanceSettings(), EnhanceContext(reference_image=True), self._LONG).length == "same"
        assert self._resolve(EnhanceSettings(), EnhanceContext(references=1, extends=True), self._LONG).length == "same"

    def test_the_enhance_writer_asks_to_shorten_a_long_prompt_and_not_a_short_one(self):
        context = EnhanceContext(references=1, notes=ImageNotes(references=("A woman.",)))
        long_prompt = " ".join(["the woman from image 1 dances"] * 4)
        for prompt, length in ((long_prompt, "shorter"), ("the woman from image 1 dances", "same")):
            enhancer = _FakeEnhancer(["The woman from <Reference 1> dances in soft light."])
            enhance_prompt(enhancer, prompt, EnhanceSettings(), mode="image", seed=1, ceiling=300, context=context)
            assert length_instruction(plan_length(word_count(prompt), length, ceiling=300)) in enhancer.calls[0][0]["content"]

    def test_an_idea_always_counts_from_the_base_words_so_a_reference_idea_is_always_shorter(self):
        enhancer = _FakeEnhancer(["The woman from <Reference 1> dances."])
        write_from_idea(enhancer, "she dances", EnhanceSettings(), mode="image", seed=1, ceiling=300, context=EnhanceContext(references=1, notes=ImageNotes(references=("A woman.",))))
        assert length_instruction(plan_idea_length("she dances", "shorter", ceiling=300)) in enhancer.calls[0][0]["content"]
