"""Tests for the prompt-enhancer bench: cases, checks, the runner with a fake model, and the compare report."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
import yaml

from bench.enhance import __main__ as bench_cli
from bench.enhance.cases import case_seeds, load_cases, parse_case, select_cases
from bench.enhance.checks import (
    CHECK_NAMES,
    GROUP_METRICS,
    IDEA_META_FORBID,
    action_steady,
    audio_format,
    audio_shape_name,
    banned_clear,
    case_forbid,
    case_score,
    camera_one_owner,
    caption_format,
    chain_story_checks,
    count_kept,
    forbid_clear,
    keep_share,
    length_check,
    length_plan,
    light_steady,
    shared_has_camera,
    shared_no_story,
    speech_all_lines,
    speech_in_shared,
    marks_kept,
    near_repeats,
    lyrics_format,
    quotes_kept,
    scene_no_events,
    scope_kept,
    tags_kept,
    variety,
    fields_filled,
    fill_tags,
    fit_ratio,
    marks_known,
    only_empty,
    values_valid,
    script_format,
    script_words,
    words_kept,
)
from bench.enhance.report import Run, check_rates, compare_runs, load_run
from bench.enhance.sheet import find_image, prompts_file_text, render_command, sheet_rows
from bench.enhance.runner import META_FILE, RESULTS_FILE, RecordingEnhancer, rescore_run, run_bench, run_case, run_idea_case, take_seed, written_text
from zvisiongenerator.utils.audio_settings import reading_characters
from zvisiongenerator.utils.audio_writers import NOTHING_TO_ADD_MESSAGE, SECTIONS_CHANGED_MESSAGE
from zvisiongenerator.utils.prompt_enhance import DEFAULT_LENGTH_CONFIG, LengthPlan
from zvisiongenerator.utils.prompt_enhance_audio import AUDIO_AXES, caption_rules
from zvisiongenerator.utils.prompt_idea import IDEA_PAIR_FALLBACK_WARNING
from zvisiongenerator.utils.speech_text import strip_marks

_OPTIONS = {"temperature": 0.7, "max_new_tokens": 700, "idle_release_seconds": 0.0, "length": DEFAULT_LENGTH_CONFIG}
_CONFIG: dict = {}


class _FakeEnhancer:
    """Yields the next scripted reply per call, word by word."""

    def __init__(self, replies: list[str]) -> None:
        self.repo = "fake/model"
        self.revision = None
        self._replies = list(replies)
        self.closed = False

    def generate(self, messages, *, seed, max_tokens, temperature, cancelled: Callable[[], bool] | None = None) -> Iterator[str]:
        reply = self._replies.pop(0) if len(self._replies) > 1 else self._replies[0]
        for word in reply.split(" "):
            yield word + " "

    def close(self) -> None:
        self.closed = True


def _audio_case(mode: str, family: str, **overrides):
    entry = {"id": "a1", "tags": ["audio"], "mode": mode, "family": family, "prompt": "a song", "settings": {}}
    entry.update(overrides)
    return parse_case(entry)


_SA3_CASE = {"mode": "audio-sound", "family": "stable_audio_3"}


def _case(**overrides):
    entry = {"id": "c1", "tags": ["t"], "prompt": "a fox in snow", "settings": {}}
    entry.update(overrides)
    return parse_case(entry)


class TestCases:
    def test_shipped_cases_load(self):
        cases = load_cases()
        assert len(cases) >= 50
        assert {case.mode for case in cases} == {"image", "video", "caption", "idea-image", "idea-video", "audio-sound", "audio-style", "audio-lyrics", "audio-script", "audio-fill"}

    @pytest.mark.parametrize("mode", ["audio-sound", "audio-style", "audio-lyrics", "audio-script", "audio-fill"])
    def test_shipped_audio_modes_have_at_least_four_cases(self, mode):
        cases = [case for case in load_cases() if case.mode == mode]
        assert len(cases) >= 4
        assert all(case.audio_context is not None and case.family for case in cases)

    def test_shipped_audio_cases_cover_both_families_and_the_starter_set(self):
        cases = [case for case in load_cases() if case.is_audio]
        assert {case.family for case in cases} == {"yue2", "stable_audio_3", "qwen3_tts"}
        assert {"song", "instrumental", "music", "sound-type", "names"} <= {tag for case in cases for tag in case.tags}
        assert {case.audio_context.sound_type for case in cases if case.task == "sound"} == {"auto", "ambience", "effect", "one-shot"}

    def test_seeds_are_stable_and_at_least_eight_digits(self):
        seeds = case_seeds("short-default", 3)
        assert seeds == case_seeds("short-default", 3)
        assert all(seed >= 10_000_000 for seed in seeds)
        assert seeds[1] == seeds[0] + 1
        assert case_seeds("other", 1) != seeds[:1]

    @pytest.mark.parametrize(
        "entry",
        [
            {"id": "x", "prompt": "a", "mode": "audio"},
            {"id": "x", "prompt": "a", "mode": "audio-style"},
            {"id": "x", "prompt": "a", "mode": "audio-style", "family": "yue2", "settings": {"space": "forest"}},
            {"id": "x", "prompt": "a", "mode": "audio-sound", "family": "stable_audio_3", "settings": {"genre": "jazz"}},
            {"id": "x", "prompt": "a", "mode": "audio-sound", "family": "stable_audio_3", "context": {"ratio": "1:1"}},
            {"id": "x", "prompt": "a", "mode": "audio-sound", "family": "stable_audio_3", "context": {"sound_type": "loop"}},
            {"id": "x", "prompt": "a", "mode": "audio-sound", "family": "stable_audio_3", "context": {"seconds": 0}},
            {"id": "x", "prompt": "[Verse]\nx", "mode": "audio-lyrics"},
            {"id": "x", "prompt": "[Verse]\nx", "mode": "audio-lyrics", "family": "yue2", "settings": {"improve": ["louder"]}},
            {"id": "x", "prompt": "[Verse]\nx", "mode": "audio-lyrics", "family": "yue2", "settings": {"action": "write", "section": 0}},
            {"id": "x", "prompt": "[Verse]\n[Chorus]", "mode": "audio-lyrics", "family": "yue2"},
            {"id": "x", "prompt": "[Verse]\nx", "mode": "audio-lyrics", "family": "yue2", "context": {"tempo": 90}},
            {"id": "x", "prompt": "[Verse]\nx", "mode": "audio-lyrics", "family": "yue2", "context": {"style": 3}},
            {"id": "x", "prompt": "Hello there.", "mode": "audio-script"},
            {"id": "x", "prompt": "Hello there.", "mode": "audio-script", "family": "qwen3_tts"},
            {"id": "x", "prompt": "Hello there.", "mode": "audio-script", "family": "qwen3_tts", "settings": {"actions": ["fit"]}},
            {"id": "x", "prompt": "Hello there.", "mode": "audio-script", "family": "qwen3_tts", "settings": {"actions": ["delivery"], "seconds": 20}},
            {"id": "x", "prompt": "[sad] ...", "mode": "audio-script", "family": "qwen3_tts", "settings": {"actions": ["delivery"]}},
            {"id": "x", "prompt": "Hello there.", "mode": "audio-script", "family": "qwen3_tts", "settings": {"actions": ["delivery"]}, "context": {"style": "folk"}},
            {"id": "x", "prompt": "a", "mode": "audio-style", "family": "yue2", "context": {"style": "folk"}},
            {"id": "x", "prompt": "", "mode": "audio-style", "family": "yue2"},
            {"id": "x", "prompt": "a", "mode": "audio-style", "family": "yue2", "context": {"describe": "a door"}},
            {"id": "x", "prompt": "a", "settings": {"style": "nope"}},
            {"id": "x", "prompt": "a", "scene": "b"},
            {"id": "x", "prompt": "", "settings": {}},
            {"id": "x", "prompt": "a", "colour": "red"},
            {"id": "x", "prompt": "a", "context": {"speed": 2}},
            {"id": "x", "prompt": "a", "settings": {"theme": "western"}},
        ],
    )
    def test_rejects_malformed_case(self, entry):
        with pytest.raises(ValueError, match="x"):
            parse_case(entry)

    def test_audio_case_parses_settings_context_and_task(self):
        case = _audio_case("audio-sound", "stable_audio_3", prompt="rain", settings={"space": "forest"}, context={"sound_type": "ambience", "seconds": 12})
        assert (case.task, case.media, case.is_audio) == ("sound", "audio", True)
        assert case.settings.space == "forest"
        assert (case.audio_context.sound_type, case.audio_context.seconds) == ("ambience", 12)

    def test_a_lyrics_case_parses_the_lyrics_settings_and_the_style_context(self):
        case = _audio_case("audio-lyrics", "yue2", prompt="[Verse]\nrain\n\n[Bridge]\n", settings={"action": "write", "section": 1}, context={"style": "folk"})

        assert (case.task, case.media, case.is_audio) == ("lyrics", "audio", True)
        assert (case.settings.action, case.settings.section, case.audio_context.style) == ("write", 1, "folk")

    def test_the_shipped_lyrics_cases_cover_improve_a_section_and_write(self):
        cases = [case for case in load_cases() if case.mode == "audio-lyrics"]

        assert {"improve", "section", "write", "rhymes", "simpler", "fit", "language", "names", "empty", "repeat"} <= {tag for case in cases for tag in case.tags}
        assert {case.settings.action for case in cases} == {"improve", "write"}
        assert any(case.settings.section is None for case in cases) and any(case.settings.section is not None for case in cases)

    def test_a_script_case_parses_the_script_settings_and_takes_no_context(self):
        case = _audio_case("audio-script", "qwen3_tts", prompt="Hello there.", settings={"actions": ["fit"], "seconds": 20, "pace": "slow"})

        assert (case.task, case.media, case.is_audio) == ("script", "audio", True)
        assert (case.settings.actions, case.settings.seconds, case.settings.pace) == (("fit",), 20, "slow")

    def test_the_shipped_script_cases_cover_delivery_and_fit(self):
        cases = [case for case in load_cases() if case.mode == "audio-script"]

        assert {"delivery", "fit", "marks", "names", "quotes", "pace", "lengthen"} <= {tag for case in cases for tag in case.tags}
        assert {action for case in cases for action in case.settings.actions} == {"delivery", "fit"}
        assert any(case.settings.pace != "normal" for case in cases) and {case.family for case in cases} == {"qwen3_tts"}
        assert any("fit" in case.settings.actions and 1 < reading_characters(case.settings.seconds, case.settings.pace) / len(strip_marks(case.prompt)) for case in cases)  # a Fit that lengthens
        assert any("fit" in case.settings.actions and reading_characters(case.settings.seconds, case.settings.pace) / len(strip_marks(case.prompt)) < 0.8 for case in cases)  # and one that shortens

    def test_rejects_duplicate_ids(self, tmp_path):
        path = tmp_path / "cases.yaml"
        path.write_text("cases:\n  - {id: a, prompt: x}\n  - {id: a, prompt: y}\n", encoding="utf-8")
        with pytest.raises(ValueError, match="Duplicate"):
            load_cases(path)

    def test_select_by_tag_and_id(self):
        cases = (_case(id="a", tags=["x"]), _case(id="b", tags=["y"]))
        assert [case.id for case in select_cases(cases, tags={"y"})] == ["b"]
        assert [case.id for case in select_cases(cases, ids={"a"})] == ["a"]
        assert len(select_cases(cases)) == 2

    def test_skip_tags_leaves_out_the_cases_that_carry_any_of_them(self):
        cases = (_case(id="a", tags=["x", "holdout"]), _case(id="b", tags=["x"]), _case(id="c", tags=["y"]))

        assert [case.id for case in select_cases(cases, tags={"x"}, skip_tags={"holdout"})] == ["b"]
        assert [case.id for case in select_cases(cases, skip_tags={"holdout"})] == ["b", "c"]


class TestChecks:
    def test_length_check(self):
        plan = LengthPlan(length="same", target=20, lo=17, hi=23, clamped=False)
        assert length_check(20, plan) == (True, 1.0)
        assert length_check(30, plan) == (False, 1.5)
        assert length_check(5, None) == (None, None)

    def test_quotes_kept(self):
        source = 'a diner with a sign that says "OPEN 24 HOURS"'
        assert quotes_kept(source, 'A diner glows; its sign reads "OPEN  24 HOURS".') is True
        assert quotes_kept(source, 'A diner with a sign reading "Open 24 Hours".') is False
        assert quotes_kept("a fox in snow", "anything") is None

    def test_keep_share_allows_case_and_plurals(self):
        assert keep_share("Two Foxes rest in deep snow.", ("fox", "snow", "owl")) == pytest.approx(2 / 3, abs=0.001)
        assert keep_share("text", ()) is None
        assert keep_share("Two friends at a café table.", ("cafe",)) == 1.0

    def test_keep_matches_stems_alternatives_and_inserted_words(self):
        assert keep_share("A walk along the riverbank.", ("river",)) == 1.0
        assert keep_share("An elderly man reads.", ("old man|elderly man", "read")) == 1.0
        assert keep_share("A green desk lamp glows.", ("green lamp",)) == 1.0
        assert keep_share("A green field and a quiet room with a lamp.", ("green lamp",)) == 0.0

    def test_count_kept_as_word_or_digit(self):
        assert count_kept("Three cats sleep.", "three cats") is True
        assert count_kept("Three fluffy grey cats sleep.", "three cats") is True
        assert count_kept("3 cats sleep.", "three cats") is True
        assert count_kept("Two cats sleep.", "three cats") is False
        assert count_kept("x", None) is None

    def test_forbid_matches_whole_words(self):
        assert forbid_clear("A woman plays chess.", ("man",)) is True
        assert forbid_clear("A man plays chess.", ("man",)) is False
        assert forbid_clear("x", ()) is None

    def test_caption_format(self):
        elements = [{"type": "obj", "desc": f"thing {index}"} for index in range(3)]
        caption = {"high_level_description": "A fox.", "compositional_deconstruction": {"background": "snow", "elements": elements}}
        assert caption_format(json.dumps(caption)) is True
        caption["compositional_deconstruction"]["elements"] = [{"type": "text", "text": "LISBOA", "desc": "big letters"}]
        assert caption_format(json.dumps(caption)) is False
        assert caption_format("not json") is False

    def test_case_score(self):
        checks = {name: None for name in CHECK_NAMES} | {"usable": True, "first_try": False, "keep": 0.5}
        assert case_score(checks) == 0.5
        assert case_score({"usable": False}) == 0.0

    def test_length_plan_per_mode(self):
        assert length_plan(_case(), ceiling=300, length_cfg=None)[1] == "prompt"
        assert length_plan(_case(mode="caption"), ceiling=300, length_cfg=None) == (None, "caption")
        action = _case(mode="video", scene="A cat on a counter.", prompt="it jumps", context={"reference_image": True})
        assert length_plan(action, ceiling=300, length_cfg=None)[1] == "action"
        pair = _case(mode="video", prompt="a cat jumps off a counter")
        assert length_plan(pair, ceiling=300, length_cfg=None)[1] == "pair"


class TestAudioChecks:
    def test_shapes_follow_the_caption_rules(self):
        assert audio_shape_name(caption_rules("yue2")) == "descriptors"
        assert audio_shape_name(caption_rules("stable_audio_3")) == "sentence"
        assert audio_shape_name(caption_rules("unknown")) == "prose"
        assert audio_shape_name(caption_rules(None)) == "prose"

    @pytest.mark.parametrize(
        ("output", "expected"),
        [
            ("Jazz, piano, tenor saxophone, upright bass, warm", True),
            ("Jazz, piano", False),
            ("Jazz, piano, upright bass, warm.", False),
            ("Jazz, piano. Upright bass, warm", False),
            ("A warm jazz trio plays a slow song with piano and bass, mellow and relaxed throughout", False),
            ("Jazz, piano, [sad], warm", False),
            ("Jazz, piano, **bass**", False),
            ("Jazz, piano,\nbass, warm", False),
            ("", False),
        ],
    )
    def test_descriptor_format(self, output, expected):
        assert audio_format(_audio_case("audio-style", "yue2"), output) is expected

    @pytest.mark.parametrize(
        ("output", "expected"),
        [
            ("A slow jazz trio with soft piano and a warm upright bass.", True),
            ("A slow jazz trio with soft piano and a warm upright bass", True),
            ("A slow jazz trio plays. The bass is warm.", False),
            ("A slow jazz trio plays at 2.5 times the speed of a ballad.", True),
            ("A slow jazz trio [with piano].", False),
            ("- A slow jazz trio with piano.", False),
            ("A *slow* jazz trio with piano.", False),
            ("A slow jazz trio.\nWith piano.", False),
        ],
    )
    def test_sentence_format(self, output, expected):
        assert audio_format(_audio_case("audio-style", "stable_audio_3"), output) is expected

    def test_unknown_family_gets_two_sentences(self):
        case = _audio_case("audio-style", "other")
        assert audio_format(case, "A slow song. It is calm.") is True
        assert audio_format(case, "A slow song. It is calm. It ends.") is False

    def test_marks_in_the_source_are_not_brackets_to_ban(self):
        case = _audio_case("audio-sound", "stable_audio_3", prompt="a door [slam] in a hall")
        assert audio_format(case, "A door [slam] in a large hall.") is True
        assert audio_format(case, "A door [bang] in a large hall.") is False

    @pytest.mark.parametrize(
        ("kwargs", "output", "expected"),
        [
            (_SA3_CASE, "A bright pop tune with a female singer.", False),
            (_SA3_CASE, "Soft vocals float over a warm pad.", False),
            (_SA3_CASE, "A warm pad with a gentle pulse.", True),
            (_SA3_CASE, "A warm pad played entirely on strings without vocals or singing.", True),
            (_SA3_CASE, "A warm pad, no vocals, no singer.", True),
            (_SA3_CASE, "A warm pad that carries the melody without any vocals.", True),
            (_SA3_CASE, "A warm pad without vocals but with a female singer.", False),
            (_SA3_CASE, "A warm pad. No vocals. Soft vocals enter later.", False),
            ({"mode": "audio-style", "family": "yue2", "context": {"instrumental": True}}, "Lo-fi, soft guitar, instrumental, no vocals", True),
            (_SA3_CASE, "A warm pad at 120 BPM.", False),
            (_SA3_CASE, "A warm pad. TrackType: music.", False),
            (_SA3_CASE, "A warm pad with a length of 30 seconds.", False),
            (_SA3_CASE, "A mid tempo warm pad.", False),
            ({"mode": "audio-style", "family": "yue2"}, "Pop, female lead vocal, synth, bright", True),
            ({"mode": "audio-style", "family": "yue2"}, "Pop, synth, 120 BPM", False),
            ({"mode": "audio-style", "family": "yue2", "context": {"instrumental": True}}, "Pop, female lead vocal, synth", False),
            ({"mode": "audio-style", "family": "yue2", "context": {"instrumental": True}}, "Pop, synth, bright, no drums", True),
        ],
    )
    def test_banned_words_per_family(self, kwargs, output, expected):
        assert banned_clear(_audio_case(**kwargs), output) is expected

    def test_a_banned_word_from_the_users_own_text_is_allowed(self):
        case = _audio_case("audio-sound", "stable_audio_3", prompt="a choir singer rehearsing, the length of a hall")
        assert banned_clear(case, "A singer rehearses in a hall.") is True

    def test_marks_kept(self):
        assert marks_kept("[Verse 1] la [sad] da", "[sad]   then [Verse 1] la") is True
        assert marks_kept("[Verse 1] la [sad] da", "[Verse 1] la") is False
        assert marks_kept("no marks", "anything") is None

    def test_length_plan_is_the_rules_range(self):
        plan, measures = length_plan(_audio_case("audio-sound", "stable_audio_3"), ceiling=0, length_cfg=None)
        assert (measures, plan.hi) == ("audio", 45)
        plan, _ = length_plan(_audio_case("audio-style", "yue2"), ceiling=0, length_cfg=None)
        assert plan.hi < 45
        assert length_check(46, length_plan(_audio_case("audio-sound", "stable_audio_3"), ceiling=0, length_cfg=None)[0])[0] is False

    def test_every_axis_of_the_contract_is_accepted_by_a_case(self):
        for item in AUDIO_AXES:
            task = "sound" if item.kind == "sound" else "style"
            slug = item.axis.options[-1].slug
            value = [slug] if item.axis.multi else slug
            assert _audio_case(f"audio-{task}", "yue2", settings={item.axis.key: value}).settings


class TestRunner:
    def test_recording_enhancer_records_each_call(self):
        ticks = iter(range(100))
        recorder = RecordingEnhancer(_FakeEnhancer(["one two three"]), clock=lambda: float(next(ticks)))
        text = "".join(recorder.generate([{"role": "user", "content": "x"}], seed=1, max_tokens=10, temperature=0.5))
        assert text.split() == ["one", "two", "three"]
        assert len(recorder.calls) == 1
        assert recorder.calls[0]["words"] == 3
        assert recorder.calls[0]["first_text_seconds"] is not None

    def test_recording_enhancer_leaves_a_default_call_alone(self):
        recorder = RecordingEnhancer(_FakeEnhancer(["one two"]))  # the fake's generate() takes no extra parameters, so none may be passed
        list(recorder.generate([], seed=1, max_tokens=100, temperature=0.5))
        assert [call["raw"] for call in recorder.calls] == ["one two "]

    def test_run_case_image_scores_output(self):
        recorder = RecordingEnhancer(_FakeEnhancer(["A red fox curls up in deep fresh snow under soft morning light, framed low and wide."]))
        record = run_case(recorder, _case(keep=["fox", "snow"]), 12345678, config=_CONFIG, options=_OPTIONS)
        assert record["error"] is None
        assert record["checks"]["usable"] is True
        assert record["checks"]["first_try"] is True
        assert record["checks"]["keep"] == 1.0
        assert record["system_prompt"]
        assert record["plan"]["measures"] == "prompt"

    def test_run_case_records_retry_and_failure(self):
        recorder = RecordingEnhancer(_FakeEnhancer(["a fox in snow"]))
        record = run_case(recorder, _case(), 12345678, config=_CONFIG, options=_OPTIONS)
        assert record["error"]
        assert record["checks"]["usable"] is False
        assert len(record["attempts"]) == 2

    def test_run_case_video_pair(self):
        reply = "SCENE: A busy kitchen with steel counters, warm light.\nACTION: The chef flips a pancake high and laughs as it lands."
        case = _case(mode="video", prompt="a chef flips a pancake and laughs", context={"audio": True, "frames": 97, "fps": 24}, keep=["chef", "kitchen"])
        record = run_case(RecordingEnhancer(_FakeEnhancer([reply])), case, 12345678, config=_CONFIG, options=_OPTIONS)
        assert record["scene"].startswith("A busy kitchen")
        assert record["checks"]["format"] is True
        assert record["checks"]["keep"] == 1.0

    def test_run_case_audio_sound_scores_shape_and_banned_words(self):
        reply = "A heavy wooden door slams shut in a large stone hall and the echo fades slowly."
        case = _audio_case("audio-sound", "stable_audio_3", prompt="a heavy wooden door slamming shut", context={"sound_type": "effect", "seconds": 5}, keep=["wooden door", "slam"])
        record = run_case(RecordingEnhancer(_FakeEnhancer([reply])), case, 12345678, config=_CONFIG, options=_OPTIONS)
        assert record["error"] is None
        checks = record["checks"]
        assert (checks["format"], checks["length_in_range"], checks["banned"], checks["keep"]) == (True, True, True, 1.0)
        assert checks["marks_kept"] is None
        assert record["plan"]["measures"] == "audio"
        assert "sound effect" in record["system_prompt"]

    def test_run_case_audio_style_flags_a_sentence_and_vocals(self):
        reply = "A warm jazz band plays a slow song with a female vocalist and soft piano."
        case = _audio_case("audio-style", "yue2", prompt="slow jazz", context={"instrumental": True})
        checks = run_case(RecordingEnhancer(_FakeEnhancer([reply])), case, 12345678, config=_CONFIG, options=_OPTIONS)["checks"]
        assert checks["format"] is False
        assert checks["banned"] is False

    def test_run_case_audio_keeps_quoted_names(self):
        case = _audio_case("audio-sound", "stable_audio_3", prompt='the bell of the "Santa Maria" ringing', keep=["bell"])
        kept = run_case(RecordingEnhancer(_FakeEnhancer(['The bell of the "Santa Maria" rings out over a calm harbour.'])), case, 12345678, config=_CONFIG, options=_OPTIONS)
        assert kept["checks"]["quotes_kept"] is True
        lost = run_case(RecordingEnhancer(_FakeEnhancer(["The bell of a ship rings out over a calm harbour."])), case, 12345678, config=_CONFIG, options=_OPTIONS)
        assert lost["checks"]["quotes_kept"] is False

    def test_run_bench_writes_results_and_meta(self, tmp_path):
        fake = _FakeEnhancer(["A red fox curls up in deep fresh snow under soft morning light."])
        out = tmp_path / "base"
        path = run_bench(
            (_case(),), factory=lambda repo, revision: fake, repo="fake/model", revision=None, model_choice="fast", config=_CONFIG, options=_OPTIONS, seeds=2, out_dir=out, echo=lambda _line: None
        )
        lines = path.read_text(encoding="utf-8").splitlines()
        assert len(lines) == 2
        assert {json.loads(line)["seed"] for line in lines} == set(case_seeds("c1", 2))
        assert json.loads((out / META_FILE).read_text(encoding="utf-8"))["repo"] == "fake/model"
        assert fake.closed
        with pytest.raises(FileExistsError):
            run_bench((_case(),), factory=lambda repo, revision: fake, repo="r", revision=None, model_choice="fast", config=_CONFIG, options=_OPTIONS, seeds=1, out_dir=out, echo=lambda _line: None)


def _write_run(run_dir: Path, reply: str) -> None:
    run_bench(
        (_case(keep=["fox"]),),
        factory=lambda repo, revision: _FakeEnhancer([reply]),
        repo="fake/model",
        revision=None,
        model_choice="fast",
        config=_CONFIG,
        options=_OPTIONS,
        seeds=1,
        out_dir=run_dir,
        echo=lambda _line: None,
    )


class TestRescore:
    def test_rescore_uses_current_expectations(self, tmp_path):
        _write_run(tmp_path / "run", "A red fox curls up in deep fresh snow.")
        assert load_run(tmp_path / "run").records[0]["checks"]["keep"] == 1.0
        count = rescore_run(tmp_path / "run", (_case(keep=["owl"]),), config=_CONFIG, options=_OPTIONS)
        assert count == 1
        record = load_run(tmp_path / "run").records[0]
        assert record["checks"]["keep"] == 0.0
        assert record["output"] == "A red fox curls up in deep fresh snow."

    def test_rescore_recomputes_audio_shape(self, tmp_path):
        case = _audio_case("audio-style", "yue2", prompt="slow jazz")
        run_bench(
            (case,),
            factory=lambda repo, revision: _FakeEnhancer(["Jazz, piano, upright bass, warm"]),
            repo="fake/model",
            revision=None,
            model_choice="fast",
            config=_CONFIG,
            options=_OPTIONS,
            seeds=1,
            out_dir=tmp_path / "run",
            echo=lambda _line: None,
        )
        assert load_run(tmp_path / "run").records[0]["checks"]["format"] is True
        assert rescore_run(tmp_path / "run", (_audio_case("audio-style", "stable_audio_3", prompt="slow jazz"),), config=_CONFIG, options=_OPTIONS) == 1
        record = load_run(tmp_path / "run").records[0]
        assert record["checks"]["format"] is True  # one clause, no sentence break: still one sentence
        assert record["plan"]["measures"] == "audio"

    def test_rescore_keeps_results_of_removed_cases(self, tmp_path):
        _write_run(tmp_path / "run", "A red fox curls up in deep fresh snow.")
        assert rescore_run(tmp_path / "run", (), config=_CONFIG, options=_OPTIONS) == 0
        assert len(load_run(tmp_path / "run").records) == 1


class TestCompare:
    def test_compare_reports_checks_and_changed_cases(self, tmp_path):
        _write_run(tmp_path / "base", "A red fox curls up in deep fresh snow.")
        _write_run(tmp_path / "new", "A quiet white field under falling snow at dawn.")
        base, new = load_run(tmp_path / "base"), load_run(tmp_path / "new")
        assert check_rates(base.records)["keep"] == (1.0, 1)
        assert check_rates(new.records)["keep"] == (0.0, 1)
        assert "c1" in compare_runs(base, new)

    def test_cli_compare_writes_report(self, tmp_path):
        _write_run(tmp_path / "base", "A red fox curls up in deep fresh snow.")
        _write_run(tmp_path / "new", "A red fox sleeps in deep fresh snow.")
        assert bench_cli.main(["compare", "base", "new", "--runs-dir", str(tmp_path)]) == 0
        assert (tmp_path / "compare-base-new.md").exists()

    def test_load_run_requires_results(self, tmp_path):
        with pytest.raises(FileNotFoundError, match=RESULTS_FILE):
            load_run(tmp_path)


class TestSheet:
    def _run(self, tmp_path, label: str, reply: str) -> Run:
        _write_run(tmp_path / label, reply)
        return load_run(tmp_path / label)

    def test_rows_hold_the_input_and_each_runs_first_rewrite(self, tmp_path):
        base, new = self._run(tmp_path, "base", "A red fox in snow."), self._run(tmp_path, "new", "A red fox curls up in deep snow.")
        rows = sheet_rows((base, new), ("c1", "missing"))
        assert [row.case for row in rows] == ["c1"]
        assert [(cell.column, cell.prompt) for cell in rows[0].cells] == [("Your prompt", "a fox in snow"), ("base", "A red fox in snow."), ("new", "A red fox curls up in deep snow.")]
        assert len({cell.name for cell in rows[0].cells}) == 3

    def test_prompts_file_has_one_set_per_cell(self, tmp_path):
        rows = sheet_rows((self._run(tmp_path, "base", "A red fox in snow."),), ("c1",))
        data = yaml.safe_load(prompts_file_text(rows))
        assert data == {cell.name: [{"prompt": cell.prompt}] for cell in rows[0].cells}

    def test_find_image_by_set_name(self, tmp_path):
        (tmp_path / "s002_2026-10-19_12-00-00.png").write_bytes(b"")
        assert find_image(tmp_path, "s002").name.startswith("s002_")
        assert find_image(tmp_path, "s001") is None

    def test_render_command_fixes_model_seed_and_turns_enhancement_off(self, tmp_path):
        command = render_command(tmp_path / "p.yaml", tmp_path, model="zit", seed=73914826, ratio="2:3", size="s")
        assert command[command.index("-m") + 1] == "zit" and command[command.index("--seed") + 1] == "73914826"
        assert "--no-enhance" in command and "-q" not in command

    def test_render_command_passes_the_quantize_level(self, tmp_path):
        command = render_command(tmp_path / "p.yaml", tmp_path, model="krea2", seed=1, ratio="2:3", size="s", quantize=8)
        assert command[command.index("-q") + 1] == "8"


_SONG = "[Verse]\nThe porch light flickers\nI keep your coat\n\n[Chorus]\nCome back home\n\n[Bridge]\n\n[Chorus]\nCome back home\n"


def _lyrics_case(**overrides):
    return _audio_case("audio-lyrics", "yue2", prompt=_SONG, **overrides)


class TestLyricsChecks:
    def test_the_tags_must_stay_in_order_each_on_its_own_line(self):
        case = _lyrics_case()

        assert tags_kept(case, _SONG.replace("flickers", "glows")) is True
        assert tags_kept(case, _SONG.replace("[Bridge]\n\n", "")) is False
        assert tags_kept(case, _SONG.replace("[Verse]\n", "[Verse] ")) is False
        assert tags_kept(case, _SONG.replace("[Bridge]", "[Refrain]")) is False
        assert tags_kept(case, "[Chorus]\nCome back home\n\n[Verse]\nx\n\n[Bridge]\n\n[Chorus]\nx") is False

    def test_a_whole_song_improvement_keeps_empty_sections_empty_and_repeats_repeated(self):
        case = _lyrics_case()
        assert scope_kept(case, _SONG.replace("Come back home", "Come home")) is True  # both choruses changed alike
        assert scope_kept(case, _SONG.replace("[Bridge]\n", "[Bridge]\nan invented bridge\n")) is False
        assert scope_kept(case, _SONG.replace("[Verse]\nThe porch light flickers\nI keep your coat\n", "[Verse]\n")) is False
        assert scope_kept(case, _SONG.replace("[Chorus]\nCome back home\n\n[Bridge]", "[Chorus]\nCome home\n\n[Bridge]")) is False  # one chorus no longer a repeat
        assert scope_kept(case, _SONG.replace("[Bridge]\n\n", "")) is False

    def test_a_section_improvement_changes_only_its_section(self):
        case = _lyrics_case(settings={"section": 0, "improve": ["tighten"]})

        assert scope_kept(case, _SONG.replace("I keep your coat", "Your coat")) is True
        assert scope_kept(case, _SONG.replace("I keep your coat", "Your coat").replace("Come back home", "Come home")) is False
        assert scope_kept(case, _SONG.replace("[Verse]\nThe porch light flickers\nI keep your coat\n", "[Verse]\n")) is False

    def test_a_write_fills_the_empty_section_and_no_other(self):
        case = _lyrics_case(settings={"action": "write", "section": 2})

        assert scope_kept(case, _SONG.replace("[Bridge]\n", "[Bridge]\nthe night is long\n")) is True
        assert scope_kept(case, _SONG) is False
        assert scope_kept(case, _SONG.replace("[Bridge]\n", "[Bridge]\nthe night is long\n").replace("flickers", "glows")) is False

    @pytest.mark.parametrize(
        ("output", "expected"), [("[Verse]\nplain words", True), ("", False), ("**[Verse]**\nwords", False), ("[Verse]\n- a list\n- of lines", False), ("```\n[Verse]\nx\n```", False)]
    )
    def test_lyrics_are_plain_text(self, output, expected):
        assert lyrics_format(output) is expected

    def test_the_new_checks_are_reported_and_only_for_lyrics(self):
        assert {"tags_kept", "scope_kept"} <= set(CHECK_NAMES)
        sound = run_case(
            RecordingEnhancer(_FakeEnhancer(["A heavy door slams shut in a large hall."])),
            _audio_case("audio-sound", "stable_audio_3", prompt="a heavy door slamming"),
            12345678,
            config=_CONFIG,
            options=_OPTIONS,
        )

        assert sound["checks"]["tags_kept"] is None and sound["checks"]["scope_kept"] is None


class TestLyricsRun:
    def test_a_run_scores_the_structure_of_the_lyrics(self):
        reply = "[Verse]\nPorch light flickers\nI keep your coat\n\n[Chorus]\nCome home\n\n[Bridge]\n\n[Chorus]\nCome home\n"
        case = _lyrics_case(settings={"improve": ["tighten"]}, context={"style": "folk"}, keep=["coat", "porch"])

        record = run_case(RecordingEnhancer(_FakeEnhancer([reply])), case, 12345678, config=_CONFIG, options=_OPTIONS)

        assert record["error"] is None and record["output"] == reply
        checks = record["checks"]
        assert (checks["usable"], checks["first_try"], checks["format"], checks["tags_kept"], checks["scope_kept"], checks["marks_kept"]) == (True, True, True, True, True, True)
        assert checks["banned"] is None and checks["length_in_range"] is None and checks["keep"] == 1.0 and record["plan"] is None
        assert "Tighten" in record["system_prompt"] and "folk" in record["system_prompt"] and record["user_message"].startswith("Lyrics:")

    def test_a_write_run_fills_only_the_target(self):
        case = _lyrics_case(settings={"action": "write", "section": 2})
        reply = "the night is long and I am still here"

        record = run_case(RecordingEnhancer(_FakeEnhancer([reply])), case, 12345678, config=_CONFIG, options=_OPTIONS)

        assert record["output"] == _SONG.replace("[Bridge]\n", "[Bridge]\nthe night is long and I am still here\n")
        assert (record["checks"]["tags_kept"], record["checks"]["scope_kept"]) == (True, True)

    def test_changed_sections_are_a_failed_run_after_the_retry(self):
        record = run_case(RecordingEnhancer(_FakeEnhancer(["[Verse]\nonly this"])), _lyrics_case(), 12345678, config=_CONFIG, options=_OPTIONS)

        assert record["error"] == SECTIONS_CHANGED_MESSAGE and record["checks"]["usable"] is False and len(record["attempts"]) == 2

    def test_a_changed_quote_is_scored_on_double_quotes_only(self):
        case = _audio_case("audio-lyrics", "yue2", prompt="[Verse]\nI'm goin' down, 'cause you're gone\nShe said \"hold on, Marie\" twice")

        kept = run_case(RecordingEnhancer(_FakeEnhancer(['[Verse]\nI\'m going down, you are gone\nShe said "hold on, Marie" two times'])), case, 12345678, config=_CONFIG, options=_OPTIONS)
        lost = run_case(RecordingEnhancer(_FakeEnhancer(["[Verse]\nI'm going down, you are gone\nShe said wait, Marie, two times"])), case, 12345678, config=_CONFIG, options=_OPTIONS)

        assert kept["checks"]["quotes_kept"] is True and lost["checks"]["quotes_kept"] is False and lost["warnings"]

    def test_rescoring_a_stored_lyrics_run_recomputes_the_structure_checks(self, tmp_path):
        reply = "[Verse]\nPorch light flickers\nI keep your coat\n\n[Chorus]\nCome home\n\n[Bridge]\n\n[Chorus]\nCome home\n"
        case = _lyrics_case()
        record = run_case(RecordingEnhancer(_FakeEnhancer([reply])), case, 12345678, config=_CONFIG, options=_OPTIONS)
        run_dir = tmp_path / "run"
        run_dir.mkdir()
        (run_dir / RESULTS_FILE).write_text(json.dumps(record) + "\n", encoding="utf-8")

        assert rescore_run(run_dir, (_lyrics_case(settings={"action": "write", "section": 2}),), config=_CONFIG, options=_OPTIONS) == 1

        rescored = json.loads((run_dir / RESULTS_FILE).read_text(encoding="utf-8"))
        assert rescored["checks"]["scope_kept"] is False and rescored["checks"]["tags_kept"] is True


_SCRIPT = "I never told anyone. Not even you. The door was open."
_MARKED = "[whisper] I never told anyone. …\nNot even you. [as set] The door was open."


def _script_case(**overrides):
    return _audio_case("audio-script", "qwen3_tts", **{"prompt": _SCRIPT, "settings": {"actions": ["delivery"]}, **overrides})


class TestScriptChecks:
    def test_the_words_of_a_script_are_what_is_left_without_marks_and_pauses(self):
        assert script_words(_MARKED) == script_words(_SCRIPT) == _SCRIPT
        assert script_words("[Sad] Hi… [sadd] there") == "Hi [sadd] there"

    def test_add_delivery_must_leave_every_word_as_it_was(self):
        case = _script_case()

        assert words_kept(case, _MARKED) is True
        assert words_kept(case, "[sad] I never told anybody. Not even you. The door was open.") is False
        assert words_kept(case, "I never told anyone, not even you. The door was open.") is False
        assert words_kept(case, "I never told anyone. Not even you.") is False

    def test_a_fit_has_no_words_check(self):
        assert words_kept(_script_case(settings={"actions": ["fit"], "seconds": 5}), "Anything.") is None

    def test_a_bracketed_word_that_is_not_a_mark_is_not_known(self):
        assert marks_known(_MARKED) is True
        assert marks_known("[sad] Hello [sighs] there") is False
        assert marks_known("Press [1] now") is True

    def test_a_fit_is_scored_by_the_share_of_its_time_it_reads_for(self):
        case = _script_case(settings={"actions": ["fit"], "seconds": 20})

        assert fit_ratio(case, "x" * 280) == 1.0
        assert fit_ratio(case, "[sad] " + "x" * 252 + " [as set]") == round((252 + 2) / 280, 3)  # the marks are not counted, the spaces around them are
        assert fit_ratio(case, "x" * 322) == 1.15 and fit_ratio(case, "x" * 140) == 0.5
        assert fit_ratio(_script_case(), "x") is None

    def test_a_fit_counts_at_the_pace(self):
        case = _script_case(settings={"actions": ["fit"], "seconds": 20, "pace": "slow"})

        assert fit_ratio(case, "x" * round(20 * 14 * 0.81)) == 1.0

    @pytest.mark.parametrize(("output", "expected"), [("[sad] plain words…", True), ("", False), ("**bold**", False), ("- a list\n- of lines", False)])
    def test_a_script_is_plain_text(self, output, expected):
        assert script_format(output) is expected


class TestScriptRun:
    def test_add_delivery_is_scored_on_its_words_and_marks(self):
        record = run_case(RecordingEnhancer(_FakeEnhancer([_MARKED])), _script_case(keep=["door"]), 12345678, config=_CONFIG, options=_OPTIONS)

        assert record["error"] is None and record["output"] == _MARKED
        checks = record["checks"]
        assert (checks["usable"], checks["first_try"], checks["format"], checks["words_kept"], checks["marks_known"], checks["marks_kept"]) == (True, True, True, True, True, None)
        assert checks["fit_in_range"] is None and checks["length_ratio"] is None and checks["banned"] is None and checks["length_in_range"] is None and checks["keep"] == 1.0
        assert record["plan"] is None and "Never change the words" in record["system_prompt"] and record["user_message"].startswith("Script:")

    def test_a_mark_the_script_had_survives_an_add_delivery_whatever_the_model_writes(self):
        case = _audio_case("audio-script", "qwen3_tts", prompt="[sad] I never told anyone.", settings={"actions": ["delivery"]})

        kept = run_case(RecordingEnhancer(_FakeEnhancer(["[sad] I never told anyone. …"])), case, 12345678, config=_CONFIG, options=_OPTIONS)
        swapped = run_case(RecordingEnhancer(_FakeEnhancer(["[whisper] I never told anyone. …"])), case, 12345678, config=_CONFIG, options=_OPTIONS)

        assert kept["checks"]["marks_kept"] is True and swapped["checks"]["marks_kept"] is True
        assert swapped["output"] == "[sad] I never told anyone. …"

    def test_a_fit_is_scored_on_how_close_it_lands_and_not_on_its_words(self):
        case = _script_case(prompt="The harbour was quiet that morning. " * 20, settings={"actions": ["fit"], "seconds": 20})

        near = run_case(RecordingEnhancer(_FakeEnhancer(["y" * 300])), case, 12345678, config=_CONFIG, options=_OPTIONS)
        far = run_case(RecordingEnhancer(_FakeEnhancer(["y" * 400, "y" * 400])), case, 12345678, config=_CONFIG, options=_OPTIONS)

        assert (near["checks"]["fit_in_range"], near["checks"]["length_ratio"], near["checks"]["words_kept"]) == (True, 1.071, None)
        assert (far["checks"]["fit_in_range"], far["checks"]["length_ratio"]) == (False, 1.429) and far["warnings"]

    def test_an_answer_that_adds_nothing_is_a_failed_run_after_the_retry(self):
        record = run_case(RecordingEnhancer(_FakeEnhancer([_SCRIPT, _SCRIPT])), _script_case(), 12345678, config=_CONFIG, options=_OPTIONS)

        assert record["error"] == NOTHING_TO_ADD_MESSAGE and record["checks"]["usable"] is False and len(record["attempts"]) == 2

    def test_words_the_model_changed_come_back_as_the_scripts_own(self):
        record = run_case(RecordingEnhancer(_FakeEnhancer(["[sad] Nobody was told."])), _script_case(), 12345678, config=_CONFIG, options=_OPTIONS)

        assert record["checks"]["words_kept"] is True and record["output"] == f"[sad] {_SCRIPT}"

    def test_the_new_checks_are_reported_and_only_for_scripts(self):
        assert {"words_kept", "marks_known", "fit_in_range"} <= set(CHECK_NAMES)
        sound = run_case(
            RecordingEnhancer(_FakeEnhancer(["A heavy door slams shut in a large hall."])),
            _audio_case("audio-sound", "stable_audio_3", prompt="a heavy door slamming"),
            12345678,
            config=_CONFIG,
            options=_OPTIONS,
        )

        assert (sound["checks"]["words_kept"], sound["checks"]["marks_known"], sound["checks"]["fit_in_range"]) == (None, None, None)

    def test_a_changed_quote_in_a_script_is_scored(self):
        case = _audio_case("audio-script", "qwen3_tts", prompt='She said "Meet me at Pier 9." Then she left.', settings={"actions": ["delivery"]})

        kept = run_case(RecordingEnhancer(_FakeEnhancer(['She said "Meet me at Pier 9." … Then she left.'])), case, 12345678, config=_CONFIG, options=_OPTIONS)

        assert kept["checks"]["quotes_kept"] is True


_FILL_ANSWER = "STYLE: folk, acoustic guitar, wistful vocal\nTEMPO: 84\nKEY: A minor\nLYRICS:\n[Verse]\nI pack the boat at dawn\n\n[Chorus]\nGoodbye to the coast"


def _fill_case(**overrides):
    return _audio_case("audio-fill", "yue2", **{"prompt": "a sad folk song about leaving the coast", "settings": {"fields": ["style", "tempo", "key", "lyrics"]}, **overrides})


class TestFillCases:
    def test_a_fill_case_parses_the_fields_the_kind_and_what_is_already_set(self):
        case = _fill_case(settings={"fields": ["tempo", "lyrics"]}, context={"style": "folk", "tempo": 90})

        assert (case.task, case.media, case.is_audio) == ("fill", "audio", True)
        assert (case.settings.kind, case.settings.fields, case.audio_context.style) == ("music", ("tempo", "lyrics"), "folk")
        assert _audio_case("audio-fill", "qwen3_tts", prompt="a secret", settings={"fields": ["vibe", "text"]}).settings.kind == "speech"

    @pytest.mark.parametrize(
        "entry",
        [
            {"prompt": "a song", "settings": {}},
            {"prompt": "a song", "settings": {"fields": ["mood"]}},
            {"prompt": "  ", "settings": {"fields": ["style"]}},
            {"prompt": "a song", "settings": {"fields": ["style", "text"]}},
            {"prompt": "a song", "settings": {"fields": ["style"]}, "context": {"describe": "x"}},
        ],
    )
    def test_a_malformed_fill_case_fails_to_load(self, entry):
        with pytest.raises(ValueError, match="a1"):
            _audio_case("audio-fill", "yue2", **entry)

    def test_the_shipped_fill_cases_cover_both_kinds_all_three_families_and_the_partial_fills(self):
        cases = [case for case in load_cases() if case.mode == "audio-fill"]

        assert {case.settings.kind for case in cases} == {"music", "speech"} and {case.family for case in cases} == {"yue2", "stable_audio_3", "qwen3_tts"}
        assert {"names", "quotes", "instrumental", "partial"} <= {tag for case in cases for tag in case.tags}
        assert all(case.audio_context.style or case.audio_context.lyrics or case.audio_context.text for case in cases if "partial" in case.tags and case.id != "qwen3-fill-keeps-vibe-text-empty")


class TestFillChecks:
    def test_the_checks_are_reported_and_only_for_fills(self):
        assert {"fields_filled", "only_empty", "values_valid", "fill_tags"} <= set(CHECK_NAMES)
        sound = run_case(RecordingEnhancer(_FakeEnhancer(["A heavy door slams shut."])), _audio_case("audio-sound", "stable_audio_3", prompt="a door"), 12345678, config=_CONFIG, options=_OPTIONS)

        assert (sound["checks"]["fields_filled"], sound["checks"]["only_empty"], sound["checks"]["values_valid"], sound["checks"]["fill_tags"]) == (None, None, None, None)

    def test_every_asked_field_filled_scores_one(self):
        record = run_case(RecordingEnhancer(_FakeEnhancer([_FILL_ANSWER])), _fill_case(keep=["coast"]), 12345678, config=_CONFIG, options=_OPTIONS)

        assert record["error"] is None and record["plan"] is None
        checks = record["checks"]
        assert (checks["usable"], checks["first_try"], checks["format"], checks["fields_filled"], checks["only_empty"], checks["values_valid"], checks["fill_tags"]) == (
            True,
            True,
            True,
            1.0,
            True,
            1.0,
            True,
        )
        assert (checks["banned"], checks["keep"], checks["length_in_range"], checks["marks_kept"]) == (True, 1.0, None, None)

    def test_a_field_left_empty_after_the_retry_lowers_the_share(self):
        answer = "STYLE: folk\nTEMPO: fast\nKEY: A minor"
        case = _fill_case(settings={"fields": ["style", "tempo", "key"]})

        record = run_case(RecordingEnhancer(_FakeEnhancer([answer, answer])), case, 12345678, config=_CONFIG, options=_OPTIONS)

        assert record["checks"]["fields_filled"] == pytest.approx(0.667, abs=0.001) and record["checks"]["first_try"] is False
        assert record["checks"]["values_valid"] == 0.5 and record["warnings"]

    def test_only_the_first_answer_decides_what_was_valid(self):
        case = _fill_case(settings={"fields": ["tempo", "key"]})

        record = run_case(RecordingEnhancer(_FakeEnhancer(["TEMPO: 900\nKEY: H", "TEMPO: 90\nKEY: A minor"])), case, 12345678, config=_CONFIG, options=_OPTIONS)

        assert record["checks"]["fields_filled"] == 1.0 and record["checks"]["values_valid"] == 0.0 and record["checks"]["first_try"] is False

    def test_a_field_the_user_already_set_must_not_be_written_again(self):
        case = _fill_case(settings={"fields": ["tempo", "key"]}, context={"style": "folk"})

        assert only_empty(case, "TEMPO: 90\nKEY: Am") is True
        assert only_empty(case, "STYLE: folk\nTEMPO: 90\nKEY: Am") is False

    def test_an_instrumental_is_filled_by_lyrics_none_and_words_are_not_filling_it(self):
        case = _fill_case(tags=["audio", "instrumental"], settings={"fields": ["style", "lyrics"]})

        assert fields_filled(case, "STYLE: piano\nLYRICS: none") == 1.0
        assert fields_filled(case, "STYLE: piano\nLYRICS:\n[Verse]\nla la") == 0.5
        assert fill_tags(case, "LYRICS: none") is None

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("LYRICS:\n[Verse]\nrain\n\n[Chorus]\nhome", True),
            ("LYRICS:\n[Verse] rain on my window\n[Chorus]\nhome", False),
            ("LYRICS:\nrain\n[Verse]\nhome", False),
            ("LYRICS:\njust words", False),
            ("STYLE: folk", False),
        ],
    )
    def test_lyrics_tags_are_alone_on_their_line_and_first(self, raw, expected):
        assert fill_tags(_fill_case(), raw) is expected

    def test_values_valid_is_not_measured_when_none_is_asked(self):
        assert values_valid(_fill_case(settings={"fields": ["style", "lyrics"]}), "STYLE: folk") is None
        assert values_valid(_audio_case("audio-fill", "qwen3_tts", prompt="a secret", settings={"fields": ["vibe", "text"]}), "VIBE: storyteller\nTEXT: hi") == 1.0

    def test_a_style_for_a_model_that_cannot_sing_is_banned_from_naming_a_voice_or_a_tempo(self):
        case = _audio_case("audio-fill", "stable_audio_3", prompt="calm piano", settings={"fields": ["style", "tempo", "key"]})

        good = run_case(RecordingEnhancer(_FakeEnhancer(["STYLE: Calm solo piano with soft pads.\nTEMPO: 70\nKEY: C"])), case, 12345678, config=_CONFIG, options=_OPTIONS)
        bad = run_case(RecordingEnhancer(_FakeEnhancer(["STYLE: Calm piano at 70 BPM with a warm vocal.\nTEMPO: 70\nKEY: C"])), case, 12345678, config=_CONFIG, options=_OPTIONS)

        assert good["checks"]["banned"] is True and bad["checks"]["banned"] is False

    def test_a_quoted_name_in_the_idea_is_scored_in_the_fields(self):
        case = _fill_case(prompt='a rock anthem whose chorus is "We Never Sleep"', keep=["We Never Sleep"])
        answer = "STYLE: rock\nTEMPO: 130\nKEY: E minor\nLYRICS:\n[Chorus]\nWe Never Sleep"

        kept = run_case(RecordingEnhancer(_FakeEnhancer([answer])), case, 12345678, config=_CONFIG, options=_OPTIONS)

        assert kept["checks"]["quotes_kept"] is True and kept["checks"]["keep"] == 1.0

    def test_rescoring_a_stored_fill_run_recomputes_the_fill_checks(self, tmp_path):
        case = _fill_case()
        record = run_case(RecordingEnhancer(_FakeEnhancer([_FILL_ANSWER])), case, 12345678, config=_CONFIG, options=_OPTIONS)
        run_dir = tmp_path / "r"
        run_dir.mkdir()
        (run_dir / RESULTS_FILE).write_text(json.dumps({**record, "checks": {}}) + "\n", encoding="utf-8")

        assert rescore_run(run_dir, (case,), config=_CONFIG, options=_OPTIONS) == 1
        rescored = json.loads((run_dir / RESULTS_FILE).read_text(encoding="utf-8"))
        assert rescored["checks"] == record["checks"]


# ── Idea cases ─────────────────────────────────────────────────────────────────

_IDEA_TAKES = [
    "A red fox curls up in deep fresh snow under soft morning light.",
    "Snowflakes settle on a sleeping fox beside a frozen pine at dusk.",
    "A lean fox trots across a white field while pale sun breaks the clouds.",
    "Frost covers the fox's whiskers as it dozes in a drift near a barn.",
]
_PAIR_TAKES = [
    "SCENE: A busy kitchen with steel counters.\nACTION: The chef flips a pancake high and laughs as it lands.",
    "SCENE: A cramped diner kitchen at night.\nACTION: The chef tosses a pancake and bows when it lands.",
    "SCENE: A sunny bakery with flour on every shelf.\nACTION: The chef spins a pancake on one finger and grins.",
]


def _idea_case(**overrides):
    entry = {"id": "i1", "tags": ["idea"], "mode": "idea-image", "prompt": "a fox in snow", "settings": {}, "context": {"ratio": "3:2"}, "takes": 3}
    entry.update(overrides)
    return parse_case(entry)


def _idea_enhancer(replies: list[str]) -> RecordingEnhancer:
    return RecordingEnhancer(_FakeEnhancer(replies))


def _system_messages(enhancer: RecordingEnhancer) -> list[str]:
    return [call["messages"][0]["content"] for call in enhancer.calls]


class TestIdeaCases:
    def test_shipped_idea_cases_are_a_small_tagged_set(self):
        cases = [case for case in load_cases() if case.is_idea]

        assert 8 <= len(cases) <= 16
        assert all("idea" in case.tags for case in cases)
        assert {"txt2img", "img2img", "txt2vid", "img2vid", "quotes", "palette", "long-run"} <= {tag for case in cases for tag in case.tags}
        assert {case.mode for case in cases} == {"idea-image", "idea-video"}
        assert max(case.takes for case in cases) == 8 and min(case.takes for case in cases) == 4

    def test_shipped_idea_cases_cover_both_palettes_and_both_start_images(self):
        cases = {case.id: case for case in load_cases() if case.is_idea}

        assert {case.settings.palette for case in cases.values()} >= {"sunset", "custom"}
        assert any(case.settings.colors and case.keep for case in cases.values())
        assert cases["idea-img2img"].context["reference_image"] and cases["idea-img2vid"].context["reference_image"]
        assert cases["idea-img2vid"].media == "video" and not cases["idea-txt2vid"].context.get("reference_image")

    def test_an_idea_case_defaults_to_four_takes_and_runs_in_its_media(self):
        image = parse_case({"id": "i", "mode": "idea-image", "prompt": "a fox"})
        video = parse_case({"id": "v", "mode": "idea-video", "prompt": "a fox runs"})

        assert image.takes == 4 and image.is_idea and image.media == "image"
        assert video.is_idea and video.media == "video"
        assert not _case().is_idea

    @pytest.mark.parametrize(
        "entry",
        [
            {"id": "x", "prompt": "a fox", "takes": 3},
            {"id": "x", "mode": "idea-image", "prompt": "a fox", "takes": 0},
            {"id": "x", "mode": "idea-image", "prompt": "a fox", "takes": True},
            {"id": "x", "mode": "idea-image", "prompt": "a fox", "takes": "3"},
            {"id": "x", "mode": "idea-image", "prompt": ""},
            {"id": "x", "mode": "idea-image", "prompt": "a fox", "scene": "snow"},
            {"id": "x", "mode": "idea-image", "prompt": "a fox", "settings": {"parts": "both"}},
            {"id": "x", "mode": "idea-video", "prompt": "a fox", "context": {"extends": True, "previous": "a fox runs"}},
            {"id": "x", "mode": "idea-image", "prompt": "a fox", "settings": {"sound": ["ambient"]}},
        ],
    )
    def test_rejects_a_malformed_idea_case(self, entry):
        with pytest.raises(ValueError, match="x"):
            parse_case(entry)


_CHAIN_REPLY = (
    "SCENE: A busker in a worn green coat on a cobbled square at dusk, her voice warm and low, passers-by with shopping bags nearby.\n"
    "CAMERA: A slow push-in on a steady tripod, the camera drifting closer to her guitar.\n"
    "PART 1: She strums the first chords and a few people stop to listen beside the fountain.\n"
    "PART 2: The crowd grows around her and she sings the chorus while a child starts to clap.\n"
    'PART 3: She says "Thank you all" and bows as everyone claps and coins drop into the case.'
)
_CHAIN_KEEP = {"keep": ["busker"]}


def _chain_case(**overrides):
    entry = {
        "id": "c1",
        "tags": ["idea", "parts"],
        "mode": "idea-video",
        "prompt": 'a busker plays and says "Thank you all"',
        "settings": {},
        "context": {"ratio": "16:9", "frames": 121, "fps": 24, "audio": True, "part_seconds": [5, 4, 4]},
        "takes": 2,
        **_CHAIN_KEEP,
    }
    entry.update(overrides)
    return parse_case(entry)


class TestIdeaChainCases:
    def test_the_shipped_chain_cases_load_with_their_part_lengths(self):
        cases = {case.id: case for case in load_cases() if case.is_idea}

        assert cases["idea-chain"].part_seconds == (5.0, 4.0, 4.0) and cases["idea-chain"].context["audio"] is True
        assert len(cases["idea-chain-long"].part_seconds) == 6 and cases["idea-chain-long"].settings.length == "extra"
        assert cases["idea-chain"].media == "video" and "parts" in cases["idea-chain"].tags
        assert cases["idea-txt2vid"].part_seconds == ()

    def test_the_real_plan_cases_are_long_first_parts_followed_by_shorter_extends(self):
        cases = {case.id: case for case in load_cases() if case.is_idea}
        real = {case_id: case for case_id, case in cases.items() if "real-plan" in case.tags}

        assert sorted(real) == ["idea-chain-h3-10", "idea-chain-h3-3", "idea-chain-h3-5", "idea-chain-holdout-action", "idea-chain-holdout-dialogue"]
        assert [len(real[case_id].part_seconds) for case_id in ("idea-chain-h3-3", "idea-chain-h3-5", "idea-chain-h3-10")] == [3, 5, 10]
        assert [len(real[case_id].part_seconds) for case_id in ("idea-chain-holdout-dialogue", "idea-chain-holdout-action")] == [3, 7]
        assert all(case.part_seconds[0] == 7.29 and all(extend < case.part_seconds[0] for extend in case.part_seconds[1:]) for case in real.values())
        assert all(case.context["frames"] == 124 and case.context["fps"] == 24 for case in real.values())
        assert {case_id for case_id, case in cases.items() if "holdout" in case.tags} == {"idea-chain-holdout-action", "idea-chain-holdout-dialogue"}
        assert cases["idea-chain-holdout-dialogue"].context["audio"] is True and cases["idea-chain-h3-5"].context["audio"] is False

    @pytest.mark.parametrize(
        "entry",
        [
            {"id": "x", "mode": "video", "prompt": "a fox runs", "context": {"part_seconds": [5, 4]}},
            {"id": "x", "mode": "idea-image", "prompt": "a fox", "context": {"part_seconds": [5, 4]}},
            {"id": "x", "mode": "idea-video", "prompt": "a fox runs", "context": {"part_seconds": [5]}},
            {"id": "x", "mode": "idea-video", "prompt": "a fox runs", "context": {"part_seconds": 5}},
            {"id": "x", "mode": "idea-video", "prompt": "a fox runs", "context": {"part_seconds": [5, 0]}},
            {"id": "x", "mode": "idea-video", "prompt": "a fox runs", "context": {"part_seconds": [5, "4"]}},
        ],
    )
    def test_rejects_malformed_part_lengths(self, entry):
        with pytest.raises(ValueError, match="x"):
            parse_case(entry)

    def test_the_plan_sums_the_scene_action_and_part_plans(self):
        plan, measures = length_plan(_chain_case(), ceiling=300, length_cfg=DEFAULT_LENGTH_CONFIG)

        assert measures == "pair"
        assert plan.target > length_plan(_idea_case(mode="idea-video", context={"frames": 121, "fps": 24}), ceiling=300, length_cfg=DEFAULT_LENGTH_CONFIG)[0].target * 0.9
        assert plan.lo < plan.target < plan.hi

    def test_a_clean_first_reply_passes_the_format_first_try_and_length(self):
        record = run_case(_idea_enhancer([_CHAIN_REPLY]), _chain_case(), 12345678, config=_CONFIG, options=_OPTIONS, take=1)

        assert record["checks"]["format"] is True and record["checks"]["first_try"] is True
        assert record["checks"]["quotes_kept"] is True and record["checks"]["keep"] == 1.0
        assert record["checks"]["length_in_range"] is True
        assert len(record["part_lines"]) == 3 and record["part_lines"][2].startswith('She says "Thank you all"')
        assert record["output"].splitlines() == [record["output"].splitlines()[0], *record["part_lines"]]
        assert record["scene"].startswith("A busker in a worn green coat")
        assert record["plan"]["measures"] == "pair"

    def test_a_reply_that_needed_a_retry_fails_the_first_try_and_the_format(self):
        two_parts = _CHAIN_REPLY.split("\nPART 3:")[0]
        record = run_case(_idea_enhancer([two_parts, _CHAIN_REPLY]), _chain_case(), 12345678, config=_CONFIG, options=_OPTIONS, take=1)

        assert record["checks"]["usable"] is True
        assert record["checks"]["first_try"] is False and record["checks"]["format"] is False
        assert len(record["attempts"]) == 2

    def test_a_clean_format_that_changed_a_quote_passes_the_format_but_not_the_first_try(self):
        changed = _CHAIN_REPLY.replace("Thank you all", "Thanks everyone")
        record = run_case(_idea_enhancer([changed, _CHAIN_REPLY]), _chain_case(), 12345678, config=_CONFIG, options=_OPTIONS, take=1)

        assert record["checks"]["format"] is True and record["checks"]["first_try"] is False

    def test_a_failed_take_counts_against_the_first_try_rate(self):
        record = run_case(_idea_enhancer(["no parts here", "none here either"]), _chain_case(), 12345678, config=_CONFIG, options=_OPTIONS, take=1)

        assert record["error"] and record["checks"]["usable"] is False
        assert record["checks"]["first_try"] is False and record["checks"]["format"] is False
        assert record["part_lines"] == []

    def test_a_one_clip_idea_keeps_its_old_format_check(self):
        case = _idea_case(mode="idea-video", prompt="a chef flips a pancake", takes=1, context={"frames": 97, "fps": 24})
        record = run_idea_case(_idea_enhancer([_PAIR_TAKES[0]]), case, 12345678, config=_CONFIG, options=_OPTIONS)[0]

        assert record["checks"]["format"] is True and "part_lines" not in record

    def test_rescore_reads_the_first_reply_again(self, tmp_path):
        run_dir = tmp_path / "r"
        case = _chain_case()
        two_parts = _CHAIN_REPLY.split("\nPART 3:")[0]
        run_bench(
            (case,),
            factory=lambda repo, revision: _FakeEnhancer([two_parts, _CHAIN_REPLY, _CHAIN_REPLY]),
            repo="fake/model",
            revision=None,
            model_choice="fast",
            config=_CONFIG,
            options=_OPTIONS,
            seeds=1,
            out_dir=run_dir,
            echo=lambda _line: None,
        )
        before = [json.loads(line)["checks"] for line in (run_dir / RESULTS_FILE).read_text().splitlines()]
        assert rescore_run(run_dir, (case,), config=_CONFIG, options=_OPTIONS) == 2
        after = [json.loads(line)["checks"] for line in (run_dir / RESULTS_FILE).read_text().splitlines()]

        assert [c["format"] for c in before] == [c["format"] for c in after] == [False, True]
        assert [c["first_try"] for c in before] == [c["first_try"] for c in after] == [False, True]


_SCENE = "A busker in a worn green coat on a cobbled square at dusk, her voice warm and low."
_ACTION = "She plays on as the camera drifts slowly closer, with the hum of street sound under her guitar."
_PARTS = ("She strums the first chords and a few people stop to listen.", "The crowd closes in around her while she sings the chorus.")


class TestChainStoryChecks:
    @pytest.mark.parametrize(
        "scene", ["A busker begins to play on a square.", "She STARTS to sing.", "The crowd gathers at dusk.", "A bus arrives at the stop.", "He starts playing.", "They begin to sing."]
    )
    def test_a_scene_with_an_event_verb_fails(self, scene):
        assert scene_no_events(scene) is False

    @pytest.mark.parametrize("scene", ["A busker in a green coat on a square at dusk.", "A crowd of gatherings and a bus arrival sign.", "The restarts counter on a wall.", ""])
    def test_a_scene_without_an_event_verb_passes(self, scene):
        assert scene_no_events(scene) is True

    @pytest.mark.parametrize(
        "action", ["The crowd gathers while she plays.", "The hum grows louder.", "The light intensifies.", "Tension builds as she plays.", "She begins to hum.", "It starts to rain."]
    )
    def test_an_action_with_a_build_up_verb_fails(self, action):
        assert action_steady(action) is False

    @pytest.mark.parametrize("action", ["She strums steadily as the balloon rises over the valley.", "The camera drifts closer with a steady hum.", "A builder works beside a growing tree."])
    def test_a_steady_action_passes_and_a_balloon_may_rise(self, action):
        assert action_steady(action) is True

    @pytest.mark.parametrize("move", ["The camera pans left.", "She sings, the camera tracking her.", "A slow dolly in.", "Zoom out.", "The camera pushes in.", "It pulls back.", "It orbits her."])
    def test_the_shared_slot_owns_the_camera_move(self, move):
        assert camera_one_owner("A square.", move, ("A girl dances.", "She bows.")) is True

    @pytest.mark.parametrize(
        ("scene", "parts"),
        [
            ("A crane shot over a square.", ("A girl dances.",)),
            ("A dolly shot of a square.", ("She sings.",)),
            ("A square.", ("The camera tracks her.",)),
            ("A square.", ("A girl dances.", "The camera zooms in.")),
            ("A square.", ("The camera pushes in.",)),
            ("A square.", ("The camera pulls back.",)),
            ("A square.", ("The camera orbits her.",)),
        ],
    )
    def test_a_camera_move_in_the_scene_or_a_part_fails(self, scene, parts):
        assert camera_one_owner(scene, "The camera pans left.", parts) is False
        assert camera_one_owner(scene, "A static wide shot.", parts) is False

    def test_a_frying_pan_is_not_a_camera_move_and_a_hyphenated_push_in_is(self):
        assert camera_one_owner(_SCENE, "A static wide shot.", ("The chef pours the mixture into a hot pan.",)) is True
        assert camera_one_owner(_SCENE, "A static wide shot.", ("The camera pans left, then pan right.",)) is False
        assert camera_one_owner(_SCENE, "A static wide shot.", ("A slow push-in on the pan.",)) is False

    def test_a_part_naming_the_camera_fails_even_when_the_shared_slot_names_none(self):
        assert camera_one_owner(_SCENE, "She plays on.", ("She sings.", "The camera tilts up.")) is False

    def test_several_camera_words_in_the_shared_slot_are_one_owner(self):
        assert camera_one_owner(_SCENE, "The camera pans left, then tilts up and tracks her.", ("She sings.",)) is True

    def test_no_camera_word_at_all_passes_and_words_match_whole_words_only(self):
        assert camera_one_owner(_SCENE, _ACTION, _PARTS) is True
        assert camera_one_owner("A pancake on a soundtrack.", "She sings in a panoramic square.", ("A cranberry cart.",)) is True

    @pytest.mark.parametrize("camera", ["A static wide shot.", "Camera on a tripod.", "A slow push-in.", "Handheld, close.", "A low angle.", "A 35mm lens, wide."])
    def test_a_shared_slot_with_a_camera_word_is_a_camera_text(self, camera):
        assert shared_has_camera(camera) is True

    @pytest.mark.parametrize("story", ["The chef whisks the eggs and pours them into the pan.", "A pancake on a soundtrack.", ""])
    def test_a_shared_slot_without_a_camera_word_is_not(self, story):
        assert shared_has_camera(story) is False

    _CHEF_SCENE = "A chef in a bright kitchen."
    _CHEF_PARTS = (
        "The chef cracks two eggs into a ceramic bowl.",
        "She whisks the eggs, then pours the mixture into a hot pan.",
        "The omelette is flipped onto a clean plate.",
    )

    def test_a_shared_slot_that_retells_a_later_part_tells_a_story(self):
        story = "The chef whisks the eggs, pours the mixture and flips the omelette."
        assert shared_no_story(self._CHEF_SCENE, story, self._CHEF_PARTS) is False

    def test_a_camera_text_shares_nothing_with_the_parts(self):
        assert shared_no_story(self._CHEF_SCENE, "A static wide shot that slowly pushes in.", self._CHEF_PARTS) is True

    def test_one_shared_word_is_not_enough_and_two_are(self):
        assert shared_no_story(self._CHEF_SCENE, "A slow push-in toward the pan.", self._CHEF_PARTS) is True
        assert shared_no_story(self._CHEF_SCENE, "A slow push-in toward the pan and the mixture.", self._CHEF_PARTS) is False

    def test_words_of_the_scene_and_stop_words_do_not_count(self):
        assert shared_no_story("The chef in a hot kitchen with a pan.", "Over the chef, hot, into a pan.", self._CHEF_PARTS) is True

    def test_part_1_is_not_compared(self):
        assert shared_no_story(self._CHEF_SCENE, "Two eggs cracked into a ceramic bowl.", self._CHEF_PARTS) is True
        assert shared_no_story(self._CHEF_SCENE, "Two eggs cracked into a ceramic bowl.", self._CHEF_PARTS[::-1]) is False

    def test_a_single_part_is_never_compared(self):
        assert shared_no_story(self._CHEF_SCENE, "The chef cracks two eggs.", self._CHEF_PARTS[:1]) is True

    @pytest.mark.parametrize("still", ["The camera is static.", "A camera on a tripod.", "A locked-off wide shot.", "A Locked off shot.", "STATIC shot."])
    def test_a_still_scene_with_a_moving_shared_slot_fails(self, still):
        assert camera_one_owner(still, "The camera slowly zooms out.", ("She sings.",)) is False
        assert camera_one_owner(still, "She sings.", ("She bows.",)) is True

    def test_a_light_phase_in_a_part_must_be_set_by_the_scene_or_the_idea(self):
        assert light_steady("A square at dusk.", "a busker plays", ("The dusk light fades.", "She sings.")) is True
        assert light_steady("A square.", "a busker plays at night", ("The night air is cold.",)) is True
        assert light_steady("A square.", "a busker plays", ("The morning sun rises.", "She sings.")) is False
        assert light_steady("A square at dusk.", "a busker plays", ("She sings.", "Night falls over the square.")) is False

    def test_a_light_phase_matches_whole_words_in_any_case(self):
        assert light_steady("A square at Dusk.", "", ("DUSK light.",)) is True
        assert light_steady("A square at night.", "", ("It is midnight now.",)) is False
        assert light_steady("A square.", "", ("A noonday walk, a sunrises sign, tonight.",)) is True

    def test_each_part_is_checked_against_the_scene_and_idea_not_against_the_other_parts(self):
        assert light_steady("A square.", "", ("It is morning.", "Still morning.")) is False

    def test_the_action_is_what_comes_before_the_part_lines(self):
        case = _chain_case()
        output = "\n".join((_ACTION, *_PARTS, "Last part."))

        assert chain_story_checks(case, scene=_SCENE, output=output, part_lines=(*_PARTS, "Last part.")) == {
            "scene_no_events": True,
            "action_steady": True,
            "camera_one_owner": True,
            "light_steady": True,
            "shared_no_story": True,
            "shared_has_camera": True,
            "speech_in_shared": True,
            "speech_all_lines": False,
        }
        bad = "\n".join(("The crowd gathers as the camera pans.", *_PARTS, "Last part."))
        assert chain_story_checks(case, scene=_SCENE, output=bad, part_lines=(*_PARTS, "Last part."))["action_steady"] is False

    def test_a_case_without_parts_has_none_of_the_checks(self):
        checks = chain_story_checks(_idea_case(), scene=_SCENE, output=_ACTION, part_lines=())

        assert checks == dict.fromkeys(("scene_no_events", "action_steady", "camera_one_owner", "light_steady", "shared_no_story", "shared_has_camera", "speech_in_shared", "speech_all_lines"))

    def test_the_checks_are_in_the_report_names(self):
        assert {"scene_no_events", "action_steady", "camera_one_owner", "light_steady", "shared_no_story", "shared_has_camera", "speech_in_shared", "speech_all_lines"} <= set(CHECK_NAMES)

    _LINE = 'She says "Thank you all".'

    def test_a_line_in_the_scene_or_the_shared_slot_fails_speech_in_shared(self):
        lines = ("Thank you all",)

        assert speech_in_shared(lines, _SCENE, _ACTION) is True
        assert speech_in_shared(lines, f"{_SCENE} {self._LINE}", _ACTION) is False
        assert speech_in_shared(lines, _SCENE, f"{_ACTION} {self._LINE}") is False

    def test_a_line_missing_from_every_part_fails_speech_all_lines(self):
        lines = ("Will you marry me?", "Yes!")

        assert speech_all_lines(lines, ('He asks "Will you marry me?"', 'She says "Yes!"')) is True
        assert speech_all_lines(lines, ('He asks "Will you marry me?"', "They hug.")) is False

    def test_the_speech_checks_do_not_apply_without_lines(self):
        assert speech_in_shared((), _SCENE, _ACTION) is None
        assert speech_all_lines((), _PARTS) is None

    def test_a_silent_chain_has_no_speech_lines(self):
        case = _chain_case(context={"ratio": "16:9", "frames": 121, "fps": 24, "audio": False, "part_seconds": [5, 4, 4]})
        checks = chain_story_checks(case, scene=_SCENE, output="\n".join((_ACTION, *_PARTS)), part_lines=_PARTS)

        assert checks["speech_in_shared"] is None and checks["speech_all_lines"] is None

    def test_run_case_scores_a_take_of_a_chain(self):
        record = run_case(_idea_enhancer([_CHAIN_REPLY]), _chain_case(), 12345678, config=_CONFIG, options=_OPTIONS, take=1)

        assert {
            name: record["checks"][name]
            for name in ("scene_no_events", "action_steady", "camera_one_owner", "light_steady", "shared_no_story", "shared_has_camera", "speech_in_shared", "speech_all_lines")
        } == {
            "scene_no_events": True,
            "action_steady": True,
            "camera_one_owner": True,
            "light_steady": True,
            "shared_no_story": True,
            "shared_has_camera": True,
            "speech_in_shared": True,
            "speech_all_lines": True,
        }

    def test_run_case_fails_a_take_that_tells_a_story_in_the_wrong_place(self):
        reply = (
            "SCENE: A busker begins to play on a cobbled square at dusk.\n"
            "ACTION: She plays on as a crowd gathers and the camera pans left.\n"
            "PART 1: She strums the first chords while the camera tilts up to the rooftops.\n"
            "PART 2: The morning sun climbs over the fountain as she sings the chorus.\n"
            'PART 3: She says "Thank you all" and bows as everyone claps.'
        )
        record = run_case(_idea_enhancer([reply]), _chain_case(), 12345678, config=_CONFIG, options=_OPTIONS, take=1)

        assert record["checks"]["scene_no_events"] is False and record["checks"]["action_steady"] is False
        assert record["checks"]["camera_one_owner"] is False and record["checks"]["light_steady"] is False

    def test_a_failed_take_has_none_of_the_checks(self):
        record = run_case(_idea_enhancer(["no parts here", "none here either"]), _chain_case(), 12345678, config=_CONFIG, options=_OPTIONS, take=1)

        assert record["checks"]["scene_no_events"] is None and record["checks"]["light_steady"] is None

    def test_rescore_adds_the_checks_to_a_stored_run_without_a_model(self, tmp_path):
        run_dir = tmp_path / "r"
        case = _chain_case(takes=1)
        run_bench(
            (case,),
            factory=lambda repo, revision: _FakeEnhancer([_CHAIN_REPLY]),
            repo="fake/model",
            revision=None,
            model_choice="fast",
            config=_CONFIG,
            options=_OPTIONS,
            seeds=1,
            out_dir=run_dir,
            echo=lambda _line: None,
        )
        path = run_dir / RESULTS_FILE
        stored = json.loads(path.read_text().splitlines()[0])
        for name in ("scene_no_events", "action_steady", "camera_one_owner", "light_steady"):
            del stored["checks"][name]
        stored["scene"] = stored["scene"].replace("on a cobbled square", "and begins to play on a cobbled square")
        path.write_text(json.dumps(stored) + "\n")

        assert rescore_run(run_dir, (case,), config=_CONFIG, options=_OPTIONS) == 1
        checks = json.loads(path.read_text().splitlines()[0])["checks"]

        assert checks["scene_no_events"] is False and checks["action_steady"] is True


class TestIdeaMetrics:
    def test_variety_is_zero_for_copies_and_one_for_texts_sharing_nothing(self):
        assert variety(["a b", "a b"]) == 0
        assert variety(["a", "b"]) == 1

    def test_variety_is_one_minus_the_mean_pairwise_overlap(self):
        # pairs: {a b}/{a c} = 1/3, {a b}/{b c} = 1/3, {a c}/{b c} = 1/3
        assert variety(["a b", "a c", "b c"]) == pytest.approx(2 / 3, abs=1e-3)

    def test_the_words_ignore_case_and_punctuation(self):
        assert variety(["Red fox, in snow!", "red FOX in snow"]) == 0

    def test_near_repeats_counts_pairs_at_the_threshold(self):
        assert near_repeats(["a b c", "a b c d e"]) == 1  # Jaccard 0.6 counts
        assert near_repeats(["a b", "a b c d"]) == 0  # 0.5 does not
        assert near_repeats(["a b c", "a b c d e", "x y z"]) == pytest.approx(1 / 3, abs=1e-3)

    @pytest.mark.parametrize("texts", [[], ["only one"]])
    def test_a_group_needs_two_texts(self, texts):
        assert variety(texts) is None and near_repeats(texts) is None


class TestIdeaForbid:
    def test_the_meta_references_are_forbidden_in_every_idea_case(self):
        assert IDEA_META_FORBID == ("this time", "unlike the", "previous", "another version")
        assert case_forbid(_idea_case(forbid=["blue"])) == ("blue", *IDEA_META_FORBID)
        assert case_forbid(_case(forbid=["blue"])) == ("blue",)

    def test_a_take_that_refers_to_another_take_fails_forbid(self):
        reply = "A fox sleeps in snow, unlike the previous one, under soft light."
        record = run_case(_idea_enhancer([reply]), _idea_case(), 12345678, config=_CONFIG, options=_OPTIONS, take=1)

        assert record["checks"]["forbid"] is False

    def test_a_clean_take_passes_forbid_without_the_case_listing_anything(self):
        record = run_case(_idea_enhancer([_IDEA_TAKES[0]]), _idea_case(), 12345678, config=_CONFIG, options=_OPTIONS, take=1)

        assert record["checks"]["forbid"] is True
        assert record["checks"]["usable"] is True and record["checks"]["first_try"] is True
        assert record["plan"]["measures"] == "prompt"

    def test_an_ordinary_case_has_no_default_forbid(self):
        reply = "A red fox curls up in snow, unlike the previous one, under soft light."

        assert run_case(RecordingEnhancer(_FakeEnhancer([reply])), _case(), 12345678, config=_CONFIG, options=_OPTIONS)["checks"]["forbid"] is None


class TestIdeaRunner:
    def test_an_idea_case_writes_takes_lines_in_order(self):
        enhancer = _idea_enhancer(_IDEA_TAKES)
        records = run_idea_case(enhancer, _idea_case(), 12345678, config=_CONFIG, options=_OPTIONS)

        assert [record["take"] for record in records] == [1, 2, 3]
        assert [record["output"] for record in records] == _IDEA_TAKES[:3]
        assert {record["seed"] for record in records} == {12345678}
        assert {record["mode"] for record in records} == {"idea-image"}

    def test_a_failed_take_does_not_stop_the_next_ones(self):
        enhancer = _idea_enhancer(["", "", _IDEA_TAKES[1], _IDEA_TAKES[2]])
        records = run_idea_case(enhancer, _idea_case(takes=2), 12345678, config=_CONFIG, options=_OPTIONS)

        assert records[0]["error"] and records[0]["checks"]["usable"] is False
        assert records[1]["checks"]["usable"] is True

    def test_each_take_has_its_own_seed_from_the_case_seed_and_its_index(self):
        enhancer = _idea_enhancer(_IDEA_TAKES)
        records = run_idea_case(enhancer, _idea_case(), 12345678, config=_CONFIG, options=_OPTIONS)
        seeds = [record["attempts"][0]["seed"] for record in records]

        assert seeds == [take_seed(12345678, take) for take in (1, 2, 3)]
        assert seeds[0] == 12345678 and len(set(seeds)) == 3

    def test_a_video_idea_records_its_scene_and_action(self):
        case = _idea_case(mode="idea-video", prompt="a chef flips a pancake", context={"frames": 97, "fps": 24, "audio": True})
        enhancer = _idea_enhancer(_PAIR_TAKES)
        records = run_idea_case(enhancer, case, 12345678, config=_CONFIG, options=_OPTIONS)
        scene = _PAIR_TAKES[0].removeprefix("SCENE: ").split("\nACTION: ")[0]

        assert records[0]["scene"] == scene and records[0]["checks"]["format"] is True
        assert records[0]["plan"]["measures"] == "pair"

    def test_the_variety_text_of_a_video_is_its_scene_and_action_unless_an_image_fixes_the_scene(self):
        plain = _idea_case(mode="idea-video", prompt="a chef flips a pancake", context={"frames": 97, "fps": 24})
        start = _idea_case(mode="idea-video", prompt="a woman on a bridge", context={"frames": 97, "fps": 24, "reference_image": True})
        image = _idea_case()

        assert written_text(plain, scene="A kitchen.", output="She flips it.") == "A kitchen. She flips it."
        assert written_text(start, scene="A bridge.", output="She waves.") == "She waves."
        assert written_text(image, scene="", output="A fox in snow.") == "A fox in snow."

    def test_a_video_format_fallback_fails_the_format_check(self):
        case = _idea_case(mode="idea-video", prompt="a chef flips a pancake", takes=1, context={"frames": 97, "fps": 24})
        record = run_idea_case(_idea_enhancer(["The chef flips a pancake high in a busy kitchen."]), case, 12345678, config=_CONFIG, options=_OPTIONS)[0]

        assert record["checks"]["format"] is False and record["scene"] == ""
        assert record["warnings"] == [IDEA_PAIR_FALLBACK_WARNING]

    def test_the_group_numbers_sit_in_the_last_take_only(self):
        records = run_idea_case(_idea_enhancer(_IDEA_TAKES), _idea_case(), 12345678, config=_CONFIG, options=_OPTIONS)

        assert all(records[at]["checks"][name] is None for at in (0, 1) for name in GROUP_METRICS)
        assert records[2]["checks"]["variety"] == variety(_IDEA_TAKES[:3])
        assert records[2]["checks"]["near_repeats"] == near_repeats(_IDEA_TAKES[:3])

    def test_the_group_numbers_are_not_part_of_the_case_score_or_the_check_names(self):
        assert not set(GROUP_METRICS) & set(CHECK_NAMES)
        record = run_idea_case(_idea_enhancer(_IDEA_TAKES), _idea_case(takes=2), 12345678, config=_CONFIG, options=_OPTIONS)[1]

        assert case_score({**record["checks"], "variety": 0.0}) == case_score(record["checks"])

    def test_fewer_than_two_usable_takes_have_no_group_numbers(self):
        records = run_idea_case(_idea_enhancer(["", "", _IDEA_TAKES[0]]), _idea_case(takes=2), 12345678, config=_CONFIG, options=_OPTIONS)

        assert records[1]["checks"]["variety"] is None and records[1]["checks"]["near_repeats"] is None


class TestIdeaBench:
    def _bench(self, tmp_path, *, label="run", replies=None, case=None) -> Path:
        run_bench(
            (case or _idea_case(),),
            factory=lambda repo, revision: _FakeEnhancer(replies or _IDEA_TAKES),
            repo="fake/model",
            revision=None,
            model_choice="fast",
            config=_CONFIG,
            options=_OPTIONS,
            seeds=2,
            out_dir=tmp_path / label,
            echo=lambda _line: None,
        )
        return tmp_path / label

    def test_a_run_writes_takes_lines_per_seed(self, tmp_path):
        run = load_run(self._bench(tmp_path))

        assert len(run.records) == 2 * 3
        assert [(record["seed"], record["take"]) for record in run.records] == [(seed, take) for seed in case_seeds("i1", 2) for take in (1, 2, 3)]
        assert len([record for record in run.records if record["checks"]["variety"] is not None]) == 2

    def test_ordinary_cases_run_as_before_beside_idea_cases(self, tmp_path):
        run = load_run(self._bench(tmp_path, case=_case(keep=["fox"]), replies=["A red fox curls up in deep fresh snow."]))

        assert len(run.records) == 2 and all("take" not in record and "variety" not in record["checks"] for record in run.records)

    def test_rescore_keeps_the_group_numbers(self, tmp_path):
        path = self._bench(tmp_path)
        before = [record["checks"]["variety"] for record in load_run(path).records]

        assert rescore_run(path, (_idea_case(keep=["owl"]),), config=_CONFIG, options=_OPTIONS) == 6
        after = load_run(path).records
        assert [record["checks"]["variety"] for record in after] == before
        assert all(record["checks"]["keep"] == 0.0 for record in after)

    def test_compare_reports_both_metrics_overall_and_per_tag(self, tmp_path):
        base = self._bench(tmp_path, label="base", replies=["A red fox sleeps in snow.", "A red fox sleeps in snow.", "A red fox sleeps in snow."])
        new = self._bench(tmp_path, label="new")
        report = compare_runs(load_run(base), load_run(new))

        section = report.split("## Variety of idea takes")[1].split("\n## ")[0]
        rows = {line.split("|")[1].strip(): [cell.strip() for cell in line.split("|")[2:-1]] for line in section.splitlines() if line.startswith("| ") and "%" in line}
        # columns: variety base, variety new, delta, near repeats base, near repeats new, delta, groups
        assert rows["all"][0] == "0%" and rows["all"][3] == "100%"  # identical takes: no variety, every pair a near repeat
        assert rows["all"][1] != "0%" and rows["all"][4] != "100%" and rows["all"][2].startswith("+") and rows["all"][5].startswith("-")
        assert rows["idea"] == rows["all"] and rows["all"][6] == "2/2"

    def test_compare_without_idea_runs_has_no_variety_section(self, tmp_path):
        _write_run(tmp_path / "base", "A red fox curls up in deep fresh snow.")
        _write_run(tmp_path / "new", "A red fox sleeps in deep fresh snow.")

        assert "Variety" not in compare_runs(load_run(tmp_path / "base"), load_run(tmp_path / "new"))
