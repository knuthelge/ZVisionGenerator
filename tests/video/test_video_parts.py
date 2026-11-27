"""Tests for splitting a video job into parts: the Extend and New splits, the fit searches and the part seeds."""

from __future__ import annotations

import argparse
import dataclasses
import math

import pytest

from zvisiongenerator.utils.config import load_config, video_family
from zvisiongenerator.utils.video_extend import window_frames
from zvisiongenerator.utils.video_parts import ExtendPart, clean_part_lines, fewest_parts, is_new_chain, part_seed, part_texts, plan_new, split_extension
from zvisiongenerator.utils.video_parts import _first_clip_frames as first_clip_frames

LTX = video_family(load_config(), "ltx")
H3_CUDA = video_family(load_config(), "h3")
H3_MAC = dataclasses.replace(H3_CUDA, carry_frames=1)
FAMILIES = {"ltx": LTX, "h3_cuda": H3_CUDA, "h3_mac": H3_MAC}


def _frames(parts):
    return [part.frames for part in parts]


def _windows(parts):
    return [part.window for part in parts]


def _fits_up_to(limit):
    """Return a fit check that passes every length up to *limit*."""
    return lambda frames: frames <= limit


class TestSplitExtension:
    @pytest.mark.parametrize(
        ("family", "new_frames", "count", "frames", "windows"),
        [
            ("ltx", 480, 7, [72] * 4 + [64] * 3, [97] * 4 + [89] * 3),
            ("h3_cuda", 476, 5, [102] * 3 + [85] * 2, [124] * 3 + [107] * 2),
            ("h3_mac", 476, 4, [119] * 4, [124] * 4),
        ],
    )
    def test_the_worked_examples(self, family, new_frames, count, frames, windows):
        parts = split_extension(new_frames, count, FAMILIES[family])

        assert _frames(parts) == frames
        assert _windows(parts) == windows
        assert sum(_frames(parts)) == new_frames

    @pytest.mark.parametrize("family", list(FAMILIES))
    def test_a_window_is_the_family_window_of_the_frames(self, family):
        parts = split_extension(8 * 17 * 3, 5, FAMILIES[family])

        assert all(part.window == window_frames(part.frames, FAMILIES[family]) for part in parts)

    @pytest.mark.parametrize("family", list(FAMILIES))
    def test_an_exact_multiple_splits_into_equal_parts(self, family):
        step = 8 if family == "ltx" else 17

        parts = split_extension(step * 12, 4, FAMILIES[family])

        assert _frames(parts) == [step * 3] * 4

    @pytest.mark.parametrize("family", list(FAMILIES))
    @pytest.mark.parametrize(("steps", "count"), [(7, 3), (10, 4), (5, 5), (9, 1), (13, 6)])
    def test_the_remainder_sits_on_the_earliest_parts(self, family, steps, count):
        step = 8 if family == "ltx" else 17

        parts = split_extension(steps * step, count, FAMILIES[family])

        lengths = _frames(parts)
        assert sum(lengths) == steps * step
        assert max(lengths) - min(lengths) <= step
        assert lengths == sorted(lengths, reverse=True)
        assert all(length > 0 and length % step == 0 for length in lengths)

    def test_one_part_is_the_whole_extension(self):
        assert split_extension(80, 1, LTX) == (ExtendPart(frames=80, window=105),)

    def test_every_step_can_be_its_own_part(self):
        assert _frames(split_extension(24, 3, LTX)) == [8, 8, 8]

    @pytest.mark.parametrize(
        ("new_frames", "count", "message"),
        [(20, 2, "multiple of 8"), (0, 1, "multiple of 8"), (-8, 1, "multiple of 8")],
    )
    def test_a_job_that_cannot_be_split_is_refused(self, new_frames, count, message):
        with pytest.raises(ValueError, match=message):
            split_extension(new_frames, count, LTX)


class TestFirstClipFrames:
    @pytest.mark.parametrize(("family", "limit", "expected"), [("ltx", 161, 161), ("ltx", 170, 169), ("h3_cuda", 158, 158), ("h3_cuda", 170, 158), ("h3_mac", 158, 158)])
    def test_the_longest_length_on_the_rule_that_fits(self, family, limit, expected):
        assert first_clip_frames(481, FAMILIES[family], _fits_up_to(limit)) == expected

    @pytest.mark.parametrize("family", list(FAMILIES))
    def test_the_search_agrees_with_a_linear_scan(self, family):
        rule = FAMILIES[family].frame_rule
        shortest = {"ltx": 25, "h3_cuda": 39, "h3_mac": 39}[family]
        lengths = [n for n in range(shortest, 482) if n >= rule.alignment + rule.offset and (n - rule.offset) % rule.alignment == 0]

        for limit in range(0, 520, 7):
            expected = max((n for n in lengths if n <= limit), default=None)
            assert first_clip_frames(481, FAMILIES[family], _fits_up_to(limit)) == expected

    def test_everything_fitting_gives_the_asked_length(self):
        assert first_clip_frames(481, LTX, lambda frames: True) == 481
        assert first_clip_frames(481, H3_CUDA, lambda frames: True) == 481

    @pytest.mark.parametrize("family", list(FAMILIES))
    def test_nothing_fitting_gives_none(self, family):
        assert first_clip_frames(481, FAMILIES[family], lambda frames: False) is None

    @pytest.mark.parametrize(("family", "limit"), [("ltx", 24), ("h3_cuda", 38), ("h3_mac", 38)])
    def test_a_clip_too_short_to_extend_is_never_chosen(self, family, limit):
        assert first_clip_frames(481, FAMILIES[family], lambda frames: frames <= limit) is None

    @pytest.mark.parametrize(("family", "shortest"), [("ltx", 25), ("h3_cuda", 39), ("h3_mac", 39)])
    def test_the_shortest_extendable_clip_is_the_floor(self, family, shortest):
        seen: list[int] = []

        def fits(frames):
            seen.append(frames)
            return frames <= shortest

        assert first_clip_frames(481, FAMILIES[family], fits) == shortest
        assert min(seen) == shortest

    def test_the_fit_check_is_asked_about_few_lengths(self):
        calls: list[int] = []

        def fits(frames):
            calls.append(frames)
            return frames <= 161

        first_clip_frames(481, LTX, fits)

        assert len(calls) <= math.ceil(math.log2(60)) + 2


class TestFewestParts:
    @pytest.mark.parametrize(
        ("family", "new_frames", "window_limit", "expected"),
        [("ltx", 480, 97, 7), ("h3_cuda", 476, 124, 5), ("h3_mac", 476, 124, 4)],
    )
    def test_the_worked_examples(self, family, new_frames, window_limit, expected):
        assert fewest_parts(new_frames, FAMILIES[family], _fits_up_to(window_limit)) == expected

    def test_a_window_that_fits_whole_gives_one_part(self):
        assert fewest_parts(480, LTX, lambda frames: True) == 1

    def test_not_even_one_step_fitting_gives_none(self):
        assert fewest_parts(480, LTX, lambda frames: False) is None
        assert fewest_parts(480, LTX, _fits_up_to(window_frames(8, LTX) - 1)) is None

    def test_one_step_fitting_gives_one_part_per_step(self):
        assert fewest_parts(480, LTX, _fits_up_to(window_frames(8, LTX))) == 60

    @pytest.mark.parametrize("family", list(FAMILIES))
    def test_the_count_equals_a_linear_scan(self, family):
        step = 8 if family == "ltx" else 17
        for limit in range(0, 400, 5):
            fits = _fits_up_to(limit)
            for steps in (1, 2, 5, 11, 28, 60):
                best = max((n for n in range(1, steps + 1) if fits(window_frames(n * step, FAMILIES[family]))), default=None)
                expected = None if best is None else math.ceil(steps / best)
                assert fewest_parts(steps * step, FAMILIES[family], fits) == expected

    @pytest.mark.parametrize("family", list(FAMILIES))
    def test_every_part_of_the_split_fits(self, family):
        step = 8 if family == "ltx" else 17
        fits = _fits_up_to(110)

        count = fewest_parts(step * 45, FAMILIES[family], fits)

        parts = split_extension(step * 45, count, FAMILIES[family])
        assert all(fits(part.window) for part in parts)
        assert not all(fits(part.window) for part in split_extension(step * 45, count - 1, FAMILIES[family])) if count > 1 else True

    @pytest.mark.parametrize("new_frames", [0, 20, -8])
    def test_a_length_off_the_step_is_refused(self, new_frames):
        with pytest.raises(ValueError, match="multiple of 8"):
            fewest_parts(new_frames, LTX, lambda frames: True)


class TestPlanNew:
    @pytest.mark.parametrize(
        ("family", "first_limit", "extend_limit", "frames"),
        [
            ("ltx", 161, 97, [161] + [64] * 5),
            ("h3_cuda", 158, 124, [158, 85, 85, 85, 68]),
            ("h3_mac", 158, 124, [158, 119, 102, 102]),
        ],
    )
    def test_the_worked_examples(self, family, first_limit, extend_limit, frames):
        parts = plan_new(481, FAMILIES[family], _fits_up_to(first_limit), _fits_up_to(extend_limit))

        assert _frames(parts) == frames

    def test_part_one_is_its_own_window_and_the_extends_carry_frames(self):
        parts = plan_new(481, LTX, _fits_up_to(161), _fits_up_to(97))

        assert parts[0] == ExtendPart(frames=161, window=161)
        assert _windows(parts) == [161] + [89] * 5

    def test_the_first_clip_is_judged_as_a_new_clip_and_the_extends_as_extends(self):
        first_asked: list[int] = []
        extend_asked: list[int] = []

        def first_fits(frames):
            first_asked.append(frames)
            return frames <= 161

        def extend_fits(frames):
            extend_asked.append(frames)
            return frames <= 97

        plan_new(481, LTX, first_fits, extend_fits)

        assert max(first_asked) <= 481
        assert 161 in first_asked
        assert extend_asked
        assert all(window <= 8 * 40 + 25 for window in extend_asked)

    def test_an_extend_tighter_than_the_clip_gives_a_long_part_one_and_more_extends(self):
        loose = plan_new(481, LTX, _fits_up_to(161), _fits_up_to(97))
        tight = plan_new(481, LTX, _fits_up_to(161), _fits_up_to(57))

        assert tight[0] == loose[0]
        assert len(tight) > len(loose)
        assert all(part.window <= 57 for part in tight[1:])
        assert sum(_frames(tight)) == 481

    @pytest.mark.parametrize("family", list(FAMILIES))
    def test_nothing_fitting_as_a_clip_gives_none(self, family):
        assert plan_new(481, FAMILIES[family], lambda frames: False, lambda frames: True) is None

    @pytest.mark.parametrize("family", list(FAMILIES))
    def test_nothing_fitting_as_an_extend_gives_none(self, family):
        assert plan_new(481, FAMILIES[family], _fits_up_to(158), lambda frames: False) is None

    def test_the_plan_equals_a_linear_scan(self):
        for first_limit in range(20, 300, 13):
            for extend_limit in range(20, 200, 11):
                plan = plan_new(481, LTX, _fits_up_to(first_limit), _fits_up_to(extend_limit))
                firsts = [n for n in range(25, 482) if (n - 1) % 8 == 0 and n <= first_limit]
                if not firsts:
                    assert plan is None
                    continue
                first = max(firsts)
                best = max((n for n in range(1, (481 - first) // 8 + 1) if 25 + 8 * n <= extend_limit), default=None)
                if best is None:
                    assert plan is None
                    continue
                assert plan[0].frames == first
                assert len(plan) == 1 + math.ceil(((481 - first) // 8) / best)


class TestCleanPartLines:
    def test_lines_are_stripped_and_trailing_blanks_dropped(self):
        assert clean_part_lines([" one ", "", "  two", "  ", ""]) == ("one", "", "two")

    def test_no_lines_or_only_blank_ones_give_nothing(self):
        assert clean_part_lines([]) == clean_part_lines(["", " "]) == ()


class TestPartTexts:
    def test_each_part_takes_the_line_of_its_position(self):
        assert part_texts(("a", "b", "c"), 3) == ("a", "b", "c")

    def test_missing_lines_are_blank(self):
        assert part_texts(("a",), 3) == ("a", "", "")
        assert part_texts((), 2) == ("", "")

    def test_blank_lines_inside_keep_their_position(self):
        assert part_texts(("a", "", "c"), 3) == ("a", "", "c")

    def test_lines_beyond_the_parts_join_the_last_one_in_order_without_the_blank_ones(self):
        assert part_texts(("a", "b", "c", "", "e"), 2) == ("a", "b c e")

    def test_one_part_takes_every_line(self):
        assert part_texts(("a", "b"), 1) == ("a b",)


class TestPartSeed:
    def test_part_one_keeps_the_seed_and_each_part_adds_one(self):
        assert [part_seed(1000, part, 4, 2**32 - 1) for part in (1, 2, 3)] == [1000, 1001, 1002]

    def test_a_seed_past_the_top_wraps_to_the_bottom_of_the_range(self):
        assert [part_seed(2**32 - 2, part, 4, 2**32 - 1) for part in (1, 2, 3, 4)] == [2**32 - 2, 2**32 - 1, 4, 5]

    def test_a_small_range_wraps_inside_it(self):
        assert [part_seed(9, part, 5, 10) for part in range(1, 6)] == [9, 10, 5, 6, 7]


class TestIsNewChain:
    def _args(self, **fields) -> argparse.Namespace:
        return argparse.Namespace(**fields)

    def test_only_a_new_clip_with_parts_is_one(self):
        parts = (ExtendPart(25, 25), ExtendPart(8, 33))

        assert is_new_chain(self._args(video_parts=parts, extend_source=None))
        assert is_new_chain(self._args(video_parts=parts))
        assert not is_new_chain(self._args(video_parts=parts, extend_source=object()))
        assert not is_new_chain(self._args(video_parts=()))
        assert not is_new_chain(self._args())
