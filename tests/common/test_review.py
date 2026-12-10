"""Tests for zvisiongenerator.review — the shared mechanics of a review before the upscale."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from zvisiongenerator.review import await_review_decision, image_review_enabled


@pytest.mark.parametrize(
    ("upscale", "review", "expected"),
    [(2, True, True), (2, False, False), (None, True, False), (0, True, False), (None, False, False)],
)
def test_review_is_enabled_only_with_an_upscale_and_the_flag(upscale, review, expected):
    assert image_review_enabled(SimpleNamespace(upscale=upscale, review=review)) is expected


def test_review_is_disabled_for_args_without_the_attributes():
    assert image_review_enabled(SimpleNamespace()) is False


def test_await_review_decision_opens_the_review_before_announcing_it():
    calls: list[str] = []
    skip = MagicMock()
    skip.begin_review.side_effect = lambda: calls.append("begin")
    skip.wait_for_review.side_effect = lambda: (calls.append("wait"), "approve")[1]

    def _callback(event):
        calls.append(event["type"])

    decision = await_review_decision(skip, progress_callback=_callback, mode="image", completed_iterations=1, total_iterations=2, review={"iteration": 2})

    assert decision == "approve"
    assert calls == ["begin", "job_paused", "wait", "job_resumed"]


def test_await_review_decision_passes_the_key_messages_on():
    skip = MagicMock()
    skip.wait_for_review.return_value = "retake"

    decision = await_review_decision(skip, progress_callback=None, mode="video", completed_iterations=0, total_iterations=1, review={"iteration": 1}, approved="approved", declined="dropped")

    assert decision == "retake"
    skip.begin_review.assert_called_once_with(approved="approved", declined="dropped")


def test_await_review_decision_leaves_the_default_messages_when_none_are_given():
    skip = MagicMock()
    skip.wait_for_review.return_value = "approve"

    await_review_decision(skip, progress_callback=None, mode="image", completed_iterations=0, total_iterations=1, review={"iteration": 1})

    skip.begin_review.assert_called_once_with()


def test_the_key_messages_are_not_part_of_the_job_paused_event():
    skip = MagicMock()
    skip.wait_for_review.return_value = "approve"
    events: list[dict] = []

    await_review_decision(skip, progress_callback=events.append, mode="video", completed_iterations=0, total_iterations=1, review={"iteration": 1}, approved="approved", declined="dropped")

    assert "approved" not in events[0]
    assert "declined" not in events[0]
