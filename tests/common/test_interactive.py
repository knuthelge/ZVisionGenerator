"""Tests for zvisiongenerator.utils.interactive — SkipSignal EOF handling."""

from __future__ import annotations

import io
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from zvisiongenerator.utils.interactive import DecisionTexts, SkipSignal


def test_listen_unix_eof_breaks_loop():
    """_listen_unix should stop when stdin returns empty string (EOF)."""
    from zvisiongenerator.utils.interactive import SkipSignal

    signal = SkipSignal()
    signal._running = True

    # Mock the byte read to return b"" (EOF) immediately
    mock_stdin = MagicMock()
    mock_stdin.fileno.return_value = 0

    with (
        patch.object(sys, "stdin", mock_stdin),
        patch("os.read", return_value=b""),
        patch("select.select", return_value=([0], [], [])),
        patch("termios.tcgetattr", return_value=[]),
        patch("termios.tcsetattr"),
        patch("tty.setcbreak"),
    ):
        signal._listen_unix()

    # No keys should have been dispatched (EOF is not a real key)
    assert signal.consume() is None


# ---------------------------------------------------------------------------
# SkipSignal isatty guard
# ---------------------------------------------------------------------------


class TestSkipSignalIsattyGuard:
    """SkipSignal.start() must check isatty() and handle fileno() failures."""

    def test_start_noop_when_not_tty(self):
        """start() should return early (no thread) when stdin is not a tty."""
        from zvisiongenerator.utils.interactive import SkipSignal

        sig = SkipSignal()
        with patch.object(sys, "stdin", new=io.StringIO("test")):
            sig.start()
            assert sig._thread is None, "Thread should NOT be started for non-tty"

    def test_start_noop_when_no_isatty(self):
        """start() should handle stdin with no isatty attribute."""
        from zvisiongenerator.utils.interactive import SkipSignal

        sig = SkipSignal()
        mock_stdin = MagicMock(spec=[])  # no isatty
        with patch.object(sys, "stdin", mock_stdin):
            sig.start()
            assert sig._thread is None

    def test_listen_unix_handles_fileno_failure(self):
        """_listen_unix should return gracefully if fileno() raises."""
        from zvisiongenerator.utils.interactive import SkipSignal

        sig = SkipSignal()
        sig._running = True
        mock_stdin = MagicMock()
        mock_stdin.fileno.side_effect = OSError("no fd")
        with patch.object(sys, "stdin", mock_stdin):
            # Should not raise
            sig._listen_unix()


class TestSkipSignalPending:
    def test_pending_reads_without_consuming(self):
        from zvisiongenerator.utils.interactive import SkipSignal

        signal = SkipSignal()
        assert signal.pending() is None
        signal.queue_action("quit")
        assert signal.pending() == "quit"
        assert signal.pending() == "quit"
        assert signal.consume() == "quit"
        assert signal.pending() is None

    @pytest.mark.parametrize("later", ["skip", "pause", "repeat"])
    def test_a_queued_quit_is_never_replaced(self, later):
        """A stopped job may hold no model; a key pressed after Quit must not turn the stop into a generation."""
        from zvisiongenerator.utils.interactive import SkipSignal

        signal = SkipSignal()
        signal.queue_action("quit")
        signal.queue_action(later)
        signal._on_key(later[0])

        assert signal.consume() == "quit"
        signal.queue_action(later)
        assert signal.consume() == later


class TestSkipSignalReview:
    """The review state: its own decision slot, separate from Pause."""

    @staticmethod
    def _wait_in_thread(signal):
        """Start wait_for_review on a thread; return (thread, result list) once the review is waiting."""
        import threading
        import time

        result: list[str] = []
        thread = threading.Thread(target=lambda: result.append(signal.wait_for_review()), daemon=True)
        thread.start()
        deadline = time.monotonic() + 1.0
        while not signal._reviewing and time.monotonic() < deadline:
            time.sleep(0.001)
        assert signal._reviewing
        return thread, result

    @pytest.mark.parametrize(("key", "decision"), [("y", "approve"), ("N", "discard"), ("r", "retake"), ("R", "retake")])
    def test_keys_decide_during_a_review(self, key, decision):
        from zvisiongenerator.utils.interactive import SkipSignal

        signal = SkipSignal()
        thread, result = self._wait_in_thread(signal)
        signal._on_key(key)
        thread.join(timeout=1.0)

        assert result == [decision]
        assert signal.pending() is None

    def test_retake_during_a_review_does_not_queue_a_repeat(self):
        from zvisiongenerator.utils.interactive import SkipSignal

        signal = SkipSignal()
        thread, result = self._wait_in_thread(signal)
        signal._on_key("r")
        thread.join(timeout=1.0)

        assert result == ["retake"]
        assert signal.pending() is None

    def test_a_retake_decision_is_accepted(self):
        from zvisiongenerator.utils.interactive import SkipSignal

        signal = SkipSignal()
        signal.begin_review()
        signal.set_review_decision("retake")

        assert signal.wait_for_review() == "retake"

    def test_q_quits_during_a_review_and_stays_queued(self):
        from zvisiongenerator.utils.interactive import SkipSignal

        signal = SkipSignal()
        thread, result = self._wait_in_thread(signal)
        signal._on_key("q")
        thread.join(timeout=1.0)

        assert result == ["quit"]
        assert signal.pending() == "quit"

    @pytest.mark.parametrize("key", ["p", "\r"])
    def test_other_keys_are_ignored_during_a_review(self, key):
        """Enter and the command keys neither decide nor queue anything, so a stray key cannot discard a render."""
        from zvisiongenerator.utils.interactive import SkipSignal

        signal = SkipSignal()
        thread, result = self._wait_in_thread(signal)
        signal._on_key(key)
        thread.join(timeout=0.1)

        assert thread.is_alive()
        assert result == []
        assert signal.pending() is None
        signal.set_review_decision("discard")
        thread.join(timeout=1.0)

    def test_first_decision_wins(self):
        """A decision set before the wait starts is not lost (the web can answer as soon as job_paused is published)."""
        from zvisiongenerator.utils.interactive import SkipSignal

        signal = SkipSignal()
        signal.set_review_decision("approve")
        signal.set_review_decision("discard")
        signal._on_key("n")

        assert signal.wait_for_review() == "approve"

    @pytest.mark.parametrize("decision", ["approve", "discard"])
    def test_web_decision_wakes_the_waiter(self, decision):
        from zvisiongenerator.utils.interactive import SkipSignal

        signal = SkipSignal()
        thread, result = self._wait_in_thread(signal)
        signal.set_review_decision(decision)
        thread.join(timeout=1.0)

        assert result == [decision]

    def test_unknown_web_decision_is_refused(self):
        from zvisiongenerator.utils.interactive import SkipSignal

        with pytest.raises(ValueError, match="Unknown review decision"):
            SkipSignal().set_review_decision("later")

    def test_queue_action_quit_wakes_the_waiter(self):
        from zvisiongenerator.utils.interactive import SkipSignal

        signal = SkipSignal()
        thread, result = self._wait_in_thread(signal)
        signal.queue_action("quit")
        thread.join(timeout=1.0)

        assert result == ["quit"]
        assert signal.pending() == "quit"

    def test_a_queued_quit_returns_at_once(self):
        from zvisiongenerator.utils.interactive import SkipSignal

        signal = SkipSignal()
        signal.queue_action("quit")

        assert signal.wait_for_review() == "quit"
        assert signal.pending() == "quit"

    def test_a_queued_skip_ends_the_review_without_an_upscale_and_stays_queued(self):
        """A Next queued before the review skips the image, as Next always does."""
        from zvisiongenerator.utils.interactive import SkipSignal

        signal = SkipSignal()
        signal.queue_action("skip")

        assert signal.wait_for_review() == "skip"
        assert signal.pending() == "skip"

    def test_a_decision_already_made_wins_over_a_queued_skip(self):
        from zvisiongenerator.utils.interactive import SkipSignal

        signal = SkipSignal()
        signal.queue_action("skip")
        signal.set_review_decision("approve")

        assert signal.wait_for_review() == "approve"

    @pytest.mark.parametrize("action", ["pause", "repeat"])
    def test_a_queued_pause_or_repeat_survives(self, action):
        from zvisiongenerator.utils.interactive import SkipSignal

        signal = SkipSignal()
        signal.queue_action(action)
        signal.set_review_decision("approve")

        assert signal.wait_for_review() == "approve"
        assert signal.pending() == action

    def test_review_does_not_use_the_pause_state(self):
        """Resume and any key end a Pause, never a review."""
        from zvisiongenerator.utils.interactive import SkipSignal

        signal = SkipSignal()
        thread, result = self._wait_in_thread(signal)
        signal.resume()
        signal._on_key("p")
        thread.join(timeout=0.1)

        assert thread.is_alive()
        assert not signal.is_waiting_for_resume()
        signal.set_review_decision("approve")
        thread.join(timeout=1.0)

    def test_a_decision_does_not_leak_into_the_next_review(self):
        from zvisiongenerator.utils.interactive import SkipSignal

        signal = SkipSignal()
        signal.set_review_decision("approve")
        assert signal.wait_for_review() == "approve"

        thread, result = self._wait_in_thread(signal)
        thread.join(timeout=0.1)
        assert thread.is_alive()
        signal.set_review_decision("discard")
        thread.join(timeout=1.0)
        assert result == ["discard"]


class TestSkipSignalStaleDecisions:
    """A decision that arrives after a review ended must not decide the next one."""

    @pytest.mark.parametrize("queued", ["skip", "quit"])
    def test_a_decision_after_an_early_return_does_not_decide_the_next_review(self, queued):
        import threading

        from zvisiongenerator.utils.interactive import SkipSignal

        signal = SkipSignal()
        signal.queue_action(queued)
        assert signal.wait_for_review() == queued

        signal.set_review_decision("approve")  # the web answered the review that just ended
        signal.consume()

        signal.begin_review()
        result: list[str] = []
        thread = threading.Thread(target=lambda: result.append(signal.wait_for_review()), daemon=True)
        thread.start()
        thread.join(timeout=0.05)

        assert thread.is_alive()
        assert result == []
        signal.set_review_decision("discard")
        thread.join(timeout=1.0)
        assert result == ["discard"]

    def test_an_answer_to_the_announcement_is_kept_once_the_review_begins(self):
        from zvisiongenerator.utils.interactive import SkipSignal

        signal = SkipSignal()
        signal.queue_action("quit")
        signal.wait_for_review()
        signal.consume()

        signal.begin_review()
        signal.set_review_decision("approve")

        assert signal.wait_for_review() == "approve"


class TestSkipSignalPauseAndQuit:
    """A Quit ends a pause, also one that starts after the Quit was queued."""

    def test_a_quit_queued_before_the_pause_returns_at_once(self):
        from zvisiongenerator.utils.interactive import SkipSignal

        signal = SkipSignal()
        signal.queue_action("quit")

        signal.wait_for_key()

        assert not signal.is_waiting_for_resume()
        assert signal.pending() == "quit"

    def test_a_quit_queued_during_the_pause_wakes_it(self):
        import threading
        import time

        from zvisiongenerator.utils.interactive import SkipSignal

        signal = SkipSignal()
        paused = threading.Thread(target=signal.wait_for_key, daemon=True)
        paused.start()
        deadline = time.monotonic() + 1.0
        while not signal.is_waiting_for_resume() and time.monotonic() < deadline:
            time.sleep(0.001)
        assert signal.is_waiting_for_resume()

        signal.queue_action("quit")
        paused.join(timeout=1.0)

        assert not paused.is_alive()
        assert signal.pending() == "quit"

    def test_other_queued_actions_do_not_end_a_pause(self):
        import threading
        import time

        from zvisiongenerator.utils.interactive import SkipSignal

        signal = SkipSignal()
        signal.queue_action("skip")
        paused = threading.Thread(target=signal.wait_for_key, daemon=True)
        paused.start()
        deadline = time.monotonic() + 1.0
        while not signal.is_waiting_for_resume() and time.monotonic() < deadline:
            time.sleep(0.001)
        paused.join(timeout=0.2)

        assert paused.is_alive()
        signal.resume()
        paused.join(timeout=1.0)
        assert not paused.is_alive()


class TestStdinIsInteractive:
    def test_follows_isatty(self, monkeypatch):
        from types import SimpleNamespace

        from zvisiongenerator.utils.interactive import stdin_is_interactive

        monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: True))
        assert stdin_is_interactive() is True
        monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: False))
        assert stdin_is_interactive() is False

    def test_false_without_isatty(self, monkeypatch):
        from zvisiongenerator.utils.interactive import stdin_is_interactive

        monkeypatch.setattr(sys, "stdin", MagicMock(spec=[]))
        assert stdin_is_interactive() is False


class TestSkipSignalReviewEdges:
    """Races and loop behaviour of the review state that the happy-path tests do not reach."""

    def test_a_quit_before_the_wait_starts_wins_over_a_decision(self):
        from zvisiongenerator.utils.interactive import SkipSignal

        signal = SkipSignal()
        signal.set_review_decision("approve")
        signal.queue_action("quit")

        assert signal.wait_for_review() == "quit"
        assert signal.pending() == "quit"
        assert signal._review_decision is None

    def test_the_wait_polls_with_a_timeout_so_ctrl_c_stays_responsive(self):
        """The waiter must never block without a timeout: Windows only delivers Ctrl-C between waits."""
        from zvisiongenerator.utils.interactive import SkipSignal

        signal = SkipSignal()
        timeouts: list[float | None] = []
        real_wait = signal._review_event.wait

        def _spy(timeout=None):
            timeouts.append(timeout)
            if len(timeouts) == 3:
                signal.set_review_decision("approve")
            return real_wait(timeout=0.001)

        signal._review_event = MagicMock(wait=_spy, set=signal._review_event.set, clear=signal._review_event.clear)

        assert signal.wait_for_review() == "approve"
        assert len(timeouts) >= 3
        assert all(t is not None and 0 < t <= 1.0 for t in timeouts)

    def test_an_interrupt_during_the_wait_leaves_the_signal_reusable(self):
        import threading

        from zvisiongenerator.utils.interactive import SkipSignal

        signal = SkipSignal()
        signal._review_event = MagicMock(wait=MagicMock(side_effect=KeyboardInterrupt), set=MagicMock(), clear=MagicMock())

        with pytest.raises(KeyboardInterrupt):
            signal.wait_for_review()

        assert signal._reviewing is False
        signal._review_event = threading.Event()
        signal.begin_review()
        signal.set_review_decision("approve")
        assert signal.wait_for_review() == "approve"

    @pytest.mark.parametrize("key", ["y", "Y", "\r"])
    def test_review_keys_do_nothing_outside_a_review(self, key):
        from zvisiongenerator.utils.interactive import SkipSignal

        signal = SkipSignal()
        signal._on_key(key)

        assert signal.pending() is None
        assert signal._review_decision is None

    def test_command_keys_still_queue_outside_a_review(self):
        """The review branch must not change Next, Quit, Pause and Repeat."""
        from zvisiongenerator.utils.interactive import SkipSignal

        for key, action in (("n", "skip"), ("p", "pause"), ("r", "repeat"), ("q", "quit")):
            signal = SkipSignal()
            signal._on_key(key)
            assert signal.consume() == action

    def test_a_key_press_ends_a_pause_but_not_a_review(self):
        """Pause keeps its any-key resume, and a review keeps its own decision slot beside it."""
        import threading
        import time

        from zvisiongenerator.utils.interactive import SkipSignal

        signal = SkipSignal()
        paused = threading.Thread(target=signal.wait_for_key, daemon=True)
        paused.start()
        deadline = time.monotonic() + 1.0
        while not signal.is_waiting_for_resume() and time.monotonic() < deadline:
            time.sleep(0.001)
        assert signal.is_waiting_for_resume()
        signal._on_key("x")
        paused.join(timeout=1.0)
        assert not paused.is_alive()
        assert signal._review_decision is None


class TestSkipSignalDecisionTexts:
    """A decision can carry a prompt and a scene (a retake's, or an approve's for the next part), kept with it under the same latch."""

    def test_a_retake_prompt_is_taken_once_with_the_decision(self):
        signal = SkipSignal()
        signal.begin_review()
        signal.set_review_decision("retake", prompt="She turns.")

        assert signal.wait_for_review() == "retake"
        assert signal.take_texts() == DecisionTexts("She turns.", None)
        assert signal.take_texts() == DecisionTexts()

    def test_a_plain_retake_keeps_the_text(self):
        signal = SkipSignal()
        signal.begin_review()
        signal.set_review_decision("retake")

        assert signal.wait_for_review() == "retake"
        assert signal.take_texts() == DecisionTexts()

    def test_the_first_decision_wins_and_a_later_retake_prompt_is_not_kept(self):
        signal = SkipSignal()
        signal.begin_review()
        signal.set_review_decision("approve")
        signal.set_review_decision("retake", prompt="Too late.")

        assert signal.wait_for_review() == "approve"
        assert signal.take_texts() == DecisionTexts()

    def test_a_retake_prompt_after_the_review_closed_is_not_kept(self):
        signal = SkipSignal()
        signal.begin_review()
        signal.set_review_decision("discard")
        signal.wait_for_review()
        signal.set_review_decision("retake", prompt="Too late.")

        assert signal.take_texts() == DecisionTexts()

    def test_begin_review_clears_a_prompt_nobody_took(self):
        signal = SkipSignal()
        signal.begin_review()
        signal.set_review_decision("retake", prompt="Left over.")
        signal.wait_for_review()
        signal.begin_review()

        assert signal.take_texts() == DecisionTexts()

    def test_quit_during_the_wait_returns_quit_and_no_prompt(self):
        signal = SkipSignal()
        signal.begin_review()
        signal.queue_action("quit")

        assert signal.wait_for_review() == "quit"
        assert signal.take_texts() == DecisionTexts()

    def test_an_approve_carries_its_text_like_a_retake(self):
        signal = SkipSignal()
        signal.begin_review()
        signal.set_review_decision("approve", prompt="She turns.")

        assert signal.wait_for_review() == "approve"
        assert signal.take_texts() == DecisionTexts("She turns.", None)
        assert signal.take_texts() == DecisionTexts()

    def test_a_blank_text_is_kept_as_blank_and_not_as_none(self):
        signal = SkipSignal()
        signal.begin_review()
        signal.set_review_decision("approve", prompt="")

        signal.wait_for_review()
        assert signal.take_texts() == DecisionTexts("", None)

    def test_a_scene_travels_with_the_prompt_in_one_value_taken_once(self):
        signal = SkipSignal()
        signal.begin_review()
        signal.set_review_decision("retake", prompt="She turns.", scene="A beach.")

        assert signal.wait_for_review() == "retake"
        assert signal.take_texts() == DecisionTexts("She turns.", "A beach.")
        assert signal.take_texts() == DecisionTexts()

    def test_a_scene_alone_and_a_blank_scene_are_kept(self):
        signal = SkipSignal()
        signal.begin_review()
        signal.set_review_decision("approve", scene="")

        signal.wait_for_review()
        assert signal.take_texts() == DecisionTexts(None, "")

    def test_the_first_decision_wins_and_a_later_scene_is_not_kept(self):
        signal = SkipSignal()
        signal.begin_review()
        signal.set_review_decision("approve")
        signal.set_review_decision("retake", prompt="Too late.", scene="Too late.")

        assert signal.wait_for_review() == "approve"
        assert signal.take_texts() == DecisionTexts()

    def test_a_scene_after_the_review_closed_is_not_kept(self):
        signal = SkipSignal()
        signal.begin_review()
        signal.set_review_decision("discard")
        signal.wait_for_review()
        signal.set_review_decision("retake", scene="Too late.")

        assert signal.take_texts() == DecisionTexts()

    def test_begin_review_clears_texts_nobody_took(self):
        signal = SkipSignal()
        signal.begin_review()
        signal.set_review_decision("retake", prompt="Left over.", scene="Left over.")
        signal.wait_for_review()
        signal.begin_review()

        assert signal.take_texts() == DecisionTexts()


class TestSkipSignalEditNextKey:
    """The ``e`` key approves and asks for the next part's text, only in a review that has a next part."""

    @staticmethod
    def _signal(**options):
        from zvisiongenerator.utils.interactive import SkipSignal
        from zvisiongenerator.utils.live_line import LiveLine

        signal = SkipSignal(live_line=MagicMock(spec=LiveLine))
        signal.begin_review(**options)
        signal._reviewing = True
        return signal

    def test_e_decides_approve_edit_when_the_review_edits_the_next_part(self):
        signal = self._signal(edits_next=True)

        signal._on_key("e")

        assert signal._review_decision == "approve_edit"
        assert signal.wait_for_review() == "approve_edit"

    def test_the_capital_key_does_the_same(self):
        signal = self._signal(edits_next=True)

        signal._on_key("E")

        assert signal._review_decision == "approve_edit"

    def test_e_is_ignored_in_a_review_without_a_next_part(self):
        signal = self._signal()

        assert signal._on_key("e") is False
        assert signal._review_decision is None
        signal._live_line.message.assert_not_called()

    def test_e_hands_the_terminal_over_for_the_next_part_text(self):
        assert self._signal(edits_next=True, asks_prompt=True)._on_key("e") is True

    def test_e_hands_the_terminal_over_whether_or_not_the_review_asks_for_a_retake_prompt(self):
        assert self._signal(edits_next=True)._on_key("e") is True

    def test_e_after_the_decision_is_made_decides_nothing(self):
        signal = self._signal(edits_next=True, asks_prompt=True)
        signal.set_review_decision("discard")

        assert signal._on_key("e") is False
        assert signal._review_decision == "discard"

    def test_the_next_review_without_the_flag_ignores_e_again(self):
        signal = self._signal(edits_next=True)
        signal.begin_review()

        signal._on_key("e")

        assert signal._review_decision is None


class TestSkipSignalReviewMessages:
    """``begin_review`` sets the messages the y and n keys print; the defaults are the image review's."""

    @staticmethod
    def _signal():
        from zvisiongenerator.utils.interactive import SkipSignal
        from zvisiongenerator.utils.live_line import LiveLine

        return SkipSignal(live_line=MagicMock(spec=LiveLine))

    def _printed(self, key, **messages):
        """Return what the *key* prints in a review opened with *messages*."""
        signal = self._signal()
        signal.begin_review(**messages)
        signal._reviewing = True
        signal._on_key(key)
        signal._live_line.message.assert_called_once()
        return signal._live_line.message.call_args.args[0]

    def test_the_defaults_give_each_key_its_own_message(self):
        approved, declined = self._printed("y"), self._printed("n")

        assert approved and declined and approved != declined

    @pytest.mark.parametrize(("key", "expected"), [("y", "approved clip"), ("n", "dropped clip")])
    def test_the_keys_print_the_messages_given(self, key, expected):
        assert self._printed(key, approved="approved clip", declined="dropped clip") == expected

    def test_the_next_review_without_messages_is_back_to_the_defaults(self):
        signal = self._signal()
        signal.begin_review(approved="approved clip", declined="dropped clip")
        signal.begin_review()
        signal._reviewing = True
        signal._on_key("n")

        signal._live_line.message.assert_called_once_with(self._printed("n"))

    def test_the_retake_message_does_not_change(self):
        assert self._printed("r", approved="a", declined="d") == self._printed("r")


class TestSkipSignalReadLine:
    """``read_line`` and ``read_lines`` ask in the terminal with the key listener stopped, and starts it again afterwards."""

    @staticmethod
    def _listening_signal():
        from zvisiongenerator.utils.interactive import SkipSignal
        from zvisiongenerator.utils.live_line import LiveLine

        signal = SkipSignal(live_line=MagicMock(spec=LiveLine))
        signal._running = True
        signal._stop_listener = MagicMock()
        signal._start_listener = MagicMock()
        return signal

    def test_it_asks_with_the_listener_stopped_and_starts_it_again_keeping_the_queued_action(self):
        signal = self._listening_signal()
        signal.queue_action("pause")
        order: list[str] = []
        signal._stop_listener.side_effect = lambda: order.append("stop")
        signal._start_listener.side_effect = lambda: order.append("start")

        def _ask(text):
            order.append(f"ask:{text}")
            return "new text"

        with patch("builtins.input", _ask):
            assert signal.read_line("Prompt: ") == "new text"

        assert order == ["stop", "ask:Prompt: ", "start"]
        assert signal.pending() == "pause"

    def test_read_lines_asks_in_order_with_one_stop_and_one_start(self):
        signal = self._listening_signal()
        order: list[str] = []
        signal._stop_listener.side_effect = lambda: order.append("stop")
        signal._start_listener.side_effect = lambda: order.append("start")
        answers = iter(["first", "second"])

        def _ask(text):
            order.append(f"ask:{text}")
            return next(answers)

        with patch("builtins.input", _ask):
            assert signal.read_lines("a: ", "b: ") == ("first", "second")

        assert order == ["stop", "ask:a: ", "ask:b: ", "start"]

    def test_read_lines_gives_blank_for_ctrl_d_on_either_question(self):
        signal = self._listening_signal()
        typed = iter(["first", EOFError()])

        def _ask(_text):
            value = next(typed)
            if isinstance(value, Exception):
                raise value
            return value

        with patch("builtins.input", _ask), patch("builtins.print"):
            assert signal.read_lines("a: ", "b: ") == ("first", "")

        signal._start_listener.assert_called_once_with()

    def test_read_line_is_the_first_answer_of_read_lines(self):
        signal = self._listening_signal()

        with patch.object(type(signal), "read_lines", return_value=("answer",)) as asked:
            assert signal.read_line("Prompt: ") == "answer"

        asked.assert_called_once_with("Prompt: ")

    @pytest.mark.parametrize("typed", [EOFError(), ""], ids=["ctrl-d", "enter"])
    def test_ctrl_d_and_enter_alone_both_return_blank_and_start_the_listener_again(self, typed):
        signal = self._listening_signal()

        def _ask(_text):
            if isinstance(typed, Exception):
                raise typed
            return typed

        with patch("builtins.input", _ask), patch("builtins.print"):
            assert signal.read_line("Prompt: ") == ""

        signal._start_listener.assert_called_once_with()

    @pytest.mark.parametrize("error", [KeyboardInterrupt(), OSError("gone")], ids=["ctrl-c", "error"])
    def test_after_an_error_or_ctrl_c_the_listener_stays_stopped(self, error):
        signal = self._listening_signal()

        def _ask(_text):
            raise error

        with patch("builtins.input", _ask), pytest.raises(type(error)):
            signal.read_line("Prompt: ")

        signal._stop_listener.assert_called_once_with()
        signal._start_listener.assert_not_called()

    def test_a_listener_that_was_not_running_is_not_started(self):
        signal = self._listening_signal()
        signal._running = False

        with patch("builtins.input", return_value="text"):
            assert signal.read_line("Prompt: ") == "text"

        signal._start_listener.assert_not_called()

    def test_stopping_the_listener_joins_it_and_restores_the_terminal(self):
        from zvisiongenerator.utils.interactive import SkipSignal

        signal = SkipSignal()
        signal._running = True
        thread = MagicMock()
        signal._thread = thread
        signal._restore_terminal = MagicMock()

        signal._stop_listener()

        assert signal._running is False
        thread.join.assert_called_once()
        signal._restore_terminal.assert_called_once_with()
        assert signal._thread is None

    @pytest.mark.parametrize("platform", ["linux", "win32"])
    def test_starting_the_listener_again_keeps_a_queued_action_on_both_listeners(self, platform):
        import threading

        from zvisiongenerator.utils.interactive import SkipSignal

        signal = SkipSignal()
        signal.queue_action("skip")
        started = threading.Event()
        with patch.object(sys, "platform", platform), patch.object(SkipSignal, "_listen_unix", lambda self: started.set()), patch.object(SkipSignal, "_listen_windows", lambda self: started.set()):
            signal._start_listener()
            assert started.wait(timeout=1.0)
            signal._thread.join(timeout=1.0)

        assert signal.pending() == "skip"


@pytest.mark.skipif(sys.platform == "win32", reason="needs a pseudo-terminal")
class TestSkipSignalReadLineOnAPseudoTerminal:
    """The real listener and the real terminal modes, on a pseudo-terminal, as the command-line review uses them."""

    @pytest.fixture
    def terminal(self, monkeypatch):
        import os
        import pty
        import termios

        master, slave = pty.openpty()
        reader = os.fdopen(os.dup(slave), "r")
        writer = os.fdopen(os.dup(slave), "w", buffering=1)
        monkeypatch.setattr(sys, "stdin", reader)
        monkeypatch.setattr(sys, "stdout", writer)
        yield SimpleNamespace(master=master, slave=slave, original=termios.tcgetattr(slave))
        reader.close()
        writer.close()
        os.close(master)
        os.close(slave)

    @staticmethod
    def _stop(signal) -> None:
        """Stop the signal and wait for its listener, so it is gone before the pseudo-terminal closes."""
        thread = signal._thread
        signal.stop()
        if thread is not None:
            thread.join(timeout=3.0)

    @staticmethod
    def _decide(signal, terminal, key: bytes) -> str:
        import os
        import threading
        import time

        result: list[str] = []
        signal.begin_review()
        thread = threading.Thread(target=lambda: result.append(signal.wait_for_review()), daemon=True)
        thread.start()
        deadline = time.monotonic() + 2.0
        while not signal._reviewing and time.monotonic() < deadline:
            time.sleep(0.005)
        time.sleep(0.3)  # the listener has to be in cbreak mode before the key arrives
        os.write(terminal.master, key)
        thread.join(timeout=3.0)
        assert not thread.is_alive()
        return result[0]

    @staticmethod
    def _ask(signal, terminal, keys: bytes) -> str:
        import os
        import threading
        import time

        result: list[str] = []
        thread = threading.Thread(target=lambda: result.append(signal.read_line("New prompt: ")), daemon=True)
        thread.start()
        deadline = time.monotonic() + 3.0
        while signal._thread is not None and time.monotonic() < deadline:
            time.sleep(0.005)
        os.write(terminal.master, keys)
        thread.join(timeout=3.0)
        assert not thread.is_alive()
        return result[0]

    def test_a_key_press_still_works_after_the_question(self, terminal):
        keys, expected = b"a new prompt\n", "a new prompt"
        import termios

        from zvisiongenerator.utils.interactive import SkipSignal
        from zvisiongenerator.utils.live_line import LiveLine

        signal = SkipSignal(live_line=LiveLine(stream=io.StringIO()))
        signal.start()
        try:
            assert self._decide(signal, terminal, b"r") == "retake"
            signal.queue_action("pause")
            assert self._ask(signal, terminal, keys) == expected
            assert signal.pending() == "pause"
            assert self._decide(signal, terminal, b"y") == "approve"
        finally:
            self._stop(signal)

        assert termios.tcgetattr(terminal.slave) == terminal.original

    def test_ctrl_c_during_the_question_leaves_the_terminal_in_its_normal_mode(self, terminal):
        import termios

        from zvisiongenerator.utils.interactive import SkipSignal
        from zvisiongenerator.utils.live_line import LiveLine

        signal = SkipSignal(live_line=LiveLine(stream=io.StringIO()))
        signal.start()
        try:
            with patch("builtins.input", side_effect=KeyboardInterrupt), pytest.raises(KeyboardInterrupt):
                signal.read_line("New prompt: ")
            assert termios.tcgetattr(terminal.slave) == terminal.original
        finally:
            self._stop(signal)

        assert termios.tcgetattr(terminal.slave) == terminal.original


class TestSkipSignalRetakeHandover:
    """A retake in a review that asks for a prompt hands the terminal over inside the listener thread."""

    @staticmethod
    def _signal(*, asks_prompt: bool):
        from zvisiongenerator.utils.interactive import SkipSignal
        from zvisiongenerator.utils.live_line import LiveLine

        signal = SkipSignal(live_line=MagicMock(spec=LiveLine))
        signal.begin_review(asks_prompt=asks_prompt)
        signal._reviewing = True
        return signal

    def test_r_hands_the_terminal_over_when_the_review_asks_for_a_prompt(self):
        signal = self._signal(asks_prompt=True)

        assert signal._on_key("r") is True
        assert signal._review_decision == "retake"

    @pytest.mark.parametrize("key", ["y", "n", "q", "x"])
    def test_other_keys_keep_the_listener_reading(self, key):
        assert self._signal(asks_prompt=True)._on_key(key) is False

    def test_r_keeps_the_listener_reading_when_the_review_asks_for_no_prompt(self):
        signal = self._signal(asks_prompt=False)

        assert signal._on_key("r") is False
        assert signal._review_decision == "retake"

    def test_r_after_the_decision_is_made_hands_nothing_over(self):
        signal = self._signal(asks_prompt=True)
        signal.set_review_decision("approve")

        assert signal._on_key("r") is False

    def test_the_next_review_without_the_flag_is_back_to_keeping_the_listener_reading(self):
        signal = self._signal(asks_prompt=True)
        signal.begin_review()
        signal._reviewing = True

        assert signal._on_key("r") is False

    def test_the_unix_listener_reads_nothing_after_the_handing_key(self):
        from zvisiongenerator.utils.interactive import SkipSignal

        signal = SkipSignal()
        signal.begin_review(asks_prompt=True)
        signal._reviewing = True
        signal._running = True
        mock_stdin = MagicMock()
        mock_stdin.fileno.return_value = 0

        with (
            patch.object(sys, "stdin", mock_stdin),
            patch("os.read", side_effect=[b"r", b"q"]) as read,
            patch("select.select", return_value=([0], [], [])),
            patch("termios.tcgetattr", return_value=[]),
            patch("termios.tcsetattr"),
            patch("tty.setcbreak"),
        ):
            signal._listen_unix()

        assert read.call_count == 1
        assert signal.pending() is None

    def test_the_windows_listener_reads_nothing_after_the_handing_key(self):
        from zvisiongenerator.utils.interactive import SkipSignal

        signal = SkipSignal()
        signal.begin_review(asks_prompt=True)
        signal._reviewing = True
        signal._running = True
        keys = [b"r", b"q"]
        fake_msvcrt = SimpleNamespace(kbhit=lambda: bool(keys), getch=lambda: keys.pop(0))

        with patch.dict(sys.modules, {"msvcrt": fake_msvcrt}):
            signal._listen_windows()

        assert keys == [b"q"]
        assert signal.pending() is None


# What a real pseudo-terminal child does: listen, wait for a review that asks for a prompt, read the answer, wait for a second review.
_RETAKE_CHILD = """
import json, os, sys, termios

sys.path.insert(0, sys.argv[1])
from zvisiongenerator.utils.interactive import SkipSignal

out = open(sys.argv[2], "w")


def log(**kw):
    out.write(json.dumps(kw) + "\\n")
    out.flush()


signal = SkipSignal()
signal.start()
signal.queue_action("pause")
signal.begin_review(approved="ok", declined="dropped", asks_prompt=True)
open(sys.argv[3], "w").close()
decision = signal.wait_for_review()
log(decision=decision)
answer = signal.read_line("New prompt: ")
log(answer=answer, pending=signal.pending())
signal.begin_review()
open(sys.argv[4], "w").close()
log(decision2=signal.wait_for_review(), pending=signal.pending())
signal.stop()
log(normal=termios.tcgetattr(0)[3] & termios.ECHO != 0)
"""


@pytest.mark.skipif(sys.platform == "win32", reason="needs a pseudo-terminal")
class TestSkipSignalRetakeOnARealTerminal:
    """The retake question in a child process on a pseudo-terminal, with text typed at once, soon and late after the ``r``."""

    @staticmethod
    def _run(tmp_path, steps: list[tuple[float, bytes]]) -> list[dict]:
        """Run the child, send *steps* (a pause, then bytes) once its review is announced; return what it logged."""
        import contextlib
        import json
        import os
        import pty
        import time

        from tests._paths import REPO_ROOT

        script = tmp_path / "child.py"
        script.write_text(_RETAKE_CHILD, encoding="utf-8")
        log = tmp_path / "log.jsonl"
        ready, ready2 = tmp_path / "ready", tmp_path / "ready2"
        pid, master = pty.fork()
        if pid == 0:
            os.execv(sys.executable, [sys.executable, str(script), str(REPO_ROOT), str(log), str(ready), str(ready2)])
        try:

            def _wait(path, timeout=20.0) -> bool:
                deadline = time.monotonic() + timeout
                while not path.exists() and time.monotonic() < deadline:
                    time.sleep(0.01)
                return path.exists()

            assert _wait(ready)
            time.sleep(0.5)  # the listener is in cbreak mode
            for pause, keys in steps:
                time.sleep(pause)
                os.write(master, keys)
            assert _wait(ready2), "the child never reached its second review"
            time.sleep(0.3)
            os.write(master, b"y")
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline and (not log.exists() or "normal" not in log.read_text()):
                time.sleep(0.02)
            return [json.loads(line) for line in log.read_text().splitlines()]
        finally:
            os.close(master)
            with contextlib.suppress(ChildProcessError, ProcessLookupError):
                os.kill(pid, 9)
                os.waitpid(pid, 0)

    @pytest.mark.parametrize("delay", [0.0, 0.15], ids=["0ms", "150ms"])
    def test_text_typed_after_r_is_the_answer_and_never_a_key(self, tmp_path, delay):
        records = self._run(tmp_path, [(0.0, b"r"), (delay, b"quit it\n")])

        assert records[0] == {"decision": "retake"}
        assert records[1] == {"answer": "quit it", "pending": "pause"}
        assert records[2] == {"decision2": "approve", "pending": "pause"}
        assert records[3] == {"normal": True}

    def test_text_typed_in_one_burst_with_the_r_is_the_answer_too(self, tmp_path):
        records = self._run(tmp_path, [(0.0, b"rquit it\n")])

        assert records[1] == {"answer": "quit it", "pending": "pause"}
        assert records[2] == {"decision2": "approve", "pending": "pause"}

    def test_arrow_keys_edit_the_answer_instead_of_entering_it(self, tmp_path):
        pytest.importorskip("readline")
        records = self._run(tmp_path, [(0.0, b"r"), (0.6, b"abc\x1b[D\x1b[DX\x1b[C\x1b[A\n")])

        assert records[1] == {"answer": "aXbc", "pending": "pause"}
        assert records[2] == {"decision2": "approve", "pending": "pause"}
