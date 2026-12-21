"""Handle interactive skip/quit signals during generation."""

from __future__ import annotations

import contextlib
import os
import sys
import threading
from dataclasses import dataclass

from zvisiongenerator.utils.live_line import LiveLine, shared_line


def stdin_is_interactive() -> bool:
    """Return whether stdin is a terminal that can deliver key presses."""
    return hasattr(sys.stdin, "isatty") and sys.stdin.isatty()


@dataclass(frozen=True)
class DecisionTexts:
    """The texts that came with a review decision; ``None`` keeps a text.

    Attributes:
        prompt: A retake's edited action, or an approve's text for the next part.
        scene: The scene for the part under review (a retake) or the next part (an approve) and every later part.
    """

    prompt: str | None = None
    scene: str | None = None


class SkipSignal:
    _DEFAULT_APPROVED_MESSAGE = "✔  [y] approved — upscaling."
    _DEFAULT_DECLINED_MESSAGE = "✖  [n] discarded."
    _LISTENER_JOIN_SECONDS = 2.0
    _INTERRUPT_ACTIONS = frozenset({"skip", "quit"})
    _KNOWN_ACTIONS = frozenset({"skip", "quit", "pause", "repeat"})
    _REVIEW_DECISIONS = frozenset({"approve", "retake", "discard"})
    _REVIEW_POLL_SECONDS = 0.2

    def __init__(self, live_line: LiveLine | None = None):
        """Create the signal.

        Args:
            live_line: The console line key messages are printed through, which ends an unfinished progress line first; the
                process console's when ``None``.
        """
        self._live_line = live_line or shared_line()
        self._action = None
        self._lock = threading.Lock()
        self._running = False
        self._thread = None
        self._old_settings = None
        self._terminal_lock = threading.Lock()
        self._waiting_for_resume = False
        self._resume_event = threading.Event()
        self._reviewing = False
        self._review_decision: str | None = None
        self._review_open = True
        self._review_event = threading.Event()
        self._decision_texts = DecisionTexts()
        self._asks_prompt = False
        self._edits_next = False
        self._stdin_handed_over = False
        self._approved_message = self._DEFAULT_APPROVED_MESSAGE
        self._declined_message = self._DEFAULT_DECLINED_MESSAGE

    def start(self):
        if not stdin_is_interactive():
            return  # Don't start listener in non-interactive contexts
        with self._lock:
            self._action = None
        self._start_listener()

    def _start_listener(self) -> None:
        """Start the key listener thread, keeping any queued action."""
        self._running = True
        with self._lock:
            self._stdin_handed_over = False
        self._thread = threading.Thread(target=self._listen, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        self._restore_terminal()

    def reset(self):
        with self._lock:
            self._action = None

    def check(self) -> bool:
        with self._lock:
            return self._action in self._INTERRUPT_ACTIONS

    def pending(self) -> str | None:
        """Return the queued action without consuming it."""
        with self._lock:
            return self._action

    def consume(self) -> str | None:
        with self._lock:
            action = self._action
            self._action = None
            return action

    def queue_action(self, action: str) -> None:
        normalized = action.strip().lower()
        if normalized not in self._KNOWN_ACTIONS:
            raise ValueError(f"Unknown action '{action}'.")
        with self._lock:
            self._set_action(normalized)
        if normalized == "quit":
            self._review_event.set()
            self._resume_event.set()

    def _set_action(self, action: str) -> None:
        """Queue *action*, unless a quit is already queued: a requested quit is never replaced (call with the lock held)."""
        if self._action != "quit":
            self._action = action

    def resume(self) -> None:
        with self._lock:
            if not self._waiting_for_resume:
                return
            self._resume_event.set()

    def is_waiting_for_resume(self) -> bool:
        with self._lock:
            return self._waiting_for_resume

    def wait_for_key(self):
        """Block until a key press or :meth:`resume`; return at once when a Quit is queued, and wake on one (it stays queued)."""
        with self._lock:
            if self._action == "quit":
                return
            self._waiting_for_resume = True
            self._resume_event.clear()
        self._resume_event.wait()
        with self._lock:
            self._waiting_for_resume = False

    def set_review_decision(self, decision: str, *, prompt: str | None = None, scene: str | None = None) -> None:
        """Record the decision of a review (``"approve"``, ``"retake"`` or ``"discard"``) and wake the waiter; the first decision wins.

        Args:
            decision: The decision.
            prompt: The text that comes with the decision, kept for :meth:`take_texts`: a retake's edited prompt or an approve's
                text for the next part; ``None`` keeps the text. Which decision may carry text, and whether it may be blank, is up
                to the caller.
            scene: The scene that comes with a retake or an approve, kept for :meth:`take_texts` like *prompt*; ``None`` keeps it.

        Raises:
            ValueError: If *decision* is not ``"approve"``, ``"retake"`` or ``"discard"``.
        """
        if decision not in self._REVIEW_DECISIONS:
            raise ValueError(f"Unknown review decision '{decision}'.")
        with self._lock:
            if not self._review_open or self._review_decision is not None:
                return
            self._review_decision = decision
            self._decision_texts = DecisionTexts(prompt, scene)
        self._review_event.set()

    def take_texts(self) -> DecisionTexts:
        """Return the texts that came with the decision and forget them; a text that was not given is ``None``."""
        with self._lock:
            texts = self._decision_texts
            self._decision_texts = DecisionTexts()
            return texts

    def begin_review(
        self,
        *,
        approved: str = _DEFAULT_APPROVED_MESSAGE,
        declined: str = _DEFAULT_DECLINED_MESSAGE,
        asks_prompt: bool = False,
        edits_next: bool = False,
    ) -> None:
        """Open the review to decisions; call it before announcing the review, so an answer to the announcement is kept.

        A review closes when :meth:`wait_for_review` ends, so a decision arriving after that cannot decide the next one.

        Args:
            approved: The message shown when the ``y`` key approves.
            declined: The message shown when the ``n`` key declines.
            asks_prompt: Whether the caller asks for a new prompt with :meth:`read_lines` after a retake. The ``r`` key then
                hands the terminal over: the key listener reads nothing more, so nothing typed after ``r`` can act as a key,
                and :meth:`read_lines` must follow (it starts the listener again).
            edits_next: Whether the ``e`` key approves and lets the caller ask for the next part's text with :meth:`read_lines`.
                The key hands the terminal over like ``r``, so the caller must ask; without *edits_next* the key is ignored.
        """
        with self._lock:
            self._review_open = True
            self._decision_texts = DecisionTexts()
            self._approved_message = approved
            self._declined_message = declined
            self._asks_prompt = asks_prompt
            self._edits_next = edits_next

    def wait_for_review(self) -> str:
        """Block until the review is decided and return ``"approve"``, ``"approve_edit"``, ``"retake"``, ``"discard"``, ``"skip"`` or ``"quit"``.

        ``"approve_edit"`` is the ``e`` key and comes only after :meth:`begin_review` with ``edits_next``.

        A Quit or Skip (Next) queued before the review returns at once and stays queued for the runner to consume (a
        decision already made wins over a Skip); a Skip ends the review without an upscale. A queued Pause or Repeat stays queued and takes effect after the
        item, whichever way the review ends. The wait polls with a short timeout so Ctrl-C stays responsive on every
        platform.
        """
        with self._lock:
            self._review_open = True
        try:
            with self._lock:
                if self._action == "quit":
                    return "quit"
                if self._action == "skip" and self._review_decision is None:
                    return "skip"
                self._reviewing = True
            while True:
                with self._lock:
                    if self._action == "quit":
                        return "quit"
                    if self._review_decision is not None:
                        return self._review_decision
                    self._review_event.clear()
                self._review_event.wait(timeout=self._REVIEW_POLL_SECONDS)
        finally:
            with self._lock:
                self._reviewing = False
                self._review_decision = None
                self._review_open = False
            self._review_event.clear()

    def _on_review_key(self, ch: str) -> str | None:
        """Map a key pressed during a review to a decision or Quit; return the message to show (call with the lock held)."""
        if self._review_decision is not None:
            return None
        if ch == "y":
            self._review_decision = "approve"
            self._review_event.set()
            return self._approved_message
        if ch == "n":
            self._review_decision = "discard"
            self._review_event.set()
            return self._declined_message
        if ch == "e" and self._edits_next:
            self._review_decision = "approve_edit"
            self._stdin_handed_over = True
            self._review_event.set()
            return "✔  [e] approved — edit the next part."
        if ch == "r":
            self._review_decision = "retake"
            self._stdin_handed_over = self._asks_prompt
            self._review_event.set()
            return "🔁  [r] retake — rendering again with a new seed."
        if ch == "q":
            self._set_action("quit")
            self._review_event.set()
            return "⏹  [q] quit."
        return None

    def _on_key(self, ch) -> bool:
        """Handle a key press; return whether the listener must stop reading, because a retake hands the terminal over."""
        msg = None
        with self._lock:
            if self._reviewing:
                msg = self._on_review_key(ch.lower())
            elif self._waiting_for_resume:
                self._resume_event.set()
                return False
            else:
                msg = self._on_command_key(ch.lower())
            handed_over = self._stdin_handed_over

        if msg:
            self._live_line.message(msg)
        return handed_over

    def _on_command_key(self, ch: str) -> str | None:
        """Queue the action for a command key and return the message to show (call with the lock held)."""
        if self._action == "quit" and ch in ("n", "p", "r"):
            return "⏹  quit already queued."
        if ch == "n":
            self._set_action("skip")
            return "⏭  [n] skip — queued, takes effect after current step."
        if ch == "q":
            self._set_action("quit")
            return "⏹  [q] quit — queued, takes effect after current step."
        if ch == "p":
            self._set_action("pause")
            return "⏸  [p] pause — queued, takes effect after the current item."
        if ch == "r":
            self._set_action("repeat")
            return "♻  [r] repeat — queued, takes effect after the current item."
        return None

    def read_line(self, text: str) -> str:
        """Ask a question in the terminal and return the answer; ``""`` on Enter alone and on Ctrl-D (see :meth:`read_lines`)."""
        return self.read_lines(text)[0]

    def read_lines(self, *questions: str) -> tuple[str, ...]:
        """Ask the questions in the terminal, in order, and return the answers; ``""`` for an answer of Enter alone and for Ctrl-D.

        The key listener is stopped once for all the questions and started again after the last, with any queued action kept, so
        nothing typed between the questions can act as a key. After a retake in a review begun with ``asks_prompt`` the listener
        has already stopped reading, in the thread that saw the ``r``, so text typed straight after it waits in the terminal and is
        part of the first answer, never a key. Arrow keys edit the answer where the platform has ``readline``. After an error or
        Ctrl-C the listener stays stopped and the terminal in its normal mode.

        Args:
            *questions: The questions, each printed on a fresh row.
        """
        was_listening = self._running
        self._stop_listener()
        self._live_line.end()
        # After the listener has handed the terminal back: editline (macOS) reads the terminal mode when it loads and never edits
        # the line if echo is off then.
        with contextlib.suppress(ImportError):
            import readline  # noqa: F401 - makes input() edit the line, so arrow keys do not end up in the answer

        answers: list[str] = []
        for text in questions:
            try:
                answers.append(input(text))
            except EOFError:
                answers.append("")
                print(file=sys.stdout)  # Ctrl-D leaves the cursor on the question's row
        if was_listening:
            self._start_listener()
        return tuple(answers)

    def _stop_listener(self) -> None:
        """Stop the key listener, wait for its thread and restore the terminal."""
        self._running = False
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=self._LISTENER_JOIN_SECONDS)
        self._thread = None
        self._restore_terminal()

    def _listen(self):
        if sys.platform == "win32":
            self._listen_windows()
        else:
            self._listen_unix()

    def _listen_unix(self):
        import select
        import termios
        import tty

        try:
            fd = sys.stdin.fileno()
        except AttributeError, OSError:
            return  # stdin not usable (e.g., redirected or unavailable)

        try:
            self._old_settings = termios.tcgetattr(fd)
        except termios.error:
            return

        try:
            tty.setcbreak(fd)
            while self._running:
                ready, _, _ = select.select([fd], [], [], 0.2)
                if ready:
                    # One unbuffered byte at a time, so nothing typed after a key waits in a buffer this thread owns.
                    data = os.read(fd, 1)
                    if not data:
                        break
                    if self._on_key(data.decode("utf-8", errors="ignore")):
                        break
        finally:
            self._restore_terminal()

    def _listen_windows(self):
        import msvcrt
        import time

        while self._running:
            if msvcrt.kbhit():
                ch = msvcrt.getch().decode("utf-8", errors="ignore")
                if self._on_key(ch):
                    break
            else:
                time.sleep(0.05)

    def _restore_terminal(self):
        with self._terminal_lock:
            if self._old_settings is not None:
                import termios

                fd = sys.stdin.fileno()
                termios.tcsetattr(fd, termios.TCSADRAIN, self._old_settings)
                self._old_settings = None
