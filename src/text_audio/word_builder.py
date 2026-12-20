"""Letter-to-text state machine for the sign language translator.

The camera layer (Person 2) produces one recognised letter per video frame. Raw
per-frame letters are noisy: a hand spends several frames travelling between two
signs, and a held sign produces 20 identical letters per second. This module turns
that stream into readable text and exposes enough state for a progress bar.

Design notes
------------
* **No I/O, no threads, no clocks we do not control.** Every entry point takes an
  optional ``timestamp`` so tests can drive it with a fake clock instead of
  ``time.sleep``. When the timestamp is omitted the module falls back to
  ``time.monotonic()``; it never uses ``time.time()`` so a system clock change
  cannot corrupt the timers.
* **Pure Python.** Nothing here imports ``cv2``, ``ultralytics`` or a GUI toolkit.
* **O(1) per frame.** ``update()`` costs a few microseconds, far below the 1 ms
  budget for the 15-30 FPS video loop.

State machine, in order of precedence::

    letter held for hold_time  ->  duplicate rules  ->  commit
    no hand for auto_space_time and word non-empty  ->  close word (space)
    hand returns / different letter  ->  cancel hold, restart progress
"""

from __future__ import annotations

import time
from dataclasses import dataclass, replace

_LETTERS = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZ")


@dataclass(frozen=True)
class WordBuilderConfig:
    """Tuning knobs. Timings are in seconds.

    Attributes:
        hold_time: How long one letter must be held before it is accepted.
            Filters the hand travelling between signs. ``0.0`` disables it.
        cooldown: Minimum time between two commits of the *same* letter when no
            clean gap was seen. Bounds spam (``HHHHHH``) while still allowing a
            double letter only after a deliberately longer continuous hold.
        reset_gap: How long a *different* letter or ``None`` must be seen before
            the same letter may be committed again. This is the normal path for
            double letters such as ``LL`` in ``HELLO``; short tracking dropouts
            between signs must not count as a deliberate gap.
        auto_space_time: How long no hand must be present before the current word
            is closed with a space (default 7.5 s).
        enable_auto_space: Master switch for the space rule.
        min_confidence: Detections below this score are treated as ``None``.
    """

    hold_time: float = 0.8
    cooldown: float = 2.5
    reset_gap: float = 0.7
    auto_space_time: float = 7.5
    enable_auto_space: bool = True
    min_confidence: float = 0.35


class WordBuilder:
    """Accumulates letters into words and words into a sentence.

    One instance belongs to one GUI thread; it holds no locks and must not be
    shared between threads. Typical use inside a video loop::

        builder = WordBuilder()
        ...
        state = builder.update(letter, timestamp=frame_time, confidence=conf)
        label.config(text=state["sentence"])
        bar.config(value=state["hold_progress"] * 100)
        if state["completed_word"]:
            tts.speak(state["completed_word"])
    """

    __slots__ = (
        "_cfg",
        "_chars",
        "_candidate",
        "_candidate_since",
        "_last_letter",
        "_last_commit_at",
        "_other_since",
        "_reset_granted",
        "_none_since",
        "_now",
    )

    def __init__(
        self,
        hold_time: float = 0.8,
        cooldown: float = 2.5,
        auto_space_time: float = 7.5,
        enable_auto_space: bool = True,
        *,
        reset_gap: float = 0.7,
        min_confidence: float = 0.35,
    ) -> None:
        self._cfg = WordBuilderConfig(
            hold_time=float(hold_time),
            cooldown=float(cooldown),
            reset_gap=float(reset_gap),
            auto_space_time=float(auto_space_time),
            enable_auto_space=bool(enable_auto_space),
            min_confidence=float(min_confidence),
        )
        self._reset()

    # ------------------------------------------------------------------ config

    @property
    def config(self) -> WordBuilderConfig:
        """Current, immutable configuration snapshot."""
        return self._cfg

    def set_hold_time(self, seconds: float) -> None:
        """Change the hold timer, e.g. from a GUI slider."""
        self._cfg = replace(self._cfg, hold_time=max(0.0, float(seconds)))

    def set_cooldown(self, seconds: float) -> None:
        """Change the duplicate cooldown, e.g. from a GUI slider."""
        self._cfg = replace(self._cfg, cooldown=max(0.0, float(seconds)))

    def set_auto_space(self, enabled: bool, seconds: float | None = None) -> None:
        """Enable/disable auto-space, optionally changing its delay too."""
        cfg = replace(self._cfg, enable_auto_space=bool(enabled))
        if seconds is not None:
            cfg = replace(cfg, auto_space_time=max(0.0, float(seconds)))
        self._cfg = cfg

    # ------------------------------------------------------------------- state

    def update(
        self,
        detected_letter: str | None,
        timestamp: float | None = None,
        *,
        confidence: float = 1.0,
    ) -> dict[str, str | float | None]:
        """Advance the machine by one video frame.

        Args:
            detected_letter: A single letter ``"A"``-``"Z"`` (any case), or
                ``None`` when no hand / no confident detection is present.
            timestamp: Monotonic time of this frame in seconds. ``None`` uses
                ``time.monotonic()``.
            confidence: Detector score for this frame. Below
                :attr:`WordBuilderConfig.min_confidence` the frame is treated as
                ``None``, which is how flicker is filtered out.

        Returns:
            dict with keys ``sentence``, ``current_word``, ``candidate_letter``,
            ``hold_progress`` (0.0-1.0), ``committed_letter`` (non-``None`` only
            on the frame a letter is accepted), ``completed_word``
            (non-``None`` only on the frame a word is closed with a space) and
            ``auto_space_remaining`` (seconds until that close, or ``0.0`` when
            no countdown is running).
        """
        now = self._resolve_time(timestamp)
        letter = self._sanitise(detected_letter, confidence)

        committed: str | None = None
        completed: str | None = None

        self._track_gap(letter, now)
        progress = self._advance_hold(letter, now)
        if progress >= 1.0 and self._duplicate_allowed(letter, now):
            self._chars.append(letter)  # type: ignore[arg-type]
            committed = letter
            self._last_letter = letter
            self._last_commit_at = now
            self._reset_granted = False
            self._other_since = None
            self._candidate_since = now
            progress = 0.0

        auto_space_remaining = 0.0
        if letter is None:
            if self._none_since is None:
                self._none_since = now
            if self._cfg.enable_auto_space and self._current_word():
                remaining = self._cfg.auto_space_time - (now - self._none_since)
                if remaining <= 0.0:
                    completed = self._close_word()
                    self._none_since = now
                else:
                    auto_space_remaining = float(remaining)
        else:
            self._none_since = None

        return {
            "sentence": self._text(),
            "current_word": self._current_word(),
            "candidate_letter": self._candidate,
            "hold_progress": progress,
            "committed_letter": committed,
            "completed_word": completed,
            "auto_space_remaining": auto_space_remaining,
        }

    def add_space(self) -> str | None:
        """Manually finish the current word.

        Returns:
            The word that was closed, or ``None`` when there was nothing to close.
            Never produces a double space.
        """
        self._candidate = None
        self._candidate_since = None
        self._none_since = None
        word = self._close_word()
        return word

    def backspace(self) -> str:
        """Delete the last character (letter or space).

        Also cancels an in-progress hold, so a letter that was about to be
        committed does not immediately reappear.

        Returns:
            The resulting full sentence.
        """
        if self._chars:
            self._chars.pop()
        self._candidate = None
        self._candidate_since = None
        self._last_letter = None
        self._last_commit_at = None
        self._reset_granted = False
        self._other_since = None
        self._none_since = self._now  # do not immediately auto-space again
        return self._text()

    def clear(self) -> str:
        """Reset everything, keeping the configuration.

        Returns:
            The resulting full sentence, i.e. ``""``.
        """
        self._reset()
        return ""

    def get_sentence(self) -> str:
        """Return the accumulated text."""
        return self._text()

    @property
    def current_word(self) -> str:
        """The word being formed (text after the last space)."""
        return self._current_word()

    # --------------------------------------------------------------- internals

    def _reset(self) -> None:
        self._chars: list[str] = []
        self._candidate: str | None = None
        self._candidate_since: float | None = None
        self._last_letter: str | None = None
        self._last_commit_at: float | None = None
        self._other_since: float | None = None
        self._reset_granted = False
        self._none_since: float | None = None
        self._now: float | None = None

    def _resolve_time(self, timestamp: float | None) -> float:
        if timestamp is None:
            now = time.monotonic()
        else:
            try:
                now = float(timestamp)
            except (TypeError, ValueError):
                now = time.monotonic()
        previous = self._now
        if previous is not None and now < previous:
            # A caller handed us a clock that went backwards; clamping keeps
            # progress monotonic instead of leaking a negative duration.
            now = previous
        self._now = now
        return now

    def _sanitise(self, letter: str | None, confidence: float) -> str | None:
        if letter is None:
            return None
        try:
            score = float(confidence)
        except (TypeError, ValueError):
            score = 1.0
        if score < self._cfg.min_confidence:
            return None
        if not isinstance(letter, str):
            return None
        clean = letter.strip().upper()
        if len(clean) != 1 or clean not in _LETTERS:
            return None
        return clean

    def _track_gap(self, letter: str | None, now: float) -> None:
        """Notice when the previous letter has been absent long enough to reset."""
        if self._last_letter is None:
            self._other_since = None
            return
        if letter == self._last_letter:
            if self._other_since is not None and now - self._other_since >= self._cfg.reset_gap:
                self._reset_granted = True
            self._other_since = None
        elif self._other_since is None:
            self._other_since = now

    def _advance_hold(self, letter: str | None, now: float) -> float:
        """Update the candidate letter and return its hold progress."""
        if letter is None:
            self._candidate = None
            self._candidate_since = None
            return 0.0
        if self._candidate != letter:
            self._candidate = letter
            self._candidate_since = now
        since = self._candidate_since if self._candidate_since is not None else now
        hold = self._cfg.hold_time
        if hold <= 0.0:
            return 1.0
        return min(1.0, max(0.0, (now - since) / hold))

    def _duplicate_allowed(self, letter: str | None, now: float) -> bool:
        if letter is None:
            return False
        if self._last_letter is None or letter != self._last_letter:
            return True
        if self._reset_granted:
            return True
        if self._last_commit_at is not None and now - self._last_commit_at >= self._cfg.cooldown:
            return True
        return False

    def _close_word(self) -> str | None:
        word = self._current_word()
        if not word:
            return None
        self._chars.append(" ")
        return word

    def _text(self) -> str:
        return "".join(self._chars)

    def _current_word(self) -> str:
        text = self._text()
        if not text:
            return ""
        return text.rsplit(" ", 1)[-1]
