"""Automatic word speech: connects ``WordBuilder`` and ``TTSEngine`` for the GUI.

The GUI (Person 3) should not have to remember "when ``completed_word`` is set,
call ``tts.speak(...)``". :class:`SpeechController` owns that rule in one place,
so the same behaviour holds in every front end:

* **Camera path** -- one :meth:`SpeechController.feed` call per processed video
  frame. Each letter that ``WordBuilder`` commits is spoken immediately as
  feedback. When the word closes after ``auto_space_time`` seconds with no hand
  (default 10.0 s), the controller then speaks the complete word **as a whole**.
  ``tts.speak`` never blocks, so this stays inside the frame budget.
* **Keyboard path** -- one :meth:`SpeechController.type_letter` call per key
  press. Each key is seen as a held sign (simulated hold time), and the word is
  spoken **as a whole** after ``word_pause`` seconds without a key press
  (default 1.2 s), or immediately on :meth:`finish_word` (Space / Enter button).

``tick()`` must be called regularly (every GUI frame is fine) for the keyboard
path's idle pause. The camera path needs no tick: its timer runs inside
``WordBuilder`` on the timestamps passed to ``feed()``.

Pure Python: no OpenCV, no model runtime, no GUI toolkit, and nothing blocks the
calling thread.

Typical GUI use::

    speech = SpeechController(tts=tts_engine)          # or pass your WordBuilder

    # every processed camera frame:
    state = speech.feed(letter, timestamp, confidence=conf)
    label.config(text=state["sentence"])
    bar.config(value=state["hold_progress"] * 100)

    # optional keyboard input in the window:
    speech.type_letter("h")                            # per key press
    speech.tick()                                      # once per GUI frame

    # window close:
    speech.shutdown()
"""

from __future__ import annotations

import time
from typing import Protocol

from .tts_engine import TTSEngine
from .word_builder import WordBuilder

__all__ = ["SpeechController", "TypingSession", "SpeechEngine"]


class SpeechEngine(Protocol):
    """The part of :class:`TTSEngine` the controller relies on.

    Tests pass a fake object with just these four methods.
    """

    def speak(self, text: str, interrupt: bool = False) -> None: ...

    def set_enabled(self, enabled: bool) -> None: ...

    def is_enabled(self) -> bool: ...

    def shutdown(self) -> None: ...


class TypingSession:
    """Feeds keyboard letters into a ``WordBuilder`` using simulated hold time.

    Each call advances a private clock instead of waiting in real time, so a
    letter typed and Enter-ed immediately still counts as held for
    ``hold_time`` seconds. One session = one word builder = one thread.
    """

    def __init__(self, builder: WordBuilder | None = None) -> None:
        self.builder = builder if builder is not None else WordBuilder()
        self.now = 0.0

    def type_letter(self, letter: str) -> dict:
        """Feed one typed letter as a hold, with a hand-drop before it.

        Returns the builder's result on the frame the letter is held long
        enough to be considered (normally the commit frame).
        """
        clean = letter.strip().upper()
        if len(clean) != 1 or not ("A" <= clean <= "Z"):
            raise ValueError(f"not a single letter: {letter!r}")

        cfg = self.builder.config

        # The hand leaves the frame: this is what lets a doubled letter
        # (the two L's in HELLO) pass the duplicate rule.
        self.now += 0.05
        self.builder.update(None, timestamp=self.now)
        self.now += max(0.0, cfg.reset_gap) + 0.05
        self.builder.update(None, timestamp=self.now)

        # The sign appears ...
        self.now += 0.05
        self.builder.update(clean, timestamp=self.now)
        # ... and is held for hold_time.
        self.now += max(0.0, cfg.hold_time) + 0.05
        return self.builder.update(clean, timestamp=self.now)

    def finish_word(self) -> str | None:
        """Close the current word; return it if there was one to speak."""
        return self.builder.add_space()

    def backspace(self) -> str:
        return self.builder.backspace()

    def clear(self) -> str:
        return self.builder.clear()

    def sentence(self) -> str:
        return self.builder.get_sentence()


class SpeechController:
    """Builds text and speaks committed letters and completed words automatically.

    One controller belongs to the GUI thread (the owner of the ``WordBuilder``).
    The speech engine itself does its work in a separate worker, so
    :meth:`feed`, :meth:`type_letter`, :meth:`tick` and :meth:`finish_word` all
    return immediately.

    Args:
        builder: The word builder to own. A new default one is created if omitted.
        tts: The speech engine to call. A new :class:`TTSEngine` is created if
            omitted (creates its worker immediately).
        word_pause: Seconds without a key press after which the typed word is
            spoken as a whole. Must be at least 0.2 s. The camera path does not
            use this value; it uses ``builder``'s ``auto_space_time``.
    """

    def __init__(
        self,
        builder: WordBuilder | None = None,
        tts: SpeechEngine | None = None,
        *,
        word_pause: float = 1.2,
    ) -> None:
        if word_pause < 0.2:
            raise ValueError("word_pause must be at least 0.2 seconds")
        self.builder = builder if builder is not None else WordBuilder()
        self.tts = tts if tts is not None else TTSEngine()
        self.word_pause = float(word_pause)
        self._typing = TypingSession(self.builder)
        self._last_letter_at: float | None = None
        self._last_spoken_word: str | None = None

    # ------------------------------------------------------------ camera path
    def feed(
        self,
        detected_letter: str | None,
        timestamp: float | None = None,
        *,
        confidence: float = 1.0,
    ) -> dict:
        """Process one camera frame; speak a committed letter and a finished word.

        Args:
            detected_letter: Single letter ``"A"``-``"Z"`` or ``None`` for no hand.
            timestamp: Monotonic frame time in seconds (``None`` uses the clock).
            confidence: Detector score; below the builder's ``min_confidence``
                the frame counts as ``None`` (no hand).

        Returns:
            The ``WordBuilder.update`` keys (``sentence``, ``current_word``,
            ``candidate_letter``, ``hold_progress``, ``committed_letter``,
            ``completed_word``, ``auto_space_remaining``) plus ``spoken_word``:
            the word that was handed to the speech engine on this frame, or
            ``None``. A committed letter is also handed to the speech engine
            immediately, but only the word is reported in ``spoken_word``.

        Each committed letter is spoken once, on its commit frame. A completed
        word is then spoken once, on the single frame where ``completed_word``
        is set (after ``auto_space_time`` with no hand, default 10.0 s, or after
        a manual :meth:`finish_word` on the previous frame). For ``HELLO`` the
        speech calls are ``H``, ``E``, ``L``, ``L``, ``O``, then ``HELLO``.
        """
        result = self.builder.update(detected_letter, timestamp, confidence=confidence)
        committed = result["committed_letter"]
        if committed:
            self.tts.speak(str(committed))
        completed = result["completed_word"]
        spoken: str | None = None
        if completed:
            spoken = self._speak(str(completed))
        return {**result, "spoken_word": spoken}

    # ---------------------------------------------------------- keyboard path
    def type_letter(self, char: str, now: float | None = None) -> dict:
        """Process one typed letter; the word is spoken by :meth:`tick` after a pause.

        Args:
            char: A single letter ``"a"``-``"z"`` or ``"A"``-``"Z"``.
            now: Monotonic time of the key press in seconds (``None`` uses the clock).

        Returns:
            The ``WordBuilder`` state keys plus ``spoken_word`` (always ``None``
            here; a typed word is spoken later by :meth:`tick` or
            :meth:`finish_word`).

        Raises:
            ValueError: ``char`` is not a single letter.
        """
        result = self._typing.type_letter(char)
        self._last_letter_at = time.monotonic() if now is None else float(now)
        return {**result, "spoken_word": None}

    def tick(self, now: float | None = None) -> str | None:
        """Call once per GUI frame; speaks the typed word once the pause elapsed.

        Returns:
            The word that was just spoken because typing paused, or ``None``.
        """
        now_value = time.monotonic() if now is None else float(now)
        if self._last_letter_at is None:
            return None
        if not self.builder.current_word:
            self._last_letter_at = None
            return None
        # 1e-9 tolerance: 3.4 - 2.4 is 0.9999999999999996, which should count as 1.0 s.
        if now_value - self._last_letter_at + 1e-9 >= self.word_pause:
            return self.finish_word()
        return None

    def finish_word(self) -> str | None:
        """Close the current word now (Space/Enter button) and speak it as a whole.

        Works for a word built from the camera or from typed letters. Returns
        the word that was spoken, or ``None`` if there was nothing to close.
        """
        self._last_letter_at = None
        word = self.builder.add_space()
        if word is None:
            return None
        self._speak(word)
        return word

    # ------------------------------------------------------------ manual edits
    def backspace(self) -> str:
        """Delete the last character and return the resulting sentence."""
        return self._typing.backspace()

    def clear(self) -> str:
        """Empty the sentence (and cancel a pending typed-word pause)."""
        self._last_letter_at = None
        return self._typing.clear()

    def get_sentence(self) -> str:
        """Return the accumulated text."""
        return self.builder.get_sentence()

    @property
    def last_spoken_word(self) -> str | None:
        """The word most recently handed to the speech engine (or ``None``)."""
        return self._last_spoken_word

    # ---------------------------------------------------------------- speech
    def set_enabled(self, enabled: bool) -> None:
        """Mute / unmute the voice without touching the text being built."""
        self.tts.set_enabled(bool(enabled))

    def is_enabled(self) -> bool:
        """Whether the voice is currently enabled (the user's setting)."""
        return self.tts.is_enabled()

    def shutdown(self) -> None:
        """Stop speaking and shut the worker down; call on window close. Idempotent."""
        self._last_letter_at = None
        self.tts.shutdown()

    def _speak(self, word: str) -> str:
        self._last_spoken_word = word
        self.tts.speak(word)
        return word
