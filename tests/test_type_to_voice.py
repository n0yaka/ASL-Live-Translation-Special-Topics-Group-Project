"""Tests for the terminal typing demo's logic; no audio, terminal or waiting involved.

The demo is a thin keyboard shell around :class:`SpeechController`'s keyboard
path, so these tests cover ``TypingSession`` and the keyboard side of the
controller. The camera side is in ``test_speech_controller.py``.
"""

from __future__ import annotations

import pytest

from text_audio.speech_controller import SpeechController, TypingSession
from text_audio.word_builder import WordBuilder


class FakeTTS:
    """Records what would have been spoken instead of touching a real speaker."""

    def __init__(self) -> None:
        self.spoken: list[str] = []
        self.enabled = True

    def speak(self, text: str, interrupt: bool = False) -> None:
        if text:
            self.spoken.append(text)

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = bool(enabled)

    def is_enabled(self) -> bool:
        return self.enabled

    def shutdown(self) -> None:
        pass


def _type(session: TypingSession, text: str) -> list[dict]:
    return [session.type_letter(ch) for ch in text]


def _type_into(
    typer: SpeechController, text: str, start: float = 0.0, step: float = 0.1
) -> list[dict]:
    """Type ``text`` one key every ``step`` seconds of the idle clock."""
    return [typer.type_letter(ch, start + i * step) for i, ch in enumerate(text)]


# --------------------------------------------------------------------------
# TypingSession: letters become one word, double letters work
# --------------------------------------------------------------------------
def test_typing_hello_commits_every_letter_including_double_l() -> None:
    session = TypingSession()
    results = _type(session, "hello")
    assert [r["committed_letter"] for r in results] == ["H", "E", "L", "L", "O"]
    assert session.sentence() == "HELLO"
    assert session.builder.current_word == "HELLO"


def test_space_or_enter_closes_word_and_returns_it() -> None:
    session = TypingSession()
    _type(session, "hello")
    assert session.finish_word() == "HELLO"
    assert session.sentence() == "HELLO "
    assert session.finish_word() is None


def test_single_letter_then_enter_speaks_that_letter() -> None:
    session = TypingSession()
    assert session.type_letter("a")["committed_letter"] == "A"
    assert session.finish_word() == "A"


def test_same_letter_twice_is_possible() -> None:
    session = TypingSession()
    _type(session, "aa")
    assert session.sentence() == "AA"


def test_two_words_and_manual_editing() -> None:
    session = TypingSession()
    _type(session, "hello")
    assert session.finish_word() == "HELLO"
    _type(session, "world")
    assert session.finish_word() == "WORLD"
    assert session.sentence() == "HELLO WORLD "

    assert session.backspace() == "HELLO WORLD"
    session.clear()
    assert session.sentence() == ""
    assert session.builder.current_word == ""


def test_invalid_character_is_rejected() -> None:
    session = TypingSession()
    with pytest.raises(ValueError):
        session.type_letter("7")
    with pytest.raises(ValueError):
        session.type_letter("AB")


def test_session_uses_given_builder_config() -> None:
    session = TypingSession(WordBuilder(hold_time=0.2, cooldown=0.5, reset_gap=0.1))
    _type(session, "z")
    assert session.sentence() == "Z"


# --------------------------------------------------------------------------
# Keyboard path: the whole word is spoken after a pause, not one letter at a time
# --------------------------------------------------------------------------
def test_typing_letters_speaks_nothing_until_the_word_is_finished() -> None:
    tts = FakeTTS()
    typer = SpeechController(tts=tts, word_pause=1.2)
    results = _type_into(typer, "hello", start=0.0, step=0.1)
    assert [r["committed_letter"] for r in results] == ["H", "E", "L", "L", "O"]
    assert tts.spoken == []
    assert typer.get_sentence() == "HELLO"


def test_idle_pause_speaks_the_complete_word_once() -> None:
    tts = FakeTTS()
    typer = SpeechController(tts=tts, word_pause=1.2)
    _type_into(typer, "hello", start=0.0, step=0.1)  # last letter typed at 0.4
    assert typer.tick(0.4 + 1.1) is None
    assert tts.spoken == []
    assert typer.tick(0.4 + 1.2) == "HELLO"
    assert tts.spoken == ["HELLO"]
    assert typer.get_sentence() == "HELLO "
    # ticking again must not speak it a second time
    assert typer.tick(10.0) is None
    assert tts.spoken == ["HELLO"]
    assert typer.last_spoken_word == "HELLO"


def test_pause_between_letters_does_not_finish_the_word_early() -> None:
    tts = FakeTTS()
    typer = SpeechController(tts=tts, word_pause=1.2)
    typer.type_letter("h", 0.0)
    assert typer.tick(1.0) is None          # 1.0 s pause, still within 1.2 s
    typer.type_letter("i", 1.1)             # timer restarts at each letter
    assert typer.tick(2.2) is None
    assert typer.tick(2.3) == "HI"
    assert tts.spoken == ["HI"]


def test_two_words_each_speak_after_their_own_pause() -> None:
    tts = FakeTTS()
    typer = SpeechController(tts=tts, word_pause=1.0)
    _type_into(typer, "hello", start=0.0, step=0.1)
    assert typer.tick(0.4 + 1.0) == "HELLO"
    _type_into(typer, "world", start=2.0, step=0.1)
    assert typer.tick(2.4 + 1.0) == "WORLD"
    assert tts.spoken == ["HELLO", "WORLD"]
    assert typer.get_sentence() == "HELLO WORLD "


def test_space_or_enter_finishes_immediately_without_waiting() -> None:
    tts = FakeTTS()
    typer = SpeechController(tts=tts, word_pause=1.2)
    _type_into(typer, "hello", start=0.0, step=0.1)
    assert typer.finish_word() == "HELLO"
    assert tts.spoken == ["HELLO"]
    assert typer.finish_word() is None      # nothing left to finish
    assert typer.tick(5.0) is None          # and no late duplicate
    assert tts.spoken == ["HELLO"]


def test_tick_does_nothing_when_no_word_is_being_typed() -> None:
    tts = FakeTTS()
    typer = SpeechController(tts=tts, word_pause=0.5)
    assert typer.tick(100.0) is None
    assert tts.spoken == []


def test_backspace_fix_then_pause_speaks_the_corrected_word() -> None:
    tts = FakeTTS()
    typer = SpeechController(tts=tts, word_pause=1.0)
    _type_into(typer, "hellx", start=0.0, step=0.1)
    assert typer.backspace() == "HELL"
    assert typer.tick(0.5 + 1.0) == "HELL"
    assert tts.spoken == ["HELL"]


def test_clear_prevents_a_late_auto_speak() -> None:
    tts = FakeTTS()
    typer = SpeechController(tts=tts, word_pause=1.0)
    _type_into(typer, "hello", start=0.0, step=0.1)
    assert typer.clear() == ""
    assert typer.tick(10.0) is None
    assert tts.spoken == []


def test_pause_must_be_sensible() -> None:
    with pytest.raises(ValueError):
        SpeechController(tts=FakeTTS(), word_pause=0.0)
    with pytest.raises(ValueError):
        SpeechController(tts=FakeTTS(), word_pause=0.1)
