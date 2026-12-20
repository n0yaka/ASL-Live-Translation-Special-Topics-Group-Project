"""Camera-path tests for SpeechController: letters and finished words are spoken.

Frames are fed at a simulated 20 FPS with fake timestamps, so the test is
instant and deterministic while exercising the same code path the GUI uses.
"""

from __future__ import annotations

import pytest

from text_audio.speech_controller import SpeechController
from text_audio.word_builder import WordBuilder

FPS = 20.0
FRAME = 1.0 / FPS
# 19 frames = 0.95 s of the same letter. The 0.15 s margin over hold_time (0.8 s)
# keeps the commit deterministic: 16 accumulated 0.05 s steps can land at
# 0.7999999999999972, just under 1.0 progress, and the commit would slip a frame.
HOLD_FRAMES = 19
GAP_FRAMES = 16      # 0.8 s of no hand > reset_gap 0.7 s, far below auto_space_time 7.5 s
SILENCE_FRAMES = 160  # 8.0 s of no hand -> auto-space closes the word (7.5 s)


class FakeTTS:
    def __init__(self) -> None:
        self.spoken: list[str] = []
        self.enabled = True
        self.shutdown_calls = 0

    def speak(self, text: str, interrupt: bool = False) -> None:
        if text:
            self.spoken.append(text)

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = bool(enabled)

    def is_enabled(self) -> bool:
        return self.enabled

    def shutdown(self) -> None:
        self.shutdown_calls += 1


def _word_frames(word: str) -> list[str | None]:
    """Frames that spell ``word``: hold each letter, then drop the hand briefly."""
    frames: list[str | None] = []
    for letter in word:
        frames.extend([letter] * HOLD_FRAMES)
        frames.extend([None] * GAP_FRAMES)
    return frames


def _run(controller: SpeechController, frames: list[str | None], start: float = 0.0):
    """Feed frames at 20 FPS; return (results, time after the last frame)."""
    results = []
    t = start
    for letter in frames:
        results.append(controller.feed(letter, t))
        t += FRAME
    return results, t


def _spell(controller: SpeechController, word: str, start: float = 0.0):
    return _run(controller, _word_frames(word), start)


def _say(controller: SpeechController, word: str, start: float = 0.0):
    """Spell a word and then wait silently until its auto-space speaks it."""
    first, t = _spell(controller, word, start)
    silence, t = _run(controller, [None] * SILENCE_FRAMES, t)
    return first + silence, t


def test_camera_letters_are_spoken_then_the_word_once_when_finished() -> None:
    tts = FakeTTS()
    speech = SpeechController(tts=tts)

    results, t = _spell(speech, "HELLO")
    committed = [r["committed_letter"] for r in results if r["committed_letter"]]
    assert committed == ["H", "E", "L", "L", "O"]
    assert speech.get_sentence() == "HELLO"
    # each committed letter was spoken on its own while the word was built
    assert tts.spoken == ["H", "E", "L", "L", "O"]
    assert all(r["spoken_word"] is None for r in results)

    # no hand for auto_space_time (7.5 s) -> the word closes and is spoken once
    silence, _ = _run(speech, [None] * SILENCE_FRAMES, t)
    spoken_frames = [r for r in silence if r["spoken_word"]]
    assert len(spoken_frames) == 1
    event = spoken_frames[0]
    assert event["completed_word"] == "HELLO"
    assert event["spoken_word"] == "HELLO"
    assert event["current_word"] == ""
    assert event["sentence"] == "HELLO "
    assert tts.spoken == ["H", "E", "L", "L", "O", "HELLO"]
    assert speech.last_spoken_word == "HELLO"

    # more silence must not speak it a second time
    _run(speech, [None] * 30, t + SILENCE_FRAMES * FRAME + 1.0)
    assert tts.spoken == ["H", "E", "L", "L", "O", "HELLO"]


def test_two_words_each_speak_their_letters_then_the_whole_word() -> None:
    tts = FakeTTS()
    speech = SpeechController(tts=tts)
    _, t = _say(speech, "HELLO")
    _, t = _say(speech, "WORLD", t)
    assert tts.spoken == ["H", "E", "L", "L", "O", "HELLO",
                          "W", "O", "R", "L", "D", "WORLD"]
    assert speech.get_sentence() == "HELLO WORLD "
    assert speech.builder.current_word == ""


def test_manual_finish_speaks_a_camera_built_word_immediately() -> None:
    tts = FakeTTS()
    speech = SpeechController(tts=tts)
    _spell(speech, "HI")  # word built, auto-space has not elapsed yet
    assert tts.spoken == ["H", "I"]

    assert speech.finish_word() == "HI"
    assert tts.spoken == ["H", "I", "HI"]
    assert speech.get_sentence() == "HI "
    assert speech.finish_word() is None      # nothing left to finish
    assert tts.spoken == ["H", "I", "HI"]
    assert speech.last_spoken_word == "HI"


def test_feed_returns_builder_state_plus_spoken_word() -> None:
    speech = SpeechController(tts=FakeTTS())
    result = speech.feed("H", 0.0)
    assert set(result) == {
        "sentence",
        "current_word",
        "candidate_letter",
        "hold_progress",
        "committed_letter",
        "completed_word",
        "auto_space_remaining",
        "spoken_word",
    }
    assert result["spoken_word"] is None
    assert isinstance(result["auto_space_remaining"], float)


def test_camera_path_does_not_depend_on_tick() -> None:
    """The camera word timer runs inside WordBuilder on feed() timestamps."""
    tts = FakeTTS()
    speech = SpeechController(tts=tts)
    _spell(speech, "HI")
    assert speech.tick(10_000.0) is None
    assert tts.spoken == ["H", "I"]


def test_builder_config_is_honoured() -> None:
    tts = FakeTTS()
    speech = SpeechController(builder=WordBuilder(auto_space_time=1.0), tts=tts)
    _, t = _spell(speech, "HI")
    # The trailing 0.8 s gap plus 0.75 s silence exceeds the custom 1.0 s
    # timeout, while the default 7.5 s would not have closed the word yet.
    silence, _ = _run(speech, [None] * 15, t)
    assert [r["spoken_word"] for r in silence if r["spoken_word"]] == ["HI"]
    assert tts.spoken == ["H", "I", "HI"]


def test_enable_toggle_editing_and_shutdown_are_delegated_to_the_engine() -> None:
    tts = FakeTTS()
    speech = SpeechController(tts=tts)
    assert speech.is_enabled()
    speech.set_enabled(False)
    assert not speech.is_enabled()
    assert tts.enabled is False
    speech.set_enabled(True)
    assert speech.is_enabled()

    _spell(speech, "HELLO")
    assert speech.backspace() == "HELL"
    speech.clear()
    assert speech.get_sentence() == ""

    speech.shutdown()
    assert tts.shutdown_calls == 1


def test_confidence_gate_is_passed_through() -> None:
    tts = FakeTTS()
    speech = SpeechController(tts=tts)
    # low-confidence frames count as no hand, so no letter is ever committed
    results = [speech.feed("H", i * FRAME, confidence=0.1) for i in range(25)]
    assert all(r["committed_letter"] is None for r in results)
    assert speech.get_sentence() == ""


@pytest.mark.parametrize("word", ["A", "HELLO", "WORLD", "ZEBRA"])
def test_various_words_speak_every_letter_then_the_whole_word(word: str) -> None:
    tts = FakeTTS()
    speech = SpeechController(tts=tts)
    _say(speech, word)
    assert tts.spoken == [*word, word]
