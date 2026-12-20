"""Unit tests for :class:`text_audio.word_builder.WordBuilder`.

Every test drives a fake clock, so nothing here sleeps and nothing here depends
on wall-clock speed. Run with::

    .venv/Scripts/python.exe -m pytest tests/test_word_builder.py -v
"""

from __future__ import annotations

import random
import time

import pytest

from text_audio.word_builder import WordBuilder

FPS = 20.0
DT = 1.0 / FPS
GAP = 0.8  # longer than the 0.7 s reset gap, shorter than the 7.5 s auto-space
AUTO_SPACE = 7.5


class Clock:
    """A monotonic fake clock, in seconds."""

    def __init__(self, start: float = 0.0) -> None:
        self.t = float(start)

    def advance(self, dt: float = DT) -> float:
        self.t += dt
        return self.t


def feed(builder: WordBuilder, clock: Clock, letter: str | None, seconds: float) -> list[dict]:
    """Push ``letter`` into the builder for ``seconds`` of simulated video."""
    states = []
    for _ in range(max(1, int(round(seconds * FPS)))):
        states.append(builder.update(letter, clock.advance(DT)))
    return states


def commits(states: list[dict]) -> list[str]:
    return [s["committed_letter"] for s in states if s["committed_letter"]]


def completions(states: list[dict]) -> list[str]:
    return [s["completed_word"] for s in states if s["completed_word"]]


def spell(builder: WordBuilder, clock: Clock, text: str) -> list[dict]:
    """Simulate a user spelling ``text`` at a natural pace, with one word gap."""
    states: list[dict] = []
    for index, char in enumerate(text):
        if char == " ":
            states += feed(builder, clock, None, AUTO_SPACE + 0.3)  # auto-space
            continue
        states += feed(builder, clock, char, 0.95)  # hold past hold_time
        following = text[index + 1] if index + 1 < len(text) else " "
        if following == char:
            states += feed(builder, clock, None, GAP)  # clean gap for LL / OO
        else:
            states += feed(builder, clock, None, GAP)
    return states


# --------------------------------------------------------------------- hold timer


def test_short_press_is_rejected():
    builder = WordBuilder(hold_time=0.8)
    clock = Clock()
    states = feed(builder, clock, "H", 0.5)
    assert commits(states) == []
    assert builder.get_sentence() == ""
    # progress is partial, so the UI can show a half-filled bar
    assert 0.4 < states[-1]["hold_progress"] < 0.8


def test_held_letter_is_accepted_exactly_once():
    builder = WordBuilder(hold_time=0.8, cooldown=1.5)
    clock = Clock()
    states = feed(builder, clock, "H", 1.1)
    assert commits(states) == ["H"]
    assert builder.get_sentence() == "H"
    # the commit frame reports progress 0.0 so a progress bar restarts cleanly
    commit_state = next(s for s in states if s["committed_letter"])
    assert commit_state["hold_progress"] == 0.0


def test_progress_rises_monotonically_before_commit():
    builder = WordBuilder(hold_time=1.0)
    clock = Clock()
    states = feed(builder, clock, "A", 0.9)
    progress = [s["hold_progress"] for s in states]
    assert progress == sorted(progress)
    assert progress[0] == 0.0
    assert progress[-1] > 0.85


def test_candidate_letter_is_exposed_for_the_ui():
    builder = WordBuilder(hold_time=0.8)
    clock = Clock()
    states = feed(builder, clock, "K", 0.4)
    assert states[-1]["candidate_letter"] == "K"
    assert commits(states) == []
    states = feed(builder, clock, None, 0.2)
    assert states[-1]["candidate_letter"] is None


def test_interrupted_hold_restarts_its_timer():
    builder = WordBuilder(hold_time=0.8)
    clock = Clock()
    feed(builder, clock, "A", 0.6)
    feed(builder, clock, "B", 0.05)  # briefly seen, not held
    states = feed(builder, clock, "A", 0.6)  # needs another 0.8 s from here
    assert commits(states) == []


# ----------------------------------------------------------------- spam / doubles


def test_holding_one_letter_does_not_spam():
    builder = WordBuilder(hold_time=0.8)
    clock = Clock()
    states = feed(builder, clock, "H", 3.0)  # 2.2 s since the commit, below 2.5 s
    assert commits(states) == ["H"]
    assert builder.get_sentence() == "H"


def test_continuous_hold_does_eventually_repeat_after_cooldown():
    builder = WordBuilder(hold_time=0.8)
    clock = Clock()
    states = feed(builder, clock, "H", 4.0)
    assert commits(states) == ["H", "H"]  # deliberate long hold allows the repeat


def test_double_letter_after_a_clean_gap():
    builder = WordBuilder()
    clock = Clock()
    states = feed(builder, clock, "H", 0.95)
    states += feed(builder, clock, None, GAP)
    states += feed(builder, clock, "H", 0.95)
    assert commits(states) == ["H", "H"]
    assert builder.get_sentence() == "HH"


def test_double_letter_rejected_without_a_gap():
    builder = WordBuilder()
    clock = Clock()
    states = feed(builder, clock, "H", 0.95)
    states += feed(builder, clock, None, 0.12)  # shorter than reset_gap 0.7
    states += feed(builder, clock, "H", 0.95)
    assert commits(states) == ["H"]


@pytest.mark.parametrize(("gap", "expected"), [(0.60, ["H"]), (0.75, ["H", "H"])])
def test_default_double_letter_requires_a_wider_clean_gap(gap, expected):
    builder = WordBuilder()
    clock = Clock()
    states = feed(builder, clock, "H", 0.95)
    states += feed(builder, clock, None, gap)
    states += feed(builder, clock, "H", 0.95)
    assert commits(states) == expected


def test_default_duplicate_and_space_timings():
    cfg = WordBuilder().config
    assert cfg.cooldown == 2.5
    assert cfg.reset_gap == 0.7
    assert cfg.auto_space_time == 7.5


def test_hello_requires_both_doubles():
    builder = WordBuilder()
    clock = Clock()
    spell(builder, clock, "HELLO")
    assert builder.get_sentence() == "HELLO"


def test_two_different_letters_never_need_a_cooldown():
    builder = WordBuilder()
    clock = Clock()
    states = feed(builder, clock, "A", 0.95)
    states += feed(builder, clock, "B", 0.95)  # no gap at all between them
    assert commits(states) == ["A", "B"]


# -------------------------------------------------------------------- auto space


def test_auto_space_closes_the_word_once():
    builder = WordBuilder(auto_space_time=2.0)
    clock = Clock()
    build = feed(builder, clock, "H", 0.95) + feed(builder, clock, "I", 0.95)
    assert completions(build) == []
    idle = feed(builder, clock, None, 2.6)
    assert completions(idle) == ["HI"]
    assert builder.get_sentence() == "HI "
    assert builder.current_word == ""
    # more idle frames must not spawn extra spaces
    assert completions(feed(builder, clock, None, 3.0)) == []
    assert builder.get_sentence() == "HI "


def test_default_auto_space_waits_seven_and_a_half_seconds():
    builder = WordBuilder()
    clock = Clock()
    feed(builder, clock, "H", 0.95)
    feed(builder, clock, "I", 0.95)
    # Seven seconds of no hand is not enough to split the word.
    assert completions(feed(builder, clock, None, 7.0)) == []
    assert builder.get_sentence() == "HI"
    # After another 0.5 s the word closes and is reported once.
    idle = feed(builder, clock, None, 0.8)
    assert completions(idle) == ["HI"]
    assert builder.get_sentence() == "HI "


def test_auto_space_countdown_counts_down_and_resets():
    builder = WordBuilder()
    clock = Clock()
    feed(builder, clock, "H", 1.0)

    idle = feed(builder, clock, None, 2.0)
    remaining = [state["auto_space_remaining"] for state in idle]
    assert remaining[0] == pytest.approx(7.5)
    assert remaining[-1] == pytest.approx(5.55)
    assert remaining == sorted(remaining, reverse=True)
    assert completions(idle) == []

    # A new hand cancels the timer and the countdown reads zero during the sign.
    letter = feed(builder, clock, "I", 0.95)
    assert commits(letter) == ["I"]
    assert all(state["auto_space_remaining"] == 0.0 for state in letter)

    # After the hand leaves again, the full 7.5 seconds are available.
    idle_again = feed(builder, clock, None, 0.1)
    assert idle_again[0]["auto_space_remaining"] == pytest.approx(7.5)
    assert idle_again[-1]["auto_space_remaining"] > 7.3


def test_auto_space_countdown_is_zero_when_disabled_or_word_empty():
    builder = WordBuilder(auto_space_time=2.0)
    clock = Clock()
    assert all(
        state["auto_space_remaining"] == 0.0
        for state in feed(builder, clock, None, 1.0)
    )
    feed(builder, clock, "A", 0.95)
    builder.set_auto_space(False)
    states = feed(builder, clock, None, 1.0)
    assert completions(states) == []
    assert all(state["auto_space_remaining"] == 0.0 for state in states)


def test_auto_space_is_off_when_disabled():
    builder = WordBuilder(auto_space_time=2.0, enable_auto_space=False)
    clock = Clock()
    feed(builder, clock, "H", 0.95)
    states = feed(builder, clock, None, 3.0)
    assert completions(states) == []
    assert builder.get_sentence() == "H"


def test_auto_space_ignored_when_nothing_buffered():
    builder = WordBuilder(auto_space_time=1.0)
    clock = Clock()
    states = feed(builder, clock, None, 2.0)
    assert completions(states) == []
    assert builder.get_sentence() == ""


def test_auto_space_can_be_toggled_at_runtime():
    builder = WordBuilder(auto_space_time=1.0)
    clock = Clock()
    feed(builder, clock, "A", 0.95)
    builder.set_auto_space(False)
    assert completions(feed(builder, clock, None, 2.0)) == []
    builder.set_auto_space(True)
    assert completions(feed(builder, clock, None, 1.2)) == ["A"]


# ---------------------------------------------------------------- manual controls


def test_add_space_returns_the_word_and_never_doubles():
    builder = WordBuilder()
    clock = Clock()
    feed(builder, clock, "A", 0.95)
    assert builder.add_space() == "A"
    assert builder.add_space() is None
    assert builder.get_sentence() == "A "


def test_backspace_deletes_one_character():
    builder = WordBuilder()
    clock = Clock()
    feed(builder, clock, "A", 0.95)
    feed(builder, clock, "B", 0.95)
    assert builder.backspace() == "A"
    assert builder.get_sentence() == "A"
    assert builder.backspace() == ""
    assert builder.backspace() == ""  # empty stays empty, no crash


def test_backspace_cancels_a_pending_hold():
    builder = WordBuilder(hold_time=0.8)
    clock = Clock()
    feed(builder, clock, "H", 0.7)
    builder.backspace()
    states = feed(builder, clock, "H", 0.3)  # not enough new hold time
    assert commits(states) == []


def test_backspace_does_not_let_auto_space_refire_instantly():
    builder = WordBuilder(auto_space_time=1.0)
    clock = Clock()
    feed(builder, clock, "A", 0.95)
    feed(builder, clock, None, 1.1)  # closes "A " by itself
    assert builder.get_sentence() == "A "
    builder.backspace()
    assert builder.get_sentence() == "A"
    states = feed(builder, clock, None, 0.2)
    assert completions(states) == []


def test_clear_resets_everything():
    builder = WordBuilder()
    clock = Clock()
    feed(builder, clock, "H", 0.95)
    assert builder.clear() == ""
    assert builder.get_sentence() == ""
    states = feed(builder, clock, "E", 0.95)
    assert commits(states) == ["E"]  # nothing remembered from before


def test_get_sentence_matches_sentence_field():
    builder = WordBuilder()
    clock = Clock()
    states = feed(builder, clock, "X", 0.95)
    assert states[-1]["sentence"] == builder.get_sentence() == "X"


# ------------------------------------------------------------------- robustness


@pytest.mark.parametrize("letter", ["ab", "", "1", "?", "  ", None, 42, ["A"]])
def test_junk_letters_are_ignored(letter):
    builder = WordBuilder()
    clock = Clock()
    states = feed(builder, clock, letter, 1.0)
    assert commits(states) == []
    assert states[-1]["sentence"] == ""


def test_lowercase_is_normalised():
    builder = WordBuilder()
    clock = Clock()
    states = feed(builder, clock, "q", 0.95)
    assert commits(states) == ["Q"]


def test_low_confidence_is_treated_as_no_hand():
    builder = WordBuilder(min_confidence=0.35)
    clock = Clock()
    states = []
    for _ in range(30):
        states.append(builder.update("H", clock.advance(DT), confidence=0.10))
    assert commits(states) == []
    assert states[-1]["candidate_letter"] is None


def test_default_confidence_is_trusting():
    builder = WordBuilder()
    clock = Clock()
    assert commits(feed(builder, clock, "H", 0.95)) == ["H"]


def test_no_wall_clock_dependency(monkeypatch):
    builder = WordBuilder()
    clock = Clock()

    def boom() -> float:  # pragma: no cover - must never run
        raise AssertionError("WordBuilder must not read the wall clock")

    monkeypatch.setattr(time, "time", boom)
    states = feed(builder, clock, "A", 0.95)
    assert commits(states) == ["A"]
    # explicit timestamp omitted -> falls back to monotonic(), which we allow
    assert builder.update(None)["sentence"] == "A"


def test_clock_going_backwards_is_clamped():
    builder = WordBuilder(hold_time=0.8)
    builder.update("A", 5.0)
    state = builder.update("A", 1.0)  # hostile / buggy caller
    assert 0.0 <= state["hold_progress"] <= 1.0


def test_return_contract_keys():
    builder = WordBuilder()
    state = builder.update(None, 0.0)
    assert set(state) == {
        "sentence",
        "current_word",
        "candidate_letter",
        "hold_progress",
        "committed_letter",
        "completed_word",
        "auto_space_remaining",
    }
    assert isinstance(state["hold_progress"], float)
    assert state["auto_space_remaining"] == 0.0
    assert isinstance(state["auto_space_remaining"], float)


def test_config_setters():
    builder = WordBuilder()
    builder.set_hold_time(0.2)
    builder.set_cooldown(0.5)
    assert builder.config.hold_time == 0.2
    assert builder.config.cooldown == 0.5
    builder.set_hold_time(-1.0)  # clamped, not negative
    assert builder.config.hold_time == 0.0


def test_update_is_microseconds_fast():
    builder = WordBuilder()
    clock = Clock()
    letters = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    samples = []
    for index in range(20000):
        letter = letters[index % 26] if index % 7 else None
        started = time.perf_counter()
        builder.update(letter, clock.advance(DT))
        samples.append((time.perf_counter() - started) * 1000.0)
    samples.sort()
    p99 = samples[-len(samples) // 100]
    assert p99 < 1.0, f"update() p99 was {p99:.3f} ms, budget is 1 ms"


def test_fuzz_invariants_hold():
    rng = random.Random(20240517)
    builder = WordBuilder()
    clock = Clock()
    letters = list("ABCDEFGHIJKLMNOP") + [None, None]
    last_sentence = ""
    for _ in range(5000):
        letter = rng.choice(letters)
        state = builder.update(letter, clock.advance(rng.choice([DT, DT, DT, 0.005, 0.2])),
                               confidence=rng.choice([0.1, 0.6, 0.99]))
        assert 0.0 <= state["hold_progress"] <= 1.0
        assert state["sentence"].startswith(last_sentence)  # only ever grows/equals
        assert "  " not in state["sentence"]
        if state["committed_letter"] is not None:
            assert state["committed_letter"] == state["candidate_letter"]
        if state["completed_word"] is not None:
            assert state["sentence"].endswith(" ")
        last_sentence = state["sentence"]


def test_modules_stay_free_of_heavy_imports():
    import inspect

    import text_audio.tts_engine as tts_mod
    import text_audio.word_builder as wb_mod

    banned = ("cv2", "ultralytics", "tkinter", "PyQt", "PySide", "torch")
    for module in (wb_mod, tts_mod):
        source = inspect.getsource(module)
        for name in banned:
            assert f"import {name}" not in source, f"{module.__name__} must not import {name}"
