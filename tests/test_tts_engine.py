"""Tests for the non-blocking speech engine.

These start a real worker process (there is no cheap way to fake SAPI5), so they
play a little audio and take a second or two each. They assert *behaviour of the
owner thread*, never acoustic output: the point is that the video loop is never
blocked, never crashed and always shuts down.

    .venv/Scripts/python.exe -m pytest tests/test_tts_engine.py -v
"""

from __future__ import annotations

import time

import pytest

from text_audio.tts_engine import TTSEngine

pytestmark = pytest.mark.uses_audio

BUDGET_MS = 5.0  # the handoff's ceiling; p99 is expected well below 1 ms


@pytest.fixture()
def engine():
    instance = TTSEngine(enabled=True)
    yield instance
    instance.shutdown()


def _percentile(samples: list[float], pct: float) -> float:
    ordered = sorted(samples)
    index = min(len(ordered) - 1, int(len(ordered) * pct / 100.0))
    return ordered[index]


def test_worker_starts_and_reports_ready(engine):
    assert engine.wait_ready(timeout=10.0) is True
    assert engine.last_error() is None
    assert engine._worker_alive() is True


def test_speak_returns_far_below_budget(engine):
    assert engine.wait_ready(timeout=10.0)
    engine.set_enabled(False)  # keep the test silent, queue behaviour unchanged
    samples: list[float] = []
    for index in range(200):
        started = time.perf_counter()
        engine.speak(f"word number {index}")
        samples.append((time.perf_counter() - started) * 1000.0)
    p99 = _percentile(samples, 99)
    assert p99 < BUDGET_MS, f"speak() p99 was {p99:.3f} ms, budget {BUDGET_MS} ms"
    assert max(samples) < BUDGET_MS


def test_empty_and_invalid_text_is_ignored(engine):
    assert engine.wait_ready(timeout=10.0)
    for text in ("", "   ", "\n\t", None, 123):
        started = time.perf_counter()
        engine.speak(text)  # type: ignore[arg-type]
        assert (time.perf_counter() - started) * 1000.0 < BUDGET_MS


def test_mute_toggle_never_raises(engine):
    assert engine.wait_ready(timeout=10.0)
    assert engine.is_enabled() is True
    engine.set_enabled(False)
    assert engine.is_enabled() is False
    engine.speak("this must be dropped")
    engine.set_enabled(True)
    assert engine.is_enabled() is True
    engine.speak("and this must be queued", interrupt=True)
    time.sleep(0.2)
    assert engine._worker_alive() is True


def test_rapid_burst_does_not_block_or_crash(engine):
    assert engine.wait_ready(timeout=10.0)
    started = time.perf_counter()
    for index in range(50):
        engine.speak(f"burst {index}")
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    assert elapsed_ms < 200.0, f"50 queued utterances took {elapsed_ms:.1f} ms"
    time.sleep(0.2)
    assert engine._worker_alive() is True


def test_interrupt_is_honoured_without_hanging(engine):
    assert engine.wait_ready(timeout=10.0)
    engine.speak("this is a deliberately long sentence that takes several seconds to read aloud")
    time.sleep(0.3)
    started = time.perf_counter()
    engine.speak("short", interrupt=True)
    assert (time.perf_counter() - started) * 1000.0 < BUDGET_MS
    time.sleep(0.4)
    assert engine._worker_alive() is True


def test_shutdown_is_clean_and_idempotent():
    instance = TTSEngine()
    assert instance.wait_ready(timeout=10.0)
    started = time.perf_counter()
    instance.shutdown()
    first_ms = (time.perf_counter() - started) * 1000.0
    assert first_ms < 3000.0, f"shutdown took {first_ms:.0f} ms"
    assert instance._worker_alive() is False
    # talking to a dead engine must be a no-op, not an exception
    instance.speak("anyone home")
    instance.set_enabled(True)
    instance.shutdown()  # second call is free


def test_context_manager_shuts_down():
    with TTSEngine(enabled=False) as instance:
        assert instance.wait_ready(timeout=10.0)
    assert instance._worker_alive() is False


def test_thread_worker_variant_also_works():
    instance = TTSEngine(enabled=False, worker="thread")
    try:
        assert instance.wait_ready(timeout=10.0)
        instance.speak("thread worker online")
        time.sleep(0.2)
        assert instance._worker_alive() is True
    finally:
        instance.shutdown()
    assert instance._worker_alive() is False
