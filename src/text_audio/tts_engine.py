"""Offline, non-blocking text-to-speech.

Why this file is shaped the way it is
-------------------------------------
``pyttsx3`` wraps a COM object (SAPI5 on Windows, NSSpeechSynthesizer on macOS,
espeak-ng on Linux). That object is single-threaded and is a classic source of
deadlocks: creating it inside a Tk callback freezes the window for the length of
the utterance, and touching it from two threads wedges the process.

So the engine lives in someone else's thread of control:

    GUI thread ──put_nowait──▶ bounded multiprocessing.Queue(maxsize=3)
                                         │
                                         ▼
                          dedicated child process
                          (owns pyttsx3, COM init, audio)

``speak()`` therefore only touches a queue and a boolean. It never blocks, never
raises, and cannot be dragged down by the audio backend. A ``Queue(maxsize=3)``
means rapid triggers drop the *oldest* pending sentence instead of building a
20-second backlog of stale words.

Contract (see docs/03-interface-contract.md):

* ``speak()`` returns in well under 1 ms and is safe from any thread.
* ``set_enabled(False)`` silences immediately and clears the backlog; the worker
  stays alive so re-enabling is instant.
* ``shutdown()`` is idempotent and returns within ~3 s.
* If the audio backend is missing the engine degrades to silence, never to an
  exception in the caller's loop.
"""

from __future__ import annotations

import logging
import multiprocessing as mp
import queue as queue_mod
import threading
import time
from typing import Any

_LOG = logging.getLogger(__name__)

#: Pending utterances allowed before the oldest is dropped. Three words of
#: speech is roughly 2 s of audio on SAPI5, which is the most a user can usefully
#: hear before it stops matching what is on screen.
MAX_QUEUE_DEPTH = 3

_STOP_SENTINEL = None
_NO_COMMAND = object()


def _quiet(func: Any) -> None:
    """Call ``func()`` and swallow anything it throws."""
    try:
        func()
    except Exception:  # noqa: BLE001 - the audio backend is third-party
        pass


def _new_engine(rate: int, volume: float) -> Any:
    """Create and configure a pyttsx3 engine (must run on the worker's thread)."""
    import pyttsx3

    engine = pyttsx3.init()
    _quiet(lambda: engine.setProperty("rate", int(rate)))
    _quiet(lambda: engine.setProperty("volume", float(volume)))
    return engine


def _tts_worker(
    cmd_queue: Any,
    ready_event: Any,
    error_queue: Any,
    rate: int,
    volume: float,
) -> None:
    """Entry point of the child process. Never returns until told to stop.

    The loop is event-driven rather than ``runAndWait()``: ``runAndWait`` blocks
    on the utterance and would never read a stop request, which makes
    ``interrupt=True`` and ``set_enabled(False)`` impossible to honour.
    """
    com = None
    engine = None
    try:
        # COM must be initialised on the thread that speaks. On Windows pyttsx3
        # often does this itself, but doing it explicitly is free and removes a
        # whole class of "works on my machine" reports.
        try:
            import pythoncom

            pythoncom.CoInitialize()
            com = pythoncom
        except Exception:  # noqa: BLE001 - not available outside Windows
            com = None

        engine = _new_engine(rate, volume)
        ready_event.set()
        engine.startLoop(False)

        while True:
            try:
                command = cmd_queue.get(timeout=0.05)
            except queue_mod.Empty:
                command = _NO_COMMAND

            if command is _STOP_SENTINEL:
                break
            if command is not _NO_COMMAND:
                kind, text, interrupt = command
                if kind == "stop":
                    _quiet(engine.stop)
                else:
                    if interrupt:
                        _quiet(engine.stop)
                    engine.say(text)

            try:
                if engine.isBusy():
                    engine.iterate()
            except Exception:  # noqa: BLE001 - driver died mid-utterance
                _LOG.warning("TTS driver failed mid-utterance; rebuilding engine")
                _quiet(engine.endLoop)
                _quiet(engine.stop)
                engine = _new_engine(rate, volume)
                engine.startLoop(False)

        _quiet(engine.endLoop)
    except BaseException as exc:  # noqa: BLE001 - report, then die quietly
        try:
            error_queue.put_nowait(repr(exc))
        except Exception:  # noqa: BLE001
            pass
        ready_event.set()
    finally:
        if engine is not None:
            _quiet(engine.stop)
        if com is not None:
            _quiet(com.CoUninitialize)


class TTSEngine:
    """Drop-in, non-blocking speech output for a real-time video loop.

    Args:
        rate: Words per minute, 80-300 is sensible. 160 is close to natural.
        volume: 0.0-1.0.
        enabled: Start muted or not.
        worker: ``"process"`` (default) isolates the audio backend in a child
            process; ``"thread"`` keeps it in a daemon thread. The process form
            is the recommended one: a wedged driver then costs audio, not the
            application.

    Note:
        On Windows and macOS a spawned child re-imports the calling module, so
        the application entry point must be guarded::

            if __name__ == "__main__":
                main()
    """

    def __init__(
        self,
        rate: int = 160,
        volume: float = 1.0,
        enabled: bool = True,
        *,
        worker: str = "process",
    ) -> None:
        self._lock = threading.Lock()
        self._enabled = bool(enabled)
        self._shutdown = False
        self._dead_reported = False
        self._worker_kind = worker

        if worker == "thread":
            self._init_thread_worker(rate, volume)
        else:
            self._init_process_worker(rate, volume)

    # ------------------------------------------------------------------ set-up

    def _init_process_worker(self, rate: int, volume: float) -> None:
        ctx = mp.get_context("spawn")  # the only start method Windows/macOS have
        self._ctx = ctx
        self._commands = ctx.Queue(maxsize=MAX_QUEUE_DEPTH)
        self._ready = ctx.Event()
        self._errors = ctx.Queue(maxsize=4)
        self._thread: threading.Thread | None = None
        self._process: Any = ctx.Process(
            target=_tts_worker,
            args=(self._commands, self._ready, self._errors, int(rate), float(volume)),
            name="tts-worker",
            daemon=True,
        )
        self._process.start()

    def _init_thread_worker(self, rate: int, volume: float) -> None:
        self._ctx = None
        self._commands = queue_mod.Queue(maxsize=MAX_QUEUE_DEPTH)
        self._ready = threading.Event()
        self._errors: queue_mod.Queue = queue_mod.Queue(maxsize=4)
        self._process = None
        self._thread = threading.Thread(
            target=_tts_worker,
            args=(self._commands, self._ready, self._errors, int(rate), float(volume)),
            name="tts-worker",
            daemon=True,
        )
        self._thread.start()

    # ------------------------------------------------------------- public API

    def speak(self, text: str, interrupt: bool = False) -> None:
        """Queue ``text`` for speech. Returns immediately, never raises.

        Args:
            text: What to say. Empty or whitespace-only text is ignored.
            interrupt: Stop whatever is being said and make room for this one.
                Use it for "speak the word the user just finished".
        """
        if self._shutdown or not self._enabled:
            return
        if not isinstance(text, str):
            return
        clean = " ".join(text.split())
        if not clean:
            return

        with self._lock:
            if self._shutdown or not self._enabled:
                return
            if not self._worker_alive():
                self._report_dead()
                return
            payload = ("say", clean, bool(interrupt))
            try:
                self._commands.put_nowait(payload)
            except queue_mod.Full:
                # Drop the stalest pending utterance, then retry once. Bounded
                # work: at most MAX_QUEUE_DEPTH drains.
                self._drain_locked()
                try:
                    self._commands.put_nowait(payload)
                except (queue_mod.Full, OSError, ValueError):
                    pass
            except (OSError, ValueError):
                self._report_dead()

    def set_enabled(self, enabled: bool) -> None:
        """Mute or unmute. Muting also clears the backlog and stops the voice."""
        value = bool(enabled)
        with self._lock:
            self._enabled = value
            if not value and not self._shutdown:
                self._drain_locked()
                try:
                    self._commands.put_nowait(("stop", None, False))
                except (queue_mod.Full, OSError, ValueError):
                    pass

    def is_enabled(self) -> bool:
        """Whether speech is currently allowed."""
        return self._enabled

    def shutdown(self) -> None:
        """Stop the worker and release the audio device. Safe to call twice."""
        with self._lock:
            if self._shutdown:
                return
            self._shutdown = True
            self._drain_locked()
            for _ in range(2):
                try:
                    self._commands.put_nowait(("stop", None, False))
                    break
                except (queue_mod.Full, OSError, ValueError):
                    self._drain_locked()
            try:
                self._commands.put_nowait(_STOP_SENTINEL)
            except (queue_mod.Full, OSError, ValueError):
                pass
            process = self._process
            thread = self._thread

        if process is not None:
            process.join(timeout=2.0)
            if process.is_alive():
                _LOG.warning("TTS worker ignored shutdown; terminating")
                process.terminate()
                process.join(timeout=1.0)
                if process.is_alive():  # last resort on Windows
                    _quiet(process.kill)
                    process.join(timeout=1.0)
        if thread is not None:
            thread.join(timeout=2.0)

    # ---------------------------------------------------------------- helpers

    def wait_ready(self, timeout: float = 5.0) -> bool:
        """Block until the audio backend has initialised (mainly for tests).

        Returns:
            ``True`` if the worker reported readiness, ``False`` on timeout.
        """
        return bool(self._ready.wait(timeout))

    def last_error(self) -> str | None:
        """The worker's last startup error, if it failed to initialise."""
        try:
            return self._errors.get_nowait()
        except (queue_mod.Empty, OSError, ValueError):
            return None

    def _worker_alive(self) -> bool:
        if self._process is not None:
            return bool(self._process.is_alive())
        return bool(self._thread is not None and self._thread.is_alive())

    def _report_dead(self) -> None:
        if not self._dead_reported:
            self._dead_reported = True
            _LOG.warning(
                "TTS worker is not running (audio disabled). Last error: %r",
                self.last_error(),
            )

    def _drain_locked(self) -> None:
        """Discard pending commands. Caller must hold ``self._lock``."""
        for _ in range(MAX_QUEUE_DEPTH + 2):
            try:
                self._commands.get_nowait()
            except queue_mod.Empty:
                return
            except (OSError, ValueError):
                return

    # ------------------------------------------------------------- context mgr

    def __enter__(self) -> TTSEngine:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.shutdown()


def now() -> float:
    """Monotonic seconds, exposed so callers measure latency the same way we do."""
    return time.monotonic()
