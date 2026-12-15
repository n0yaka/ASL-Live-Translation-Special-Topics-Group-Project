#!/usr/bin/env python
"""Type letters in the terminal; finished words are spoken aloud.

This is the keyboard version of the camera loop: every letter you type is
treated as if you had held that hand sign in front of the camera for
``hold_time`` seconds, with a short hand-drop between letters so double letters
work. The text goes through the real :class:`WordBuilder` and the real
:class:`TTSEngine`, wired by :class:`SpeechController` -- the same controller
the GUI uses, so the "a finished word is spoken as one word" rule is shared
with the front end.

Type letters and they build the current word. The word is spoken **as a whole**
when you stop typing for a moment (``--word-pause``, default 1.2 seconds), or
straight away when you press Space or Enter. So typing ``hello``, pausing, and
hearing "HELLO" is one word, not five letters.

Usage::

    .venv/Scripts/python.exe tests/type_to_voice.py

Keys:

* letters a-z / A-Z  build the current word
* Space or Enter     finish and speak the word now
* Backspace          delete the last character
* Ctrl+C             quit (the speech worker is shut down cleanly)

Slash commands start with ``/`` so they never collide with a word you want to
spell; type the command and press Enter:

    /help   /backspace   /clear   /mute   /unmute   /quit
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from text_audio.speech_controller import SpeechController  # noqa: E402
from text_audio.tts_engine import TTSEngine  # noqa: E402

HELP = """\
Type letters: they build ONE word. Stop typing for a moment and the whole
word is spoken (h e l l o, pause -> "HELLO"). Space or Enter speaks the word
immediately.

  Backspace            delete the last character
  Space / Enter        finish and speak the current word now
  Ctrl+C               quit
  /<command> + Enter   /help  /backspace  /clear  /mute  /unmute  /quit
"""


def _classify(ch: str) -> tuple[str, str]:
    """Name a raw keypress so the main loop does not compare control codes."""
    if ch in ("\r", "\n"):
        return "enter", ""
    if ch == " ":
        return "space", ""
    if ch in ("\x7f", "\x08"):
        return "backspace", ""
    if ch == "\x03":
        return "ctrl-c", ""
    if ch in ("\x04", "\x1a"):
        return "eof", ""
    if ch.isalpha():
        return "letter", ch
    return "other", ch


class KeyReader:
    """Single-key input without Enter: msvcrt on Windows, termios on POSIX.

    If stdin is not a terminal (piped input), characters are read straight
    from it instead, so the demo can be scripted in tests.
    """

    def __init__(self, stream=None) -> None:
        self._stream = stream if stream is not None else sys.stdin
        self._tty = bool(self._stream.isatty())
        self._fd: int | None = None
        self._termios = None
        self._restore = None

    def __enter__(self) -> "KeyReader":
        if self._tty and os.name != "nt":
            import termios
            import tty

            self._termios = termios
            self._fd = self._stream.fileno()
            self._restore = termios.tcgetattr(self._fd)
            tty.setcbreak(self._fd)
        return self

    def __exit__(self, *exc) -> None:
        if self._restore is not None and self._termios is not None:
            self._termios.tcsetattr(self._fd, self._termios.TCSADRAIN, self._restore)
            self._restore = None

    def read(self, timeout: float | None) -> str | None:
        """Return the next raw character, or None if ``timeout`` expired."""
        if not self._tty:
            # Piped / redirected input: blocking character read.
            ch = self._stream.read(1)
            return ch if ch != "" else "\x04"

        if os.name == "nt":
            import msvcrt

            deadline = None if timeout is None else time.monotonic() + timeout
            while True:
                if msvcrt.kbhit():
                    ch = msvcrt.getwch()
                    if ch in ("\x00", "\xe0"):
                        msvcrt.getwch()  # second code of an arrow / function key
                        continue
                    return ch
                if deadline is not None and time.monotonic() >= deadline:
                    return None
                time.sleep(0.01)

        import select

        ready, _, _ = select.select([self._stream], [], [], timeout)
        if not ready:
            return None
        data = os.read(self._fd, 1)
        if not data:
            return "\x04"
        return data.decode("utf-8", errors="ignore")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Type letters in the terminal; finished words are spoken aloud."
    )
    parser.add_argument("--rate", type=int, default=160, help="speech rate, words per minute")
    parser.add_argument("--volume", type=float, default=1.0, help="volume 0.0-1.0")
    parser.add_argument("--mute", action="store_true", help="start with the voice off")
    parser.add_argument(
        "--word-pause",
        type=float,
        default=1.2,
        help="seconds of no typing after which the whole word is spoken (default 1.2)",
    )
    args = parser.parse_args(argv)
    if args.word_pause < 0.2:
        parser.error("--word-pause must be at least 0.2 seconds")

    tts = TTSEngine(rate=args.rate, volume=args.volume, enabled=not args.mute)
    # SpeechController owns the "word finished -> speak it as a whole" rule;
    # the GUI front end imports the same class.
    speech = SpeechController(tts=tts, word_pause=args.word_pause)

    print("Type-to-Voice: your keyboard stands in for the camera.")
    print(
        f"Type letters; the whole word is spoken after {args.word_pause:.1f}s of no typing "
        "or at once on Space / Enter."
    )
    print(HELP)

    def run_command(raw: str) -> bool:
        """Run a slash command. Returns False when the user wants to quit."""
        command = raw.strip().lower()
        if command in ("quit", "exit", "q"):
            return False
        if command in ("help", "h", "?"):
            print(HELP)
        elif command in ("backspace", "bs", "del"):
            print(f"  sentence: {speech.backspace()!r}")
        elif command in ("clear", "reset"):
            speech.clear()
            print("  sentence: ''")
        elif command == "mute":
            tts.set_enabled(False)
            print("  voice: muted")
        elif command == "unmute":
            tts.set_enabled(True)
            print("  voice: on")
        else:
            print(f"  unknown command '/{raw.strip()}'; try /help")
        return True

    command_chars: list[str] | None = None
    try:
        with KeyReader() as keys:
            while True:
                ch = keys.read(0.05)
                now = time.monotonic()

                if ch is None:
                    word = speech.tick(now)
                    if word is not None:
                        print(f"  speak: {word!r}   (pause)")
                        print(f"  sentence: {speech.get_sentence()!r}")
                    continue

                kind, value = _classify(ch)

                if command_chars is not None:
                    # Typing a /command: echo characters until Enter.
                    if kind == "enter":
                        command = "".join(command_chars).strip()
                        command_chars = None
                        print()
                        if not run_command(command):
                            break
                    elif kind == "backspace":
                        if command_chars:
                            command_chars.pop()
                            sys.stdout.write("\b \b")
                            sys.stdout.flush()
                    elif kind in ("ctrl-c", "eof"):
                        command_chars = None
                        print("\n  (command cancelled)")
                    elif ch.isprintable():
                        command_chars.append(ch)
                        sys.stdout.write(ch)
                        sys.stdout.flush()
                    continue

                if kind in ("ctrl-c", "eof"):
                    print()
                    break
                if kind == "letter":
                    result = speech.type_letter(value, now)
                    if result["committed_letter"] is not None:
                        print(
                            f"  + {result['committed_letter']}   "
                            f"word: {result['current_word']!r}   "
                            f"sentence: {result['sentence']!r}"
                        )
                elif kind in ("space", "enter"):
                    word = speech.finish_word()
                    if word is not None:
                        print(f"  speak: {word!r}")
                        print(f"  sentence: {speech.get_sentence()!r}")
                elif kind == "backspace":
                    print(f"  sentence: {speech.backspace()!r}")
                elif value == "/":
                    command_chars = []
                    sys.stdout.write("  command> ")
                    sys.stdout.flush()
    except KeyboardInterrupt:
        print("\nbye")
    finally:
        speech.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
