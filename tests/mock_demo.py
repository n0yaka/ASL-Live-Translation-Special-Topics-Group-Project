#!/usr/bin/env python
"""Interactive proof that the text/audio layer works, with no camera and no GUI.

It feeds a synthetic 20 FPS letter stream into :class:`WordBuilder`, draws the
hold-progress bar a real UI would draw, and speaks each committed letter and
then each finished word through :class:`TTSEngine`. Everything is also recorded
by :class:`BenchmarkLogger`, so one run produces the CSV and the summary table
for the report.

Examples::

    python tests/mock_demo.py                      # scripted "HELLO WORLD"
    python tests/mock_demo.py --words "SIGN TEST"  # spell something else
    python tests/mock_demo.py --fast               # instant, no sleeping, no audio
    python tests/mock_demo.py --interactive        # type letters on the keyboard
    python tests/mock_demo.py --mute               # silent run

In ``--interactive`` mode, which is the one to record on video: hold a letter key
down as if holding the sign (the letter stays "visible" until you release it or
change letters), ``Space`` finishes the word, ``Backspace`` deletes a character,
``Esc`` lifts your hand out of frame, ``q`` quits.
"""

from __future__ import annotations

import argparse
import os
import random
import sys
import time
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from qa.benchmark_logger import BenchmarkLogger  # noqa: E402
from text_audio.tts_engine import TTSEngine  # noqa: E402
from text_audio.word_builder import WordBuilder  # noqa: E402

BAR_WIDTH = 20
END = "\x00end"


# --------------------------------------------------------------------- timeline


def build_segments(
    text: str,
    hold: float = 0.95,
    gap: float = 0.80,
    space_wait: float = 7.90,
) -> list[tuple[float, str | None]]:
    """Turn a target string into ``(duration, letter)`` segments.

    ``gap`` is deliberately longer than the builder's 0.7 s reset gap so a double
    letter (``LL`` in ``HELLO``) is possible the same way a real user would make
    it: by dropping the hand for a clear pause between the two letters.
    """
    segments: list[tuple[float, str | None]] = []
    for index, char in enumerate(text):
        if char.isspace():
            segments.append((space_wait, None))
            continue
        segments.append((hold, char))
        segments.append((gap, None))
        # a word boundary already gets its long silence from the space itself
        if index + 1 < len(text) and text[index + 1].isspace():
            segments.pop()
    # trailing silence so the very last word is closed (and spoken) too
    segments.append((space_wait, None))
    return segments


def letter_at(segments: list[tuple[float, str | None]], t: float) -> str | None | object:
    """Return the letter visible at time ``t`` or :data:`END` past the end."""
    cursor = 0.0
    for duration, letter in segments:
        if t < cursor + duration:
            return letter
        cursor += duration
    return END


# ---------------------------------------------------------------- presentation


class LiveLine:
    """Single-line status display with a hold-progress bar."""

    def __init__(self) -> None:
        self._width = 0
        self._enabled = sys.stdout.isatty()

    def render(self, text: str) -> None:
        if not self._enabled:
            return
        padding = max(0, self._width - len(text))
        sys.stdout.write("\r" + text + " " * padding)
        sys.stdout.flush()
        self._width = len(text)

    def log(self, text: str) -> None:
        if self._enabled:
            sys.stdout.write("\r" + " " * self._width + "\r")
        print(text, flush=True)
        self._width = 0


def bar(progress: float) -> str:
    filled = int(round(max(0.0, min(1.0, progress)) * BAR_WIDTH))
    return "[" + "#" * filled + "-" * (BAR_WIDTH - filled) + "]"


# ------------------------------------------------------------------ key polling


class KeyPoller:
    """Non-blocking key reader. Only the Windows (msvcrt) path is implemented."""

    def __init__(self) -> None:
        self.available = os.name == "nt"
        if self.available:
            import msvcrt

            self._msvcrt = msvcrt

    def poll(self) -> str | None:
        if not self.available:
            return None
        import msvcrt

        if not msvcrt.kbhit():
            return None
        key = msvcrt.getwch()
        if key in ("\x00", "\xe0"):  # arrow / function key: consume the second byte
            msvcrt.getwch()
            return None
        if key in ("\r", "\n"):
            return "ENTER"
        if key == "\x08":
            return "BACKSPACE"
        if key == "\x1b":
            return "ESC"
        if key == " ":
            return "SPACE"
        return key.upper() if key.isalpha() else None


# ---------------------------------------------------------------- demo runners


def run_scripted(args: argparse.Namespace, builder: WordBuilder, tts: TTSEngine) -> int:
    # Leave 0.4 s on top of the builder's auto-space pause so the word closes
    # before the synthetic hand appears again.
    segments = build_segments(
        args.words,
        hold=args.hold,
        space_wait=args.auto_space_time + 0.4,
    )
    total = sum(duration for duration, _ in segments)
    fps = args.fps
    line = LiveLine()
    logger = BenchmarkLogger(tag=args.tag)

    rng = random.Random(7)
    speak_samples: list[float] = []
    update_samples: list[float] = []
    commits: list[str] = []
    words: list[str] = []

    frame_dt = 1.0 / fps
    if args.fast:
        start = 0.0
        now = 0.0
        index = 0
        while True:
            letter = letter_at(segments, now)
            if letter is END:
                break
            started = time.perf_counter()
            state = builder.update(letter, now)
            update_samples.append((time.perf_counter() - started) * 1000.0)
            logger.record(
                frame_ts=now,
                inference_ms=update_samples[-1],
                tts_dispatch_ms=_speak_if_needed(state, tts, speak_samples),
            )
            _report(state, commits, words, line, quiet=args.quiet)
            now += frame_dt
            index += 1
        achieved_fps = fps
    else:
        wall_start = time.monotonic()
        next_frame = wall_start
        frames = 0
        while True:
            now = time.monotonic() - wall_start
            if now > total:
                break
            letter = letter_at(segments, now)
            if letter is END:
                break
            started = time.perf_counter()
            state = builder.update(letter, now)
            update_samples.append((time.perf_counter() - started) * 1000.0)
            logger.record(
                frame_ts=now,
                inference_ms=update_samples[-1],
                tts_dispatch_ms=_speak_if_needed(state, tts, speak_samples),
            )
            _report(state, commits, words, line, quiet=args.quiet)
            frames += 1
            line.render(
                f"{now / max(total, 1e-9) * 100:5.1f}% | {_status(state, fps, frames, now)}"
            )
            next_frame += frame_dt * rng.uniform(0.9, 1.1)
            delay = next_frame - time.monotonic()
            if delay > 0:
                time.sleep(delay)
        achieved_fps = frames / max(time.monotonic() - wall_start, 1e-9)

    _print_report(builder, logger, update_samples, speak_samples, commits, words,
                  achieved_fps, line, args)
    return 0


def run_interactive(args: argparse.Namespace, builder: WordBuilder, tts: TTSEngine) -> int:
    keys = KeyPoller()
    if not keys.available:
        print("Interactive mode needs Windows (msvcrt). Use the scripted demo instead.")
        return 2

    line = LiveLine()
    logger = BenchmarkLogger(tag=args.tag if args.tag != "default" else "interactive")
    print("Interactive mode: press letter keys to 'hold' a sign.")
    print("  Space = finish word, Backspace = delete, Esc = no hand, q = quit\n")

    sticky: str | None = None
    speak_samples: list[float] = []
    update_samples: list[float] = []
    commits: list[str] = []
    words: list[str] = []

    frame_dt = 1.0 / args.fps
    wall_start = time.monotonic()
    frames = 0
    next_frame = wall_start
    try:
        while True:
            key = keys.poll()
            if key == "q":
                break
            if key == "SPACE":
                word = builder.add_space()
                if word:
                    words.append(word)
                    _speak(word, tts, speak_samples)
                    line.log(f'  >> manual space, spoke "{word}"')
            elif key == "BACKSPACE":
                line.log(f"  << backspace -> {builder.get_sentence()!r}")
                builder.backspace()
            elif key == "ESC":
                sticky = None
            elif key == "ENTER":
                word = builder.add_space()
                if word:
                    words.append(word)
                    _speak(word, tts, speak_samples)
            elif key is not None and len(key) == 1 and key.isalpha():
                sticky = key

            now = time.monotonic() - wall_start
            started = time.perf_counter()
            state = builder.update(sticky, now)
            update_samples.append((time.perf_counter() - started) * 1000.0)
            logger.record(
                frame_ts=now,
                inference_ms=update_samples[-1],
                tts_dispatch_ms=_speak_if_needed(state, tts, speak_samples),
            )
            _report(state, commits, words, line, quiet=args.quiet)
            line.render(f"[holding {sticky or '-':<2}] {_status(state, args.fps, frames, now)}")
            frames += 1
            next_frame += frame_dt
            delay = next_frame - time.monotonic()
            if delay > 0:
                time.sleep(delay)
    except KeyboardInterrupt:
        line.log("\nInterrupted.")

    achieved_fps = frames / max(time.monotonic() - wall_start, 1e-9)
    _print_report(builder, logger, update_samples, speak_samples, commits, words,
                  achieved_fps, line, args)
    return 0


# --------------------------------------------------------------------- helpers


def _speak(word: str, tts: TTSEngine, samples: list[float]) -> float:
    started = time.perf_counter()
    tts.speak(word, interrupt=True)
    elapsed = (time.perf_counter() - started) * 1000.0
    samples.append(elapsed)
    return elapsed


def _speak_if_needed(state: dict, tts: TTSEngine, samples: list[float]) -> float | None:
    elapsed: float | None = None
    letter = state["committed_letter"]
    if letter:
        elapsed = _speak(str(letter), tts, samples)
    word = state["completed_word"]
    if word:
        word_elapsed = _speak(str(word), tts, samples)
        elapsed = word_elapsed if elapsed is None else elapsed + word_elapsed
    return elapsed


def _status(state: dict, fps: float, frames: int, now: float) -> str:
    measured = frames / now if now > 0 else fps
    candidate = state["candidate_letter"] or "-"
    remaining = state["auto_space_remaining"]
    countdown = f" space:{remaining:4.1f}s" if remaining > 0.0 else ""
    return (
        f"{measured:4.1f} fps {bar(state['hold_progress'])} "
        f"{state['hold_progress'] * 100:3.0f}% cand:{candidate:<2} "
        f"word:{state['current_word']!r:<8}{countdown} | {state['sentence']}"
    )


def _report(
    state: dict,
    commits: list[str],
    words: list[str],
    line: LiveLine,
    quiet: bool = False,
) -> None:
    if state["committed_letter"]:
        commits.append(state["committed_letter"])
        if not quiet:
            line.log(f"  + committed {state['committed_letter']!r}  -> {state['sentence']!r}")
    if state["completed_word"]:
        words.append(state["completed_word"])
        if not quiet:
            line.log(f'  >> word finished: "{state["completed_word"]}" (spoken)')


def _percentile(samples: list[float], pct: float) -> float:
    if not samples:
        return 0.0
    ordered = sorted(samples)
    index = min(len(ordered) - 1, int(len(ordered) * pct / 100.0))
    return ordered[index]


def _print_report(
    builder: WordBuilder,
    logger: BenchmarkLogger,
    update_samples: list[float],
    speak_samples: list[float],
    commits: list[str],
    words: list[str],
    achieved_fps: float,
    line: LiveLine,
    args: argparse.Namespace,
) -> None:
    line.log("")
    line.log("=" * 62)
    line.log(f"  final sentence : {builder.get_sentence()!r}")
    line.log(f"  letters typed  : {len(commits)}  ({''.join(commits)})")
    line.log(f"  words finished : {words}")
    line.log(f"  measured FPS   : {achieved_fps:.1f}")
    line.log(
        f"  update()       : mean {sum(update_samples) / max(len(update_samples), 1):.4f} ms, "
        f"p99 {_percentile(update_samples, 99):.4f} ms"
    )
    line.log(
        f"  speak()        : mean {sum(speak_samples) / max(len(speak_samples), 1):.3f} ms, "
        f"max {max(speak_samples) if speak_samples else 0.0:.3f} ms"
    )
    line.log("=" * 62)

    if args.csv and len(logger):
        path = logger.to_csv(args.csv, hardware=args.hardware)
        line.log(f"  CSV written    : {path}")
    if len(logger):
        print()
        logger.print_summary()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Camera-free demo of the ASL text/TTS layer.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--words", default="HELLO WORLD", help="text to spell out")
    parser.add_argument("--fps", type=float, default=20.0, help="simulated camera FPS")
    parser.add_argument("--hold", type=float, default=0.95,
                        help="seconds each synthetic letter is held")
    parser.add_argument("--fast", action="store_true",
                        help="no sleeping (instant run, useful for CI)")
    parser.add_argument("--interactive", action="store_true",
                        help="drive the builder from the keyboard instead")
    parser.add_argument("--mute", action="store_true", help="do not speak")
    parser.add_argument("--quiet", action="store_true", help="only print the final report")
    parser.add_argument("--tag", default="default", help="benchmark condition tag")
    parser.add_argument("--csv", default="logs/demo.csv", help="where to write the CSV")
    parser.add_argument("--hardware", default=None, help="hardware note for the CSV header")
    parser.add_argument("--hold-time", type=float, default=0.8,
                        help="WordBuilder hold confirmation time")
    parser.add_argument("--auto-space-time", type=float, default=7.5)
    args = parser.parse_args(argv)

    tts = TTSEngine(rate=170, enabled=not (args.mute or args.fast))
    if not (args.mute or args.fast):
        if not tts.wait_ready(timeout=10.0):
            print("warning: TTS backend did not start; continuing silently")
        error = tts.last_error()
        if error:
            print(f"warning: TTS backend error: {error}; continuing silently")

    builder = WordBuilder(
        hold_time=args.hold_time,
        auto_space_time=args.auto_space_time,
    )
    try:
        if args.interactive:
            return run_interactive(args, builder, tts)
        return run_scripted(args, builder, tts)
    finally:
        tts.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
