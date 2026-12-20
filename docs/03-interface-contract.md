# Interface Contract (v1.4 — paste this into the group chat)

Purpose: nobody writes conflicting code. Three boundaries are defined: **P2 → P4 → P3**.
`SpeechController` (section 3b) is the recommended way for Person 3 to wire Persons 4's layer.
Anything not written here is not agreed.

---

## 1. Frame contract (Person 2 → Person 3, and Person 2 → Person 4)

Person 2's capture/inference layer produces one record per processed frame:

```python
@dataclass(frozen=True)
class Detection:
    frame_index: int          # monotonically increasing
    timestamp: float          # time.monotonic() at capture
    letter: str | None        # single A-Z char, or None when no hand / below threshold
    confidence: float         # 0.0-1.0, for whichever letter was chosen
    bbox: tuple[int, int, int, int] | None   # x1, y1, x2, y2 in frame pixels
    fps: float                # rolling FPS, display only
```

Rules:

- `letter` is **`None`** when no hand is present. Never `""`, never `"None"`, never a space.
  One absence value across the whole codebase.
- `letter` is the **raw per-frame argmax** — Person 2 does **not** apply a hold timer or a
  duplicate filter. Those belong to `WordBuilder` (see review item B2).
- `bbox` is `None` exactly when `letter` is `None`.
- `timestamp` comes from `time.monotonic()`, never `time.time()`.

If Person 2 would rather expose a pre-debounced letter, that is allowed but must be written here
first, and `hold_time` drops to 0.2 s so the user does not wait for two timers.

---

## 2. Person 4 → Person 3, contract A: `WordBuilder`

Final signature (the handoff's, plus one additive keyword-only parameter):

```python
class WordBuilder:
    def __init__(self, hold_time: float = 0.8, cooldown: float = 2.5,
                 auto_space_time: float = 7.5, enable_auto_space: bool = True, *,
                 reset_gap: float = 0.7, min_confidence: float = 0.35) -> None: ...

    def update(self, detected_letter: str | None, timestamp: float | None = None, *,
               confidence: float = 1.0) -> dict: ...

    def add_space(self) -> str | None: ...
    def backspace(self) -> str: ...
    def clear(self) -> str: ...
    def get_sentence(self) -> str: ...

    # additive, optional, safe to ignore
    def set_hold_time(self, seconds: float) -> None: ...
    def set_cooldown(self, seconds: float) -> None: ...
    def set_auto_space(self, enabled: bool, seconds: float | None = None) -> None: ...
```

`update()` returns exactly these seven keys:

| Key | Type | Meaning |
| --- | --- | --- |
| `sentence` | `str` | Full text so far |
| `current_word` | `str` | Text after the last space |
| `candidate_letter` | `str \| None` | Letter currently being held |
| `hold_progress` | `float` | `0.0`–`1.0`, for the UI bar |
| `committed_letter` | `str \| None` | Non-`None` for exactly one call |
| `completed_word` | `str \| None` | Non-`None` for exactly one call |
| `auto_space_remaining` | `float` | Seconds left before auto-space closes the word; `0.0` when no countdown is running |

Default duplicate timing: a repeated letter needs either a clean gap of at least
`reset_gap` **0.7 s** (a different letter or no hand) **or** a continuous hold for
`cooldown` **2.5 s** after the previous commit. A short tracking dropout between
repeated signs must not count as a deliberate gap. Raise `reset_gap` or `cooldown`
if a live camera still produces too many accidental doubles.

Resolution of the previously undefined points:

- **`backspace()` and `clear()` return the resulting full sentence**, not the removed character.
  `backspace()` on an empty builder returns `""`. `backspace()` deletes the last character of the
  sentence whatever it is (a space joins two words back together) and recomputes `current_word`.
- **`backspace()` also cancels an in-progress hold**, so a letter cannot re-commit immediately
  after deletion.
- **`add_space()` returns the completed word** it just closed, else `None`; it never creates two
  spaces in a row.
- **`committed_letter` and `completed_word` can both be non-`None` in one call** only if a space
  is added on the same frame a letter commits — in practice they are disjoint; code should check
  each independently, not `elif`.
- **`update()` never raises** for any input. Unknown characters, wrong types, `None`
  timestamps, and non-increasing timestamps are all handled by ignoring the frame.
- `confidence < min_confidence` is treated as `None` (no hand), so a weak detection cannot type.
- The class is **not thread-safe**. Person 3 calls it from the GUI thread only. One owner.

---

## 3. Person 4 → Person 3, contract B: `TTSEngine`

```python
class TTSEngine:
    def __init__(self, rate: int = 160, volume: float = 1.0, enabled: bool = True) -> None: ...
    def speak(self, text: str, interrupt: bool = False) -> None: ...
    def set_enabled(self, enabled: bool) -> None: ...
    def is_enabled(self) -> bool: ...
    def shutdown(self) -> None: ...
```

Guarantees Person 3 may rely on:

1. **`speak()` never blocks and never raises.** Empty/whitespace strings are ignored. Calling it
   after `shutdown()` is a silent no-op.
2. **`__init__` returns fast (< 50 ms)** and starts the worker immediately. Startup cost of the
   underlying engine is not paid on the first word.
3. **`set_enabled(False)`** stops current speech and drops the queue, but keeps the worker alive.
   Re-enabling speaks again without re-initialising anything.
4. **Queue depth never exceeds 3.** Oldest utterance is dropped in favour of the newest.
5. **`shutdown()` is idempotent** and returns within ~3 s. Call it from the window-close handler
   and from `atexit`; two calls are safe.
6. If the audio backend is missing (headless Linux, no voice installed, COM failure), the engine
   degrades to silent and `is_enabled()` still reports the user's setting. **No exception
   surfaces to the caller, ever.**

Constraints Person 3 must honour (not optional):

- **`app.py` must have an `if __name__ == "__main__": main()` guard.** The TTS worker is a real
  subprocess on Windows; without the guard the app respawns itself indefinitely.
- **Construct `TTSEngine` inside `main()`,** never at module import time — the child process
  re-imports the module.
- Keep the `TTSEngine` reference on the app object and call `shutdown()` on close. Do not let it
  be garbage collected while speaking.

---

## 3b. Person 4 → Person 3, contract B2: `SpeechController` — when a word is spoken

The rule *"each committed camera letter is spoken once, then a finished word is spoken
once as a whole"* lives in the library, not in the GUI. `SpeechController` wraps one
`WordBuilder` and one `TTSEngine` and owns the `tts.speak()` calls. The mock demo, the
terminal demo and the GUI all mirror this behaviour.

```python
class SpeechEngine(Protocol):          # anything with this shape is accepted
    def speak(self, text: str, interrupt: bool = False) -> None: ...
    def set_enabled(self, enabled: bool) -> None: ...
    def is_enabled(self) -> bool: ...
    def shutdown(self) -> None: ...

class SpeechController:
    def __init__(self, builder: WordBuilder | None = None, tts: TTSEngine | None = None,
                 *, word_pause: float = 1.2) -> None: ...

    # camera path (detection stream from Person 2)
    def feed(self, detected_letter: str | None, timestamp: float | None = None,
             *, confidence: float = 1.0) -> dict: ...

    # keyboard path (typed letters, Space / Enter, optional buttons)
    def type_letter(self, char: str, now: float | None = None) -> dict: ...
    def tick(self, now: float | None = None) -> str | None: ...
    def finish_word(self) -> str | None: ...

    def backspace(self) -> str: ...
    def clear(self) -> str: ...
    def get_sentence(self) -> str: ...
    @property
    def last_spoken_word(self) -> str | None: ...
    def set_enabled(self, enabled: bool) -> None: ...
    def is_enabled(self) -> bool: ...
    def shutdown(self) -> None: ...
```

Rules:

- **Camera path.** Call `feed(letter, det.timestamp, confidence=det.confidence)` every
  frame instead of `word_builder.update()`. It returns the seven `WordBuilder` keys
  **plus `spoken_word: str | None`**. On the frame where `committed_letter` is set,
  the controller calls `tts.speak(committed_letter)` once as immediate feedback; that
  letter is not reported in `spoken_word`. When a word finishes — auto-space after
  `auto_space_time` (7.5 s) of no hand — the controller then calls `tts.speak(word)`
  once, on that frame, and reports it in `spoken_word` (same frame as
  `completed_word`). For `HELLO` the speech calls are `H`, `E`, `L`, `L`, `O`, then
  `HELLO`. **Do not call `tts.speak()` for `committed_letter`, `completed_word` or
  `spoken_word` in the GUI**; that would speak them twice.
- **Keyboard path.** `type_letter("h", now)` adds a letter immediately (the hold is
  simulated, there is no camera). Call `tick(now)` once per GUI tick: when
  `now - last_typed_at >= word_pause` (default 1.2 s) the finished word is spoken
  once and `tick()` returns it, else `None`. `finish_word()` (Space / Enter / Finish
  button) closes and speaks the current word at once and returns it. `type_letter`
  returns the `WordBuilder` keys plus `spoken_word=None`. The keyboard path still
  speaks only the finished word, not each typed letter.
- **The two timers are independent.** `tick()` never closes a camera-built word;
  a camera word closes only by auto-space or `finish_word()`.
- `finish_word()` works for both paths (`WordBuilder.add_space()` → speak the result
  if non-empty).
- `backspace()`, `clear()`, `get_sentence()` pass straight through to `WordBuilder`;
  `set_enabled()`, `is_enabled()`, `last_spoken_word` and `shutdown()` pass through
  to `TTSEngine`. `shutdown()` is idempotent.
- **Auto-space countdown.** `auto_space_remaining` is the builder's live time left
  (`auto_space_time` minus the no-hand elapsed time, rounded to frame timestamps).
  It is `0.0` when the switch is disabled, the current word is empty, or a hand is
  present, and resets to the full timeout when the hand leaves again. The countdown
  begins on the caller's first consecutive `None` frame: with the anti-flicker
  stabilizer in `main.py`, that is about 0.3 s after the last raw hand frame, so the
  word closes about `auto_space_time + 0.3 s` after the hand actually leaves.
- **One owner, GUI thread only** (same rule as `WordBuilder`). Every call is
  non-blocking: the only audio call is `TTSEngine.speak()`.
- If `tts` is omitted a default `TTSEngine()` is created — still do that inside
  `main()` so the Windows `spawn` child does not re-import the app.
- `word_pause` must be `>= 0.2` s, else `ValueError`.

Minimum GUI wiring:

```python
speech = SpeechController(tts=TTSEngine())            # inside main()

# each camera frame
event = speech.feed(det.letter, det.timestamp, confidence=det.confidence)
ui.show(event)                                        # sentence, hold_progress, auto_space_remaining, ...
if event["spoken_word"]:
    pass                                              # already sent to TTS; nothing to do

# keyboard / buttons (optional)
speech.type_letter("h"); speech.tick()                # once per GUI tick
speech.finish_word()                                  # Space / Enter / Finish
speech.backspace(); speech.clear()

speech.shutdown()                                     # window close
```

---

## 4. Person 4 → Person 3, contract C: QA logger

```python
class BenchmarkLogger:
    def __init__(self, tag: str, capacity: int = 100_000) -> None: ...
    def record(self, *, frame_ts: float, inference_ms: float,
               tts_dispatch_ms: float | None = None) -> None: ...
    def summary(self) -> dict: ...
    def to_csv(self, path: str, *, hardware: dict | None = None) -> str: ...
```

- `record()` is called from the capture loop: single writer, no lock, no file I/O, < 5 µs.
- `summary()` and `to_csv()` are called from the main thread at the end of a run.
- `tag` is the condition name (`good_light`, `low_light`, `cluttered_bg`, `fast_signing`, `no_hand`).
- CSV is written `utf-8-sig` so Excel opens it without mojibake.

---

## 5. Startup and shutdown order (the whole app)

```
main()
 ├─ cv2 access / camera open                     (P2)
 ├─ load model (ONNX or .pt)                     (P2)
 ├─ speech = SpeechController(tts=TTSEngine())   ← worker starts     (P4)
 ├─ BenchmarkLogger(tag)                         (P4)
 └─ GUI loop                                     (P3)
      each frame:
        det   = P2.step()
        event = speech.feed(det.letter, det.timestamp, confidence=det.confidence)
        UI update from event (sentence, current_word, hold_progress, ...)
        # the controller speaks committed_letter and event["spoken_word"] itself
        logger.record(...)
      on close:
        logger.to_csv(...)
        speech.shutdown()                           # -> tts.shutdown()
        camera release                              (P2)
```

Order matters: TTS worker first so the first word has a warm engine, GUI last so nothing renders
into a half-built model. Shutdown in reverse: stop producing `speak()` calls, then shut TTS down,
then release the camera.

`WordBuilder.update()` and `TTSEngine.speak()` remain available if Person 3 prefers to own the
wiring; then Person 3 must call `tts.speak(committed_letter)` on the `committed_letter` frame and
`tts.speak(completed_word)` on the `completed_word` frame itself (see contract B). Using
`SpeechController.feed()` instead is the recommended path and is what the demos use.

---

## 6. Change log

| Date | Change | Agreed by |
| --- | --- | --- |
| 2026-12-07 | v1 created: added optional `confidence`, defined `backspace`/`clear` return, named the `__main__` guard constraint, fixed letter-ownership split | P4 (pending P2/P3 confirm) |
| 2026-12-15 | v1.1 added contract B2 `SpeechController`: the auto-speak rule (a finished camera word is spoken once on the `completed_word` frame; a typed word is spoken after `word_pause` idle) lives in this class, so the GUI only calls `feed()` / `type_letter()` + `tick()` and must not call `tts.speak(completed_word)` itself | P4 |
| 2026-12-20 | v1.2 camera path voices each committed letter on its commit frame, then the whole finished word once; `spoken_word` still reports only the word. Keyboard path unchanged | P4 |
| 2026-12-20 | v1.3 auto-space default widened from 5.0 s to 10.0 s after it still felt too short in live use; `WordBuilder.update()` adds `auto_space_remaining` (seconds left, `0.0` when inactive) so the overlay can show the countdown | P4 |
| 2026-12-20 | v1.4 auto-space default lowered to 7.5 s in live use; double letters made harder: clean reset gap widened from 0.3 s to 0.7 s and same-letter cooldown from 1.5 s to 2.5 s. `reset_gap` is now shown in the constructor signature | P4 |
