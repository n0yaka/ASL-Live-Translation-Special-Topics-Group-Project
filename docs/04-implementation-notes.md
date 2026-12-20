# Implementation notes and evidence log

Everything below was run on this machine on 2026-12-07, not estimated.

- OS: Windows 11 build 26300, Asia/Kuala_Lumpur
- Python: **3.14.5** (`C:\Python314\python.exe`), virtual environment `.venv/`
- `pyttsx3` **2.99**, backend **SAPI5** (Microsoft Hazel / Zira installed)
- No CUDA in the project venv; this layer does not touch the GPU

## 1. What is built

| Deliverable | Source | Tests |
| --- | --- | --- |
| A — `WordBuilder` | `src/text_audio/word_builder.py` | 45 |
| B — `TTSEngine` | `src/text_audio/tts_engine.py` | 9 |
| Bridge — `SpeechController` (auto-speak rule) | `src/text_audio/speech_controller.py` | 12 (`test_speech_controller.py`) + 16 in `test_type_to_voice.py` |
| C — tests + camera-free demo | `tests/` | — |
| D — `BenchmarkLogger` | `src/qa/benchmark_logger.py` | 10 |
| E — diagrams | `docs/architecture.md` | — |

`pytest -q` → **95 passed** (last run 2026-12-20; most of the time is spawning real
TTS worker processes). NumPy, OpenCV and the GUI toolkits are not needed to run any
of it.

## 2. Measured results

### Hot path (the numbers the report needs)

| Metric | Budget | Measured |
| --- | --- | --- |
| `WordBuilder.update()` mean | < 1 ms | **0.032 ms** real-time run, 0.0014 ms in a tight loop |
| `WordBuilder.update()` p99 | < 1 ms | **0.006 ms** (20 000 iterations, A–Z cycling) |
| `TTSEngine.speak()` p99 | < 5 ms | **0.468 ms** mean, **0.886 ms** worst case |
| Demo loop FPS | ≥ 15 | **20.2 FPS** over 681 frames with audio live |
| Frames ≥ 15 FPS | 100 % | **100 %**, min instant FPS 16.0 |
| Camera-style feedback | — | `H E L L O HELLO W O R L D WORLD` — 12 utterances, no repeats |
| Word events spoken | — | `HELLO`, `WORLD` — one each, no repeats |

The demo run produced `logs/demo.csv` (681 rows) and this summary:

```
 mean FPS            : 20.2
 min FPS             : 16.0
 5th percentile FPS  : 18.3
 frames >= 15 FPS    : 100.0 %
 inference mean      : 0.03 ms
 TTS dispatch p95    : 1.070 ms
 TTS dispatch max    : 1.070 ms
 TTS utterances      : 12
```

`inference mean` there is the *word-builder* cost, because the demo has no model.
When Person 3 wraps the real pipeline, the same logger reports the model's
inference time without any change to the logger.

### Cold-start costs (why they are off the hot path)

| Step | Time |
| --- | --- |
| `import text_audio.tts_engine` | 8 ms (pyttsx3 is imported lazily, inside the worker) |
| `TTSEngine()` constructor | ~15 ms (spawns the child, returns immediately) |
| `pyttsx3.init()` + COM init **in the child** | 162 ms + 16 ms |
| First audible word after `TTSEngine()` | ≈ 0.4 s (not on the caller's thread) |

## 3. Runbook

```bash
# from the repo root, Windows
.venv/Scripts/python.exe -m pytest -q                       # everything
.venv/Scripts/python.exe -m pytest tests/test_word_builder.py -v
.venv/Scripts/python.exe tests/mock_demo.py                 # ~33 s, speaks aloud
.venv/Scripts/python.exe tests/mock_demo.py --fast --quiet  # instant, silent
.venv/Scripts/python.exe tests/mock_demo.py --interactive   # keyboard driven
.venv/Scripts/python.exe tests/mock_demo.py --words "SIGN LANGUAGE" --tag good_light
.venv/Scripts/python.exe tests/type_to_voice.py              # type letters; pause, Space or Enter speaks the whole word
```

`type_to_voice.py` reads one key at a time. Letters accumulate into one word (a
double letter is easy: the 0.1 s gap between key presses counts as a reset). The
whole word is spoken once when you pause for `--word-pause` seconds (default 1.2 s),
or at once with Space / Enter. Raise `--word-pause` if you pause a lot between
letters of the same word.

`--interactive` keys: letter keys "hold" a sign, `Space` finishes the word,
`Backspace` deletes a character, `Esc` lifts the hand out of frame, `q` quits.
That mode is the one to record if the camera pipeline is not ready yet.

## 4. Recording script for the individual demo video (≈ 2 min)

1. **0:00–0:15 — context.** Show `docs/architecture.md` diagram 1. One sentence:
   "I own everything between a recognised letter and a spoken word."
2. **0:15–0:45 — the problem.** Run `pytest tests/test_word_builder.py -v` and let
   the hold-timer / spam / double-letter tests pass on screen. Point at
   `test_holding_one_letter_does_not_spam` and `test_hello_requires_both_doubles`:
   these are the two rules that make the letters usable.
3. **0:45–1:15 — live behaviour.** Run `mock_demo.py` (audio on). Narrate the bar:
   hold fills to 100 %, the committed letter is spoken, second `L` needs a gap,
   the word closes after 7.5 s of no hand, with the countdown in the HUD, and the
   whole word is then spoken.
4. **1:15–1:40 — why audio cannot stall video.** Show diagram 3, then run
   `pytest tests/test_tts_engine.py -v` — specifically
   `test_speak_returns_far_below_budget` (200 calls, p99 < 5 ms) and
   `test_shutdown_is_clean_and_idempotent`.
5. **1:40–2:00 — QA.** Show the CSV in Excel and the printed summary table. Say
   what it is for: three lighting conditions × per-frame FPS and latency for the
   evaluation chapter.

Optional: `mock_demo.py --interactive` at the end, typing a word by hand, to prove
it is not a pre-recorded animation.

## 5. OS quirks (for the contribution log and report)

**Windows — SAPI5.**
`pyttsx3.init()` picks the SAPI5 driver and enumerates the installed Microsoft
voices (`engine.getProperty("voices")`). COM has to be initialised on the thread
that speaks; the worker calls `pythoncom.CoInitialize()` explicitly because
pyttsx3 only sometimes does it for you, and the failure mode is a silent hang, not
an exception.

**Linux — espeak-ng.**
`pyttsx3` needs the shared library, not just the Python package:

```bash
sudo apt install espeak-ng libespeak-ng1
```

Without it, `pyttsx3.init()` raises `OSError: libespeak.so.1: cannot open shared
object file` — in our design that surfaces as `last_error()` on the engine and the
app keeps running silently, which is the intended degradation. Voice quality is
noticeably worse than SAPI5; for the demo video, record on Windows.

**macOS.** `NSSpeechSynthesizer` is deprecated in recent macOS; pyttsx3 may raise
`AttributeError`. Not tested here, and not required for the course.

**Windows multiprocessing.** The start method is `spawn`, so `app.py` **must**
guard its entry point:

```python
if __name__ == "__main__":
    main()
```

Without it the child re-executes the module, opens a second window, and on Windows
the process tree can loop. This is the one integration rule that breaks an app
loudly, so it is called out in `03-interface-contract.md` too.

**Antivirus / SmartScreen.** Spawning a Python child process on first run can
trigger a Defender prompt on some machines; it is a false positive caused by
`multiprocessing` creating `python.exe` again. Cached after the first run.

## 6. What is left for integration (Persons 2 and 3)

1. Person 2 emits `letter=None` (never `""`) and a `confidence`; Person 3 passes
   both into `update(letter, timestamp, confidence=conf)`.
2. Person 3 wires Person 4's layer through **`SpeechController`** (contract B2 in
   `03-interface-contract.md`): construct `SpeechController(tts=TTSEngine())` inside
   `main()`, call `event = speech.feed(det.letter, det.timestamp, confidence=det.confidence)`
   for every camera frame, and call `speech.shutdown()` on window close. The controller
   voices each committed letter immediately, then speaks the finished word once by
   itself (`event["spoken_word"]`); the GUI must **not** call `tts.speak()` for either.
   For keyboard input use
   `speech.type_letter(ch, now)` plus `speech.tick(now)`; a "Finish word" button calls
   `speech.finish_word()`. `WordBuilder.update()` and `TTSEngine.speak()` still work
   directly if Person 3 prefers to own the wiring.
3. Person 3 wraps the pipeline with `BenchmarkLogger` for the three lighting
   conditions and hands over three CSVs.
4. Agree the letter set with Person 1: **J and Z are motion letters**, so a static
   bounding-box classifier cannot separate `J` from `I` or `Z` from an open hand.
   Recommendation stands: 24 static classes (A–Y, minus J) and document the
   limitation in the report (see `00-plan-review.md`, item B1).
5. Nothing in this layer needs to change for any of the above.

## 7. Integration status (`main`)

`main.py` from `origin/feat/integrate-pipeline` now calls the real
`SpeechController(tts=TTSEngine())` inside `main()`. Its old 12-frame hold counter and
its own sentence string were removed, so hold timing, duplicate protection,
auto-space, backspace and clear all happen in `WordBuilder`. Each committed camera
letter is voiced immediately and a finished word is then spoken once by the
controller.

- Every camera frame feeds the anti-flicker `stable_label` (never the raw display
  label), with the frame timestamp and the last known confidence for that label.
  Toggling `S` still only switches the overlay between smoothed and raw display.
- Space calls `finish_word()`, Backspace calls `backspace()`, `C` calls `clear()`.
  `S`, `M` and `Q` keep their original camera/display meanings.
- `speech.shutdown()`, `cap.release()` and `cv2.destroyAllWindows()` run in `finally`.
- `tests/test_main_integration.py` replaces the camera, YOLO model, overlay and TTS
  worker with fakes, then runs the real `main()` with the real stabilizer and Person 4
   code. It checks each letter is spoken once and then the whole word once,
   Space/Backspace/C behaviour, that the displayed sentence and hold progress come
   from the controller, and shutdown.
- Verified on Windows: 92 passed in the team `.venv-app` after installing
  `requirements-person4-dev.txt` there. The earlier integration baseline was 89
  before the new timing test. A live camera and the trained `best.pt` weights were
  not available for this automated check.
- **Auto-space delay widened to 5.0 s after live use.** The original 2.0 s pause
  closed words while the user was still forming a sentence. The default in
  `WordBuilder`, the mock demo and `AUTO_SPACE_TIME` in `main.py` were raised to 5.0 s;
  `mock_demo.py --auto-space-time` and `WordBuilder(auto_space_time=...)` still
  override it. That was still reported as too quick in live use, so the next bullet
  widens it again. The keyboard path's separate `word_pause` (1.2 s) is unchanged.
- **Auto-space widened to 10.0 s and surfaced as a live countdown.** After live
  feedback that the 5 s pause still felt too short, the defaults in
  `WordBuilderConfig` / `WordBuilder`, `AUTO_SPACE_TIME` in `main.py` and
  `mock_demo.py` are now **10.0 s**; `--auto-space-time` and
  `WordBuilder(auto_space_time=...)` still override them. `WordBuilder.update()`
  now also returns `auto_space_remaining` (seconds until the space, `0.0` when
  disabled, empty, or a hand is present), and `SpeechController.feed()` passes it
  through. `main.py` sends it to `ASLOverlayUI.render()`, which draws
  `AUTO-SPACE IN n.n s` on the right of the caption header, amber normally and red
  during the last 3 s; it disappears once a hand returns or the space fires. The
  countdown is the builder's real remaining time, so with the 10-frame/6-vote
  stabilizer the word closes about **10.3 s after the last raw hand frame** (the
  extra 0.3 s is voter settling). The mock demo's status line shows the same
  countdown, and its default scripted pause is `auto_space_time + 0.4 s`.
- **Camera feedback voices letters, then the word.** After the user asked to hear
  `H E L L O` followed by `HELLO`, `SpeechController.feed()` now calls
  `tts.speak(committed_letter)` on each commit frame and then `tts.speak(word)` once
  on the `completed_word` frame. `spoken_word` still reports only the word, and the
  keyboard path is unchanged. The mock demo mirrors this: its scripted silence is
  now `auto_space_time + 0.4 s`, so it actually closes and voices both `HELLO` and
  `WORLD`. Both `--fast --quiet` and a live-audio run showed 12 utterances and
  sentence `'HELLO WORLD '`; the live run after the countdown change held
  **20.2 FPS over 681 frames**, with TTS dispatch p95/max **1.070 ms** and all
  **92 tests passing**.
- **Auto-space lowered to 7.5 s; double letters made harder.** Live feedback
  asked for a shorter word gap but fewer accidental repeats. The defaults in
  `WordBuilderConfig` / `WordBuilder`, `AUTO_SPACE_TIME` in `main.py` and
  `mock_demo.py` are now **7.5 s**; the mock's scripted gap before a repeated
  letter is **0.8 s** and its `space_wait` is **7.9 s**. A repeated letter now
  needs either a clean **0.7 s** reset gap (was 0.3 s) or a continuous
  **2.5 s** same-letter cooldown (was 1.5 s). Through the 10-frame/6-vote
  stabilizer, the shortest raw no-hand gap that reaches the clean reset path
  is **14 frames = 0.7 s**, versus **6 frames = 0.3 s** before; holding the same
  sign still allows a repeat once the longer cooldown expires. The added tests
  cover both sides of the clean-gap boundary, the new defaults, and the 7.5 s
  HUD countdown. Full suite: **95 passed** (92 layer + 3 app wiring).
  `mock_demo.py --fast --quiet` still produces `'HELLO WORLD '`, 12 utterances,
  650 frames at 20.0 FPS.
- Still open: `BenchmarkLogger` is not wired into `main.py`; its three lighting CSVs
  remain a Person 3/QA hookup.
