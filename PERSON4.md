# Real-Time ASL Alphabet Translator — Person 4 scope (integrated on `main`)

Course project (WIG3007). This repository holds the **text, audio and QA** layer:

| Module | Purpose |
| --- | --- |
| `src/text_audio/word_builder.py` | Letters → words → sentences, with hold confirmation, duplicate cooldown, auto-space |
| `src/text_audio/tts_engine.py` | Offline, non-blocking speech, isolated in its own worker so the video loop never stalls |
| `src/text_audio/speech_controller.py` | The rule Person 3 imports: each committed camera letter is voiced, then the finished word is spoken once as a whole. `feed()` on every camera frame; `type_letter()` + `tick()` for keyboard input (whole word only) |
| `src/qa/benchmark_logger.py` | Per-frame profiling, CSV export, report summary table |
| `tests/` | Unit tests with injected timestamps, plus `mock_demo.py` and `type_to_voice.py` |

These modules import **no** `cv2`, `ultralytics`, `tkinter` or `PyQt`. That is a hard rule, not a
preference: it keeps the test suite sub-second and lets the GUI call into this layer from any
event loop.

## Documents

- [`docs/00-plan-review.md`](docs/00-plan-review.md) — review of the original plan: what holds,
  nine blocking issues, risks, open decisions
- [`docs/01-task-plan.md`](docs/01-task-plan.md) — phases, task IDs, dependencies, acceptance
  criteria, schedule
- [`docs/02-tech-stack.md`](docs/02-tech-stack.md) — pinned versions, why each choice, OS quirks
  (Windows SAPI5 / Linux espeak-ng), measured TTS timings
- [`docs/03-interface-contract.md`](docs/03-interface-contract.md) — the agreed data contracts;
  paste into the group chat
- [`docs/architecture.md`](docs/architecture.md) — the three Mermaid diagrams for the report
- [`docs/04-implementation-notes.md`](docs/04-implementation-notes.md) — what is built, measured
  numbers, runbook, OS quirks, video recording script

## Quick start

```bash
# Windows, Python 3.14.5 — this exact sequence was run and passed
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements-person4-dev.txt
.venv/Scripts/python.exe -m pytest -q            # 95 passed (92 layer + 3 app wiring)
.venv/Scripts/python.exe tests/mock_demo.py      # spells + speaks "HELLO WORLD"
.venv/Scripts/python.exe tests/mock_demo.py --fast --quiet   # instant, silent, no camera
.venv/Scripts/python.exe tests/mock_demo.py --interactive    # drive it from the keyboard
.venv/Scripts/python.exe tests/type_to_voice.py  # type letters; pause or Space/Enter speaks the whole word
```

The full app's dependencies (OpenCV, Ultralytics, ONNX Runtime) are owned by Persons 1–3 and live in
the team's `requirements.txt`. This layer never imports them. On a fresh env, install
`requirements-person4-dev.txt` on top of the team environment.

To run the full app on the team's integration branch, use the team environment
(`.venv-app`) with `requirements-person4-dev.txt` installed, plus the trained model
at `runs/yolov8n_v2/weights/best.pt`.

## Status

| Deliverable | File | State |
| --- | --- | --- |
| A — word/sentence state machine | `src/text_audio/word_builder.py` | done, 45 tests |
| B — non-blocking offline TTS | `src/text_audio/tts_engine.py` | done, 9 tests |
| Bridge — auto-speak rule for the GUI | `src/text_audio/speech_controller.py` | done, 12 tests + 16 typing-demo tests |
| C — tests + camera-free demo | `tests/` | done, `mock_demo.py` runs end to end; `type_to_voice.py` speaks typed words, 16 tests |
| D — QA benchmark harness | `src/qa/benchmark_logger.py` | done, 10 tests, writes CSV |
| E — architecture diagrams | `docs/architecture.md` | done, 3 Mermaid diagrams |
| Integration — app hookup | `main.py`, `tests/test_main_integration.py` | done: controller replaces the frame-count hold and wires its 7.5 s auto-space countdown to the HUD; 3 camera-free wiring tests; 95 passed |

Measured on this machine: `update()` p99 **0.006 ms**, `speak()` max **1.070 ms**, demo held
**20.2 FPS** with audio live; **95 tests** pass. Details and the recording script are in
[`docs/04-implementation-notes.md`](docs/04-implementation-notes.md).
