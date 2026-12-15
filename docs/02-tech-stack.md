# Technology Stack

Everything below was checked against this machine on 2026-12-07
(Windows 11 build 26300, Python 3.14.5, `torch 2.12.0+cpu`, no conda, no `espeak`/`piper` on PATH).

---

## The one decision that matters first: Python version

| Option | For | Against |
| --- | --- | --- |
| **3.12 — recommended** | Inside every dependency's declared support range (`pyttsx3` classifiers list 3.9–3.13); wheels for torch/torchvision/opencv/onnxruntime all exist; matches most tutorials | One install step on your machine |
| 3.14 (installed here) | Everything I probed does resolve and install | `pyttsx3` officially stops at 3.13; OpenCV resolves to 5.x; you are the only person testing this combination |
| 3.11 | Also safe | Older than necessary; some newer libs will start dropping it |

**Recommendation: the whole team standardises on 3.12.x.** You are four people on four machines,
and the failure mode you cannot afford is Person 3's app working on their laptop and hanging on
yours during the recording. One version, one pinned file, one person responsible for the freeze.

Installing it on Windows does not disturb your 3.14:

```bash
winget install --id Python.Python.3.12 -e
py -3.12 -m venv .venv
```

Your `str | None` type hints already require 3.10+, so 3.12 costs you nothing.

If you decide to stay on 3.14, that is defensible — but then T0.3 (the SAPI5 spike) becomes a
**hard gate**, not a nice-to-have, and you write down the exact versions you tested.

---

## Runtime stack

| Layer | Choice | Version | Why this one |
| --- | --- | --- | --- |
| Language | CPython | 3.12.x | see above |
| Text FSM | standard library only (`dataclasses`, `time`, `typing`) | — | Your module must stay importable without any GUI/vision package |
| TTS engine | `pyttsx3` | **2.99** (2025-07-08) | Fully offline, uses the OS voice (SAPI5 on Windows, espeak-ng on Linux); no model download, no network |
| COM binding (Win) | `comtypes` (auto-installed by `pyttsx3`) | 1.5.0 | Comes in as a dependency; do not pin separately unless a conflict appears |
| Concurrency | `multiprocessing` + `queue.Queue` (bounded) | stdlib | Isolation from the COM/SAPI thread-affinity problem, and a bounded queue gives you drop-stale for free |
| Testing | `pytest` | latest (dev-only) | The handoff names it |
| Test safety | `pytest-timeout` | latest (dev-only) | Turns a `pyttsx3` hang into a red test instead of a stuck terminal — worth it for exactly this project |
| QA stats | `statistics` (stdlib) | — | Mean/percentiles on a few thousand floats do not need numpy, and keeping numpy out keeps your test suite dependency-free |
| Docs | Mermaid in Markdown | — | Renders in GitHub, VS Code, and Word/PDF via export |

**Do not install for your modules:** `numpy`, `opencv-python`, `ultralytics`, `torch`, `tkinter`,
`PyQt`. Your tests must pass on a machine that has none of them. That is not purism — it is the
thing that lets you run `pytest -q` in one second while Person 3 is still fighting the GUI.

### `pyttsx3` fallback, honestly stated

The handoff lists `piper-tts` as a fallback "offline" engine. It is offline **at runtime** but
needs a ~60 MB ONNX voice model downloaded during setup, which contradicts "100% offline out of
the box" if a grader asks. Keep `pyttsx3` as the only default and mention piper in the report as
a considered alternative with its trade-off (better voice quality, external model dependency).

A third option worth one sentence in the report: shell out to `espeak-ng` on Linux via
`subprocess` if `pyttsx3` proves unstable there. Ten lines, no COM, no threads.

---

## Dependency files (split on purpose)

Three files beat one, because they let you install your scope in seconds:

`requirements.txt` — what your modules need. Nothing else.

```
pyttsx3==2.99
```

`requirements-app.txt` — what the integrated app needs (Person 1/2/3 own these; you only keep
the file honest). Versions below are what resolved on this machine today; if your index differs,
install the nearest and lock with a freeze.

```
opencv-python==5.1.0.95        # note: OpenCV 5.x; most tutorials are 4.x
ultralytics==8.4.230
onnxruntime==1.32.0
numpy==2.4.6
```

`requirements-dev.txt` — tests and lint only.

```
-r requirements.txt
pytest>=8
pytest-timeout>=2.3
```

Then lock what you actually ran:

```bash
python -m pip freeze > requirements.lock.txt
```

and tell the team that `requirements.lock.txt` is the thing in the repo that reproduces the demo.

---

## OS-specific behaviour

This is the section your contribution log wants, so keep it factual and dated.

### Windows (your machine, and the demo machine) — **measured, not assumed**

I ran the T0.3 spike here on 2026-12-07 (Windows 11 26300, Python 3.14.5, `pyttsx3==2.99`):

| Probe | Result |
| --- | --- |
| `import pyttsx3` | 50 ms |
| `init()` main thread, cold | 807 ms |
| `init()` inside spawned worker process | 162 ms (`CoInitialize` 16 ms) |
| `init()` inside worker thread | 207 ms (`CoInitialize` 22 ms) |
| `say("Test one two")` + `runAndWait()` | 2260 ms |
| Voices | 3 — Microsoft Hazel (GB), Microsoft Zira (US), +1 |
| Clean worker exit | yes, `exitcode 0` on both paths |

So on this machine the process approach works, and the thread fallback works too. Notes:

- `pyttsx3` uses the **SAPI5** driver (`pyttsx3.drivers.sapi5`).
- Voices come from Windows itself. If `getProperty('voices')` returns an empty list, the machine
  has no speech voice installed (Settings → Time & language → Speech) — a machine configuration
  failure, not a code bug, and worth checking **before** recording.
- SAPI5 is a **COM** API and COM must be initialised on the thread that creates the voice object.
  It worked here without me calling `pythoncom.CoInitialize()` explicitly, but keep it in the
  worker anyway: it costs 20 ms and removes a whole class of intermittent `COMError` on other
  machines. `pywin32` (312 here) provides `pythoncom`.
- `init()` is 0.16–0.8 s, so it must never sit on the first `speak()`.
- ~3 words ≈ 2.3 s of audio, so `maxsize=3` really is the right ceiling; 10 would be a 7 s backlog.
- `multiprocessing` uses **spawn**: see B6 in the [review](./00-plan-review.md). The entry script
  needs the `__main__` guard; the child re-imports modules; startup is ~0.16–1 s.
- Do not put the TTS worker inside a `PyInstaller` build without `multiprocessing.freeze_support()`
  if the team ever packages the app for submission.
- If the laptop has no active output device (headphones unplugged mid-switch), SAPI can silently
  no-op. Keep a device check in the demo checklist.

### Linux (likely Person 2 or 3, and any CI)

```bash
sudo apt update && sudo apt install espeak-ng libespeak1
```

Drivers are `espeak` (or `nsss` on old builds); output goes through `aplay`/PulseAudio, so a
headless box will "speak" into nothing without erroring. `mp.Queue` and `fork` behave differently
from Windows — your code must not rely on `qsize()` exactness.

### macOS

`nsss`/AVSpeech driver, `pyobjc` required (`pip install pyobjc>=9.0.1` if `init()` fails).
Not a target here, but one line in the report shows you checked.

### Cross-platform rule that avoids all of the above

`TTSEngine` must **detect and degrade, never crash**: if `pyttsx3.init()` raises, set
`self._enabled = False`, log once, keep `speak()` returning immediately, and let the app run
silently. A demo without voice is a B; a demo that hangs on its first word is an F.

---

## Hardware reality check

- `torch 2.12.0+cpu` — **no CUDA here.** YOLOv8 training must run on Colab or a lab GPU; Person 1's
  deliverable is the exported weights, not a training run on your laptop.
- Inference target: YOLOv8n (or s) at 416–640 px through ONNX Runtime on CPU. Budget roughly
  40–80 ms/frame at 640, 20–40 ms at 416. The 15 FPS target is achievable but it is a
  *measurement*, not an assumption — which is what your harness is for.
- The demo machine's CPU is the number that goes in the report. Record the model string.

---

## Install runbook (one screen, for the team chat)

```bash
git clone <repo> && cd <repo>
py -3.12 -m venv .venv
.venv/Scripts/activate            # Windows;  source .venv/bin/activate on Linux/macOS
python -m pip install -U pip
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m pytest -q                # your scope only, must be green in < 5 s
python tests/mock_demo.py          # must speak "HELLO", "WORLD"
python -m pip install -r requirements-app.txt   # only when you need the full app
```
