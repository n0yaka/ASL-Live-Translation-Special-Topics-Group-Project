# Task Plan — Person 4 (Text, Audio & QA)

Scope: deliverables A–E from the handoff, plus the de-risking and integration-support work
needed to actually ship them. Person 1/2/3 work is shown only where it blocks you.

Legend: **ID** · task · estimate (focused hours) · dependency · evidence produced.

---

## Dependency graph

```mermaid
graph LR
  subgraph P0["Phase 0 — de-risk (day 1)"]
    T01[T0.1 repo + pinned env]
    T02[T0.2 interface contract signed off]
    T03[T0.3 pyttsx3 SAPI5 spike]
    T04[T0.4 J/Z + debounce decisions]
  end

  subgraph P1["Phase 1 — WordBuilder (day 1-2)"]
    T11[T1.1 FSM core]
    T12[T1.2 pytest suite]
    T13[T1.3 mock demo]
  end

  subgraph P2["Phase 2 — TTSEngine (day 2-3)"]
    T21[T2.1 worker + queue]
    T22[T2.2 interrupt path]
    T23[T2.3 pytest suite]
    T24[T2.4 OS quirk notes]
  end

  subgraph P3["Phase 3 — QA harness (day 3-4)"]
    T31[T3.1 benchmark logger]
    T32[T3.2 CSV + summary]
    T33[T3.3 measurement protocol]
  end

  subgraph P4["Phase 4 — docs (day 4)"]
    T41[T4.1 architecture.md x3 diagrams]
  end

  subgraph P5["Phase 5 — integration support (week of demo)"]
    T51[T5.1 wrap app.py]
    T52[T5.2 A/B FPS test]
    T53[T5.3 condition runs + report]
  end

  T01 --> T11
  T02 --> T11
  T03 --> T21
  T04 --> T11
  T11 --> T12 --> T13
  T11 --> T21 --> T22 --> T23
  T21 --> T24
  T13 --> T31
  T31 --> T32 --> T33
  T23 --> T41
  T12 --> T41
  T32 --> T51
  T51 --> T52 --> T53
```

---

## Phase 0 — De-risk, before any module code (day 1, ~3 h)

| ID | Task | Dep | Done when |
| --- | --- | --- | --- |
| T0.1 | `git init`, create `src/text_audio/`, `src/qa/`, `tests/`, `docs/`; install the pinned `requirements*.txt`; `pip freeze > requirements.lock.txt` | — | `python -m pytest` runs (0 tests ok), `import pyttsx3` succeeds |
| T0.2 | Send [the interface contract](./03-interface-contract.md) to the group; get Person 3 to confirm the `__main__` guard and Person 2 to confirm the letter-debounce split | — | Written "agreed" from both in the group chat, screenshot it |
| T0.3 | **Spike**: 40-line script that starts a `multiprocessing.Process`, calls `pyttsx3.init()` *inside* it, speaks, and exits cleanly. Then repeat with `startLoop()`/`iterate()` and a stop between utterances | — | You know whether process or thread wins on this machine, and whether `interrupt` is implementable |
| T0.4 | Settle D3 (J/Z) and D5 (auto-space default) with the team | — | Recorded in `docs/03-interface-contract.md` changelog |

T0.3 is the single highest-value hour in this plan. Everything in Phase 2 depends on its answer,
and if it fails you want to know while there is still time to fall back to `espeak-ng` via
`subprocess` or a sounddevice-based player.

**Decision rule for T0.3:** if COM init fails inside the worker process and `pythoncom.CoInitialize()`
does not fix it, switch to a worker **thread** that calls `pythoncom.CoInitialize()` first.
Same queue, same public interface, one line of documentation different. Do not spend two days
on the process version.

---

## Phase 1 — `WordBuilder` (day 1–2, ~6 h)

| ID | Task | Dep | Done when |
| --- | --- | --- | --- |
| T1.1 | Implement `WordBuilder` with the exact published signature, `time.monotonic()` fallback, optional keyword-only `confidence`, runtime setters, and `WordBuilderConfig` dataclass | T0.1, T0.2, T0.4 | Module imports with zero third-party imports; all state rules from the handoff implemented |
| T1.2 | `tests/test_word_builder.py`: hold rejection, hold acceptance, spam prevention, `HELLO` double letter, auto-space, backspace, clear, plus the extras below | T1.1 | `pytest tests/test_word_builder.py` green in < 2 s |
| T1.3 | `tests/mock_demo.py`: synthetic 20 FPS stream spelling `HELLO WORLD` with jitter and pauses; live progress bar, sentence, FPS; speaks completed words | T1.2 | Runs on Windows end to end; usable as demo footage |

Required test list (handoff) **plus** these, because they are where FSM bugs actually live:

- letter flicker (`H`, `None`, `H` within one hold window) must not commit
- hold progress goes 0 → 1 and resets to 0 when the candidate changes
- a `None` gap shorter than `reset_gap` does **not** allow a duplicate immediately
- a duplicate after `cooldown` **is** allowed while the sign is still held
- auto-space fires once, not once per frame, during a long no-hand stretch
- auto-space does not fire when `current_word` is empty or already ends in a space
- `committed_letter` / `completed_word` are non-`None` for exactly one call
- timestamps that do not increase (equal, or slightly backwards) do not crash or double-commit
- `time.time` is never called (monkeypatch it to raise)
- fuzz: 50k random frames over 10 minutes of fake time → invariants hold (progress in `[0,1]`,
  sentence length changes only via the documented methods, no letter committed twice inside
  the cooldown window without a reset)

**DoD for Deliverable A:** the published signature is unchanged; the extras are additive;
module has no `cv2`/`ultralytics`/`tkinter`/`PyQt` import; `pytest` and the mock demo both pass;
`update()` p99 < 1 ms measured over 2000 calls.

---

## Phase 2 — `TTSEngine` (day 2–3, ~7 h)

| ID | Task | Dep | Done when |
| --- | --- | --- | --- |
| T2.1 | Worker (process or thread per T0.3) created in `__init__`, bounded queue (`maxsize=3`), drop-oldest on overflow, sentinel-based shutdown, idempotent `shutdown()` with join → terminate fallback | T0.3 | 200 `speak()` calls in a burst leave a queue depth ≤ 3 and no leaked process/thread |
| T2.2 | `interrupt=True` path (T0.3 approach): stop the current utterance, then speak the new one | T2.1 | Speaking a 5 s sentence and interrupting at 1 s produces the new sentence within ~150 ms |
| T2.3 | `tests/test_tts_engine.py`: `speak()` returns `< 1 ms` p99 / `< 5 ms` max, empty and whitespace strings ignored, mute toggle speaks nothing but does not crash, rapid burst, double `shutdown()`, `speak()` after `shutdown()` is a no-op not an exception | T2.2 | `pytest tests/test_tts_engine.py` green; group-run 20× with no hang |
| T2.4 | `docs/tts-platform-notes.md`: Windows SAPI5 vs Linux espeak-ng, voices, COM init, what to install, what breaks | T2.3 | A teammate on Linux can follow it and hear audio |

Implementation constraints worth writing down before you start:

- **`speak()` must do three things only:** check the enabled flag, `put_nowait` the text, return.
  No init, no logging to disk, no string formatting of the whole sentence.
- **Never raise into the caller.** If the worker is dead, `speak()` logs once and returns.
  A crashed TTS must not kill the video loop.
- **`set_enabled(False)`**: clear the queue, stop current speech, but keep the worker alive.
  Killing and recreating the engine is what leaks threads.
- **`shutdown()`**: idempotent, sets a flag, pushes the sentinel, joins with a 3 s timeout,
  then `terminate()`, then `kill()`. After that, `speak()` is a no-op.
- **Queue drain:** `mp.Queue.put_nowait` raises `queue.Full`; on `Full`, `get_nowait()` in a
  loop until the put succeeds. Never let the producer block.

---

## Phase 3 — QA harness (day 3–4, ~5 h)

| ID | Task | Dep | Done when |
| --- | --- | --- | --- |
| T3.1 | `src/qa/benchmark_logger.py`: `record(...)` per frame (inference ms, frame dt, tts dispatch ms, condition tag), bounded ring buffer, lock-free single-writer by convention | T1.3 | 100k records in < 2 s, memory flat |
| T3.2 | CSV export + summary: mean/min FPS, FPS p5, % frames ≥ 15 FPS, inference p50/p95, TTS dispatch p95, hardware header | T3.1 | Summary prints as a table; CSV opens in Excel without encoding issues (write `utf-8-sig`) |
| T3.3 | `docs/qa-protocol.md`: conditions, run length, warm-up, repeats, what counts as a frame, the exact formulas | T3.2 | Person 3 can run it from the doc alone |

Protocol to encode (this is what makes the numbers defensible in a report):

| Condition | Setup | Runs × length |
| --- | --- | --- |
| `good_light` | Desk lamp, plain wall | 3 × 60 s |
| `low_light` | Lamp off, monitor glow only | 3 × 60 s |
| `cluttered_bg` | Poster/objects behind the hand | 3 × 60 s |
| `fast_signing` | Deliberate rapid letter changes | 3 × 60 s |
| `no_hand` | Camera on, nobody signing | 1 × 60 s (checks auto-space + idle cost) |

Rules: discard the first 3 s of every run (warm-up), compute FPS as `1/dt` per frame (not a
rolling average), report the median run rather than the best one, and always print the CPU/GPU
model, camera resolution, and model input size. TTS latency is reported twice: **dispatch**
(what you control, ms) and **audio start** (measured separately once, ~200–500 ms, honest in
the report).

Also run the A/B that makes your contribution visible: **same 60 s clip, TTS enabled vs
disabled.** If mean FPS moves by more than ~2 %, the TTS path is stealing frames and that is a
real finding for the report.

---

## Phase 4 — Documentation (day 4, ~3 h)

| ID | Task | Dep | Done when |
| --- | --- | --- | --- |
| T4.1 | `docs/architecture.md` with three Mermaid diagrams: 4-module system + data contracts, `WordBuilder` FSM, TTS producer–consumer | T1.2, T2.3 | Diagrams render on GitHub and in the report PDF |

FSM states to draw (this is the part graders check against the code):
`IDLE → CANDIDATE (letter held) → COMMITTED → COOLDOWN → IDLE`, plus `NO_HAND` → `AUTO_SPACE`,
plus a `SUPPRESSED` state for a letter inside its cooldown window that returns to `CANDIDATE`
after `reset_gap` or `cooldown`.

---

## Phase 5 — Integration support (week of the demo, ~4 h)

| ID | Task | Dep | Done when |
| --- | --- | --- | --- |
| T5.1 | Sit with Person 3 and wire `WordBuilder` + `TTSEngine` into `app.py` (they type, you review) | T3.2 | App runs, letters appear, words speak, window close exits cleanly |
| T5.2 | A/B FPS test (TTS on/off), 3 runs each | T5.1 | Table in hand for the report |
| T5.3 | Full condition matrix + CSV export + summary tables for the report | T5.2 | `results/` folder with CSVs plus your summary table |

---

## Definition of done (whole scope)

- [ ] `pytest` green from a clean clone with `requirements.txt` + `requirements-dev.txt` only —
      no torch, no OpenCV required to run **your** tests
- [ ] `python tests/mock_demo.py` speaks on Windows and on a Linux box (documented)
- [ ] `update()` and `speak()` p99 < 1 ms, no frame dropped by the TTS path
- [ ] 10-minute soak: no memory growth beyond ~50 MB, thread/process count returns to baseline
      after `shutdown()`
- [ ] `docs/architecture.md` diagrams match the shipped code
- [ ] Contribution log has dated commits per task ID, so each claim is verifiable

---

## Suggested schedule (8 days, ~1.5 h/day)

| Day | Work |
| --- | --- |
| 1 | T0.1–T0.4. Stop if T0.3 is unresolved. |
| 2 | T1.1, T1.2 |
| 3 | T1.3, start T2.1 |
| 4 | T2.2, T2.3 |
| 5 | T2.4, T3.1 |
| 6 | T3.2, T3.3 |
| 7 | T4.1, buffer |
| 8 | T5.1–T5.3 (depends on Person 3) |

Buffer is deliberate: T5 is gated on someone else's code, so day 7 is where you absorb their slip.
