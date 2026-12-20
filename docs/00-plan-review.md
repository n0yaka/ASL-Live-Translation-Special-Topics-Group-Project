# Plan Review — Person 4 (Text, Audio & QA)

Reviewed: the Gemini handoff for the ASL alphabet translator (WIG3007).
Checked against: this machine (Windows 11, Python 3.14.5, torch 2.12.0+cpu, no conda, no
espeak/piper), current PyPI metadata for `pyttsx3`, and the four-member split.

Companion documents: [tech stack](./02-tech-stack.md), [task plan](./01-task-plan.md),
[interface contract](./03-interface-contract.md).

---

## Verdict

The plan is **good and unusually well-specified** for a student project: the two public
interfaces are written as real contracts, timestamps are injectable, and the mock demo means
you can produce evidence before integration exists. Keep that structure.

Two problems are structural and must be settled **before anyone writes code**, because they
change what Person 2 hands you and what Person 3 calls. Six more are correctness issues in
your own modules. None of them invalidate the plan.

---

## What the plan already gets right

1. **Injectable timestamps.** `update(letter, timestamp=None)` makes the whole FSM testable
   without a webcam or `sleep`. Most teams get this wrong and end up with flaky tests.
2. **Process isolation for `pyttsx3`.** Correct instinct. The library is not thread-safe and
   its documented failure mode is a hang, not an exception — a hang in the video loop is the
   worst outcome possible.
3. **Bounded queue with stale-drop.** Refusing to build a 20-second audio backlog is the right
   call for a live captioning demo.
4. **Mock demo as a deliverable.** This is the strongest part of the plan: it decouples your
   grade from Persons 1–3 finishing on time.
5. **Hard import boundary.** "No `cv2` in your modules" also buys you a test suite that runs in
   under a second, which is why the block stays enforceable in practice.

---

## Blocking issues

### B1. J and Z cannot be detected by a static bounding box

ASL `J` and `Z` are **motion** letters — `J` traces a hook with the pinky, `Z` traces a Z with
the index finger. A YOLOv8 box on a single frame sees the same static pose as `I` (for J) and
as a loose open hand (for Z). This is a property of the language, not a model weakness, and it
will show up as two specific confusions in the confusion matrix.

You cannot fix this inside your scope. Fix it in the plan and in the report:

- Recommended, lowest cost: declare **A–Y minus J**, 24 classes, and state the limitation in
  the report ("static-frame detection cannot represent motion letters J and Z; extending to
  them requires temporal keypoint tracking").
- If the team insists on 26: accept that J collapses into I and Z into an undefined class, and
  report the measured drop rather than hiding it.
- Only if there is spare time: Person 2 adds a 0.5 s bbox-centre trajectory check for the two
  letters. That is a Person 2 task, not yours.

**Decide this with Person 1 and Person 2 this week.** It changes their dataset and class list,
and it is the one item here that is expensive to discover in week 3.

### B2. Two debouncers will fight

The split says Person 2 owns "frame debouncing" and you own a 0.8 s hold timer. If both
operate on letters, a single sign gets delayed by the sum of the two windows and the app feels
broken (you sign `H`, nothing happens for over a second).

**Give one owner per concern:**

| Concern | Owner |
| --- | --- |
| Box jitter, tracking, flicker | Person 2 (EMA on bbox, confidence hysteresis) |
| Which letter this *frame* shows | Person 2 (raw per-frame argmax + confidence) |
| Hold, duplicates, words, spacing | You (`WordBuilder`) |

So Person 2's output field must be the **raw current letter**, not a pre-debounced "stable
letter". If Person 2 insists on a stable letter, then `hold_time` drops to ~0.2 s and their
window does the confirmation — but then your FSM is redundant and the report's claim about
"hold confirmation" is false. Pick one story and put it in the contract.

### B3. The latency budget contradicts itself

Section 2 says every public method called from the video loop returns in **< 1 ms**.
Deliverable C tests `speak()` for **< 5 ms**. Two numbers, one requirement.

Use one gate and test it as a percentile, not a single sample (a loaded machine will spike
occasionally and a single-sample assert makes the suite flaky):

- `WordBuilder.update` — p99 < 1 ms, hard ceiling 5 ms
- `TTSEngine.speak` — p99 < 1 ms, hard ceiling 5 ms
- Measure over 200 calls and assert on p99 plus max.

### B4. Use a monotonic clock

If `timestamp=None` falls back to `time.time()`, an NTP correction or a DST change can move the
clock backwards and freeze or fast-forward the hold timer. The FSM must use
`time.monotonic()`, and injected timestamps in tests are monotonic-style floats (`0.0`, `0.033`,
`1.2`).

Add one test that monkeypatches `time.time` to raise, proving the module never calls it.

### B5. `pyttsx3` 2.98 is not the current version, and 3.14 is outside its support range

Verified today from PyPI:

- Latest release is **2.99** (2025-07-08). 2.98 exists but is superseded.
- Its declared classifiers stop at **Python 3.13**. This machine has **3.14.5**.

**I ran the spike rather than guessing** (details below), and it works on 3.14.5 here:
`pyttsx3==2.99` installed, SAPI5 initialised, three voices found, audio produced — both in the
main thread and inside a spawned worker process. So B5 is downgraded from "risk" to "works, but
outside the declared support range". The recommendation stands anyway: everyone on **3.12**,
exact pins, `pip freeze`. Cross-machine drift is the thing that will actually bite you, not this
one library.

### Measured evidence (Windows 11 26300, Python 3.14.5, pyttsx3 2.99)

| Probe | Result |
| --- | --- |
| `import pyttsx3` | 50 ms |
| `pyttsx3.init()` (first, main thread, cold) | **807 ms** |
| `pyttsx3.init()` inside spawned process | **162 ms** (`com_init` 16 ms) |
| `pyttsx3.init()` inside worker thread | **207 ms** (`com_init` 22 ms) |
| `say("Test one two")` + `runAndWait()` | **2260 ms** |
| Voices present | 3 — Microsoft Hazel (GB), Microsoft Zira (US), +1 |
| Worker exits cleanly, `exitcode 0` | yes, both paths |

Three consequences:

1. **`init()` is 0.16–0.8 s.** It must never happen on the first `speak()`. Your `__init__`
   front-loads it inside the worker; the caller still returns in milliseconds.
2. **~3 words ≈ 2.3 s of audio.** A queue depth of 3 can therefore hold ~7 s of speech — which
   confirms the drop-stale design rather than leaving it as taste.
3. Both isolation strategies are viable on this machine, so pick the **process** (stronger
   isolation, no COM thread-affinity surprises between runs) and keep the thread as a proven
   fallback.

### B6. `multiprocessing` on Windows is `spawn`, and that has three side effects

1. **`app.py` needs an `if __name__ == "__main__": main()` guard.** Without it the child
   re-imports the entry script and respawns itself forever. This is a constraint on **Person 3**,
   so it belongs in the interface contract, not in your notes.
2. **The child re-imports your module.** So `TTSEngine` and any `cv2`/`ultralytics` import must
   never run at module import time in the file that hosts the worker — otherwise every spawn
   pays a 2 GB torch import.
3. **Startup costs ~0.3–1 s.** Create the worker in `__init__`, never on the first `speak()`.
   A demo that freezes for a second on the first sentence looks like a bug.

### B7. `interrupt=True` cannot work if the worker sits inside `runAndWait()`

`engine.runAndWait()` blocks the worker until the utterance finishes; while it is blocked it
cannot read the queue, so a queued stop request is not seen until the sentence is over —
exactly when you no longer need it. Use `startLoop()` + `iterate()` polling between queue reads,
or a nested thread inside the worker. **Spike this on day 1** (Task T0.3) and pick whichever
survives contact.

### B8. `backspace()` / `clear()` return values are undefined

The contract says `-> str` and nothing else. Person 3 will assume it returns the removed
character and render it in a toast, or assume it returns the new sentence and flicker the
display. Define in the contract: **both return the resulting full sentence** (`backspace()` on
an empty builder returns `""`).

Also decide the boundary case: does `backspace()` delete a space (joining two words) or refuse
when the current word is empty? Recommended: it deletes the last character of the sentence,
whatever it is, and recomputes `current_word` from the last space. Simple, predictable.

### B9. No confidence gate

26 classes means a 0.4-confidence argmax is still "a letter". `WordBuilder` will happily type
it. Add a **keyword-only** optional parameter so the published contract stays valid:

```python
def update(self, detected_letter, timestamp=None, *, confidence: float = 1.0) -> dict
```

and treat `confidence < min_confidence` as `None`. Person 3 can ignore the new argument;
Person 2 can start passing it whenever it is ready. Nothing breaks in either order.

---

## Should fix (not blocking)

| # | Item | Why |
| --- | --- | --- |
| S1 | Add setters for `hold_time`, `cooldown`, `auto_space_time`, `enable_auto_space` | The plan says "toggleable", but there is no way to toggle it at runtime, and Person 3 will want sliders |
| S2 | Auto-space double-fire guard | Continued `None` must not append a second space; reset the timer after firing |
| S3 | `backspace()` while a candidate is mid-hold | Decide: delete the last committed letter, reset the candidate. Otherwise a 0.9 s hold can re-commit right after deletion |
| S4 | Config dataclass (`WordBuilderConfig`) instead of magic numbers scattered in code | One place to change defaults; the CSV/report can print the exact config used |
| S5 | Benchmark logger: single writer + `snapshot()`, bounded ring buffer | Logging must never allocate unboundedly during a 10-minute run |
| S6 | Define "95th percentile" (nearest-rank) and "% frames ≥ 15 FPS" (instantaneous 1/dt) | Two graders can compute two different numbers from the same CSV; write the formula down |
| S7 | Put hardware spec in the CSV header | FPS numbers without the machine model are meaningless in a report |
| S8 | `piper-tts` is not "100% offline out of the box" | It needs a ~60 MB voice model downloaded once. Either ship it with the report as an appendix or drop the fallback claim |
| S9 | No git repo yet | `git init` before the first file, so your contribution log has real commit history — graders like that |

---

## Risk register

| ID | Risk | Likelihood | Impact | Mitigation |
| --- | --- | --- | --- | --- |
| R1 | J/Z unrepresentable by static frames | Certain | Medium | Decide class list up front; state as a limitation (B1) |
| R2 | Training is CPU-only here (torch 2.12.0+cpu, no CUDA) | Certain | High | Person 1 trains on Colab; you measure FPS on the actual demo laptop |
| R3 | `opencv-python` now resolves to 5.x, most tutorials are 4.x | Medium | Medium | Pin the resolved version in the shared requirements file |
| R4 | SAPI5 COM init fails inside the worker process | **Low** (spike passed, both paths) | High | Already spiked; keep `pythoncom.CoInitialize()` in the worker and the thread fallback documented |
| R5 | Teammates' environments drift | High | Medium | One pinned `requirements*.txt`, Python 3.12 everywhere, freeze after known-good install |
| R6 | Audio start latency (~200–500 ms) mistaken for dispatch latency | High | Low | Report both numbers; dispatch is what you control |

R2 deserves emphasis: **you are on a CPU-only build.** YOLOv8n at 640 px on a laptop CPU is
roughly 40–80 ms per frame, which is 12–25 FPS before any TTS work. The 15 FPS target is
reachable but not free — it depends on input size, ONNX Runtime thread count, and the demo
machine. That is Person 2's problem to solve, but **your QA harness is what proves it**, so
agree the measurement protocol with them early (see Phase 5 in the task plan).

---

## Decisions to take to the team

| # | Decision | Owner | Recommended |
| --- | --- | --- | --- |
| D1 | Python version for everyone | all | 3.12 (see tech stack) |
| D2 | Who owns letter-level debouncing | Person 2 + you | Person 2 owns the box, you own the letter |
| D3 | J/Z policy | Person 1 | 24 classes, documented limitation |
| D4 | Does `update()` take `confidence` | Person 2 | Yes, keyword-only, default 1.0 |
| D5 | Auto-space on or off during the demo | you | On, 7.5 s — lowered from 10.0 s after live use; the same pass widened the double-letter gap and cooldown so repeated signs need a deliberate pause. See the contract changelog for the countdown field |
| D6 | `backspace()` return value | you + Person 3 | Resulting sentence |
