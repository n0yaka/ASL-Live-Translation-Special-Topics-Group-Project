# System architecture — diagrams for the report

Three diagrams, each answering a question the marker will ask. They are Mermaid
source: paste them into GitHub, Notion, Obsidian or <https://mermaid.live> to get
a PNG for the report.

1. [Module architecture and data contracts](#1-module-architecture) — "who talks to whom, and what exactly is passed?"
2. [`WordBuilder` state machine](#2-wordbuilder-state-machine) — "how does a twitchy per-frame letter become clean text?"
3. [Non-blocking TTS](#3-non-blocking-tts-producerconsumer) — "why does speech never stall the camera?"

---

## 1. Module architecture

Four owners, one direction of data, no circular imports. The heavy parts (camera,
model, GUI) are on the outside; the text/audio layer in the middle imports none
of them.

```mermaid
flowchart LR
    subgraph P1["Person 1 — Data & Model"]
        DS[ASL dataset] --> TRAIN["YOLOv8n training"]
        TRAIN --> ONNX["model/best.onnx<br/>+ mAP, confusion matrix"]
    end

    subgraph P2["Person 2 — Capture & Inference"]
        CAM["Webcam thread<br/>OpenCV CAP_DSHOW"] --> INF["ONNX Runtime<br/>preprocess + argmax"]
        ONNX -.->|loads once| INF
        INF --> SMOOTH["EMA bbox smoothing<br/>+ confidence gate"]
        SMOOTH --> DET["Detection<br/>frame_index, timestamp,<br/>letter, confidence, bbox, fps"]
    end

    subgraph P3["Person 3 — UI & App Integration"]
        APP["app.py main loop<br/>20-30 FPS"] --> RENDER["Tkinter view<br/>frame, bbox, sentence, bar"]
        DET --> APP
    end

    subgraph P4["Person 4 — Text, Audio & QA (this repo)"]
        SC["SpeechController<br/>owns the auto-speak rule"]
        WB["WordBuilder<br/>hold timer, cooldown, auto-space"]
        TTS["TTSEngine<br/>producer side"]
        QA["BenchmarkLogger<br/>per-frame timings"]
    end

    APP -->|"feed(letter, timestamp, confidence)<br/>returns state + spoken_word"| SC
    SC -->|"update()"| WB
    SC -->|"speak(committed_letter) on commit,<br/>then speak(completed_word) once"| TTS
    SC -->|"state: sentence, current_word, hold_progress,<br/>auto_space_remaining, committed_letter,<br/>completed_word, spoken_word"| RENDER
    APP -->|"record(frame_ts, inference_ms,<br/>tts_dispatch_ms)"| QA
    QA -->|"summary() / to_csv()"| REPORT["Evaluation chapter<br/>FPS table, latency table"]
```

The single most important line is `SC -> TTS`: speech is triggered by builder events,
not by a timer, not by the GUI refreshing and not by the GUI code deciding when to
speak. `SpeechController` (contract B2 in `03-interface-contract.md`) voices each
`committed_letter` on its commit frame, then the whole `completed_word` once when the
word finishes. The keyboard path still speaks only the finished word.

**Data contract in one table** (full version in
[`03-interface-contract.md`](03-interface-contract.md)):

| Producer | Payload | Consumer | Frequency |
| --- | --- | --- | --- |
| Person 2 | `Detection(frame_index, timestamp, letter: str \| None, confidence: float, bbox, fps)` | Person 3 | every frame |
| Person 3 | `SpeechController.feed(letter, timestamp, confidence=…)` | Person 4 | every frame |
| Person 4 | `dict(sentence, current_word, candidate_letter, hold_progress, committed_letter, completed_word, auto_space_remaining, spoken_word)` | Person 3 UI | every frame |
| Person 4 | `TTSEngine.speak(text)` (called by `SpeechController` for `committed_letter`, then `completed_word`; or by `finish_word()`, or after `word_pause` idle on the typing path) | audio device | once per committed camera letter + once per finished word |
| Person 3 | `BenchmarkLogger.record(...)` | Person 4 CSV | every frame |

---

## 2. `WordBuilder` state machine

Two independent timers produce the behaviour: the **hold timer** (is this letter
real?) and the **gap/cooldown timer** (may I commit this letter again?).

```mermaid
stateDiagram-v2
    direction LR
    [*] --> NoHand

    NoHand : NoHand
    NoHand : candidate = None
    NoHand : progress = 0

    Holding : Holding
    Holding : candidate = L
    Holding : 0 <= progress < 1

    Blocked : Blocked
    Blocked : hold satisfied
    Blocked : duplicate suppressed

    Composing : Composing
    Composing : letters appended to sentence

    NoHand --> Holding : letter L seen
    Holding --> Holding : same L, progress += dt / hold_time
    Holding --> Holding : different letter L', candidate restarts at 0
    Holding --> NoHand : no hand, or confidence < min_confidence
    Holding --> Composing : progress >= 1 and L is allowed
    Holding --> Blocked : progress >= 1 but L == last committed<br/>and no gap and cooldown not elapsed

    Blocked --> Composing : L != last letter,<br/>or gap for reset_gap (0.7 s),<br/>or cooldown (2.5 s) elapsed
    Blocked --> NoHand : no hand

    Composing --> Holding : candidate resets, hold timer restarts
    Composing --> Composing : None for auto_space_time (7.5 s)<br/>and word non-empty => append space,<br/>emit completed_word
```

Reading it as three rules:

| Rule | Timer | Default | What it fixes |
| --- | --- | --- | --- |
| Hold confirmation | `hold_time` | 0.8 s | the hand travelling between two signs is not a letter |
| Duplicate cooldown | `cooldown` / `reset_gap` | 2.5 s / 0.7 s | `HHHHHH` spam, while still allowing `LL` in `HELLO` only after a deliberate gap or longer hold |
| Auto-space | `auto_space_time` | 7.5 s | words need boundaries without a keyboard, with time to pause between letters; HUD shows the live `auto_space_remaining` countdown |

`Composing` is where `backspace()`, `clear()` and `add_space()` act from the GUI;
they are manual events, not part of the automatic flow. `SpeechController` voices
each `committed_letter` event, then the `completed_word` event (emitted on the
auto-space transition), or its own `finish_word()` / `word_pause` timer, so each
letter and each finished word is spoken exactly once.

---

## 3. Non-blocking TTS producer/consumer

`pyttsx3` blocks for the length of the utterance and owns a single-threaded COM
object. Two consequences: it cannot live in the video loop, and it must be created
and driven by exactly one thread of control.

```mermaid
sequenceDiagram
    autonumber
    participant GUI as GUI thread<br/>(app.py video loop)
    participant Q as bounded queue<br/>maxsize = 3
    participant W as TTS worker process<br/>(owns pyttsx3 + COM)
    participant SPK as SAPI5 / espeak-ng

    Note over GUI: SpeechController.feed() voices each committed letter,<br/>then on a finished word calls speak(word)
    GUI->>Q: put_nowait(("say", word, interrupt=True))
    Note over GUI: returns in ~0.5 ms,<br/>never blocks, never raises
    Q-->>W: get(timeout=0.05)
    W->>SPK: engine.say(text)
    loop while engine.isBusy()
        W->>SPK: engine.iterate()
        SPK-->>W: chunk played
    end

    Note over GUI,Q: queue full scenario
    GUI->>Q: put_nowait(new word) -> Full
    GUI->>Q: drop the oldest pending word, retry once
    Note over Q: depth stays <= 3, so audio can never<br/>lag more than ~3 utterances behind

    GUI->>Q: put_nowait(("stop", None, False))
    Q-->>W: stop
    W->>SPK: engine.stop()

    GUI->>Q: put_nowait(None)
    Q-->>W: None (sentinel)
    W->>SPK: endLoop(), CoUninitialize()
    W-->>GUI: process exits (join <= 2 s)
```

Why a **process** and not just a thread: if the audio driver wedges (it happens on
Windows when a Bluetooth headset disappears mid-sentence), a process can be
terminated, a thread cannot. The thread variant (`TTSEngine(worker="thread")`)
exists for environments that forbid spawning, and the tests cover both.

Timings measured on this machine (Python 3.14.5, pyttsx3 2.99, SAPI5):

| Step | Cost |
| --- | --- |
| `pyttsx3` import | 50 ms |
| `pyttsx3.init()` inside the worker | 162 ms (one-off, off the GUI thread) |
| `speak()` on the GUI thread | **< 1 ms** (0.886 ms worst case observed) |
| One short word of audio | ≈ 0.8 s |
| `shutdown()` | < 0.3 s |
