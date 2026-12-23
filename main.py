import argparse
import math
import platform
import sys
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

from src.qa import BenchmarkLogger
from src.text_audio import SpeechController, TTSEngine, WordBuilder
from stabilizer import BoxSmoother, LabelVoter
from ui import ASLOverlayUI

MODEL_PATH = "runs/yolov8n_v2/weights/best.pt"
CAMERA = 0
IMG_SIZE = 416
CONFIDENCE = 0.5
# Pause after the hand leaves before a word is closed with a space.  Long enough
# to lower the hand, think or reposition between letters without splitting a word.
AUTO_SPACE_TIME = 7.5
DEFAULT_BENCHMARK_DIR = Path(__file__).resolve().parent / "logs" / "benchmarks"

RAW_BOX_COLOR = (0, 165, 255)  # Orange (BGR) when anti-flicker is OFF


def _condition_tag(value: str) -> str:
    tag = value.strip()
    if not tag or any(not (char.isalnum() or char in "_-") for char in tag):
        raise argparse.ArgumentTypeError(
            "use letters, digits, underscores or hyphens only, e.g. good_light"
        )
    return tag


def _seconds(value: str, *, allow_zero: bool) -> float:
    try:
        seconds = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a number of seconds") from exc
    if not math.isfinite(seconds) or seconds < 0 or (seconds == 0 and not allow_zero):
        qualifier = "zero or more" if allow_zero else "more than zero"
        raise argparse.ArgumentTypeError(f"must be {qualifier} seconds")
    return seconds


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the live ASL translator. Pass --condition to record a "
            "warm-up-adjusted benchmark CSV."
        )
    )
    parser.add_argument(
        "--condition",
        type=_condition_tag,
        metavar="TAG",
        help=(
            "Enable benchmark recording and label the run, for example "
            "good_light, low_light or cluttered_bg."
        ),
    )
    parser.add_argument(
        "--duration",
        type=lambda value: _seconds(value, allow_zero=False),
        default=60.0,
        metavar="SECONDS",
        help="Seconds to record after warm-up (default: 60).",
    )
    parser.add_argument(
        "--warmup",
        type=lambda value: _seconds(value, allow_zero=True),
        default=3.0,
        metavar="SECONDS",
        help="Warm-up seconds to discard before recording (default: 3).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_BENCHMARK_DIR,
        metavar="DIR",
        help=f"Directory for benchmark CSVs (default: {DEFAULT_BENCHMARK_DIR}).",
    )
    parser.add_argument(
        "--hardware",
        help="Optional hardware description for the CSV header; detected if omitted.",
    )
    return parser.parse_args([] if argv is None else list(argv))


def _next_benchmark_path(directory: Path, condition: str) -> Path:
    index = 1
    while True:
        candidate = directory / f"{condition}_run{index}.csv"
        if not candidate.exists():
            return candidate
        index += 1


def _hardware_description(
    camera_size: tuple[int, int] | None, override: str | None
) -> str:
    if override:
        return override
    camera = "unknown" if camera_size is None else f"{camera_size[0]}x{camera_size[1]}"
    cpu = platform.processor() or platform.machine() or "unknown CPU"
    return (
        f"{platform.system()} {platform.release()}; {cpu}; camera {camera}; "
        f"model input {IMG_SIZE}x{IMG_SIZE}; model {MODEL_PATH}; "
        f"Python {platform.python_version()}; device Ultralytics auto"
    )


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    logger = BenchmarkLogger(tag=args.condition) if args.condition else None

    model = YOLO(MODEL_PATH)
    print("Classes:", list(model.names.values()))

    # Use DirectShow on Windows for faster camera startup, with fallback
    cap = cv2.VideoCapture(CAMERA, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(CAMERA)
    if not cap.isOpened():
        raise RuntimeError(
            "Cannot open webcam (source=0). Close Zoom/Teams/Camera and try again."
        )
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    box_smoother = BoxSmoother()
    voter = LabelVoter()
    ui = ASLOverlayUI()
    speech = SpeechController(
        builder=WordBuilder(auto_space_time=AUTO_SPACE_TIME),
        tts=TTSEngine(),
    )

    smoothing = True
    mirror_frame = True
    label_confs = {}

    frames = 0
    raw_changes = 0
    stable_changes = 0
    prev_raw = None
    prev_stable = None

    fps = 0.0
    prev_time = time.time()

    run_start = None
    record_started_at = None
    benchmark_complete = False
    recording = False
    camera_size: tuple[int, int] | None = None
    if logger is not None:
        print(
            f"Benchmark: condition={args.condition}, warm-up={args.warmup:g} s, "
            f"record={args.duration:g} s"
        )

    print("Live ASL Translator started!")
    print("Controls: [S] Anti-flicker ON/OFF | [M] Mirror | [SPACE] Space | [BKSP] Delete | [C] Clear | [Q] Quit")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Cannot read from webcam")
                break
            frame_ts = time.monotonic()
            if camera_size is None:
                camera_size = (frame.shape[1], frame.shape[0])

            if logger is not None:
                # Start the warm-up clock at the first camera frame, not before
                # model loading, so startup time is never counted as recording.
                if run_start is None:
                    run_start = frame_ts
                elapsed = frame_ts - run_start
                if (
                    recording
                    and record_started_at is not None
                    and frame_ts - record_started_at >= args.duration
                ):
                    benchmark_complete = True
                    break
                if not recording and elapsed >= args.warmup:
                    recording = True
                    record_started_at = frame_ts
                    print(f"Benchmark recording started ({args.condition}).")

            # 1. Detect hand on the unflipped frame (matches training orientation)
            inference_start = time.monotonic()
            results = model(frame, imgsz=IMG_SIZE, conf=CONFIDENCE, verbose=False)
            inference_ms = (time.monotonic() - inference_start) * 1000.0
            boxes = results[0].boxes

            raw_label = None
            raw_box = None
            raw_conf = 0.0
            if len(boxes) > 0:
                best = int(boxes.conf.argmax())
                raw_label = model.names[int(boxes.cls[best])]
                raw_box = boxes.xyxy[best].tolist()
                raw_conf = float(boxes.conf[best])
                label_confs[raw_label] = raw_conf

            # 2. Anti-flicker smoothing & majority voting (Person 2)
            smooth_box = box_smoother.update(raw_box)
            stable_label = voter.update(raw_label)

            # 3. Track flicker reduction metrics (for project report)
            frames += 1
            if frames > 1:
                if raw_label != prev_raw:
                    raw_changes += 1
                if stable_label != prev_stable:
                    stable_changes += 1
            prev_raw = raw_label
            prev_stable = stable_label

            # 4. Letters -> words -> speech (Person 4).  Feed the stabilised
            # stream only: SpeechController owns hold timing, duplicate
            # protection, auto-space countdown and letter/word speech calls.
            if stable_label is None:
                stable_conf = 0.0
            elif raw_label == stable_label:
                stable_conf = raw_conf
            else:
                stable_conf = label_confs.get(stable_label, 0.0)
            feed_start = time.monotonic()
            text_state = speech.feed(stable_label, frame_ts, confidence=stable_conf)
            feed_ms = (time.monotonic() - feed_start) * 1000.0

            if logger is not None and recording:
                tts_dispatch_ms = (
                    feed_ms
                    if (text_state["committed_letter"] or text_state["spoken_word"])
                    else None
                )
                logger.record(
                    frame_ts=frame_ts,
                    inference_ms=inference_ms,
                    tts_dispatch_ms=tts_dispatch_ms,
                )

            if text_state["committed_letter"]:
                print("Typed:", text_state["committed_letter"])
            if text_state["spoken_word"]:
                print("Spoke:", text_state["spoken_word"])

            # 5. Select active detection data for UI overlay
            if smoothing:
                box = smooth_box
                label = stable_label
                display_conf = stable_conf
                box_color = None  # Use confidence-based colors (green/amber/red)
                status_note = "Anti-flicker: ON | Hold sign to type"
            else:
                box = raw_box
                label = raw_label
                display_conf = raw_conf
                box_color = RAW_BOX_COLOR  # Orange highlights raw unsmoothed mode
                status_note = "Anti-flicker: OFF (RAW mode)"

            # Mirror frame for natural display and mirror box x-coordinates to match
            if mirror_frame:
                frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]

            detections = []
            if box is not None:
                if mirror_frame:
                    x1 = int(w - box[2])
                    x2 = int(w - box[0])
                else:
                    x1 = int(box[0])
                    x2 = int(box[2])
                y1 = int(box[1])
                y2 = int(box[3])
                detections.append((x1, y1, x2, y2, label or "", display_conf))

            # Smoothed FPS calculation (guarded against zero division)
            now = time.time()
            dt = max(now - prev_time, 1e-6)
            instant_fps = 1.0 / dt
            fps = instant_fps if frames == 1 else (0.9 * fps + 0.1 * instant_fps)
            prev_time = now

            hold_progress = float(text_state["hold_progress"])
            auto_space_remaining = float(text_state["auto_space_remaining"])

            # Render full HUD via UI module (Simon's ui/overlay_ui.py)
            rendered = ui.render(
                frame=frame,
                detections=detections,
                fps=fps,
                formed_text=text_state["sentence"],
                status_note=status_note,
                hold_progress=hold_progress,
                auto_space_remaining=auto_space_remaining,
                box_color=box_color,
            )

            cv2.imshow(ui.window_name, rendered)

            # 6. Keyboard controls (text edits go through the same builder)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:
                break
            elif key == ord("s"):
                smoothing = not smoothing
            elif key == ord("m"):
                mirror_frame = not mirror_frame
            elif key == 32:  # SPACE: close the word and speak it once
                speech.finish_word()
            elif key in (8, 127):  # BACKSPACE
                speech.backspace()
            elif key == ord("c"):
                speech.clear()
    finally:
        speech.shutdown()
        cap.release()
        cv2.destroyAllWindows()

    if logger is not None:
        if benchmark_complete and len(logger) > 0:
            logger.print_summary()
            target = _next_benchmark_path(args.output_dir, args.condition)
            logger.to_csv(
                target,
                hardware=_hardware_description(camera_size, args.hardware),
            )
            print(f"Benchmark CSV: {target}")
        elif benchmark_complete:
            print("Benchmark reached its planned duration but recorded no frames.")
        else:
            print("Benchmark ended before its planned duration; no CSV written.")

    print("\n--- Summary ---")
    print(f"Frames: {frames}")
    print(f"Last FPS: {fps:.1f}")
    print(f"Raw letter changes: {raw_changes}")
    print(f"Stable letter changes: {stable_changes}")
    if raw_changes > 0:
        print(f"Flicker reduced by: {100 * (1 - stable_changes / raw_changes):.0f}%")
    print("Sentence:", speech.get_sentence())


if __name__ == "__main__":
    main(sys.argv[1:])
