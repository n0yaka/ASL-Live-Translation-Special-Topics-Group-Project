"""One-off QA probe: measure YOLOv8 inference time per image on this laptop (CPU).

Not part of the product; not imported by the Person 4 layer. Uses saved dataset
images, so no webcam, GUI or capture loop is involved.
"""
from __future__ import annotations

import platform
import statistics
import time
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "runs" / "yolov8n_v2" / "weights" / "best.pt"
VAL_DIR = ROOT / "asl_yolo" / "images" / "val"


def percentile(values: list[float], p: float) -> float:
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    k = (len(ordered) - 1) * p
    lo = int(k)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo)


def main() -> None:
    images = sorted(VAL_DIR.rglob("*.jpg"))
    print("images:", len(images))
    # 12 images spread across the validation set
    step = max(1, len(images) // 12)
    sample = images[::step][:12]
    frames = [cv2.imread(str(p)) for p in sample]
    assert all(f is not None for f in frames), "failed to read sample images"

    model = YOLO(str(MODEL))
    kwargs = dict(imgsz=416, conf=0.25, device="cpu", verbose=False)

    # warmup (model load + first inference cost is excluded)
    for _ in range(3):
        model.predict(frames[0], **kwargs)

    times: list[float] = []
    boxes: list[int] = []
    for run in range(4):  # 48 timed frames = 4 passes over the 12 images
        for frame in frames:
            t0 = time.perf_counter()
            result = model.predict(frame, **kwargs)
            times.append((time.perf_counter() - t0) * 1000.0)
            boxes.append(len(result[0].boxes))

    mean = statistics.fmean(times)
    print("python:", platform.python_version(), "| torch:", torch.__version__,
          "| cuda available:", torch.cuda.is_available(), "| torch threads:", torch.get_num_threads())
    print(f"timed frames: {len(times)}  mean {mean:.1f} ms  median {statistics.median(times):.1f} ms  "
          f"min {min(times):.1f}  max {max(times):.1f}  p95 {percentile(times, 0.95):.1f} ms")
    print(f"implied max inference FPS from mean: {1000.0 / mean:.1f}")
    print(f"frames under 66.7 ms (15 FPS budget): {sum(t <= 1000.0 / 15 for t in times)}/{len(times)} "
          f"({100.0 * sum(t <= 1000.0 / 15 for t in times) / len(times):.0f}%)")
    print(f"boxes detected per frame: mean {statistics.fmean(boxes):.2f}")


if __name__ == "__main__":
    main()
