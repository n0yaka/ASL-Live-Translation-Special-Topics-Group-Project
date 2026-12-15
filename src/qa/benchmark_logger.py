"""Lightweight in-memory profiler for integrated evaluation runs.

Person 3 wraps the main loop with a few ``record()`` calls and gets the numbers
the report needs without dragging in matplotlib or pandas::

    logger = BenchmarkLogger(tag="good_light")
    ...
    t0 = time.perf_counter()
    frame = pipeline.step()
    inference_ms = (time.perf_counter() - t0) * 1000
    logger.record(frame_ts=t, inference_ms=inference_ms, tts_dispatch_ms=dispatch_ms)
    ...
    print(logger.format_summary())
    logger.to_csv("logs/good_light.csv", hardware="i7-1165G7 / Logitech C920")

The logger is a *single-writer* object: call ``record()`` from the video loop
only. Reading a summary while recording is safe enough for a live HUD, but do not
call ``record()`` from two threads at once.
"""

from __future__ import annotations

import csv
import math
from collections import deque
from pathlib import Path
from typing import Any, Iterable, Sequence

#: Frames-per-second target from the project brief; the summary reports what
#: share of the run actually met it.
TARGET_FPS = 15.0


def _percentile(values: Sequence[float], pct: float) -> float:
    """Nearest-rank percentile. Returns 0.0 for an empty input."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = math.ceil((pct / 100.0) * len(ordered))
    index = min(max(rank - 1, 0), len(ordered) - 1)
    return float(ordered[index])


def _mean(values: Sequence[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


class BenchmarkLogger:
    """Collects per-frame timings and turns them into report-ready numbers.

    Args:
        tag: Test-condition label, e.g. ``good_light``, ``low_light``,
            ``cluttered_bg``.
        capacity: Ring-buffer size. 100k frames is ~55 minutes at 30 FPS and
            keeps memory around 10 MB.
    """

    def __init__(self, tag: str = "default", capacity: int = 100_000) -> None:
        self.tag = str(tag)
        self.capacity = int(capacity)
        self._frames: deque[tuple[float, float, float | None]] = deque(maxlen=self.capacity)
        self._started_at: float | None = None

    # ----------------------------------------------------------------- writing

    def record(
        self,
        *,
        frame_ts: float,
        inference_ms: float,
        tts_dispatch_ms: float | None = None,
    ) -> None:
        """Append one frame.

        Args:
            frame_ts: Monotonic timestamp of the frame, in seconds.
            inference_ms: Time the pipeline spent on this frame, in milliseconds.
            tts_dispatch_ms: Time the TTS ``speak()`` call took, if one happened
                on this frame.
        """
        ts = float(frame_ts)
        if self._started_at is None:
            self._started_at = ts
        self._frames.append((ts, float(inference_ms), None if tts_dispatch_ms is None else float(tts_dispatch_ms)))

    def extend(self, rows: Iterable[tuple[float, float, float | None]]) -> None:
        """Bulk-append ``(frame_ts, inference_ms, tts_dispatch_ms)`` tuples."""
        for ts, inference_ms, tts_ms in rows:
            self.record(frame_ts=ts, inference_ms=inference_ms, tts_dispatch_ms=tts_ms)

    def reset(self) -> None:
        """Forget everything collected so far, keeping the tag and capacity."""
        self._frames.clear()
        self._started_at = None

    # ---------------------------------------------------------------- analysis

    def __len__(self) -> int:
        return len(self._frames)

    @property
    def frames(self) -> int:
        """Number of recorded frames."""
        return len(self._frames)

    def summary(self) -> dict[str, Any]:
        """Compute the metrics table as a plain dict.

        Keys: ``tag``, ``frames``, ``duration_s``, ``mean_fps``, ``min_fps``,
        ``p5_fps``, ``pct_frames_at_least_15fps``, ``inference_ms_mean``,
        ``inference_ms_p95``, ``tts_dispatch_ms_p95``, ``tts_dispatch_max_ms``,
        ``tts_speaks``.
        """
        frames = list(self._frames)
        n = len(frames)
        if n < 2:
            return {
                "tag": self.tag,
                "frames": n,
                "duration_s": 0.0,
                "mean_fps": 0.0,
                "min_fps": 0.0,
                "p5_fps": 0.0,
                "pct_frames_at_least_15fps": 0.0,
                "inference_ms_mean": _mean([s[1] for s in frames]),
                "inference_ms_p95": 0.0,
                "tts_dispatch_ms_p95": 0.0,
                "tts_dispatch_max_ms": 0.0,
                "tts_speaks": 0,
            }

        timestamps = [s[0] for s in frames]
        inference = [s[1] for s in frames]
        tts = [s[2] for s in frames if s[2] is not None]

        # Per-frame FPS from consecutive timestamps. Skips zero/negative deltas
        # so a stalled or clock-adjusted frame cannot poison the mean.
        inst_fps = [
            1.0 / (timestamps[i] - timestamps[i - 1])
            for i in range(1, n)
            if timestamps[i] - timestamps[i - 1] > 1e-9
        ]

        return {
            "tag": self.tag,
            "frames": n,
            "duration_s": timestamps[-1] - timestamps[0],
            "mean_fps": _mean(inst_fps),
            "min_fps": min(inst_fps) if inst_fps else 0.0,
            "p5_fps": _percentile(inst_fps, 5.0),
            "pct_frames_at_least_15fps": (
                100.0 * sum(1 for f in inst_fps if f >= TARGET_FPS) / len(inst_fps)
                if inst_fps
                else 0.0
            ),
            "inference_ms_mean": _mean(inference),
            "inference_ms_p95": _percentile(inference, 95.0),
            "tts_dispatch_ms_p95": _percentile(tts, 95.0),
            "tts_dispatch_max_ms": max(tts) if tts else 0.0,
            "tts_speaks": len(tts),
        }

    def format_summary(self) -> str:
        """Render the summary as an aligned text table for the report/log."""
        s = self.summary()
        rows = [
            ("condition tag", f"{s['tag']}"),
            ("frames recorded", f"{s['frames']}"),
            ("duration", f"{s['duration_s']:.1f} s"),
            ("mean FPS", f"{s['mean_fps']:.1f}"),
            ("min FPS", f"{s['min_fps']:.1f}"),
            ("5th percentile FPS", f"{s['p5_fps']:.1f}"),
            (f"frames >= {TARGET_FPS:.0f} FPS", f"{s['pct_frames_at_least_15fps']:.1f} %"),
            ("inference mean", f"{s['inference_ms_mean']:.2f} ms"),
            ("inference p95", f"{s['inference_ms_p95']:.2f} ms"),
            ("TTS dispatch p95", f"{s['tts_dispatch_ms_p95']:.3f} ms"),
            ("TTS dispatch max", f"{s['tts_dispatch_max_ms']:.3f} ms"),
            ("TTS utterances", f"{s['tts_speaks']}"),
        ]
        width = max(len(label) for label, _ in rows)
        lines = ["=" * (width + 20), f" Benchmark: {self.tag}", "-" * (width + 20)]
        lines += [f" {label.ljust(width)} : {value}" for label, value in rows]
        lines.append("=" * (width + 20))
        return "\n".join(lines)

    def print_summary(self) -> None:
        """Print :meth:`format_summary` to stdout."""
        print(self.format_summary())

    # ----------------------------------------------------------------- export

    def to_csv(self, path: str | Path, *, hardware: str | None = None) -> Path:
        """Write every frame to ``path`` and return the final path.

        The file is UTF-8 with a BOM so Excel opens it correctly. A short header
        block records the condition tag and hardware string, then one row per
        frame: ``frame_index,timestamp_s,delta_ms,instant_fps,inference_ms,tts_dispatch_ms``.
        """
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)

        frames = list(self._frames)
        started = frames[0][0] if frames else 0.0

        with target.open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.writer(handle)
            writer.writerow([f"# condition={self.tag}", f"frames={len(frames)}"])
            if hardware:
                writer.writerow([f"# hardware={hardware}"])
            writer.writerow(
                [
                    "frame_index",
                    "timestamp_s",
                    "delta_ms",
                    "instant_fps",
                    "inference_ms",
                    "tts_dispatch_ms",
                ]
            )
            previous: float | None = None
            for index, (ts, inference_ms, tts_ms) in enumerate(frames):
                delta_ms = "" if previous is None else f"{1000.0 * (ts - previous):.3f}"
                instant = "" if previous is None or ts <= previous else f"{1.0 / (ts - previous):.2f}"
                writer.writerow(
                    [
                        index,
                        f"{ts - started:.6f}",
                        delta_ms,
                        instant,
                        f"{inference_ms:.4f}",
                        "" if tts_ms is None else f"{tts_ms:.4f}",
                    ]
                )
                previous = ts
        return target
