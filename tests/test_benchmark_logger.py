"""Tests for the QA benchmark logger."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from qa.benchmark_logger import BenchmarkLogger, TARGET_FPS


def _feed(logger: BenchmarkLogger, fps: float, seconds: float, inference_ms: float = 8.0) -> None:
    frames = int(round(fps * seconds))
    for index in range(frames):
        logger.record(
            frame_ts=index / fps,
            inference_ms=inference_ms,
            tts_dispatch_ms=0.05 if index % 50 == 0 else None,
        )


def test_empty_logger_summary_is_all_zero():
    summary = BenchmarkLogger(tag="empty").summary()
    assert summary["frames"] == 0
    assert summary["mean_fps"] == 0.0
    assert summary["pct_frames_at_least_15fps"] == 0.0


def test_summary_reports_measured_fps():
    logger = BenchmarkLogger(tag="good_light")
    _feed(logger, fps=20.0, seconds=2.0)
    summary = logger.summary()
    assert summary["frames"] == 40
    assert summary["mean_fps"] == pytest.approx(20.0, rel=0.01)
    assert summary["min_fps"] == pytest.approx(20.0, rel=0.01)
    assert summary["pct_frames_at_least_15fps"] == 100.0
    assert summary["inference_ms_mean"] == pytest.approx(8.0)
    assert summary["tts_speaks"] == 1


def test_summary_flags_runs_that_miss_the_target():
    logger = BenchmarkLogger(tag="low_light")
    _feed(logger, fps=10.0, seconds=3.0)  # 10 FPS, below the 15 FPS target
    summary = logger.summary()
    assert summary["mean_fps"] < TARGET_FPS
    assert summary["pct_frames_at_least_15fps"] == 0.0


def test_summary_handles_a_single_frame():
    logger = BenchmarkLogger(tag="one")
    logger.record(frame_ts=0.0, inference_ms=12.0)
    summary = logger.summary()
    assert summary["frames"] == 1
    assert summary["mean_fps"] == 0.0
    assert summary["duration_s"] == 0.0


def test_duplicate_timestamps_do_not_divide_by_zero():
    logger = BenchmarkLogger(tag="jitter")
    for _ in range(5):
        logger.record(frame_ts=1.0, inference_ms=9.0)
    summary = logger.summary()
    assert summary["frames"] == 5
    assert summary["mean_fps"] == 0.0


def test_reset_clears_samples():
    logger = BenchmarkLogger(tag="phase1")
    _feed(logger, fps=20.0, seconds=0.5)
    logger.reset()
    assert len(logger) == 0
    assert logger.summary()["frames"] == 0


def test_capacity_is_bounded():
    logger = BenchmarkLogger(tag="bounded", capacity=10)
    _feed(logger, fps=20.0, seconds=2.0)
    assert len(logger) == 10


def test_format_summary_contains_the_report_numbers():
    logger = BenchmarkLogger(tag="cluttered_bg")
    _feed(logger, fps=18.0, seconds=2.0)
    text = logger.format_summary()
    assert "cluttered_bg" in text
    assert "mean FPS" in text
    assert "15 FPS" in text
    assert "inference p95" in text


def test_to_csv_writes_one_row_per_frame(tmp_path: Path):
    logger = BenchmarkLogger(tag="good_light")
    _feed(logger, fps=20.0, seconds=1.0)
    target = logger.to_csv(tmp_path / "logs" / "good_light.csv", hardware="test rig")
    assert target.exists()

    rows = list(csv.reader(target.open(encoding="utf-8-sig")))
    assert rows[0][0].startswith("# condition=good_light")
    assert rows[1][0] == "# hardware=test rig" or rows[1][0] == "# condition=good_light"
    header = next(row for row in rows if row and row[0] == "frame_index")
    assert header == [
        "frame_index",
        "timestamp_s",
        "delta_ms",
        "instant_fps",
        "inference_ms",
        "tts_dispatch_ms",
    ]
    data = [row for row in rows if row and row[0].isdigit()]
    assert len(data) == 20
    assert data[0][1] == "0.000000"
    assert data[1][3] == "20.00"


def test_to_csv_of_empty_logger_is_valid(tmp_path: Path):
    target = BenchmarkLogger(tag="empty").to_csv(tmp_path / "empty.csv")
    rows = list(csv.reader(target.open(encoding="utf-8-sig")))
    assert any(row and row[0] == "frame_index" for row in rows)
