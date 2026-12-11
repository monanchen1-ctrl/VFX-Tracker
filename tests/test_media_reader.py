from __future__ import annotations

import subprocess
from pathlib import Path
from threading import Event

import cv2
import numpy as np
import pytest

from vfx_tracker.config import ExportFormat, TimeStrategy
from vfx_tracker.media import MediaScanCancelled, VideoExporter, VideoReader, locate_ffmpeg


def _write_png(path: Path, rgb: tuple[int, int, int], alpha: int | None = None) -> None:
    channels = 4 if alpha is not None else 3
    image = np.zeros((24, 32, channels), np.uint8)
    image[..., :3] = rgb[::-1]
    if alpha is not None:
        image[..., 3] = alpha
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    encoded.tofile(path)


def test_exact_vfr_index_uses_presentation_timestamps(tmp_path: Path) -> None:
    colors = [(250, 10, 10), (10, 240, 10), (10, 10, 230)]
    for index, color in enumerate(colors):
        _write_png(tmp_path / f"f{index}.png", color)
    concat = tmp_path / "frames.txt"
    concat.write_text(
        "file 'f0.png'\nduration 0.12\nfile 'f1.png'\nduration 0.37\nfile 'f2.png'\nduration 0.21\n",
        encoding="utf-8",
    )
    target = tmp_path / "真正变帧率.mkv"
    subprocess.run(
        [
            locate_ffmpeg(),
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat),
            "-fps_mode",
            "vfr",
            "-c:v",
            "ffv1",
            str(target),
        ],
        check=True,
    )
    with VideoReader(target, exact_index=True) as reader:
        assert reader.metadata.frame_count == 3
        stamps = [reader.timestamp(i) for i in range(3)]
        assert stamps == sorted(stamps)
        assert (stamps[1] - stamps[0]) != pytest.approx(stamps[2] - stamps[1], abs=0.02)
        # Random order must still identify frames by exact indexed PTS.
        assert reader.read_frame(2)[0, 0, 2] > 200
        assert reader.read_frame(0)[0, 0, 0] > 200
        assert reader.read_frame(1)[0, 0, 1] > 200
        assert reader.frame_at_time((stamps[1] + stamps[2]) / 2)[0, 0, 1] > 200
        assert reader.frame_at_time(reader.metadata.duration + 0.02)[0, 0, 0] > 200
        assert reader.frame_at_time(0, TimeStrategy.OFFSET, stamps[2])[0, 0, 2] > 200
        with reader.fork() as worker:
            assert worker._frame_pts is reader._frame_pts
            assert worker._container is not reader._container
            assert worker.read_frame(2)[0, 0, 2] > 200
        assert reader.read_frame(0)[0, 0, 0] > 200


def test_exact_scan_can_be_cancelled_before_decode(tmp_path: Path) -> None:
    _write_png(tmp_path / "still.png", (1, 2, 3))
    target = tmp_path / "video.mkv"
    subprocess.run(
        [
            locate_ffmpeg(),
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-loop",
            "1",
            "-i",
            str(tmp_path / "still.png"),
            "-t",
            "1",
            "-c:v",
            "ffv1",
            str(target),
        ],
        check=True,
    )
    cancelled = Event()
    cancelled.set()
    with pytest.raises(MediaScanCancelled):
        VideoReader(target, exact_index=True, cancel=cancelled)


def test_webm_alpha_is_imported_as_rgba(tmp_path: Path) -> None:
    frame = np.zeros((24, 32, 4), np.uint8)
    frame[..., :3] = (200, 30, 10)
    frame[:, 16:, 3] = 255
    target = tmp_path / "alpha.webm"
    VideoExporter().export([frame], target, fps=24, format=ExportFormat.WEBM)
    with VideoReader(target, exact_index=True) as reader:
        assert reader.metadata.has_alpha
        decoded = reader.read_frame(0)
        assert decoded.shape == (24, 32, 4)
        assert decoded[:, :12, 3].max() < 16
        assert decoded[:, 20:, 3].min() > 240
