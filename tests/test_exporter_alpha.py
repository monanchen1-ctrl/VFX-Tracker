from __future__ import annotations

import subprocess
from fractions import Fraction
from pathlib import Path
from threading import Event

import numpy as np
import pytest

from vfx_tracker.config import AudioStrategy, ExportFormat
from vfx_tracker.media import ExportCancelled, VideoExporter, locate_ffmpeg


def alpha_frames() -> list[np.ndarray]:
    frame = np.zeros((32, 48, 4), dtype=np.uint8)
    frame[..., :3] = (220, 40, 10)
    frame[:, :24, 3] = 0
    frame[:, 24:, 3] = 255
    return [frame, frame.copy()]


def decode_rgba(path: Path, webm: bool = False) -> np.ndarray:
    cmd = [locate_ffmpeg(), "-hide_banner", "-loglevel", "error"]
    if webm:
        cmd += ["-c:v", "libvpx-vp9"]
    cmd += ["-i", str(path), "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgba", "pipe:1"]
    raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(32, 48, 4)


@pytest.mark.parametrize("fmt,suffix", [(ExportFormat.MOV, ".mov"), (ExportFormat.WEBM, ".webm")])
def test_transparent_video_round_trip_real_alpha(
    tmp_path: Path, fmt: ExportFormat, suffix: str
) -> None:
    target = tmp_path / ("透明测试" + suffix)
    result = VideoExporter().export(alpha_frames(), target, fps=24, format=fmt)
    assert result.frame_count == 2
    decoded = decode_rgba(target, fmt == ExportFormat.WEBM)
    assert decoded[:, :20, 3].max() <= 8
    assert decoded[:, 28:, 3].min() >= 247


def test_png_sequence_preserves_exact_alpha_and_unicode_path(tmp_path: Path) -> None:
    target = tmp_path / "透明序列"
    result = VideoExporter().export(alpha_frames(), target, fps=24, format=ExportFormat.PNG)
    assert result.frame_count == 2
    import cv2

    decoded = cv2.imdecode(np.fromfile(target / "frame_000000.png", np.uint8), cv2.IMREAD_UNCHANGED)
    assert np.array_equal(decoded[..., 3], alpha_frames()[0][..., 3])


def test_mp4_accepts_rgba_and_odd_dimensions(tmp_path: Path) -> None:
    frame = np.zeros((31, 47, 4), dtype=np.uint8)
    frame[..., 1:] = 255
    target = tmp_path / "普通.mp4"
    result = VideoExporter().export(
        [frame], target, fps=25, format=ExportFormat.MP4, audio_strategy=AudioStrategy.SOURCE
    )
    assert result.frame_count == 1 and target.stat().st_size > 0


def test_cancel_removes_partial_output(tmp_path: Path) -> None:
    target = tmp_path / "cancel.mov"
    cancel = Event()
    cancel.set()
    with pytest.raises(ExportCancelled):
        VideoExporter().export(
            alpha_frames(), target, fps=24, format=ExportFormat.MOV, cancel=cancel
        )
    assert not target.exists()


def test_cancel_preserves_existing_output(tmp_path: Path) -> None:
    target = tmp_path / "existing.mov"
    original = b"do not replace me"
    target.write_bytes(original)
    cancel = Event()
    cancel.set()
    with pytest.raises(ExportCancelled):
        VideoExporter().export(
            alpha_frames(), target, fps=24, format=ExportFormat.MOV, cancel=cancel
        )
    assert target.read_bytes() == original
    assert not list(tmp_path.glob(".existing-*"))


def test_short_audio_is_padded_to_full_video_duration(tmp_path: Path) -> None:
    audio = tmp_path / "short.wav"
    subprocess.run(
        [
            locate_ffmpeg(),
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=0.08",
            str(audio),
        ],
        check=True,
    )
    target = tmp_path / "full.mp4"
    frames = [np.zeros((32, 48, 3), np.uint8) for _ in range(30)]
    VideoExporter().export(
        frames,
        target,
        fps=Fraction(30000, 1001),
        format=ExportFormat.MP4,
        source_audio=audio,
        audio_strategy=AudioStrategy.SOURCE,
        prefer_hardware=False,
    )
    import av

    with av.open(str(target)) as container:
        video = container.streams.video[0]
        duration = float(video.duration * video.time_base)
        assert video.average_rate == Fraction(30000, 1001)
        assert duration > 0.95


def test_png_requires_absent_or_empty_target_and_preserves_nonempty(tmp_path: Path) -> None:
    target = tmp_path / "frames"
    target.mkdir()
    marker = target / "keep.txt"
    marker.write_text("keep", encoding="utf-8")
    with pytest.raises(FileExistsError):
        VideoExporter().export(alpha_frames(), target, fps=24, format=ExportFormat.PNG)
    assert marker.read_text(encoding="utf-8") == "keep"
