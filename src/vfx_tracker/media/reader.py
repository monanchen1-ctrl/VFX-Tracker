from __future__ import annotations

from collections import OrderedDict
from bisect import bisect_right
from dataclasses import dataclass
from fractions import Fraction
import os
from pathlib import Path
import subprocess
from typing import Any

import cv2
import numpy as np

from vfx_tracker.config import TimeStrategy

try:
    import av
except ImportError:  # pragma: no cover - exercised on minimal installs
    av = None


@dataclass(frozen=True, slots=True)
class VideoMetadata:
    path: Path
    width: int
    height: int
    fps: Fraction
    frame_count: int
    duration: float
    has_audio: bool
    is_image: bool = False
    has_alpha: bool = False


class MediaScanCancelled(RuntimeError):
    """Raised when an exact media-index scan is cancelled."""


_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
FRAME_CACHE_BYTES = 64 * 1024**2


def _cv_imread(path: Path) -> np.ndarray | None:
    """OpenCV imread that does not lose Unicode Windows paths."""
    try:
        data = np.fromfile(path, dtype=np.uint8)
    except OSError:
        return None
    return cv2.imdecode(data, cv2.IMREAD_UNCHANGED)


def probe_media(
    path: str | Path, *, exact_index: bool = False, cancel: object | None = None
) -> VideoMetadata:
    with VideoReader(path, cache_size=1, exact_index=exact_index, cancel=cancel) as reader:
        return reader.metadata


class VideoReader:
    """Exact, frame-indexed PyAV reader with a bounded LRU cache.

    Returned arrays are RGB (or RGBA for images carrying alpha), uint8 and owned by
    the caller. PyAV is required for videos; images use OpenCV's Unicode-safe path.
    """

    def __init__(
        self,
        path: str | Path,
        cache_size: int = 32,
        *,
        exact_index: bool = False,
        cancel: object | None = None,
    ):
        self.path = Path(path).expanduser().resolve()
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        stat = self.path.stat()
        self._file_signature = (stat.st_size, stat.st_mtime_ns)
        if cache_size < 0:
            raise ValueError("cache_size must be non-negative")
        self.cache_size = cache_size
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self._timestamps: OrderedDict[int, float] = OrderedDict()
        self._container: Any = None
        self._stream: Any = None
        self._image: np.ndarray | None = None
        self._frame_pts: list[int] | None = None
        self._frame_times: list[float] | None = None
        self._decoder = None
        self._next_index = None
        if self.path.suffix.lower() in _IMAGE_EXTENSIONS:
            raw = _cv_imread(self.path)
            if raw is None:
                raise ValueError(f"cannot decode image: {self.path}")
            if raw.ndim == 2:
                raw = cv2.cvtColor(raw, cv2.COLOR_GRAY2RGB)
            elif raw.shape[2] == 4:
                raw = cv2.cvtColor(raw, cv2.COLOR_BGRA2RGBA)
            else:
                raw = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
            if raw.dtype == np.uint16:
                raw = ((raw.astype(np.uint32) + 128) // 257).astype(np.uint8)
            self._image = np.ascontiguousarray(raw)
            h, w = raw.shape[:2]
            self.metadata = VideoMetadata(
                self.path, w, h, Fraction(1), 1, 0.0, False, True, raw.shape[2] == 4
            )
            return
        if av is None:
            raise RuntimeError("PyAV is required to read video files (pip install av)")
        try:
            self._container = av.open(str(self.path))
            self._stream = self._container.streams.video[0]
        except Exception:
            self.close()
            raise
        rate = self._stream.average_rate or self._stream.base_rate or Fraction(30)
        fps = Fraction(rate.numerator, rate.denominator)
        duration = self._duration_seconds()
        count = int(self._stream.frames or 0)
        if count <= 0 and duration > 0:
            count = max(1, round(duration * float(fps)))
        has_audio = bool(self._container.streams.audio)
        pixel_format = str(self._stream.codec_context.pix_fmt or "")
        alpha_formats = ("yuva", "gbrap", "rgba", "bgra", "argb", "abgr", "ya", "ayuv", "vuya")
        has_alpha = (
            pixel_format.startswith(alpha_formats) or self._stream.metadata.get("alpha_mode") == "1"
        )
        self.metadata = VideoMetadata(
            self.path,
            int(self._stream.codec_context.width),
            int(self._stream.codec_context.height),
            fps,
            count,
            duration,
            has_audio,
            False,
            has_alpha,
        )
        frame_bytes = self.metadata.width * self.metadata.height * (4 if has_alpha else 3)
        if frame_bytes:
            self.cache_size = min(cache_size, FRAME_CACHE_BYTES // frame_bytes)
        if exact_index:
            try:
                self._scan_exact_index(cancel)
            except Exception:
                self.close()
                raise

    def fork(self, *, cancel=None) -> "VideoReader":
        """Open a separate decoder sharing the existing presentation index."""
        if self._is_cancelled(cancel):
            raise MediaScanCancelled(f"media scan cancelled: {self.path}")
        child = VideoReader(self.path, self.cache_size)
        if child._file_signature != self._file_signature:
            child.close()
            raise ValueError("媒资在导入后发生变化，请重新导入")
        if self._frame_pts is not None:
            child.metadata = self.metadata
            child._frame_pts = self._frame_pts
            child._frame_times = self._frame_times
        return child

    @staticmethod
    def _is_cancelled(cancel: object | None) -> bool:
        if cancel is None:
            return False
        if callable(cancel):
            return bool(cancel())
        check = getattr(cancel, "is_set", None)
        return bool(check()) if check else bool(cancel)

    def _scan_exact_index(self, cancel: object | None) -> None:
        """Decode once to build an exact presentation-order PTS index for VFR media."""
        if self._is_cancelled(cancel):
            raise MediaScanCancelled(f"media scan cancelled: {self.path}")
        pts: list[int] = []
        times: list[float] = []
        last_duration = 0.0
        self._container.seek(0, stream=self._stream, backward=True)
        for frame in self._container.decode(self._stream):
            if self._is_cancelled(cancel):
                self.close()
                raise MediaScanCancelled(f"media scan cancelled: {self.path}")
            if frame.pts is None:
                continue
            pts.append(int(frame.pts))
            times.append(float(frame.time))
            if frame.duration:
                last_duration = float(frame.duration * self._stream.time_base)
        if self._is_cancelled(cancel):
            self.close()
            raise MediaScanCancelled(f"media scan cancelled: {self.path}")
        self._frame_pts = pts
        if pts:
            start = times[0]
            self._frame_times = [time - start for time in times]
            if not last_duration:
                last_duration = (
                    (times[-1] - times[-2]) if len(times) > 1 else 1 / float(self.metadata.fps)
                )
            self.metadata = VideoMetadata(
                self.metadata.path,
                self.metadata.width,
                self.metadata.height,
                self.metadata.fps,
                len(pts),
                self._frame_times[-1] + max(0.0, last_duration),
                self.metadata.has_audio,
                self.metadata.is_image,
                self.metadata.has_alpha,
            )
        else:
            raise ValueError(f"视频没有可解码的画面帧：{self.path}")

    def _duration_seconds(self) -> float:
        if self._stream.duration is not None and self._stream.time_base is not None:
            return float(self._stream.duration * self._stream.time_base)
        if self._container.duration is not None:
            return float(self._container.duration / av.time_base)
        return 0.0

    def _remember(
        self, index: int, frame: np.ndarray, timestamp: float | None = None
    ) -> np.ndarray:
        if timestamp is not None and self._frame_times is None:
            self._timestamps[index] = timestamp
            self._timestamps.move_to_end(index)
            while len(self._timestamps) > max(1, self.cache_size):
                self._timestamps.popitem(last=False)
        if self.cache_size:
            self._cache[index] = frame
            self._cache.move_to_end(index)
            while len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        return frame.copy()

    def read_frame(self, index: int) -> np.ndarray:
        if self._image is not None:
            if index != 0:
                raise IndexError(index)
            return self._image.copy()
        if index < 0 or (self.metadata.frame_count and index >= self.metadata.frame_count):
            raise IndexError(index)
        if index in self._cache:
            self._cache.move_to_end(index)
            if index in self._timestamps:
                self._timestamps.move_to_end(index)
            return self._cache[index].copy()

        # FFmpeg's native VP9 decoder (also used by PyAV) discards the auxiliary
        # alpha plane. Explicit libvpx decoding is required for alpha WebM.
        if self.metadata.has_alpha and self.path.suffix.lower() == ".webm":
            return self._read_webm_alpha(index)

        if self._frame_pts is not None:
            target_pts = self._frame_pts[index]
            if (
                self._decoder is None
                or self._next_index is None
                or not 0 <= index - self._next_index <= 12
            ):
                self._decoder = None
                self._container.seek(
                    target_pts, stream=self._stream, backward=True, any_frame=False
                )
                self._decoder = self._container.decode(self._stream)
            for decoded in self._decoder:
                if decoded.pts == target_pts:
                    self._next_index = index + 1
                    fmt = "rgba" if self.metadata.has_alpha else "rgb24"
                    return self._remember(
                        index, decoded.to_ndarray(format=fmt), self._frame_times[index]
                    )
                if decoded.pts is not None and decoded.pts > target_pts:
                    break
            self._decoder = self._next_index = None
            raise IndexError(f"indexed frame {index} (PTS {target_pts}) is not decodable")

        # Seek slightly before the CFR target, then identify decoded frames by PTS.
        # This is exact for ordinary CFR editing media and avoids OpenCV's imprecise seek.
        target_seconds = Fraction(index, 1) / self.metadata.fps
        tb = self._stream.time_base
        target_pts = int(target_seconds / tb)
        self._container.seek(
            max(0, target_pts), stream=self._stream, backward=True, any_frame=False
        )
        nearest = None
        nearest_distance = float("inf")
        for decoded in self._container.decode(self._stream):
            if decoded.pts is None:
                continue
            frame_index = round(float(decoded.pts * tb * self.metadata.fps))
            distance = abs(frame_index - index)
            if distance < nearest_distance:
                nearest, nearest_distance = decoded, distance
            if frame_index == index or frame_index > index:
                chosen = decoded if frame_index == index else nearest
                assert chosen is not None
                fmt = "rgba" if self.metadata.has_alpha else "rgb24"
                return self._remember(index, chosen.to_ndarray(format=fmt), float(chosen.time))
        if nearest is not None and nearest_distance <= 1:
            fmt = "rgba" if self.metadata.has_alpha else "rgb24"
            return self._remember(index, nearest.to_ndarray(format=fmt), float(nearest.time))
        raise IndexError(f"frame {index} is not decodable")

    def _read_webm_alpha(self, index: int) -> np.ndarray:
        from .exporter import locate_ffmpeg

        select = f"select=eq(n\\,{index})"
        command = [
            locate_ffmpeg(),
            "-hide_banner",
            "-loglevel",
            "error",
            "-c:v",
            "libvpx-vp9",
            "-i",
            str(self.path),
            "-vf",
            select,
            "-frames:v",
            "1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgba",
            "pipe:1",
        ]
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        result = subprocess.run(command, capture_output=True, creationflags=flags)
        expected = self.metadata.width * self.metadata.height * 4
        if result.returncode or len(result.stdout) != expected:
            detail = result.stderr.decode(errors="replace").strip()
            raise IndexError(f"alpha frame {index} is not decodable: {detail}")
        array = (
            np.frombuffer(result.stdout, np.uint8)
            .reshape(self.metadata.height, self.metadata.width, 4)
            .copy()
        )
        timestamp = (
            self._frame_pts[index] * float(self._stream.time_base)
            if self._frame_pts is not None
            else index / float(self.metadata.fps)
        )
        return self._remember(index, array, timestamp)

    def timestamp(self, index: int) -> float:
        """Return the decoded frame's presentation timestamp in seconds (VFR-safe)."""
        if self._image is not None:
            if index != 0:
                raise IndexError(index)
            return 0.0
        if self._frame_times is not None:
            if index < 0:
                raise IndexError(index)
            return self._frame_times[index]
        if index not in self._timestamps:
            self.read_frame(index)
        return self._timestamps[index]

    def frame_at_time(
        self,
        seconds: float,
        strategy: TimeStrategy = TimeStrategy.LOOP,
        offset_seconds: float = 0.0,
    ) -> np.ndarray:
        if self._image is not None:
            return self._image.copy()
        count = self.metadata.frame_count
        if count <= 0:
            raise RuntimeError("media frame count is unknown")
        position = max(
            0.0,
            float(seconds) + (float(offset_seconds) if strategy == TimeStrategy.OFFSET else 0.0),
        )
        if self._frame_times is not None:
            if strategy == TimeStrategy.LOOP and self.metadata.duration > 0:
                position %= self.metadata.duration
            return self.read_frame(max(0, bisect_right(self._frame_times, position + 1e-9) - 1))
        raw_index = int(position * float(self.metadata.fps))
        if strategy == TimeStrategy.LOOP:
            index = raw_index % count
        elif strategy in (TimeStrategy.FREEZE, TimeStrategy.OFFSET):
            index = min(raw_index, count - 1)
        else:
            raise ValueError(f"unsupported time strategy: {strategy}")
        return self.read_frame(index)

    def close(self) -> None:
        self._decoder = self._next_index = None
        if self._container is not None:
            self._container.close()
            self._container = None
        self._cache.clear()
        self._timestamps.clear()

    def __enter__(self) -> "VideoReader":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
