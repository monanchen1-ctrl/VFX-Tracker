from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Callable, Iterable, Iterator

import cv2
import numpy as np

from vfx_tracker.config import AudioStrategy, ExportFormat


class ExportCancelled(RuntimeError):
    """Export stopped before the staged result was published."""


@dataclass(frozen=True, slots=True)
class ExportResult:
    output_path: Path
    frame_count: int
    cancelled: bool = False


def locate_ffmpeg() -> str:
    system = shutil.which("ffmpeg")
    if system:
        return system
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError) as exc:
        raise FileNotFoundError(
            "ffmpeg not found on PATH and imageio-ffmpeg is unavailable"
        ) from exc


def _cancelled(cancel: object | None) -> bool:
    if cancel is None:
        return False
    if callable(cancel):
        return bool(cancel())
    check = getattr(cancel, "is_set", None)
    return bool(check()) if check else bool(cancel)


class VideoExporter:
    def __init__(self, ffmpeg_path: str | Path | None = None):
        self.ffmpeg_path = str(ffmpeg_path or locate_ffmpeg())
        self._explicit_ffmpeg = ffmpeg_path is not None
        self._nvenc: bool | None = None
        self._audio_cache: dict[tuple[str, int, int], bool] = {}

    @staticmethod
    def _creationflags() -> int:
        return subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0

    def supports_nvenc(self) -> bool:
        """Probe actual encoder usability, not merely whether FFmpeg lists it."""
        if self._nvenc is None:
            cmd = [
                self.ffmpeg_path,
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=size=16x16:rate=1",
                "-frames:v",
                "1",
                "-c:v",
                "h264_nvenc",
                "-f",
                "null",
                "-",
            ]
            self._nvenc = (
                subprocess.run(
                    cmd,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    creationflags=self._creationflags(),
                ).returncode
                == 0
            )
        return self._nvenc

    def _select_ffmpeg(self, codec, audio_codec, prefer_hardware):
        choices = [self.ffmpeg_path]
        if not self._explicit_ffmpeg:
            try:
                import imageio_ffmpeg

                bundled = imageio_ffmpeg.get_ffmpeg_exe()
                if bundled not in choices:
                    choices.append(bundled)
            except (ImportError, RuntimeError):
                choices = [self.ffmpeg_path]

        for path in choices:
            try:
                result = subprocess.run(
                    [path, "-hide_banner", "-encoders"],
                    capture_output=True,
                    text=True,
                    errors="replace",
                    creationflags=self._creationflags(),
                    timeout=10,
                )
            except (OSError, subprocess.TimeoutExpired):
                continue
            names = {
                line.split()[1]
                for line in result.stdout.splitlines()
                if line.startswith((" V", " A")) and len(line.split()) >= 2
            }
            if codec in names and (audio_codec is None or audio_codec in names):
                if self.ffmpeg_path != path:
                    self.ffmpeg_path = path
                    self._nvenc = None
                return
            if (
                prefer_hardware
                and codec == "libx264"
                and path == self.ffmpeg_path
                and "h264_nvenc" in names
                and self.supports_nvenc()
                and (audio_codec is None or audio_codec in names)
            ):
                return
        required = f"{codec} / {audio_codec}" if audio_codec else codec
        raise RuntimeError(
            f"FFmpeg 缺少编码器 {required}。请安装包含所需编码器的 FFmpeg，或使用 PNG RGBA 序列导出。"
        )

    def _has_audio(self, path: str | Path | None) -> bool:
        if not path or not Path(path).is_file():
            return False
        target = Path(path).resolve()
        stat = target.stat()
        key = (str(target), stat.st_mtime_ns, stat.st_size)
        if key not in self._audio_cache:
            try:
                import av

                with av.open(str(target)) as container:
                    self._audio_cache[key] = bool(container.streams.audio)
            except Exception:
                self._audio_cache[key] = False
        return self._audio_cache[key]

    def _audio_args(
        self,
        strategy: AudioStrategy,
        source: str | Path | None,
        insert: str | Path | None,
        source_volume: float,
        insert_volume: float,
        codec: str = "aac",
    ) -> list[str]:
        src, ins = self._has_audio(source), self._has_audio(insert)
        if strategy == AudioStrategy.MUTE or (not src and not ins):
            return ["-an"]
        if strategy == AudioStrategy.SOURCE and src:
            return [
                "-filter_complex",
                f"[1:a]volume={source_volume},apad[a]",
                "-map",
                "0:v:0",
                "-map",
                "[a]",
                "-c:a",
                codec,
                "-shortest",
            ]
        if strategy == AudioStrategy.INSERT and ins:
            input_index = 2 if src else 1
            return [
                "-filter_complex",
                f"[{input_index}:a]volume={insert_volume},apad[a]",
                "-map",
                "0:v:0",
                "-map",
                "[a]",
                "-c:a",
                codec,
                "-shortest",
            ]
        if strategy == AudioStrategy.MIX and src and ins:
            second = 2
            graph = (
                f"[1:a]volume={source_volume}[a0];[{second}:a]volume={insert_volume}[a1];"
                "[a0][a1]amix=inputs=2:duration=longest:dropout_transition=0,apad[a]"
            )
            return [
                "-filter_complex",
                graph,
                "-map",
                "0:v:0",
                "-map",
                "[a]",
                "-c:a",
                codec,
                "-shortest",
            ]
        # Missing requested stream: degrade to the available track.
        if not (src or ins):
            return ["-an"]
        idx = 1
        volume = source_volume if src else insert_volume
        return [
            "-filter_complex",
            f"[{idx}:a]volume={volume},apad[a]",
            "-map",
            "0:v:0",
            "-map",
            "[a]",
            "-c:a",
            codec,
            "-shortest",
        ]

    def export(
        self,
        frames: Iterable[np.ndarray] | Callable[[], Iterable[np.ndarray]],
        output_path: str | Path,
        *,
        fps: float,
        format: ExportFormat,
        source_audio: str | Path | None = None,
        insert_audio: str | Path | None = None,
        audio_strategy: AudioStrategy = AudioStrategy.MUTE,
        source_volume: float = 1.0,
        insert_volume: float = 1.0,
        crf: int = 19,
        progress: Callable[[int], None] | None = None,
        cancel: object | None = None,
        prefer_hardware: bool = True,
    ) -> ExportResult:
        if fps <= 0:
            raise ValueError("fps must be positive")
        iterator = iter(frames() if callable(frames) else frames)
        try:
            first = np.asarray(next(iterator))
        except StopIteration as exc:
            raise ValueError("frames is empty") from exc
        self._validate_frame(first, format)
        output = Path(output_path).expanduser().resolve()
        if format == ExportFormat.PNG:
            return self._export_png(first, iterator, output, progress, cancel)
        codec = {
            ExportFormat.MP4: "libx264",
            ExportFormat.MOV: "prores_ks",
            ExportFormat.WEBM: "libvpx-vp9",
        }[format]
        audio_codec = "libopus" if format == ExportFormat.WEBM else "aac"
        has_audio = audio_strategy != AudioStrategy.MUTE and (
            self._has_audio(source_audio) or self._has_audio(insert_audio)
        )
        self._select_ffmpeg(codec, audio_codec if has_audio else None, prefer_hardware)
        output.parent.mkdir(parents=True, exist_ok=True)
        handle = tempfile.NamedTemporaryFile(
            prefix=f".{output.stem}-", suffix=output.suffix, dir=output.parent, delete=False
        )
        staged = Path(handle.name)
        handle.close()
        staged.unlink(missing_ok=True)
        h, w = first.shape[:2]
        rgba = first.shape[2] == 4
        input_pix = "rgba" if rgba else "rgb24"
        command = [
            self.ffmpeg_path,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            input_pix,
            "-s:v",
            f"{w}x{h}",
            "-r",
            self._fps_arg(fps),
            "-i",
            "pipe:0",
        ]
        if has_audio and self._has_audio(source_audio):
            command += ["-i", str(Path(source_audio))]
        if has_audio and self._has_audio(insert_audio):
            command += ["-i", str(Path(insert_audio))]
        if format == ExportFormat.MP4:
            video_codec = "h264_nvenc" if prefer_hardware and self.supports_nvenc() else "libx264"
            quality = (
                ["-cq:v", str(crf), "-b:v", "0"]
                if video_codec == "h264_nvenc"
                else ["-crf", str(crf)]
            )
            command += [
                "-c:v",
                video_codec,
                *quality,
                "-pix_fmt",
                "yuv420p",
                "-vf",
                "pad=ceil(iw/2)*2:ceil(ih/2)*2,scale=out_color_matrix=bt709",
                "-colorspace",
                "bt709",
                "-color_primaries",
                "bt709",
                "-color_trc",
                "bt709",
            ]
        elif format == ExportFormat.MOV:
            command += [
                "-c:v",
                "prores_ks",
                "-profile:v",
                "4444",
                "-pix_fmt",
                "yuva444p10le",
                "-vendor",
                "apl0",
            ]
        elif format == ExportFormat.WEBM:
            command += [
                "-c:v",
                "libvpx-vp9",
                "-pix_fmt",
                "yuva420p",
                "-b:v",
                "0",
                "-crf",
                "20",
                "-row-mt",
                "1",
            ]
        else:
            raise ValueError(f"unsupported export format: {format}")
        command += (
            self._audio_args(
                audio_strategy,
                source_audio,
                insert_audio,
                source_volume,
                insert_volume,
                audio_codec,
            )
            if has_audio
            else ["-an"]
        )
        command.append(str(staged))
        proc = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            creationflags=self._creationflags(),
        )
        count = 0
        try:
            for frame in self._chain(first, iterator):
                if _cancelled(cancel):
                    raise ExportCancelled("export cancelled")
                self._validate_matching(frame, first, format)
                assert proc.stdin is not None
                proc.stdin.write(np.ascontiguousarray(frame).tobytes())
                count += 1
                if progress:
                    progress(count)
            assert proc.stdin is not None
            proc.stdin.close()
            stderr = proc.stderr.read().decode(errors="replace") if proc.stderr else ""
            code = proc.wait()
            if code:
                raise RuntimeError(f"ffmpeg export failed ({code}): {stderr.strip()}")
            if _cancelled(cancel):
                raise ExportCancelled("export cancelled")
        except BaseException:
            if proc.stdin:
                try:
                    proc.stdin.close()
                except OSError:
                    pass
            proc.kill()
            proc.wait()
            staged.unlink(missing_ok=True)
            raise
        try:
            os.replace(staged, output)
        except BaseException:
            staged.unlink(missing_ok=True)
            raise
        return ExportResult(output, count)

    @staticmethod
    def _fps_arg(fps: float) -> str:
        rate = fps if isinstance(fps, Fraction) else Fraction(fps).limit_denominator(1_000_000)
        return f"{rate.numerator}/{rate.denominator}"

    @staticmethod
    def _chain(first: np.ndarray, rest: Iterator[np.ndarray]) -> Iterator[np.ndarray]:
        yield first
        yield from rest

    @staticmethod
    def _validate_frame(frame: np.ndarray, format: ExportFormat) -> None:
        if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] not in (3, 4):
            raise ValueError("frames must be HxWx3 RGB or HxWx4 RGBA uint8")
        if (
            format in (ExportFormat.MOV, ExportFormat.WEBM, ExportFormat.PNG)
            and frame.shape[2] != 4
        ):
            raise ValueError(f"{format.value} export requires RGBA frames")

    def _validate_matching(
        self, frame: np.ndarray, first: np.ndarray, format: ExportFormat
    ) -> None:
        self._validate_frame(np.asarray(frame), format)
        if frame.shape != first.shape:
            raise ValueError("all frames must have identical dimensions and channel count")

    def _export_png(
        self,
        first: np.ndarray,
        iterator: Iterator[np.ndarray],
        output: Path,
        progress: Callable[[int], None] | None,
        cancel: object | None,
    ) -> ExportResult:
        output.parent.mkdir(parents=True, exist_ok=True)
        existed_empty = output.is_dir() and not any(output.iterdir())
        if output.exists() and not existed_empty:
            raise FileExistsError(f"PNG output directory must be absent or empty: {output}")
        staged = Path(tempfile.mkdtemp(prefix=f".{output.name}-", dir=output.parent))
        count = 0
        try:
            for frame in self._chain(first, iterator):
                if _cancelled(cancel):
                    raise ExportCancelled("export cancelled")
                self._validate_matching(frame, first, ExportFormat.PNG)
                target = staged / f"frame_{count:06d}.png"
                bgra = cv2.cvtColor(frame, cv2.COLOR_RGBA2BGRA)
                ok, encoded = cv2.imencode(".png", bgra)
                if not ok:
                    raise OSError(f"failed to encode {target}")
                encoded.tofile(target)  # numpy's Unicode-safe writer returns None on success
                count += 1
                if progress:
                    progress(count)
        except BaseException:
            shutil.rmtree(staged, ignore_errors=True)
            raise
        if existed_empty:
            output.rmdir()
        os.replace(staged, output)
        return ExportResult(output, count)
