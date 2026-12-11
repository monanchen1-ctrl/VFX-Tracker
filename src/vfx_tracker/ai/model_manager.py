from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
import gc
import hashlib
from pathlib import Path
import threading
from urllib.request import Request, urlopen

from ..config import CHECKPOINTS, SamVariant


@dataclass(frozen=True)
class ModelFile:
    name: str
    url: str
    size: int
    sha256: str


HF = "https://huggingface.co/"
MAT = HF + "PeiqingYang/MatAnyone2/resolve/main/"
SAM_SMALL = ModelFile(
    "sam2.1_hiera_small.pt",
    "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt",
    184416285,
    "6d1aa6f30de5c92224f8172114de081d104bbd23dd9dc5c58996f0cad5dc4d38",
)
SAM_LARGE = ModelFile(
    "sam2.1_hiera_large.pt",
    "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt",
    898083611,
    "2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318",
)
SAM_CONFIGS = {
    SAM_SMALL: "configs/sam2.1/sam2.1_hiera_s.yaml",
    SAM_LARGE: "configs/sam2.1/sam2.1_hiera_l.yaml",
}
CO = ModelFile(
    "scaled_offline.pth",
    HF + "facebook/cotracker3/resolve/main/scaled_offline.pth",
    101890938,
    "2670d4562ed69326dda775a26e54883925cd11b6fc9b24cb7aa9f8078bce7834",
)
MAT_CONFIG = ModelFile(
    "matanyone2/config.json",
    MAT + "config.json",
    2814,
    "48dfbea235039093873586f352f0d05fbfdcbfeda094f2d8b257bc6408e68063",
)
MAT_MODEL = ModelFile(
    "matanyone2/model.safetensors",
    MAT + "model.safetensors",
    141199924,
    "70d3bf1d85d0aaf2020f9ef3577239f4f83b77c2ba47fca1eebaaf872f9ad40f",
)
HAND = ModelFile(
    "hand_landmarker.task",
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
    7819105,
    "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1",
)
DOWNLOAD_LOCK = threading.Lock()


class Cancelled(Exception):
    """Background operation cancelled by the user."""


def check_cancel(cancel) -> None:
    if cancel is not None and cancel.is_set():
        raise Cancelled("操作已取消")


class ModelManager:
    def __init__(self, root: Path = CHECKPOINTS):
        self.root = root
        self.verified = {}

    def missing(self, files) -> list[ModelFile]:
        return [file for file in files if not self._right_size(file)]

    def select_sam(self, variant: SamVariant) -> ModelFile:
        if variant == SamVariant.LARGE or (
            variant == SamVariant.AUTO and self._right_size(SAM_LARGE)
        ):
            return SAM_LARGE
        return SAM_SMALL

    def _right_size(self, file):
        path = self.root / file.name
        return path.is_file() and path.stat().st_size == file.size

    def _verified(self, file):
        if not self._right_size(file):
            return False
        path = self.root / file.name
        stamp = path.stat().st_mtime_ns
        if self.verified.get(file) != stamp:
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != file.sha256:
                    return False
            self.verified[file] = stamp
        return True

    def ensure(self, file: ModelFile, progress, cancel) -> Path:
        target = self.root / file.name
        with DOWNLOAD_LOCK:
            check_cancel(cancel)
            if self._verified(file):
                return target
            target.parent.mkdir(parents=True, exist_ok=True)
            part = target.with_suffix(target.suffix + ".part")
            try:
                self._download(file, part, progress, cancel)
                with part.open("rb") as stream:
                    good = (
                        part.stat().st_size == file.size
                        and hashlib.file_digest(stream, "sha256").hexdigest() == file.sha256
                    )
                if not good:
                    part.unlink(missing_ok=True)
                    raise ValueError("文件大小或 SHA-256 校验失败，请重试")
                check_cancel(cancel)
                part.replace(target)
                self.verified[file] = target.stat().st_mtime_ns
            except (OSError, ValueError) as error:
                raise RuntimeError(
                    f"无法下载 {file.name}。可从 {file.url} 手动下载到 {target}。{error}"
                ) from error
        return target

    @staticmethod
    def _download(file, part, progress, cancel):
        done = part.stat().st_size if part.exists() else 0
        if done == file.size:
            return
        if done > file.size:
            done = 0
        headers = {"Range": f"bytes={done}-"} if done else {}
        with urlopen(Request(file.url, headers=headers), timeout=20) as response:
            if response.status != 206 or not response.headers.get("Content-Range", "").startswith(
                f"bytes {done}-"
            ):
                done = 0
            with part.open("ab" if done else "wb") as stream:
                while True:
                    check_cancel(cancel)
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    stream.write(chunk)
                    done += len(chunk)
                    progress(f"下载 {file.name}", done, file.size)


class PipelineOrchestrator:
    def __init__(self, models=None):
        self.models = models or ModelManager()
        self.lock = threading.RLock()
        self.preview = None

    @staticmethod
    def device():
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"

    @staticmethod
    def release():
        import torch

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @contextmanager
    def stage(self, *, release_preview=True, mixed=True):
        import torch

        with self.lock:
            if release_preview:
                self.preview = None
                self.release()
            device = self.device()
            precision = nullcontext()
            if device == "cuda" and mixed:
                dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
                precision = torch.autocast(device, dtype=dtype)
            try:
                with torch.inference_mode(), precision:
                    yield device
            finally:
                if release_preview:
                    self.release()
