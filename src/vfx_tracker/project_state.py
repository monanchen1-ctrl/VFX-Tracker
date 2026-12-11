from dataclasses import asdict, dataclass, field, replace
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from .config import (
    AudioStrategy,
    BackgroundMode,
    CompositionSettings,
    ExportFormat,
    ExportSettings,
    FitMode,
    Layer,
    Mode,
    Prompt,
    ReferenceColor,
    RegionAction,
    ROOT,
    SamVariant,
    TimeStrategy,
)

MASK_RAM_LIMIT = 96 * 1024**2
COPY_BLOCK = 4 * 1024**2


def _scratch_file():
    location = ROOT / ".cache"
    location.mkdir(exist_ok=True)
    return TemporaryFile(dir=location, prefix="mask-")


class _CheckedWriter:
    def __init__(self, stream, check):
        self.stream = stream
        self.check = check

    def write(self, data):
        self.check()
        return self.stream.write(data)


def atomic_write(path: Path, writer) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with temporary.open("wb") as stream:
            writer(stream)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


@dataclass
class TrackCache:
    source_id: str = ""
    masks: dict[Layer, np.ndarray] = field(default_factory=dict)
    corners: np.ndarray | None = None
    homographies: np.ndarray | None = None
    points: np.ndarray | None = None
    visible: np.ndarray | None = None
    hand_frames: np.ndarray | None = None
    reference_masks: dict[Layer, dict[int, np.ndarray]] = field(default_factory=dict, repr=False)

    @staticmethod
    def allocate_mask(reader) -> np.ndarray:
        meta = reader.metadata
        size = (meta.frame_count, meta.height, meta.width)
        if int(np.prod(size)) <= MASK_RAM_LIMIT:
            return np.zeros(size, dtype=np.uint8)
        with _scratch_file() as scratch:
            # The mapped view keeps its temporary backing file alive on Windows.
            return np.memmap(scratch, mode="w+", dtype=np.uint8, shape=size)

    def update_hand_frames(self, check=lambda: None) -> None:
        masks = self.masks.get(Layer.HAND)
        self.hand_frames = None
        if masks is not None:
            flags = np.empty(len(masks), dtype=bool)
            for index, frame in enumerate(masks):
                check()
                flags[index] = frame.any()
            self.hand_frames = flags

    def save(self, path: Path, *, check=lambda: None) -> None:
        data = {f"mask_{layer.value}": mask for layer, mask in self.masks.items()}
        data.update(
            {
                f"seed_{layer.value}_{index}": mask
                for layer, frames in self.reference_masks.items()
                for index, mask in frames.items()
            }
        )
        for name in ("corners", "homographies", "points", "visible", "hand_frames"):
            value = getattr(self, name)
            if value is not None:
                data[name] = value
        data["source_id"] = np.asarray(self.source_id)

        def write(stream):
            with ZipFile(stream, "w", compression=ZIP_DEFLATED) as archive:
                for name, array in data.items():
                    with archive.open(f"{name}.npy", "w", force_zip64=True) as member:
                        np.lib.format.write_array(
                            _CheckedWriter(member, check), array, allow_pickle=False
                        )
            check()

        atomic_write(path, write)

    @classmethod
    def load(cls, path: Path, source_id: str, *, check=lambda: None) -> "TrackCache":
        check()
        with np.load(path, allow_pickle=False) as archive, ZipFile(path) as zip_file:
            if str(archive["source_id"]) != source_id:
                raise ValueError("跟踪缓存与当前主视频不匹配")
            data = {
                name: archive[name]
                for name in ("corners", "homographies", "points", "visible", "hand_frames")
                if name in archive
            }
            masks = {}
            reference_masks = {}
            for name in archive.files:
                if name.startswith("seed_"):
                    check()
                    _, layer, index = name.split("_", 2)
                    mask = archive[name]
                    if mask.dtype != np.uint8 or mask.ndim != 2:
                        raise ValueError("参考遮罩格式无效")
                    reference_masks.setdefault(Layer(layer), {})[int(index)] = mask
            for layer in Layer:
                name = f"mask_{layer.value}"
                if name not in archive:
                    continue
                check()
                entry = zip_file.getinfo(f"{name}.npy")
                if entry.file_size <= MASK_RAM_LIMIT + 4096:
                    masks[layer] = archive[name]
                    continue
                with _scratch_file() as scratch, zip_file.open(entry) as source:
                    while block := source.read(COPY_BLOCK):
                        check()
                        scratch.write(block)
                    scratch.seek(0)
                    version = np.lib.format.read_magic(scratch)
                    if version == (1, 0):
                        shape, fortran, dtype = np.lib.format.read_array_header_1_0(scratch)
                    elif version == (2, 0):
                        shape, fortran, dtype = np.lib.format.read_array_header_2_0(scratch)
                    else:
                        raise ValueError("无法读取此遮罩缓存版本")
                    if dtype != np.dtype(np.uint8) or len(shape) != 3:
                        raise ValueError("跟踪缓存遮罩格式不正确")
                    masks[layer] = np.memmap(
                        scratch, dtype, "r", scratch.tell(), shape, "F" if fortran else "C"
                    )
        result = cls(source_id, masks, **data, reference_masks=reference_masks)
        if result.hand_frames is None:
            result.update_hand_frames(check=check)
        return result


@dataclass
class ProjectState:
    source: str = ""
    insert: str = ""
    reference: int = 0
    current: int = 0
    composition: CompositionSettings = field(default_factory=CompositionSettings)
    export: ExportSettings = field(default_factory=ExportSettings)
    time_strategy: TimeStrategy = TimeStrategy.LOOP
    offset_seconds: float = 0.0
    smooth: int = 5
    precise: bool = False
    auto_hand: bool = False
    prompts: dict[Layer, dict[int, Prompt]] = field(
        default_factory=lambda: {layer: {} for layer in Layer}
    )
    overrides: dict[int, list[list[float]]] = field(default_factory=dict)
    initial_corners: list[list[float]] | None = None
    sam_variant: SamVariant = SamVariant.AUTO
    reference_masks: dict[Layer, dict[int, np.ndarray]] = field(default_factory=dict, repr=False)
    reference_color: ReferenceColor = ReferenceColor.GREEN

    def source_id(self) -> str:
        if not self.source:
            return ""
        info = Path(self.source).stat()
        with Path(self.source).open("rb") as stream:
            head = stream.read(65536)
            stream.seek(max(0, info.st_size - 65536))
            tail = stream.read(65536)
        return hashlib.sha256(str(info.st_size).encode() + head + tail).hexdigest()

    def save(self, path: Path, cache: TrackCache | None = None, *, check=lambda: None) -> None:
        data = asdict(replace(self, reference_masks={}))
        data.pop("reference_masks")
        data["version"] = 2
        for key in ("source", "insert"):
            if data[key]:
                try:
                    data[key] = os.path.relpath(data[key], path.parent)
                except ValueError:
                    data[key] = str(Path(data[key]).resolve())
        if any(self.reference_masks.values()) or (
            cache is not None and (cache.masks or cache.corners is not None)
        ):
            # Immutable cache names keep a previously saved project valid if writing JSON fails.
            from uuid import uuid4

            cache_path = path.with_name(f"{path.stem}.{uuid4().hex}.vfxcache.npz")
            bundle = replace(
                cache or TrackCache(),
                source_id=self.source_id(),
                reference_masks=self.reference_masks,
            )
            bundle.save(cache_path, check=check)
            data["cache"] = cache_path.name
        else:
            cache_path = None
        prior = None
        if path.is_file():
            try:
                previous = json.loads(path.read_text(encoding="utf-8")).get("cache", "")
                if (
                    Path(previous).name == previous
                    and previous.startswith(f"{path.stem}.")
                    and previous.endswith(".vfxcache.npz")
                ):
                    prior = path.with_name(previous)
            except (OSError, ValueError, AttributeError):
                prior = None
        try:
            check()
            atomic_write(
                path,
                lambda stream: stream.write(
                    json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8")
                ),
            )
        except Exception:
            if cache_path is not None:
                cache_path.unlink(missing_ok=True)
            raise
        if prior is not None:
            try:
                prior.unlink(missing_ok=True)
            except OSError:
                prior = None

    @classmethod
    def load(cls, path: Path, *, check=lambda: None) -> tuple["ProjectState", TrackCache | None]:
        data = json.loads(path.read_text(encoding="utf-8"))
        version = data.pop("version", None)
        if version not in (1, 2):
            raise ValueError("不支持此工程文件版本")
        cache_name = data.pop("cache", None)
        compose = data.pop("composition")
        export = data.pop("export")
        export.update(format=ExportFormat(export["format"]), audio=AudioStrategy(export["audio"]))
        if version == 1:
            old_mode = compose["mode"]
            transparent = export["format"].transparent
            backdrop = BackgroundMode.TRANSPARENT if transparent else BackgroundMode.GREEN
            fill = compose.pop("cutout_fill", "AUTO")
            outside = {
                "OUTER_CHROMA_OR_ALPHA": backdrop,
                "OUTER_CHROMA": BackgroundMode.GREEN,
                "OUTER_TRANSPARENT": BackgroundMode.TRANSPARENT,
            }
            if old_mode == "MODE_1_OBJECT_CUTOUT":
                compose.update(
                    mode=Mode.CUTOUT,
                    background=outside.get(compose["background"], backdrop),
                    region_action=RegionAction.KEEP_SELECTION,
                )
            elif old_mode == "MODE_2_REGION_CUTOUT":
                hole = fill == "TRANSPARENT" or (fill == "AUTO" and transparent)
                compose.update(
                    mode=Mode.CUTOUT,
                    region_action=RegionAction.TRANSPARENT if hole else RegionAction.GREEN,
                )
            elif old_mode == "MODE_3_PLANAR_INSERT":
                compose["mode"] = Mode.PICTURE_IN_PICTURE
                compose.setdefault("insert_feather", compose["feather"])
            compose["background"] = outside.get(compose["background"], compose["background"])
        compose.update(
            mode=Mode(compose["mode"]),
            background=BackgroundMode(compose["background"]),
            region_action=RegionAction(compose.get("region_action", RegionAction.GREEN)),
            fit=FitMode(compose["fit"]),
            chroma=tuple(compose["chroma"]),
        )
        data["time_strategy"] = TimeStrategy(data["time_strategy"])
        data["sam_variant"] = SamVariant(data.get("sam_variant", SamVariant.AUTO))
        data["reference_color"] = ReferenceColor(data.get("reference_color", ReferenceColor.GREEN))
        data["overrides"] = {int(index): quad for index, quad in data["overrides"].items()}
        prompts = data.pop("prompts")
        for key in ("source", "insert"):
            if data[key]:
                data[key] = str((path.parent / data[key]).resolve())
        project = cls(
            **data, composition=CompositionSettings(**compose), export=ExportSettings(**export)
        )
        for layer, items in prompts.items():
            project.prompts[Layer(layer)] = {
                int(index): Prompt(**prompt) for index, prompt in items.items()
            }
        cache = None
        if (
            cache_name
            and Path(cache_name).name == cache_name
            and (path.parent / cache_name).is_file()
        ):
            cache = TrackCache.load(path.parent / cache_name, project.source_id(), check=check)
            project.reference_masks = {
                layer: dict(frames) for layer, frames in cache.reference_masks.items()
            }
        return project, cache
