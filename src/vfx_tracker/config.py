from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
import sys

APP_NAME = "wtm视频工作站v1"
ROOT = (
    Path(sys.executable).resolve().parent
    if getattr(sys, "frozen", False)
    else Path(__file__).resolve().parents[2]
)
BUNDLE_DIR = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
CHECKPOINTS = ROOT / "checkpoints"


class Mode(StrEnum):
    CUTOUT = "cutout"
    PICTURE_IN_PICTURE = "picture_in_picture"


class BackgroundMode(StrEnum):
    KEEP_BG = "KEEP_BG"
    GREEN = "green"
    TRANSPARENT = "transparent"

    @property
    def uses_outer_mask(self) -> bool:
        return self != self.KEEP_BG


class RegionAction(StrEnum):
    GREEN = "green"
    TRANSPARENT = "transparent"
    KEEP_SELECTION = "keep_selection"


class ReferenceColor(StrEnum):
    GREEN = "green"
    WHITE = "white"


class FitMode(StrEnum):
    COVER = "COVER"
    STRETCH = "STRETCH"
    CONTAIN = "CONTAIN"


class ExportFormat(StrEnum):
    MP4 = "mp4"
    MOV = "mov"
    WEBM = "webm"
    PNG = "png"

    @property
    def transparent(self) -> bool:
        return self != self.MP4


class AudioStrategy(StrEnum):
    SOURCE = "source"
    INSERT = "insert"
    MIX = "mix"
    MUTE = "mute"


class TimeStrategy(StrEnum):
    LOOP = "loop"
    FREEZE = "freeze"
    OFFSET = "offset"


class Layer(StrEnum):
    OBJECT = "object"
    SCREEN = "screen"
    HAND = "hand"


class SamVariant(StrEnum):
    AUTO = "auto"
    LARGE = "large"
    SMALL = "small"


@dataclass
class Prompt:
    box: tuple[float, float, float, float] | None = None
    points: list[tuple[float, float, int]] = field(default_factory=list)

    @property
    def seeded(self) -> bool:
        return self.box is not None or any(label for _, _, label in self.points)


@dataclass
class CompositionSettings:
    mode: Mode = Mode.CUTOUT
    background: BackgroundMode = BackgroundMode.KEEP_BG
    fit: FitMode = FitMode.COVER
    strict_screen: bool = True
    opacity: float = 1.0
    feather: float = 0.0
    choke: int = 0
    radius: float = 0.0
    chroma: tuple[int, int, int] = (0, 255, 0)
    keep_hand: bool = True
    insert_feather: float = 1.5
    region_action: RegionAction = RegionAction.GREEN

    @property
    def requests_transparency(self) -> bool:
        return self.background == BackgroundMode.TRANSPARENT or (
            self.mode == Mode.CUTOUT and self.region_action == RegionAction.TRANSPARENT
        )


@dataclass
class ExportSettings:
    format: ExportFormat = ExportFormat.MP4
    audio: AudioStrategy = AudioStrategy.SOURCE
    source_volume: float = 1.0
    insert_volume: float = 1.0
    crf: int = 19
