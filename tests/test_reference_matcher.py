from fractions import Fraction
from pathlib import Path
from threading import Event

import cv2
import numpy as np
import pytest

from vfx_tracker.ai.model_manager import Cancelled
from vfx_tracker.ai.reference_matcher import match_reference_image
from vfx_tracker.compositor.engine import compose
from vfx_tracker.config import BackgroundMode, CompositionSettings, ReferenceColor, RegionAction
from vfx_tracker.media import VideoMetadata, VideoReader


ROOT = Path(__file__).resolve().parents[1]


def _iou(a, b):
    a, b = a > 0, b > 0
    return np.count_nonzero(a & b) / np.count_nonzero(a | b)


def test_real_green_reference_matches_frame_zero_and_region():
    video_path = ROOT / "samples" / "case1_prop_screen.mp4"
    ref_path = ROOT / "samples" / "case1_screen_ref.jpg"
    if not video_path.is_file() or not ref_path.is_file():
        pytest.skip("Optional local sample media not bundled in the open-source repository.")
    with VideoReader(video_path, cache_size=100) as reader:
        result = match_reference_image(reader, ref_path, mark_color=ReferenceColor.GREEN)
        assert result.frame_index == 0
        source = cv2.imdecode(np.fromfile(ref_path, np.uint8), cv2.IMREAD_COLOR)
        source = cv2.resize(source, (reader.metadata.width, reader.metadata.height))
    expected = (
        (source[:, :, 1] > 180)
        & (source[:, :, 1] > source[:, :, 0] * 1.5)
        & (source[:, :, 1] > source[:, :, 2] * 1.5)
    )
    assert _iou(result.mask, expected) >= 0.94
    assert result.corners is not None and result.confidence > 0.8


class MemoryReader:
    def __init__(self, frames):
        self.frames = frames
        h, w = frames[0].shape[:2]
        self.metadata = VideoMetadata(
            Path("memory"), w, h, Fraction(25), len(frames), len(frames) / 25, False
        )

    def read_frame(self, index):
        return self.frames[index].copy()


def _sequence():
    rng = np.random.default_rng(7)
    base = rng.integers(20, 220, (180, 320, 3), np.uint8)
    base = cv2.GaussianBlur(base, (0, 0), 2)
    frames = []
    for index in range(40):
        frame = np.roll(base, index * 2, axis=1)
        cv2.putText(frame, str(index), (8, 35), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        frames.append(frame)
    return frames


def _write(path, rgba):
    encoded_image = (
        cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA)
        if rgba.shape[2] == 4
        else cv2.cvtColor(rgba, cv2.COLOR_RGB2BGR)
    )
    ok, encoded = cv2.imencode(path.suffix, encoded_image)
    assert ok
    encoded.tofile(path)


def test_real_tablet_middle_frame_with_white_paint(tmp_path):
    video_path = ROOT / "samples" / "case1_prop_screen.mp4"
    if not video_path.is_file():
        pytest.skip("Optional local sample media not bundled in the open-source repository.")
    with VideoReader(video_path, exact_index=True) as reader:
        image = reader.read_frame(25)
        expected = np.zeros(image.shape[:2], np.uint8)
        expected[645:805, 380:615] = 255
        image[expected > 0] = 255
        path = tmp_path / "白色参考帧.png"
        _write(path, image)
        result = match_reference_image(reader, path, mark_color=ReferenceColor.WHITE)
        assert result.frame_index == 25 and _iou(result.mask, expected) > 0.94


def test_middle_frame_25_painted_and_slightly_cropped(tmp_path):
    frames = _sequence()
    painted = frames[25].copy()
    painted[65:125, 118:218] = (0, 255, 0)
    # Simulate an editor trimming a small border before exporting the reference.
    painted = painted[3:-3, 5:-5]
    path = tmp_path / "painted.png"
    _write(path, painted)
    result = match_reference_image(MemoryReader(frames), path, mark_color=ReferenceColor.GREEN)
    assert result.frame_index == 25
    expected = np.zeros((180, 320), np.uint8)
    expected[65:125, 118:218] = 255
    assert _iou(result.mask, expected) > 0.78


def test_middle_frame_25_alpha_hole_and_binary_current_frame(tmp_path):
    frames = _sequence()
    rgba = np.dstack((frames[25], np.full((180, 320), 255, np.uint8)))
    rgba[60:120, 110:210, 3] = 0
    alpha_path = tmp_path / "hole.png"
    _write(alpha_path, rgba)
    alpha = match_reference_image(MemoryReader(frames), alpha_path, current_frame=2)
    expected = np.zeros((180, 320), np.uint8)
    expected[60:120, 110:210] = 255
    assert alpha.frame_index == 25 and _iou(alpha.mask, expected) == 1

    binary_path = tmp_path / "binary.png"
    binary = np.zeros((90, 160, 3), np.uint8)
    binary[20:60, 30:100] = 255
    _write(binary_path, binary)
    result = match_reference_image(MemoryReader(frames), binary_path, current_frame=17)
    assert result.frame_index == 17 and result.mode_hint == "二值遮罩"
    assert set(np.unique(result.mask)) <= {0, 255}


def test_cancelled_before_work(tmp_path):
    frames = _sequence()
    path = tmp_path / "ref.png"
    _write(path, frames[0])
    cancel = Event()
    cancel.set()
    with pytest.raises(Cancelled):
        match_reference_image(MemoryReader(frames), path, cancel=cancel)


@pytest.mark.parametrize(
    "color,paint,natural",
    [
        (ReferenceColor.GREEN, (0, 255, 0), (0, 230, 0)),
        (ReferenceColor.WHITE, (255, 255, 255), (250, 250, 250)),
    ],
)
def test_explicit_color_preserves_unpainted_holes_and_ignores_natural_color(
    tmp_path, color, paint, natural
):
    frames = _sequence()
    for frame in frames:
        frame[12:30, 240:280] = natural  # unchanged natural same-color content
        frame[83:99, 135:156] = natural  # naturally colored cutout through the object
    reference = frames[25].copy()
    reference[70:125, 105:205] = paint
    # One naturally colored slot, one narrow unpainted slot and an open notch.
    holes = (np.s_[83:99, 135:156], np.s_[109:113, 163:190], np.s_[117:125, 128:133])
    for hole in holes:
        reference[hole] = frames[25][hole]
    path = tmp_path / f"{color.value}.png"
    _write(path, reference)
    result = match_reference_image(MemoryReader(frames), path, mark_color=color)
    expected = np.zeros((180, 320), np.uint8)
    expected[70:125, 105:205] = 255
    for hole in holes:
        expected[hole] = 0
    assert result.frame_index == 25
    assert _iou(result.mask, expected) > 0.94
    assert not np.any(result.mask[12:30, 240:280])
    assert result.mask[90, 120] == 255 and result.mask[40, 40] == 0
    for hole in holes:
        assert not result.mask[hole].any()

    settings = CompositionSettings(
        background=BackgroundMode.TRANSPARENT,
        region_action=RegionAction.KEEP_SELECTION,
    )
    output = compose(frames[25], settings, object_mask=result.mask, transparent=True)
    assert output[90, 120, 3] == 255
    for hole in holes:
        assert not output[hole][:, :, 3].any()


def test_wrong_explicit_color_fails_without_generic_fallback(tmp_path):
    frames = _sequence()
    reference = frames[25].copy()
    reference[70:125, 105:205] = (0, 255, 0)
    path = tmp_path / "green.png"
    _write(path, reference)
    with pytest.raises(ValueError, match="white"):
        match_reference_image(MemoryReader(frames), path, mark_color=ReferenceColor.WHITE)


def test_none_keeps_legacy_arbitrary_paint_fallback(tmp_path):
    frames = _sequence()
    reference = frames[25].copy()
    reference[70:125, 105:205] = (25, 40, 245)  # neither configured UI mark color
    path = tmp_path / "arbitrary.png"
    _write(path, reference)
    result = match_reference_image(MemoryReader(frames), path, mark_color=None)
    expected = np.zeros((180, 320), np.uint8)
    expected[70:125, 105:205] = 255
    assert result.frame_index == 25 and _iou(result.mask, expected) > 0.94
