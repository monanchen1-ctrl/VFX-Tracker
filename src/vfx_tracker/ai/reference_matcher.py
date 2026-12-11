from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from ..config import ReferenceColor
from .model_manager import Cancelled
from .planar_tracker import fit_corners


@dataclass
class ReferenceMatchResult:
    frame_index: int
    mask: np.ndarray
    box: tuple[float, float, float, float]
    points: list[tuple[float, float, int]]
    corners: np.ndarray | None
    mode_hint: str
    confidence: float
    is_region_hole: bool = True


def _cancel(cancel) -> None:
    if cancel is not None and (
        (callable(cancel) and cancel()) or (hasattr(cancel, "is_set") and cancel.is_set())
    ):
        raise Cancelled("操作已取消")


def _report(progress, stage, done, total):
    if progress is not None:
        progress(stage, done, total)


def _read_image(path: str | Path) -> np.ndarray:
    target = Path(path).expanduser().resolve()
    if not target.is_file():
        raise FileNotFoundError(target)
    image = cv2.imdecode(np.fromfile(target, np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"无法读取参考图：{target}")
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGRA2RGBA if image.shape[2] == 4 else cv2.COLOR_BGR2RGB)


def _is_binary(image):
    gray = image if image.ndim == 2 else None
    if image.ndim == 3:
        rgb = image[:, :, :3]
        if np.mean(np.max(rgb, axis=2) - np.min(rgb, axis=2) <= 2) < 0.95:
            return False
        gray = np.mean(rgb, axis=2)
    return float(np.mean((gray < 15) | (gray > 240))) >= 0.95


def _trimmed_mad(reference, frame, valid=None):
    difference = np.mean(np.abs(reference.astype(np.float32) - frame.astype(np.float32)), axis=2)
    values = difference.ravel() if valid is None else difference[valid]
    if not len(values):
        return float("inf")
    keep = max(1, int(len(values) * 0.65))
    return float(np.partition(values, keep - 1)[:keep].mean())


def _search_frame(reader, reference, progress, cancel, valid=None):
    count = reader.metadata.frame_count
    stride = max(1, count // 100)
    ref_small = cv2.resize(reference[:, :, :3], (320, 180), interpolation=cv2.INTER_AREA)
    valid_small = (
        None
        if valid is None
        else cv2.resize(valid.astype(np.uint8), (320, 180), interpolation=cv2.INTER_NEAREST) > 0
    )
    coarse_indices = list(range(0, count, stride))
    if coarse_indices[-1] != count - 1:
        coarse_indices.append(count - 1)
    scores = []
    for done, index in enumerate(coarse_indices, 1):
        _cancel(cancel)
        frame = cv2.resize(
            reader.read_frame(index)[:, :, :3], (320, 180), interpolation=cv2.INTER_AREA
        )
        scores.append((_trimmed_mad(ref_small, frame, valid_small), index))
        _report(progress, "粗搜参考帧", done, len(coarse_indices))
    candidates = sorted(scores)[:5]
    fine = sorted(
        {
            i
            for _, center in candidates
            for i in range(max(0, center - stride), min(count, center + stride + 1))
        }
    )
    fine_scores = []
    for done, index in enumerate(fine, 1):
        _cancel(cancel)
        frame = cv2.resize(
            reader.read_frame(index)[:, :, :3], (320, 180), interpolation=cv2.INTER_AREA
        )
        # A lightly cropped editor export can be one frame off under raw MAD.
        # Geometrically align only the small Top-5 neighbourhood, keeping coarse
        # search cheap while making the final choice crop/scale tolerant.
        compared, compared_valid = ref_small, valid_small
        aligned, matrix, _ = _align(ref_small, frame)
        if matrix is not None:
            compared = aligned
            if valid_small is not None:
                compared_valid = (
                    cv2.warpPerspective(
                        valid_small.astype(np.uint8), matrix, (320, 180), flags=cv2.INTER_NEAREST
                    )
                    > 0
                )
        fine_scores.append((_trimmed_mad(compared, frame, compared_valid), index))
        _report(progress, "精搜参考帧", done, len(fine))
    best_score, best_index = min(fine_scores)
    # Score is deliberately relative: compression-heavy references remain usable.
    confidence = float(np.clip(1.0 - best_score / 48.0, 0.0, 1.0))
    return best_index, confidence


def _align(reference, frame):
    h, w = frame.shape[:2]
    resized = cv2.resize(reference[:, :, :3], (w, h), interpolation=cv2.INTER_LINEAR)
    gray_ref = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)
    gray_frame = cv2.cvtColor(frame[:, :, :3], cv2.COLOR_RGB2GRAY)
    try:
        detector = cv2.SIFT_create(2500)
        norm, ratio = cv2.NORM_L2, 0.75
    except AttributeError:
        detector = cv2.ORB_create(3000)
        norm, ratio = cv2.NORM_HAMMING, 0.78
    kp_ref, desc_ref = detector.detectAndCompute(gray_ref, None)
    kp_frame, desc_frame = detector.detectAndCompute(gray_frame, None)
    if desc_ref is None or desc_frame is None:
        return resized, None, 0
    pairs = cv2.BFMatcher(norm).knnMatch(desc_ref, desc_frame, k=2)
    good = [a for a, b in pairs if a.distance < ratio * b.distance]
    if len(good) < 12:
        return resized, None, len(good)
    source = np.float32([kp_ref[m.queryIdx].pt for m in good])
    target = np.float32([kp_frame[m.trainIdx].pt for m in good])
    matrix, inliers = cv2.findHomography(source, target, cv2.USAC_MAGSAC, 3.0)
    if matrix is None or inliers is None or int(inliers.sum()) < 12:
        return resized, None, 0 if inliers is None else int(inliers.sum())
    linear_det = abs(float(np.linalg.det(matrix[:2, :2])))
    if not np.isfinite(matrix).all() or not 0.2 < linear_det < 5.0 or abs(matrix[2, 2]) < 1e-8:
        return resized, None, int(inliers.sum())
    aligned = cv2.warpPerspective(
        resized, matrix, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
    return aligned, matrix, int(inliers.sum())


def _clean_mask(mask, *, restrict_to_input=False):
    cleaned = cv2.morphologyEx(
        mask.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    )
    cleaned = cv2.morphologyEx(
        cleaned, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    )
    count, labels, stats, _ = cv2.connectedComponentsWithStats(cleaned, 8)
    if count <= 1:
        return np.zeros_like(cleaned)
    areas = stats[1:, cv2.CC_STAT_AREA]
    maximum = int(areas.max())
    minimum = max(maximum * 0.25, mask.size * 0.0005)
    kept = np.isin(labels, np.flatnonzero(areas >= minimum) + 1).astype(np.uint8)
    if restrict_to_input:
        # Explicit paint defines the boundary, including unpainted slots and gaps.
        return (kept & mask) * 255
    # Fill holes independently for each retained component.
    flood = kept.copy()
    padded = cv2.copyMakeBorder(flood, 1, 1, 1, 1, cv2.BORDER_CONSTANT)
    cv2.floodFill(padded, None, (0, 0), 1)
    holes = padded[1:-1, 1:-1] == 0
    return ((kept > 0) | holes).astype(np.uint8) * 255


def _marked_color_mask(rgb, color: ReferenceColor):
    red, green, blue = np.moveaxis(rgb[:, :, :3].astype(np.float32), -1, 0)
    if color == ReferenceColor.GREEN:
        # JPEG edges can be yellow-shifted; saturation and green dominance are
        # intentionally a little wider than the UI's nominal #00ff00.
        return (
            (green > 170)
            & (green > red * 1.25)
            & (green > blue * 1.25)
            & ((green - np.minimum(red, blue)) > 45)
        )
    if color == ReferenceColor.WHITE:
        spread = np.max(rgb[:, :, :3], axis=2) - np.min(rgb[:, :, :3], axis=2)
        return (red > 225) & (green > 225) & (blue > 225) & (spread < 25)
    raise ValueError(f"不支持的参考图标记色：{color}")


def _describe(mask, frame_index, mode_hint, confidence, *, is_region_hole=True):
    binary = (mask > 127).astype(np.uint8)
    x, y, w, h = cv2.boundingRect(binary)
    if not w or not h:
        raise ValueError("未能从参考图提取有效遮罩")
    distance = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    points = []
    work = distance.copy()
    for _ in range(3):
        _, peak, _, location = cv2.minMaxLoc(work)
        if peak < 2:
            break
        points.append((float(location[0]), float(location[1]), 1))
        cv2.circle(work, location, max(4, int(peak * 0.8)), 0, -1)
    try:
        corners = fit_corners(mask)
    except ValueError:
        corners = None
    return ReferenceMatchResult(
        frame_index,
        mask.astype(np.uint8),
        (float(x), float(y), float(x + w), float(y + h)),
        points,
        corners,
        mode_hint,
        confidence,
        is_region_hole,
    )


def _outer_chroma_mask(rgb: np.ndarray) -> np.ndarray | None:
    """Detect when a reference frame has its *outer background* replaced by solid chroma green."""
    r, g, b = (
        rgb[:, :, 0].astype(np.float32),
        rgb[:, :, 1].astype(np.float32),
        rgb[:, :, 2].astype(np.float32),
    )
    green = (g > 180) & (g > r * 1.45) & (g > b * 1.45)
    border = np.concatenate((green[0], green[-1], green[:, 0], green[:, -1]))
    if float(border.mean()) >= 0.65 and 0.35 <= float(green.mean()) < 0.995:
        return green
    return None


def match_reference_image(
    reader,
    image_path: str | Path,
    current_frame: int = 0,
    progress: Callable | None = None,
    cancel=None,
    *,
    mark_color: ReferenceColor | None = None,
) -> ReferenceMatchResult:
    image = _read_image(image_path)
    height, width = reader.metadata.height, reader.metadata.width
    current_frame = int(np.clip(current_frame, 0, max(0, reader.metadata.frame_count - 1)))
    _cancel(cancel)
    if _is_binary(image):
        gray = image if image.ndim == 2 else cv2.cvtColor(image[:, :, :3], cv2.COLOR_RGB2GRAY)
        mask = cv2.resize(gray, (width, height), interpolation=cv2.INTER_NEAREST)
        _report(progress, "解析二值遮罩", 1, 1)
        return _describe(
            (mask > 127).astype(np.uint8) * 255, current_frame, "二值遮罩", 1.0, is_region_hole=True
        )

    if image.ndim == 3 and image.shape[2] == 4 and np.any(image[:, :, 3] < 250):
        alpha = image[:, :, 3]
        opaque = alpha > 127
        edge = np.concatenate((opaque[0], opaque[-1], opaque[:, 0], opaque[:, -1]))
        hole = float(edge.mean()) > 0.5
        target = ~opaque if hole else opaque
        texture = image[:, :, :3][opaque]
        textured = len(texture) > 64 and float(np.mean(np.std(texture.astype(float), axis=0))) > 10
        if textured:
            frame_index, confidence = _search_frame(
                reader, image[:, :, :3], progress, cancel, opaque
            )
        else:
            frame_index, confidence = current_frame, 0.75
        mask = (
            cv2.resize(target.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST)
            * 255
        )
        _report(progress, "解析 Alpha 遮罩", 1, 1)
        return _describe(mask, frame_index, "Alpha透明遮罩", confidence, is_region_hole=hole)

    rgb = image[:, :, :3] if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    outer_chroma = _outer_chroma_mask(rgb) if mark_color is None else None
    if outer_chroma is not None:
        valid = ~outer_chroma
        frame_index, confidence = _search_frame(reader, rgb, progress, cancel, valid)
        mask = _clean_mask(
            cv2.resize(valid.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST) > 0
        )
        _report(progress, "提取绿幕前景主体", 1, 1)
        return _describe(mask, frame_index, "外部绿幕主体参考图", confidence, is_region_hole=False)

    color_mask = None
    if mark_color is not None:
        color_mask = _marked_color_mask(rgb, mark_color)
        if np.count_nonzero(color_mask) < max(32, color_mask.size * 0.0005):
            raise ValueError(f"参考图中未检测到所选标记色：{mark_color.value}")
        # Matching must ignore user paint, including compressed edge pixels.
        excluded = cv2.dilate(color_mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        frame_index, confidence = _search_frame(reader, rgb, progress, cancel, ~excluded)
    else:
        frame_index, confidence = _search_frame(reader, rgb, progress, cancel)
    frame = reader.read_frame(frame_index)[:, :, :3]
    aligned, matrix, inliers = _align(rgb, frame)
    diff = np.linalg.norm(aligned.astype(np.float32) - frame.astype(np.float32), axis=2)
    noise = float(np.quantile(diff, 0.65))
    threshold = max(32.0, noise * 4.0)
    changed = diff > threshold
    if color_mask is not None:
        resized_color = cv2.resize(
            color_mask.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST
        )
        if matrix is not None:
            resized_color = cv2.warpPerspective(
                resized_color, matrix, (width, height), flags=cv2.INTER_NEAREST
            )
        mask = _clean_mask((resized_color > 0) & changed, restrict_to_input=True)
        if not np.any(mask):
            raise ValueError(f"所选{mark_color.value}标记色未形成与原视频不同的有效区域")
    else:
        mask = _clean_mask(changed)
    _report(progress, "提取涂色区域", 1, 1)
    confidence *= min(1.0, 0.55 + inliers / 80.0)
    return _describe(mask, frame_index, "涂色参考帧匹配", confidence, is_region_hole=True)
