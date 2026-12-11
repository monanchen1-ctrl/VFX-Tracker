"""Mask processing and halo-safe perspective warping helpers."""

from __future__ import annotations

import cv2
import numpy as np


def as_rgba(image: np.ndarray) -> np.ndarray:
    """Return an image as float32 straight RGBA in the range 0..1."""
    array = np.asarray(image)
    if array.ndim != 3 or array.shape[2] not in (3, 4):
        raise ValueError("image must have shape (height, width, 3 or 4)")
    result = array.astype(np.float32)
    if np.issubdtype(array.dtype, np.integer):
        result /= float(np.iinfo(array.dtype).max)
    elif result.size and (result.min() < 0.0 or result.max() > 1.0):
        raise ValueError("floating point images must be in the range 0..1")
    if result.shape[2] == 3:
        result = np.dstack((result, np.ones(result.shape[:2], np.float32)))
    return np.clip(result, 0.0, 1.0)


def normalize_mask(
    mask: np.ndarray | None, shape: tuple[int, int], *, default: float = 0.0
) -> np.ndarray:
    """Normalize a scalar mask to float32 0..1 and validate its frame size."""
    if mask is None:
        return np.full(shape, default, np.float32)
    array = np.asarray(mask)
    if array.ndim == 3 and array.shape[2] == 1:
        array = array[..., 0]
    if array.shape != shape:
        raise ValueError(f"mask shape {array.shape} does not match frame shape {shape}")
    result = array.astype(np.float32)
    if np.issubdtype(array.dtype, np.integer):
        result /= float(np.iinfo(array.dtype).max)
    elif result.size and (result.min() < 0.0 or result.max() > 1.0):
        raise ValueError("floating point masks must be in the range 0..1")
    return np.clip(result, 0.0, 1.0)


def refine_mask(mask: np.ndarray, choke: int = 0, feather: float = 0.0) -> np.ndarray:
    """Apply choke then feather. Positive choke shrinks; negative expands."""
    result = np.asarray(mask, dtype=np.float32)
    amount = abs(int(choke))
    if amount:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (amount * 2 + 1,) * 2)
        operation = cv2.MORPH_ERODE if choke > 0 else cv2.MORPH_DILATE
        result = cv2.morphologyEx(result, operation, kernel)
    if feather > 0:
        result = cv2.GaussianBlur(result, (0, 0), sigmaX=float(feather), sigmaY=float(feather))
    return np.clip(result, 0.0, 1.0)


def _fit_canvas(rgba: np.ndarray, width: int, height: int, fit: object) -> np.ndarray:
    name = getattr(fit, "name", str(fit)).upper()
    if name == "STRETCH":
        return cv2.resize(rgba, (width, height), interpolation=cv2.INTER_LINEAR)
    ih, iw = rgba.shape[:2]
    scale = max(width / iw, height / ih) if name == "COVER" else min(width / iw, height / ih)
    nw, nh = max(1, round(iw * scale)), max(1, round(ih * scale))
    resized = cv2.resize(rgba, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.zeros((height, width, 4), np.float32)
    if name == "CONTAIN":
        # Contain letterboxing is an opaque black screen, per the product spec.
        canvas[..., 3] = 1.0
    x0, y0 = (width - nw) // 2, (height - nh) // 2
    sx0, sy0 = max(0, -x0), max(0, -y0)
    dx0, dy0 = max(0, x0), max(0, y0)
    copy_w, copy_h = min(nw - sx0, width - dx0), min(nh - sy0, height - dy0)
    canvas[dy0 : dy0 + copy_h, dx0 : dx0 + copy_w] = resized[sy0 : sy0 + copy_h, sx0 : sx0 + copy_w]
    return canvas


def rounded_mask(width: int, height: int, radius: float, supersample: int = 4) -> np.ndarray:
    """Generate an antialiased rounded-rectangle mask."""
    scale = max(1, int(supersample))
    w, h = width * scale, height * scale
    r = int(np.clip(radius * scale, 0, min(w, h) / 2))
    mask = np.zeros((h, w), np.uint8)
    cv2.rectangle(mask, (r, 0), (w - r, h), 255, -1)
    cv2.rectangle(mask, (0, r), (w, h - r), 255, -1)
    for cx, cy in ((r, r), (w - r, r), (w - r, h - r), (r, h - r)):
        cv2.circle(mask, (cx, cy), r, 255, -1, lineType=cv2.LINE_AA)
    return (
        cv2.resize(mask, (width, height), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    )


def warp_insert(
    insert: np.ndarray,
    corners: np.ndarray,
    output_shape: tuple[int, int],
    fit: object,
    radius: float = 0.0,
    *,
    extend_edges: bool = False,
) -> np.ndarray:
    """Fit and perspective-warp RGBA using premultiplied interpolation.

    Premultiplication happens before both resize and warp, then the result is
    converted back to straight alpha. This prevents transparent RGB from
    bleeding into antialiased edges.
    """
    rgba = as_rgba(insert)
    height, width = output_shape
    points = np.asarray(corners, np.float32)
    if points.shape != (4, 2) or not np.isfinite(points).all():
        raise ValueError("corners must be finite [TL, TR, BR, BL] coordinates")
    capacity = max(2, 2 * max(width, height))
    edge_w = int(
        np.clip(
            round(
                max(np.linalg.norm(points[1] - points[0]), np.linalg.norm(points[2] - points[3]))
            ),
            2,
            capacity,
        )
    )
    edge_h = int(
        np.clip(
            round(
                max(np.linalg.norm(points[3] - points[0]), np.linalg.norm(points[2] - points[1]))
            ),
            2,
            capacity,
        )
    )
    premul = rgba.copy()
    premul[..., :3] *= premul[..., 3:4]
    fitted = _fit_canvas(premul, edge_w, edge_h, fit)
    if radius > 0:
        fitted *= rounded_mask(edge_w, edge_h, radius)[..., None]
    src = np.array([[0, 0], [edge_w - 1, 0], [edge_w - 1, edge_h - 1], [0, edge_h - 1]], np.float32)
    matrix = cv2.getPerspectiveTransform(src, points)
    warped = cv2.warpPerspective(
        fitted,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE if extend_edges else cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )
    alpha = np.clip(warped[..., 3], 0.0, 1.0)
    rgb = np.divide(
        warped[..., :3],
        alpha[..., None],
        out=np.zeros_like(warped[..., :3]),
        where=alpha[..., None] > 1e-6,
    )
    return np.dstack((np.clip(rgb, 0.0, 1.0), alpha))
