"""Straight-alpha compositor for Cutout and Picture-in-Picture modes."""

from __future__ import annotations
import numpy as np
from vfx_tracker.config import BackgroundMode, Mode, RegionAction
from .warp_utils import as_rgba, normalize_mask, refine_mask, warp_insert


def _over(fg_rgb, fg_a, bg_rgb, bg_a):
    out_a = fg_a + bg_a * (1.0 - fg_a)
    premul = fg_rgb * fg_a[..., None] + bg_rgb * bg_a[..., None] * (1.0 - fg_a[..., None])
    out_rgb = np.divide(
        premul, out_a[..., None], out=np.zeros_like(premul), where=out_a[..., None] > 1e-7
    )
    return out_rgb, out_a


def _chroma(shape, settings):
    return np.broadcast_to(np.asarray(settings.chroma, np.float32) / 255.0, (*shape, 3))


def _apply_background(src_rgb, src_a, envelope, background, settings):
    if background == BackgroundMode.KEEP_BG:
        return src_rgb, src_a
    kept_a = src_a * envelope
    if background == BackgroundMode.GREEN:
        return _over(src_rgb, kept_a, _chroma(src_a.shape, settings), np.ones_like(src_a))
    return src_rgb, kept_a


def _finish(rgb, alpha, settings, transparent):
    if not transparent and np.any(alpha < 1.0):
        rgb, alpha = _over(rgb, alpha, _chroma(alpha.shape, settings), np.ones_like(alpha))
    output = np.dstack((np.clip(rgb, 0, 1), np.clip(alpha, 0, 1)))
    return np.rint(output * 255).astype(np.uint8)


def compose(
    source,
    settings,
    *,
    object_mask=None,
    screen_mask=None,
    hand_mask=None,
    insert=None,
    corners=None,
    transparent=False,
):
    """Compose a uint8 straight-RGBA frame using the V2 two-mode semantics."""
    src = as_rgba(source)
    shape = src.shape[:2]
    hand = normalize_mask(hand_mask, shape)
    selected = refine_mask(normalize_mask(screen_mask, shape), settings.choke, settings.feather)
    supplied_object = object_mask is not None
    obj = (
        refine_mask(normalize_mask(object_mask, shape), settings.choke, settings.feather)
        if supplied_object
        else selected
    )
    if settings.mode == Mode.CUTOUT:
        action = settings.region_action
        if action == RegionAction.KEEP_SELECTION:
            envelope = np.maximum(obj, hand) if settings.keep_hand else obj
            background = (
                settings.background
                if settings.background != BackgroundMode.KEEP_BG
                else BackgroundMode.GREEN
            )
            rgb, alpha = _apply_background(
                src[..., :3], src[..., 3], envelope, background, settings
            )
        else:
            envelope = np.maximum(obj, hand)
            rgb, alpha = _apply_background(
                src[..., :3], src[..., 3], envelope, settings.background, settings
            )
            affected = selected * (1.0 - hand)
            if action == RegionAction.GREEN:
                rgb, alpha = _over(_chroma(shape, settings), affected, rgb, alpha)
            elif action == RegionAction.TRANSPARENT:
                alpha = alpha * (1.0 - affected)
            else:
                raise ValueError(f"unsupported cutout region action: {action!r}")
    elif settings.mode == Mode.PICTURE_IN_PICTURE:
        if insert is None or corners is None:
            raise ValueError("picture-in-picture mode requires insert and corners")
        radius = 0 if settings.strict_screen else settings.radius
        warped = warp_insert(
            insert, corners, shape, settings.fit, radius, extend_edges=settings.strict_screen
        )
        warp_alpha = warped[..., 3]
        if not settings.strict_screen and settings.insert_feather:
            warp_alpha = np.minimum(
                warp_alpha, refine_mask(warp_alpha, feather=settings.insert_feather)
            )
        if settings.strict_screen:
            constraint = refine_mask(
                normalize_mask(screen_mask, shape), settings.choke, settings.insert_feather
            )
            warp_alpha = warp_alpha * constraint
        insert_a = warp_alpha * (1.0 - hand) * float(settings.opacity)
        rgb, alpha = _over(warped[..., :3], insert_a, src[..., :3], src[..., 3])
        if settings.background != BackgroundMode.KEEP_BG:
            envelope = np.maximum(obj, hand)
            rgb, alpha = _apply_background(rgb, alpha, envelope, settings.background, settings)
    else:
        raise ValueError(f"unsupported compositor mode: {settings.mode!r}")
    return _finish(rgb, alpha, settings, transparent)
