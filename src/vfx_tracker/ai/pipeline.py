from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np

from ..config import Layer, Mode, Prompt, RegionAction, ROOT
from ..project_state import TrackCache
from .hand_detector import fill_hand_holes, find_hand_prompts, find_screen_occluder_prompts
from .mat_refiner import refine_layer
from .model_manager import CO, HAND, MAT_CONFIG, MAT_MODEL, SAM_CONFIGS, check_cancel
from .planar_tracker import (
    estimate_geometry,
    fit_corners,
    matrices,
    repair_reference_corners,
    sample_points,
    track_points,
)
from .sam2_engine import propagate_layer


def _has_selection(state, cache, layer):
    return (
        bool(state.reference_masks.get(layer))
        or (cache is not None and layer in cache.masks)
        or any(prompt.seeded for prompt in state.prompts[layer].values())
    )


def selected_region_layer(state, cache=None):
    settings = state.composition
    if settings.mode == Mode.PICTURE_IN_PICTURE:
        return Layer.SCREEN
    keep_object = settings.region_action == RegionAction.KEEP_SELECTION
    preferred, alternate = (
        (Layer.OBJECT, Layer.SCREEN) if keep_object else (Layer.SCREEN, Layer.OBJECT)
    )
    if _has_selection(state, cache, preferred) or not _has_selection(state, cache, alternate):
        return preferred
    return alternate


def required_layers(state, cache=None):
    settings = state.composition
    keep_object = (
        settings.mode == Mode.CUTOUT and settings.region_action == RegionAction.KEEP_SELECTION
    )
    layers = [selected_region_layer(state, cache)]
    if (
        not keep_object
        and Layer.OBJECT not in layers
        and settings.background.uses_outer_mask
        and (settings.mode == Mode.PICTURE_IN_PICTURE or _has_selection(state, cache, Layer.OBJECT))
    ):
        layers.append(Layer.OBJECT)
    if not keep_object or settings.keep_hand:
        layers.append(Layer.HAND)
    return layers


def required_models(state, manager, cache=None, *, screen_only=False):
    if screen_only:
        if cache is not None and Layer.SCREEN in cache.masks:
            return [CO]
        return [manager.select_sam(state.sam_variant), CO]
    result = [manager.select_sam(state.sam_variant)]
    if state.composition.mode == Mode.PICTURE_IN_PICTURE:
        result.append(CO)
    layers = required_layers(state, cache)
    if state.auto_hand and Layer.HAND in layers:
        result.append(HAND)
    if state.precise and any(layer in layers for layer in (Layer.OBJECT, Layer.HAND)):
        result.extend((MAT_CONFIG, MAT_MODEL))
    return result


def _segment(path, config, device, reader, state, layers, cache, hand_path, progress, cancel):
    from sam2.build_sam import build_sam2_video_predictor

    model = build_sam2_video_predictor(config, str(path), device=device, apply_postprocessing=False)
    labels = {Layer.OBJECT: "主体", Layer.SCREEN: "屏幕", Layer.HAND: "手部"}
    if Layer.SCREEN not in layers and Layer.SCREEN not in cache.masks and hand_path is not None:
        layers = [Layer.SCREEN, *layers]
    for layer in layers:
        prompts = deepcopy(state.prompts[layer])
        seeds = state.reference_masks.get(layer, {})
        if (
            layer == Layer.SCREEN
            and not seeds
            and not any(prompt.seeded for prompt in prompts.values())
            and state.initial_corners
        ):
            quad = np.asarray(state.initial_corners)
            center = quad.mean(axis=0)
            h, w = reader.metadata.height, reader.metadata.width
            bounds = np.r_[quad.min(axis=0), quad.max(axis=0)].clip(0, [w - 1, h - 1, w - 1, h - 1])
            prompts[state.reference] = Prompt(
                box=tuple(bounds), points=[(float(center[0]), float(center[1]), 1)]
            )
        if layer == Layer.HAND and hand_path is not None:
            screens = cache.masks.get(Layer.SCREEN, cache.masks.get(Layer.OBJECT))
            if screens is not None:
                proposals = find_hand_prompts(
                    reader, screens, hand_path, state.reference, progress, cancel
                )
                spacing = 0.35 * float(reader.metadata.fps)
                for index, proposal in proposals.items():
                    if any(
                        abs(index - manual) <= spacing and prompt.seeded
                        for manual, prompt in prompts.items()
                    ):
                        continue
                    manual = prompts.get(index)
                    if manual is None:
                        prompts[index] = proposal
                    else:
                        points = [
                            (x, y, label)
                            for x, y, label in proposal.points
                            if not any(
                                (x - mx) ** 2 + (y - my) ** 2 < 36
                                for mx, my, ml in manual.points
                                if not ml
                            )
                        ]
                        manual.points.extend(points)
        if seeds or any(prompt.seeded for prompt in prompts.values()):
            cache.masks[layer] = propagate_layer(
                model,
                reader,
                prompts,
                state.reference,
                f"SAM 2.1 · {labels[layer]}",
                progress,
                cancel,
                output=cache.allocate_mask(reader),
                seed_masks=seeds,
            )
        elif layer == Layer.HAND and hand_path is not None:
            # A new scan supersedes an earlier automatic layer, including an empty result.
            cache.masks.pop(Layer.HAND, None)


def _working_cache(state, existing):
    source_id = state.source_id()
    return (
        TrackCache(
            source_id,
            dict(existing.masks),
            existing.corners,
            existing.homographies,
            existing.points,
            existing.visible,
            existing.hand_frames,
            state.reference_masks,
        )
        if existing is not None and existing.source_id == source_id
        else TrackCache(source_id, reference_masks=state.reference_masks)
    )


def run_hand_detection(orchestrator, reader, state, existing, progress, cancel):
    cache = _working_cache(state, existing)
    if (
        Layer.SCREEN not in cache.masks
        and Layer.OBJECT not in cache.masks
        and not state.initial_corners
        and not state.reference_masks.get(Layer.SCREEN)
        and not any(prompt.seeded for prompt in state.prompts[Layer.SCREEN].values())
    ):
        raise ValueError("请先框选屏幕、设置四角，或加载已有的屏幕或主体跟踪缓存")
    hand_path = orchestrator.models.ensure(HAND, progress, cancel)
    checkpoint = orchestrator.models.select_sam(state.sam_variant)
    sam_path = orchestrator.models.ensure(checkpoint, progress, cancel)
    with orchestrator.stage() as device:
        _segment(
            sam_path,
            SAM_CONFIGS[checkpoint],
            device,
            reader,
            state,
            [Layer.HAND],
            cache,
            hand_path,
            progress,
            cancel,
        )
    _recover_screen_hand(orchestrator, reader, state, cache, checkpoint, sam_path, progress, cancel)
    layers = [Layer.HAND] if Layer.HAND in cache.masks else []
    _refine_and_save(orchestrator, reader, state, cache, layers, progress, cancel)
    return cache


def _recover_screen_hand(
    orchestrator, reader, state, cache, checkpoint, sam_path, progress, cancel
):
    if cache.corners is None or cache.visible is None or Layer.SCREEN not in cache.masks:
        return False
    current = cache.masks.get(Layer.HAND)
    if current is not None and any(frame.any() for frame in current):
        return False
    seeds = find_screen_occluder_prompts(
        reader, cache.masks[Layer.SCREEN], cache.corners, cache.visible, progress, cancel
    )
    if not seeds:
        return False
    fallback_state = deepcopy(state)
    fallback_state.prompts[Layer.HAND].update(seeds)
    with orchestrator.stage() as device:
        _segment(
            sam_path,
            SAM_CONFIGS[checkpoint],
            device,
            reader,
            fallback_state,
            [Layer.HAND],
            cache,
            None,
            progress,
            cancel,
        )
    return Layer.HAND in cache.masks


def _planar_anchor(reader, state, screens, hands, cancel):
    index = state.reference
    screen = screens[index]
    quad = (
        np.asarray(state.initial_corners, dtype=np.float32)
        if state.initial_corners is not None
        else fit_corners(screen)
    )
    seed = state.reference_masks.get(Layer.SCREEN, {}).get(index)
    if seed is not None and index not in state.overrides:
        repaired = repair_reference_corners(seed, quad)
        if repaired is not None:
            quad = repaired
    h, w = screen.shape
    margin = max(3, round(min(h, w) * 0.004))
    clipped = np.any(quad < margin) or np.any(quad >= [w - margin, h - margin])
    manual_outside = np.any(quad < -margin) or np.any(quad > [w + margin, h + margin])
    if not clipped or manual_outside or index not in state.reference_masks.get(Layer.SCREEN, {}):
        return index, screen, quad

    # A cropped reference is still the exact segmentation seed. Establish the
    # rigid plane at a nearby, fully visible frame so the hidden corners aren't guessed from the crop.
    reach = max(6, round(float(reader.metadata.fps) * 2))
    candidates = range(max(0, index - reach), min(len(screens), index + reach + 1))
    minimum = cv2.contourArea(quad) * 1.10
    best_score = 0
    original = index
    for candidate in candidates:
        check_cancel(cancel)
        mask = screens[candidate]
        x, y, bw, bh = cv2.boundingRect(mask)
        if (
            x < margin
            or y < margin
            or x + bw > w - margin
            or y + bh > h - margin
            or bw * bh < minimum
        ):
            continue
        try:
            fitted = fit_corners(mask)
        except ValueError:
            continue
        area = cv2.contourArea(fitted)
        if area < minimum:
            continue
        covered = (
            0
            if hands is None
            else np.count_nonzero(
                (mask[y : y + bh, x : x + bw] > 127)
                & (hands[candidate, y : y + bh, x : x + bw] > 127)
            )
            / area
        )
        score = area * max(0, 1 - 3 * covered) / (1 + 0.03 * abs(candidate - original))
        if score > best_score:
            best_score = score
            index, screen, quad = candidate, mask, fitted
    return index, screen, quad


def run_tracking(orchestrator, reader, state, existing, progress, cancel, *, screen_only=False):
    cache = _working_cache(state, existing)
    layers = [Layer.SCREEN] if screen_only else required_layers(state, cache)
    for layer in layers:
        if layer == Layer.HAND or (layer == Layer.SCREEN and state.initial_corners is not None):
            continue
        if (
            not any(prompt.seeded for prompt in state.prompts[layer].values())
            and not state.reference_masks.get(layer)
            and layer not in cache.masks
        ):
            raise ValueError("请先给需要跟踪的主体层或屏幕层添加框选或正样本点")
    cache_path = ROOT / ".cache" / f"{cache.source_id}.vfxcache.npz"
    hand_path = (
        orchestrator.models.ensure(HAND, progress, cancel)
        if state.auto_hand and Layer.HAND in layers
        else None
    )
    checkpoint = orchestrator.models.select_sam(state.sam_variant)
    sam_path = None
    if not screen_only or Layer.SCREEN not in cache.masks:
        sam_path = orchestrator.models.ensure(checkpoint, progress, cancel)
        with orchestrator.stage() as device:
            progress(f"{checkpoint.name} · {device.upper()}", 0, 1)
            _segment(
                sam_path,
                SAM_CONFIGS[checkpoint],
                device,
                reader,
                state,
                layers,
                cache,
                hand_path,
                progress,
                cancel,
            )
        cache.save(cache_path, check=lambda: check_cancel(cancel))
    if screen_only or state.composition.mode == Mode.PICTURE_IN_PICTURE:
        co_path = orchestrator.models.ensure(CO, progress, cancel)
        hand = cache.masks.get(Layer.HAND)
        anchor, screen, quad = _planar_anchor(
            reader, state, cache.masks[Layer.SCREEN], hand, cancel
        )
        if anchor != state.reference:
            progress(f"参考画面被裁切，使用第 {anchor} 帧定位完整边框", 0, 1)
        sample_mask = screen
        reference_hand = None if hand is None else hand[anchor]
        if not screen.any() and state.initial_corners is not None:
            sample_mask = cv2.fillConvexPoly(
                np.zeros_like(screen), np.rint(quad).astype(np.int32), 255
            )
        seed = state.reference_masks.get(Layer.SCREEN, {}).get(anchor)
        if seed is not None and anchor not in state.overrides:
            recovered = repair_reference_corners(seed, None)
            if recovered is not None and np.allclose(quad, recovered, atol=2):
                sample_mask = cv2.fillConvexPoly(
                    np.zeros_like(seed), np.rint(quad).astype(np.int32), 255
                )
                missing = sample_mask & (255 - seed)
                missing = cv2.morphologyEx(missing, cv2.MORPH_OPEN, np.ones((11, 11), np.uint8))
                missing = cv2.dilate(
                    missing, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (51, 51))
                )
                reference_hand = (
                    missing if reference_hand is None else np.maximum(reference_hand, missing)
                )
        query, border = sample_points(
            reader.read_frame(anchor),
            sample_mask,
            reference_hand,
        )
        with orchestrator.stage() as device:
            cache.points, visibility = track_points(
                reader, query, anchor, co_path, device, progress, cancel
            )
            cache.corners, cache.visible = estimate_geometry(
                cache.points,
                visibility,
                anchor,
                quad,
                hand,
                border,
                screens=cache.masks[Layer.SCREEN],
            )
            cache.homographies = matrices(cache.corners, state.reference)
            cache.save(cache_path, check=lambda: check_cancel(cancel))
        if hand_path is not None and _recover_screen_hand(
            orchestrator, reader, state, cache, checkpoint, sam_path, progress, cancel
        ):
            cache.corners, cache.visible = estimate_geometry(
                cache.points,
                visibility,
                anchor,
                quad,
                cache.masks[Layer.HAND],
                border,
                screens=cache.masks[Layer.SCREEN],
            )
            cache.homographies = matrices(cache.corners, state.reference)
    alpha_layers = [
        layer for layer in (Layer.OBJECT, Layer.HAND) if layer in layers and layer in cache.masks
    ]
    _refine_and_save(orchestrator, reader, state, cache, alpha_layers, progress, cancel)
    return cache


def _refine_and_save(orchestrator, reader, state, cache, layers, progress, cancel):
    if layers and state.precise:
        orchestrator.models.ensure(MAT_CONFIG, progress, cancel)
        path = orchestrator.models.ensure(MAT_MODEL, progress, cancel).parent
        with orchestrator.stage() as device:
            _refine(cache, layers, reader, state, path, device, progress, cancel)
    elif layers:
        _refine(cache, layers, reader, state, None, "cpu", progress, cancel)
    cache.update_hand_frames(check=lambda: check_cancel(cancel))
    cache_path = ROOT / ".cache" / f"{cache.source_id}.vfxcache.npz"
    cache.save(cache_path, check=lambda: check_cancel(cancel))


def _refine(cache, layers, reader, state, path: Path | None, device, progress, cancel):
    model = None
    if path is not None:
        from matanyone2 import MatAnyone2

        model = MatAnyone2.from_pretrained(str(path), local_files_only=True).to(device).eval()
    for layer in layers:
        check_cancel(cancel)
        label = ("MatAnyone 2" if model is not None else "快速导向羽化") + f" · {layer.value}"
        masks = cache.allocate_mask(reader)
        for index, frame in enumerate(cache.masks[layer]):
            check_cancel(cancel)
            masks[index] = frame
            if layer == Layer.HAND:
                fill_hand_holes(masks[index])
        refine_layer(reader, masks, state.reference, model, device, label, progress, cancel)
        cache.masks[layer] = masks
