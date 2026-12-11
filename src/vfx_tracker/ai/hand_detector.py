import cv2
import numpy as np

from ..config import Prompt
from .model_manager import check_cancel


def _motion_residual(current, previous):
    gray = cv2.cvtColor(current, cv2.COLOR_RGB2GRAY)
    if previous is None or previous.shape != gray.shape:
        return np.zeros_like(gray)
    delta = cv2.absdiff(gray, previous)
    return np.clip(delta.astype(np.float32) - float(np.median(delta)), 0, 255).astype(np.uint8)


def _landmark_cue_score(current, previous, screen, anchors):
    """Screen-local cues rank confirmed landmarks; they never create candidates."""
    if not len(anchors):
        return 0.0
    residual = _motion_residual(current, previous)
    lab = cv2.cvtColor(current, cv2.COLOR_RGB2LAB).astype(np.float32)
    inside = screen > 0
    display = (
        np.median(lab[inside], axis=0) if inside.any() else np.median(lab.reshape(-1, 3), axis=0)
    )
    scores = []
    for x, y in np.rint(anchors).astype(int):
        x, y = np.clip(x, 0, current.shape[1] - 1), np.clip(y, 0, current.shape[0] - 1)
        patch = np.s_[
            max(0, y - 5) : min(current.shape[0], y + 6),
            max(0, x - 5) : min(current.shape[1], x + 6),
        ]
        motion = float(np.percentile(residual[patch], 75))
        contrast = float(np.linalg.norm(np.median(lab[patch], axis=(0, 1)) - display))
        scores.append(min(motion / 24, 2) + min(contrast / 32, 2))
    return float(np.mean(scores))


def _guarded_motion_assist(current, previous, screen, anchors):
    """Add points only to local motion blobs crossing the physical screen edge."""
    if previous is None or not len(anchors):
        return []
    residual = _motion_residual(current, previous)
    med = float(np.median(residual))
    mad = float(np.median(np.abs(residual.astype(float) - med)))
    moving = (residual > max(18, med + 4 * max(mad, 1))).astype(np.uint8)
    moving = cv2.morphologyEx(moving, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    if moving.mean() > 0.28:
        return []
    count, labels, stats, _ = cv2.connectedComponentsWithStats(moving, 8)
    anchors = np.asarray(anchors, np.float32)
    result = []
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < max(16, moving.size * 0.001) or area > moving.size * 0.16:
            continue
        component = labels == label
        outside = component & (screen == 0)
        if np.count_nonzero(component & (screen > 0)) < 4 or np.count_nonzero(outside) < 4:
            continue
        ys, xs = np.nonzero(component)
        if np.min((xs[:, None] - anchors[:, 0]) ** 2 + (ys[:, None] - anchors[:, 1]) ** 2) > 22**2:
            continue
        oy, ox = np.nonzero(outside)
        distance = np.min(
            (ox[:, None] - anchors[:, 0]) ** 2 + (oy[:, None] - anchors[:, 1]) ** 2, axis=1
        )
        pick = int(np.argmin(distance))
        result.append((float(ox[pick]), float(oy[pick])))
        if len(result) == 2:
            break
    return result


def _palm_anchors(landmarks, width, height):
    wrist = landmarks[0]
    palm = landmarks[[0, 5, 9, 13, 17]].mean(axis=0)
    tips_center = landmarks[[4, 8, 12, 16, 20]].mean(axis=0)
    arm_vec = wrist - tips_center
    back = palm + 0.35 * arm_vec
    knuckles = [landmarks[i] for i in (2, 5, 9, 13, 17)]
    wrist_extension = wrist + 0.45 * arm_vec
    cuff = wrist + 0.95 * arm_vec
    anchors = [palm, back, wrist, wrist_extension, cuff, *knuckles]
    return [(float(x), float(y), 1) for x, y in anchors if 0 <= x < width and 0 <= y < height]


def _hand_box_and_negatives(xy, screen, width, height):
    wrist = xy[0]
    tips_center = xy[[4, 8, 12, 16, 20]].mean(axis=0)
    arm_vec = wrist - tips_center
    span = max(float(np.ptp(xy[:, 0])), float(np.ptp(xy[:, 1])), 48.0)
    perp = np.array([-arm_vec[1], arm_vec[0]], dtype=np.float32)
    perp_norm = float(np.linalg.norm(perp))
    perp_unit = perp / perp_norm if perp_norm > 1e-3 else np.array([0.0, 1.0], dtype=np.float32)
    cuff_center = wrist + 1.85 * arm_vec
    extended = np.vstack(
        (
            xy,
            cuff_center + perp_unit * (0.85 * span),
            cuff_center - perp_unit * (0.85 * span),
            wrist + perp_unit * (0.75 * span),
            wrist - perp_unit * (0.75 * span),
        )
    )
    x1, y1 = extended.min(axis=0)
    x2, y2 = extended.max(axis=0)
    pad = max(18.0, 0.28 * span)
    box = (
        float(np.clip(x1 - pad, 0, width - 1)),
        float(np.clip(y1 - pad, 0, height - 1)),
        float(np.clip(x2 + pad, 0, width - 1)),
        float(np.clip(y2 + pad, 0, height - 1)),
    )
    negatives = []
    sy, sx = np.nonzero(screen > 0)
    if len(sx) > 32:
        step = max(1, len(sx) // 256)
        samples = np.column_stack((sx[::step], sy[::step])).astype(np.float32)
        min_dist_sq = ((samples[:, None, :] - extended[None, :, :]) ** 2).sum(axis=2).min(axis=1)
        safe = samples[min_dist_sq > max(56.0, 0.60 * span) ** 2]
        if len(safe):
            for idx in np.linspace(0, len(safe) - 1, min(3, len(safe))).astype(int):
                negatives.append((float(safe[idx, 0]), float(safe[idx, 1]), 0))
    return box, negatives


def fill_hand_holes(mask):
    """Fill small enclosed defects inside a glove while retaining open finger gaps."""
    x, y, w, h = cv2.boundingRect(mask)
    if not w or not h:
        return
    crop = mask[y : y + h, x : x + w]
    binary = (crop > 127).astype(np.uint8)
    contours, hierarchy = cv2.findContours(binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return
    limit = max(16, float(binary.sum()) * 0.04)
    for index, hierarchy_entry in enumerate(hierarchy[0]):
        if hierarchy_entry[3] >= 0 and cv2.contourArea(contours[index]) <= limit:
            cv2.drawContours(crop, contours, index, 255, cv2.FILLED)


def find_screen_occluder_prompts(reader, screens, corners, visible, progress, cancel):
    """Find a large, edge-connected obstruction when hand landmarks are unavailable."""
    candidates = []
    every = max(1, round(float(reader.metadata.fps) / 12))
    for index in range(0, len(screens), every):
        check_cancel(cancel)
        if int(visible[index].sum()) < 24:
            continue
        screen = screens[index]
        quad = corners[index]
        height, width = screen.shape
        x0, y0 = quad.min(axis=0)
        x1, y1 = quad.max(axis=0)
        left, top = max(0, int(x0)), max(0, int(y0))
        right, bottom = min(width, int(np.ceil(x1)) + 1), min(height, int(np.ceil(y1)) + 1)
        if right - left < 25 or bottom - top < 25:
            continue
        shape = (bottom - top, right - left)
        plane = cv2.fillConvexPoly(
            np.zeros(shape, np.uint8), np.rint(quad - [left, top]).astype(np.int32), 1
        )
        inset = max(5, round(min(shape) * 0.04))
        core = cv2.distanceTransform(plane, cv2.DIST_L2, 5) > inset
        core_area = core.sum()
        if core_area < 500:
            continue
        region = (screen[top:bottom, left:right] > 127).astype(np.uint8)
        guard = cv2.dilate(region, np.ones((7, 7), np.uint8)) > 0
        missing = (core & ~guard).astype(np.uint8)
        missing = cv2.morphologyEx(missing, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
        n, labels, stats, _ = cv2.connectedComponentsWithStats(missing)
        edge = core & (cv2.erode(core.astype(np.uint8), np.ones((17, 17), np.uint8)) == 0)
        for component in range(1, n):
            _, _, cw, ch, area = stats[component]
            if not (0.035 * core_area <= area <= 0.47 * core_area) or min(cw, ch) < 20:
                continue
            support = labels == component
            if (support & edge).sum() < 25:
                continue
            distance = cv2.distanceTransform(support.astype(np.uint8), cv2.DIST_L2, 5)
            _, radius, _, center = cv2.minMaxLoc(distance)
            if radius < max(8, 0.04 * min(shape)):
                continue
            cy, cx = np.argwhere(support).mean(axis=0)
            direction = np.array([cx + left, cy + top]) - quad.mean(axis=0)
            norm = np.linalg.norm(direction)
            if norm < 1:
                continue
            direction /= norm
            center = np.asarray(center, np.float32) + [left, top]
            boundary = np.array([left, top]) + np.argwhere(support & edge)[:, ::-1].mean(axis=0)
            if np.dot(boundary - center, direction) < -5:
                continue
            frame = reader.read_frame(index)
            positives = [(*center, 1)]
            glove = np.median(frame[top:bottom, left:right][support], axis=0)
            extent = max(cw, ch)
            for fraction in (0.24, 0.55, 0.85):
                point = center + direction * extent * fraction
                px, py = np.rint(point).astype(int)
                if (
                    0 <= px < width
                    and 0 <= py < height
                    and screen[py, px] < 128
                    and np.linalg.norm(frame[py, px] - glove) < 60
                ):
                    positives.append((float(px), float(py), 1))
            if len(positives) < 2:
                continue
            sy, sx = np.nonzero(guard & core)
            negatives = []
            if len(sx):
                anchors = np.column_stack((sx[::16] + left, sy[::16] + top))
                opposite = anchors[(anchors - center) @ direction < -extent * 0.8]
                if len(opposite):
                    negatives = [(*opposite[len(opposite) // 2].astype(float), 0)]
            points = [tuple(map(float, point[:2])) + (point[2],) for point in positives + negatives]
            candidates.append((area * radius, index, Prompt(points=points)))
        progress("屏幕边缘遮挡辅助检测", min(index + every, len(screens)), len(screens))

    spacing = max(1, round(float(reader.metadata.fps) * 0.7))
    prompts = {}
    for _, index, prompt in sorted(candidates, key=lambda candidate: -candidate[0]):
        if any(abs(other - index) <= spacing for other in prompts):
            continue
        # Require a neighboring frame as well, so a one-frame tracking glitch does not seed a hand.
        if sum(0 < abs(other - index) <= 2 * every for _, other, _ in candidates) > 0:
            prompts[index] = prompt
    return prompts


def find_hand_prompts(reader, screens, path, reference, progress, cancel):
    import mediapipe as mp

    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=path.read_bytes()),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.35,
    )
    candidates = []
    count = reader.metadata.frame_count
    every = max(1, round(float(reader.metadata.fps) / 12))
    previous = None
    last_timestamp = -1
    with mp.tasks.vision.HandLandmarker.create_from_options(options) as detector:
        for index in range(0, count, every):
            check_cancel(cancel)
            rgb = np.ascontiguousarray(reader.read_frame(index)[:, :, :3])
            height, width = rgb.shape[:2]
            screen = (screens[index] > 127).astype(np.uint8)
            x, y, w, h = cv2.boundingRect(screen)
            if w and h:
                margin = max(24, int(0.32 * max(w, h)))
                left, top = max(0, x - margin), max(0, y - margin)
                right, bottom = min(width, x + w + margin), min(height, y + h + margin)
                thumb = cv2.resize(rgb[top:bottom, left:right], (256, 256))
                screen_thumb = cv2.resize(
                    screen[top:bottom, left:right], (256, 256), interpolation=cv2.INTER_NEAREST
                )
                timestamp = max(last_timestamp + 1, round(reader.timestamp(index) * 1000))
                last_timestamp = timestamp
                found = detector.detect_for_video(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=thumb), timestamp
                )
                for landmarks in found.hand_landmarks:
                    thumb_xy = np.array([(p.x * 255, p.y * 255) for p in landmarks], np.float32)
                    xy = np.column_stack(
                        (
                            left + thumb_xy[:, 0] / 255 * (right - left),
                            top + thumb_xy[:, 1] / 255 * (bottom - top),
                        )
                    )
                    intersects = (
                        (xy[:, 0] >= x - margin * 0.35)
                        & (xy[:, 0] <= x + w + margin * 0.35)
                        & (xy[:, 1] >= y - margin * 0.35)
                        & (xy[:, 1] <= y + h + margin * 0.35)
                    )
                    if not intersects.any():
                        continue
                    tips = [i for i in (4, 8, 12, 16, 20) if intersects[i]]
                    if not tips:
                        tips = [int(np.flatnonzero(intersects)[0])]
                    points = [
                        (
                            float(np.clip(xy[i, 0], 0, width - 1)),
                            float(np.clip(xy[i, 1], 0, height - 1)),
                            1,
                        )
                        for i in tips
                    ]
                    points.extend(_palm_anchors(xy, width, height))
                    assist = _guarded_motion_assist(thumb, previous, screen_thumb, thumb_xy[tips])
                    points += [
                        (left + ax / 255 * (right - left), top + ay / 255 * (bottom - top), 1)
                        for ax, ay in assist
                    ]
                    hand_box, negatives = _hand_box_and_negatives(xy, screen, width, height)
                    points.extend(negatives)
                    cue = _landmark_cue_score(thumb, previous, screen_thumb, thumb_xy[tips])
                    candidates.append(
                        (
                            int(intersects.sum()) + cue - 0.01 * abs(index - reference),
                            index,
                            points,
                            hand_box,
                        )
                    )
                previous = cv2.cvtColor(thumb, cv2.COLOR_RGB2GRAY)
            progress("MediaPipe 手部检测", min(index + every, count), count)
    prompts = {}
    spacing = max(1, round(float(reader.metadata.fps)))
    for _, index, points, hand_box in sorted(candidates, key=lambda item: -item[0]):
        if index in prompts:
            # Multiple hands on the same frame: drop single-hand box so neither hand is clipped.
            prompts[index].box = None
            prompts[index].points = [p for p in prompts[index].points if p[2] == 1] + [
                p for p in points if p[2] == 1
            ]
        elif all(abs(index - existing) >= spacing for existing in prompts):
            prompts[index] = Prompt(box=hand_box, points=points)
    return prompts
