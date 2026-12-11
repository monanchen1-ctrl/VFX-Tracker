import cv2
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, median_filter
from scipy.signal import savgol_filter

from .model_manager import check_cancel


def valid_quad(quad):
    points = np.asarray(quad, dtype=np.float32)
    return (
        points.shape == (4, 2)
        and np.isfinite(points).all()
        and cv2.isContourConvex(points)
        and cv2.contourArea(points, oriented=True) > 2
    )


def _order_quad(points):
    polygon = np.asarray(points, dtype=np.float32).reshape(4, 2)
    if cv2.contourArea(polygon, oriented=True) < 0:
        polygon = polygon[::-1]
    return np.roll(polygon, -int(np.argmin(polygon.sum(axis=1))), axis=0)


def _circumscribed_bezel_quad(mask, bleed=0.0):
    """Fit the 4 straight outer bezel lines excluding rounded corner arcs.

    Unlike ``approxPolyDP``—which picks vertices *on* rounded corners and slices
    chords across the inside of rounded screens—this intersects the 4 outer
    straight edge tangents so rounded-corner displays are 100% covered while
    sharp quadrilaterals still match their exact vertices.
    """
    contours, _ = cv2.findContours(
        (mask > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    if not contours:
        raise ValueError("请先分割屏幕区域")
    contour = max(contours, key=cv2.contourArea)
    hull_pts = cv2.convexHull(contour)
    hull = hull_pts.reshape(-1, 2).astype(np.float32)
    hull_area = float(cv2.contourArea(hull_pts))
    if len(hull) < 4 or hull_area <= 4.0:
        raise ValueError("屏幕区域过小或四角无效，可手动调整")
    solidity = float(cv2.contourArea(contour)) / max(hull_area, 1.0)

    # Seed canonical [TL, TR, BR, BL] side orientations from approxPolyDP or minAreaRect
    perimeter = cv2.arcLength(hull_pts, True)
    seed_poly = None
    for fraction in np.linspace(0.01, 0.085, 22):
        candidate = cv2.approxPolyDP(hull_pts, fraction * perimeter, True)
        if len(candidate) == 4:
            seed_poly = candidate.reshape(4, 2).astype(np.float32)
            break
    if seed_poly is None or not valid_quad(seed_poly):
        seed_poly = cv2.boxPoints(cv2.minAreaRect(hull_pts)).astype(np.float32)
    box = _order_quad(seed_poly)
    if not valid_quad(box):
        raise ValueError("屏幕区域过小或四角无效，可手动调整")

    center = hull.mean(axis=0)
    nxt = np.roll(hull, -1, axis=0)
    seg_vec = nxt - hull
    seg_len = np.linalg.norm(seg_vec, axis=1)
    valid_seg = seg_len > 1e-3
    if np.count_nonzero(valid_seg) < 4:
        return contour, hull_pts, box, solidity
    hull_a = hull[valid_seg]
    hull_b = nxt[valid_seg]
    seg_vec = seg_vec[valid_seg]
    seg_len = seg_len[valid_seg]
    tangents = seg_vec / seg_len[:, None]
    normals = np.column_stack((-tangents[:, 1], tangents[:, 0]))
    mids = 0.5 * (hull_a + hull_b)
    normals[((mids - center) * normals).sum(axis=1) < 0] *= -1

    lines = []
    for side in range(4):
        p0, p1 = box[side], box[(side + 1) % 4]
        side_dir = p1 - p0
        side_len = float(np.linalg.norm(side_dir))
        if side_len < 1e-3:
            return contour, hull_pts, box, solidity
        side_dir = side_dir / side_len
        side_n = np.array([-side_dir[1], side_dir[0]], np.float32)
        if np.dot(0.5 * (p0 + p1) - center, side_n) < 0:
            side_n = -side_n

        keep = (normals @ side_n) > 0.84
        if not np.any(keep):
            lines.append((side_n, float(np.max(hull @ side_n)) + float(bleed)))
            continue
        sampled = []
        for a, b, length in zip(hull_a[keep], hull_b[keep], seg_len[keep]):
            t = np.linspace(0.0, 1.0, max(2, int(length / 2.0)), dtype=np.float32)[:, None]
            sampled.append(a + t * (b - a))
        side_pts = np.vstack(sampled)
        proj = side_pts @ side_dir
        lo, hi = np.quantile(proj, [0.18, 0.82])
        straight = side_pts[(proj >= lo) & (proj <= hi)]
        if len(straight) >= 6:
            vx, vy, _, _ = cv2.fitLine(straight, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
            n_fit = np.array([-vy, vx], np.float32)
            if np.dot(n_fit, side_n) < 0:
                n_fit = -n_fit
        else:
            n_fit = side_n
        offset = float(np.percentile(hull @ n_fit, 99.8)) + float(bleed)
        lines.append((n_fit, offset))

    quad = []
    for i in range(4):
        n1, d1 = lines[(i - 1) % 4]
        n2, d2 = lines[i]
        system = np.vstack((n1, n2))
        if abs(float(np.linalg.det(system))) < 0.25:
            return contour, hull_pts, box, solidity
        quad.append(np.linalg.solve(system, np.array([d1, d2], np.float32)))
    quad = _order_quad(quad)
    if not valid_quad(quad) or cv2.contourArea(quad) > hull_area * 1.45:
        return contour, hull_pts, box, solidity
    return contour, hull_pts, quad, solidity


def _outline_and_quad(mask):
    contour, hull, polygon, solidity = _circumscribed_bezel_quad(mask, bleed=0.0)
    if solidity < 0.94:
        # The rounded-edge fit can pick an occluder edge. Use the convex
        # silhouette as the starting point for reconstructing the hidden corner.
        perimeter = cv2.arcLength(hull, True)
        for fraction in np.linspace(0.01, 0.085, 22):
            candidate = cv2.approxPolyDP(hull, fraction * perimeter, True)
            if len(candidate) <= 4:
                break
        if len(candidate) != 4:
            candidate = cv2.boxPoints(cv2.minAreaRect(hull))
        polygon = _order_quad(candidate)
        if not valid_quad(polygon):
            raise ValueError("屏幕区域过小或四角无效，可手动调整")
    return contour, hull, polygon


def _refit_bezel(contour, hull, quad):
    # A hand can carve a deep recess from a rectangular screen. Its silhouette
    # must not replace the lower/right bezel in the perspective transform.
    hull_area = cv2.contourArea(hull)
    if cv2.contourArea(contour) >= 0.94 * hull_area:
        return quad
    size = np.linalg.norm(np.roll(quad, -1, axis=0) - quad, axis=1)
    shortest = float(size.min())
    tolerance = max(2, shortest * 0.006)
    segments = cv2.approxPolyDP(contour, tolerance, True).reshape(-1, 2).astype(np.float64)
    points = contour.reshape(-1, 2).astype(np.float64)
    lines = []
    for index, (start, end) in enumerate(zip(quad, np.roll(quad, -1, axis=0))):
        axis = (end - start) / size[index]
        normal = np.array([axis[1], -axis[0]])
        candidates = []
        for a, b in zip(segments, np.roll(segments, -1, axis=0)):
            delta = b - a
            length = np.linalg.norm(delta)
            if length < max(9, 0.055 * size[index]):
                continue
            direction = delta / length
            if abs(direction @ axis) < 0.89:
                continue
            position = (a + b) / 2 - start
            if not (-0.16 * size[index] <= position @ axis <= 1.16 * size[index]):
                continue
            distance = position @ normal
            if not (-tolerance * 2 <= distance <= shortest * 0.22):
                continue
            candidates.append((length, a, direction))
        if not candidates:
            return quad
        length, a, direction = max(candidates, key=lambda candidate: candidate[0])
        relative = points - a
        along = relative @ direction
        deviation = np.abs(relative @ np.array([direction[1], -direction[0]]))
        support = points[(along >= 0) & (along <= length) & (deviation <= tolerance)]
        if len(support) >= 4:
            vx, vy, x, y = cv2.fitLine(
                support.astype(np.float32), cv2.DIST_L2, 0, 0.01, 0.01
            ).ravel()
            a, direction = np.array([x, y]), np.array([vx, vy])
        lines.append((a, direction))

    corners = []
    for (a, u), (b, v) in zip(lines[-1:] + lines[:-1], lines):
        system = np.column_stack((u, -v))
        if abs(np.linalg.det(system)) < 0.40:
            return quad
        corners.append(a + np.linalg.solve(system, b - a)[0] * u)
    recovered = np.asarray(corners, np.float32)
    if not valid_quad(recovered):
        return quad
    delta = np.linalg.norm(recovered - quad, axis=1)
    area = cv2.contourArea(recovered)
    if area < hull_area * 1.03 or area > hull_area * 1.55 or delta.max() > shortest * 0.45:
        return quad
    if np.count_nonzero(delta > shortest * 0.075) != 1:
        return quad
    return recovered


def fit_corners(mask):
    contour, hull, quad = _outline_and_quad(mask)
    return _refit_bezel(contour, hull, quad)


def repair_reference_corners(mask, corners):
    """Upgrade legacy automatic corners while preserving manually adjusted pins."""
    contour, hull, quad = _outline_and_quad(mask)
    if corners is not None and not np.allclose(corners, quad, atol=2):
        return None
    recovered = _refit_bezel(contour, hull, quad)
    return recovered if recovered is not quad else None


def sample_points(image, screen, hand=None):
    region = (screen > 127).astype(np.uint8)
    distance_out = cv2.distanceTransform(1 - region, cv2.DIST_L2, 5)
    distance_in = cv2.distanceTransform(region, cv2.DIST_L2, 5)
    ring = ((distance_out <= 24) & (distance_in <= 4)).astype(np.uint8)
    outside_ring = ((distance_out >= 4) & (distance_out <= 24)).astype(np.uint8)
    near_inside = ((distance_in > 4) & (distance_in <= 16)).astype(np.uint8)
    if hand is not None:
        occluded = cv2.dilate((hand > 127).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        ring[occluded] = 0
        outside_ring[occluded] = 0
        near_inside[occluded] = 0
    gray = cv2.cvtColor(image[:, :, :3], cv2.COLOR_RGB2GRAY)
    features = cv2.goodFeaturesToTrack(gray, 128, 0.009, 6, mask=ring)
    border = np.empty((0, 2), dtype=np.float32) if features is None else features.reshape(-1, 2)
    ys, xs = np.nonzero(outside_ring)
    if not len(xs):
        ys, xs = np.nonzero(ring)
    if not len(xs):
        raise ValueError("参考帧屏幕完全被遮挡")
    step = max(3, round(np.sqrt(len(xs) / 220)))
    gx, gy = np.meshgrid(
        np.arange(xs.min(), xs.max() + 1, step),
        np.arange(ys.min(), ys.max() + 1, step),
    )
    gx, gy = gx.ravel(), gy.ravel()
    chosen = outside_ring[gy, gx] != 0
    grid = np.column_stack((gx[chosen], gy[chosen])).astype(np.float32)
    if len(grid) and len(border):
        far = ((grid[:, None] - border[None]) ** 2).sum(axis=2).min(axis=1) >= 16
        grid = grid[far]
    if len(grid) > 220 - len(border):
        grid = grid[np.linspace(0, len(grid) - 1, 220 - len(border)).astype(int)]
    bezel = np.vstack((border, grid))
    inner = np.empty((0, 2), dtype=np.float32)
    if len(border) < 24 and len(bezel) >= 4:
        supplements = cv2.goodFeaturesToTrack(
            gray, min(24, max(1, len(bezel) // 4)), 0.01, 6, mask=near_inside
        )
        if supplements is not None:
            inner = supplements.reshape(-1, 2)
    all_points = np.vstack((bezel, inner))
    if len(all_points) < 4:
        raise ValueError("参考帧上没有足够的屏幕特征点")
    return all_points, np.arange(len(all_points)) < len(bezel)


def _quad_at(reference, matrix):
    return cv2.perspectiveTransform(reference[None].astype(np.float32), matrix)[0]


def _plausible_perspective(reference, projected, inliers):
    if not valid_quad(projected) or np.any(
        np.ptp(inliers, axis=0) < 0.22 * np.ptp(reference, axis=0)
    ):
        return False
    lengths = np.linalg.norm(np.roll(projected, -1, axis=0) - projected, axis=1)
    reference_lengths = np.linalg.norm(np.roll(reference, -1, axis=0) - reference, axis=1)
    relative = lengths / np.maximum(reference_lengths, 1e-3)
    opposite = relative[:2] / np.maximum(relative[2:], 1e-3)
    area_ratio = cv2.contourArea(projected) / max(cv2.contourArea(reference), 1.0)
    return np.all((opposite >= 0.72) & (opposite <= 1.38)) and 0.25 <= area_ratio <= 2.8


def _solve_pair_transform(origin, target, quad, allow_homography=True):
    """Solve a stable 2D transform mapping ``origin`` -> ``target`` and project ``quad``."""
    if len(origin) < 3:
        return None
    if allow_homography and len(origin) >= 12:
        candidate, inliers = cv2.findHomography(origin, target, cv2.USAC_MAGSAC, 2.0)
        if candidate is not None and inliers is not None and int(inliers.sum()) >= 10:
            projected = _quad_at(quad, candidate)
            if _plausible_perspective(quad, projected, origin[inliers.ravel() != 0]):
                return projected
    if len(origin) >= 6:
        affine6, inliers = cv2.estimateAffine2D(
            origin, target, method=cv2.USAC_MAGSAC, ransacReprojThreshold=2.5
        )
        if affine6 is not None and inliers is not None and int(inliers.sum()) >= 5:
            projected = _quad_at(quad, np.vstack((affine6, [0.0, 0.0, 1.0])))
            if valid_quad(projected):
                area_ratio = cv2.contourArea(projected) / max(cv2.contourArea(quad), 1.0)
                if 0.25 <= area_ratio <= 3.0:
                    return projected
    affine4, inliers = cv2.estimateAffinePartial2D(
        origin, target, method=cv2.RANSAC, ransacReprojThreshold=2.5
    )
    if affine4 is not None and inliers is not None and int(inliers.sum()) >= 3:
        projected = _quad_at(quad, np.vstack((affine4, [0.0, 0.0, 1.0])))
        if valid_quad(projected):
            return projected
    return None


def _despike_and_smooth(corner_track, smooth_window):
    """Remove single/multi-frame RANSAC spikes via Hampel filter, then apply Savitzky-Golay."""
    n = len(corner_track)
    if n < 5:
        return corner_track.copy()
    cleaned = corner_track.copy()
    hampel_win = min(9, n if n % 2 == 1 else n - 1)
    if hampel_win >= 5:
        for c in range(4):
            for d in range(2):
                series = cleaned[:, c, d]
                med = median_filter(series, size=hampel_win, mode="nearest")
                mad = median_filter(np.abs(series - med), size=hampel_win, mode="nearest") + 1.0
                cleaned[:, c, d] = np.where(np.abs(series - med) > 3.0 * mad, med, series)

    win = min(int(smooth_window), n if n % 2 == 1 else n - 1)
    if win >= 3:
        win -= 1 - win % 2
        candidate = savgol_filter(cleaned, win, min(2, win - 1), axis=0, mode="interp")
        cleaned = np.stack(
            [q if valid_quad(q) else cleaned[i] for i, q in enumerate(candidate)]
        ).astype(np.float32)
    return cleaned


def _enforce_visible_screen_coverage(corner_track, screens, hand=None):
    """Guarantee the 4-corner quad covers 100% of visible unoccluded screen pixels smoothly."""
    n = len(corner_track)
    pushes = np.zeros((n, 4), dtype=np.float32)
    for t in range(n):
        sm = screens[t] > 127
        if hand is not None:
            sm = sm & ~(hand[t] > 127)
        ys, xs = np.nonzero(sm)
        if len(xs) < 48:
            continue
        stride = max(1, len(xs) // 2000)
        vpts = np.column_stack((xs[::stride], ys[::stride])).astype(np.float32)
        q = corner_track[t]
        center = q.mean(axis=0)
        shortest = float(np.linalg.norm(np.roll(q, -1, axis=0) - q, axis=1).min())
        bleed = max(3.5, shortest * 0.008)
        for side in range(4):
            p0, p1 = q[side], q[(side + 1) % 4]
            vec = p1 - p0
            length = float(np.linalg.norm(vec))
            if length < 1e-3:
                continue
            normal = np.array([-vec[1], vec[0]], np.float32) / length
            if np.dot(0.5 * (p0 + p1) - center, normal) < 0:
                normal = -normal
            d_cur = float(np.dot(p0, normal))
            d_req = float(np.percentile(vpts @ normal, 99.9)) + bleed
            if d_req > d_cur:
                pushes[t, side] = min(d_req - d_cur, 0.22 * length)

    if not np.any(pushes > 0.25):
        return corner_track
    if n >= 5:
        pushes = gaussian_filter1d(
            maximum_filter1d(pushes, size=min(7, n), axis=0), sigma=2.0, axis=0
        )

    output = corner_track.copy()
    for t in range(n):
        if np.all(pushes[t] < 0.25):
            continue
        q = output[t]
        center = q.mean(axis=0)
        lines = []
        for side in range(4):
            p0, p1 = q[side], q[(side + 1) % 4]
            vec = p1 - p0
            length = max(float(np.linalg.norm(vec)), 1e-3)
            normal = np.array([-vec[1], vec[0]], np.float32) / length
            if np.dot(0.5 * (p0 + p1) - center, normal) < 0:
                normal = -normal
            lines.append((normal, float(np.dot(p0, normal)) + float(pushes[t, side])))
        updated = []
        valid = True
        for i in range(4):
            n1, d1 = lines[(i - 1) % 4]
            n2, d2 = lines[i]
            system = np.vstack((n1, n2))
            if abs(float(np.linalg.det(system))) < 0.20:
                valid = False
                break
            updated.append(np.linalg.solve(system, np.array([d1, d2], np.float32)))
        if valid:
            candidate = np.asarray(updated, np.float32)
            if valid_quad(candidate):
                output[t] = candidate
    return output


def _estimate_from_mask_edges(sm, hm, template_quad, margin, width, height):
    """Fallback alignment of ``template_quad`` onto unclipped, unoccluded edges of ``sm``."""
    vis_sm = sm & (1 - hm)
    if int(vis_sm.sum()) < 800:
        return None
    x, y, bw, bh = cv2.boundingRect(vis_sm)
    if bw < 16 or bh < 16:
        return None
    top_ok = (y >= margin) and (
        np.count_nonzero(hm[max(0, y - 4) : min(height, y + 20), x : x + bw]) < 0.05 * bw * 24
    )
    bot_ok = (y + bh <= height - margin) and (
        np.count_nonzero(hm[max(0, y + bh - 20) : min(height, y + bh + 4), x : x + bw])
        < 0.05 * bw * 24
    )
    left_ok = (x >= margin) and (
        np.count_nonzero(hm[y : y + bh, max(0, x - 4) : min(width, x + 20)]) < 0.05 * bh * 24
    )
    right_ok = (x + bw <= width - margin) and (
        np.count_nonzero(hm[y : y + bh, max(0, x + bw - 20) : min(width, x + bw + 4)])
        < 0.05 * bh * 24
    )
    if not (top_ok or bot_ok) or not (left_ok or right_ok):
        return None
    scale = 1.0
    tmpl_span_x = float(template_quad[:, 0].max() - template_quad[:, 0].min())
    tmpl_span_y = float(template_quad[:, 1].max() - template_quad[:, 1].min())
    if left_ok and right_ok and tmpl_span_x > 8:
        scale = (bw + 8.0) / tmpl_span_x
    elif top_ok and bot_ok and tmpl_span_y > 8:
        scale = (bh + 8.0) / tmpl_span_y
    scale = float(np.clip(scale, 0.65, 1.45))
    scaled = (template_quad - template_quad.mean(axis=0)) * scale + template_quad.mean(axis=0)
    dx = (
        (x - 4.0) - float(scaled[:, 0].min())
        if left_ok
        else (x + bw + 4.0) - float(scaled[:, 0].max())
    )
    dy = (
        (y - 4.0) - float(scaled[:, 1].min())
        if top_ok
        else (y + bh + 4.0) - float(scaled[:, 1].max())
    )
    candidate = scaled + np.array([dx, dy], np.float32)
    return candidate if valid_quad(candidate) else None


def estimate_geometry(
    points, visibility, reference, quad, hand=None, border=None, screens=None
):
    frames = visibility.shape[0]
    accepted = (visibility > 0.5) & np.isfinite(points).all(axis=2)
    quad = np.asarray(quad, dtype=np.float32)
    corner_track = np.full((frames, 4, 2), np.nan, dtype=np.float32)
    corner_track[reference] = quad

    dilated_hands = None
    if hand is not None:
        dilated_hands = np.empty_like(hand, dtype=np.uint8)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
        for index, xy in enumerate(points):
            dil = cv2.dilate((hand[index] > 127).astype(np.uint8), kernel)
            dilated_hands[index] = dil
            h, w = dil.shape
            x, y = np.rint(np.nan_to_num(xy, nan=-1)).astype(int).T
            inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
            accepted[index] &= inside & (dil[y.clip(0, h - 1), x.clip(0, w - 1)] == 0)

    # When SAM 2.1 screen masks are available, extract drift-free circumscribed quads
    # on clean (unclipped, unoccluded) frames and map custom pin offsets consistently.
    clean_anchors = {reference: quad}
    if screens is not None and len(screens) == frames:
        h, w = screens[0].shape[:2]
        margin = max(4, round(min(h, w) * 0.004))
        # Mapping from canonical reference mask quad -> user/anchor ``quad``
        ref_canonical = None
        if screens[reference].any():
            try:
                _, _, ref_canonical, _ = _circumscribed_bezel_quad(screens[reference], bleed=4.0)
            except ValueError:
                ref_canonical = None
        if ref_canonical is not None and not valid_quad(ref_canonical):
            ref_canonical = None

        raw_clean = {}
        for t in range(frames):
            sm = (screens[t] > 127).astype(np.uint8)
            area = int(sm.sum())
            if area < max(512, int(0.002 * h * w)):
                continue
            x, y, bw, bh = cv2.boundingRect(sm)
            if x < margin or y < margin or x + bw > w - margin or y + bh > h - margin:
                continue
            if dilated_hands is not None:
                if np.count_nonzero(sm & (dilated_hands[t] > 0)) / area > 0.015:
                    continue
            try:
                _, _, q_t, solidity = _circumscribed_bezel_quad(screens[t], bleed=4.0)
            except ValueError:
                continue
            if solidity >= 0.92 and valid_quad(q_t):
                mapped = (
                    _quad_at(quad, cv2.getPerspectiveTransform(ref_canonical, q_t))
                    if ref_canonical is not None
                    else q_t
                )
                if valid_quad(mapped):
                    raw_clean[t] = mapped

        if len(raw_clean) >= 3:
            c_indices = sorted(raw_clean.keys())
            c_areas = np.array([cv2.contourArea(raw_clean[i]) for i in c_indices], np.float32)
            med_areas = median_filter(c_areas, size=min(9, len(c_areas)), mode="nearest")
            for idx, area, med_a in zip(c_indices, c_areas, med_areas):
                if 0.84 <= area / max(float(med_a), 1.0) <= 1.16:
                    clean_anchors[idx] = raw_clean[idx]
        else:
            clean_anchors.update(raw_clean)
        clean_anchors[reference] = quad

        for idx, anchor_quad in clean_anchors.items():
            corner_track[idx] = anchor_quad

        anchor_list = np.array(sorted(clean_anchors.keys()), dtype=int)
        for t in range(frames):
            if t in clean_anchors:
                continue
            pos = int(np.searchsorted(anchor_list, t))
            left_idx = int(anchor_list[pos - 1]) if pos > 0 else None
            right_idx = int(anchor_list[pos]) if pos < len(anchor_list) else None

            estimates = []
            weights = []
            for anc_idx in (left_idx, right_idx):
                if anc_idx is None:
                    continue
                sel = accepted[t] & accepted[anc_idx]
                org, dst = points[anc_idx, sel], points[t, sel]
                if border is not None and np.count_nonzero(border[sel]) >= 8:
                    edge = border[sel]
                    org, dst = org[edge], dst[edge]
                proj = _solve_pair_transform(
                    org, dst, clean_anchors[anc_idx], allow_homography=(abs(t - anc_idx) <= 15)
                )
                if proj is not None:
                    estimates.append(proj)
                    weights.append(1.0 / max(1, abs(t - anc_idx)))

            if estimates:
                w_arr = np.asarray(weights, np.float32)
                w_arr /= w_arr.sum()
                blended = sum(w_i * est for w_i, est in zip(w_arr, estimates))
                if valid_quad(blended):
                    corner_track[t] = blended
                    continue

            # Secondary fallback using unoccluded visible edges of screens[t]
            nearest_anc = int(anchor_list[np.argmin(np.abs(anchor_list - t))])
            sm = (screens[t] > 127).astype(np.uint8)
            hm = dilated_hands[t] if dilated_hands is not None else np.zeros_like(sm)
            edge_est = _estimate_from_mask_edges(
                sm, hm, clean_anchors[nearest_anc], margin, w, h
            )
            if edge_est is not None:
                corner_track[t] = edge_est
    else:
        # Pure point-tracking mode (used when screens is None, e.g., unit tests)
        for index, xy in enumerate(points):
            if index == reference:
                continue
            selected = accepted[index] & accepted[reference]
            origin, target = points[reference, selected], xy[selected]
            if border is not None and np.count_nonzero(border[selected]) >= 8:
                edge = border[selected]
                origin, target = origin[edge], target[edge]
            proj = _solve_pair_transform(origin, target, quad, allow_homography=True)
            if proj is not None:
                corner_track[index] = proj

    good = np.flatnonzero(np.isfinite(corner_track).all(axis=(1, 2)))
    missing = np.flatnonzero(~np.isfinite(corner_track).all(axis=(1, 2)))
    if len(good) == 1:
        corner_track[missing] = corner_track[good[0]]
    elif len(missing):
        interpolator = CubicSpline(good, corner_track[good], axis=0, bc_type="natural")
        for index, candidate in zip(missing, interpolator(missing.clip(good[0], good[-1]))):
            nearest = good[np.argmin(abs(good - index))]
            corner_track[index] = candidate if valid_quad(candidate) else corner_track[nearest]

    if screens is not None and len(screens) == frames:
        corner_track = _despike_and_smooth(corner_track, smooth_window=9)
        corner_track = _enforce_visible_screen_coverage(corner_track, screens, hand=hand)
        corner_track[reference] = clean_anchors[reference]

    return corner_track, accepted


def edit_trajectory(corners, overrides, reference, smooth):
    original = np.asarray(corners, dtype=np.float32)
    n = len(original)
    output = _despike_and_smooth(original, smooth_window=int(smooth)) if int(smooth) >= 3 else original.copy()
    keys = {
        int(i): np.asarray(quad, dtype=np.float32)
        for i, quad in overrides.items()
        if 0 <= int(i) < n and valid_quad(quad)
    }
    keys.setdefault(reference, original[reference])
    indices = sorted({0, n - 1} | keys.keys())
    if len(indices) > 1:
        delta = np.stack([keys.get(i, output[i]) - output[i] for i in indices])
        corrections = CubicSpline(indices, delta, axis=0, bc_type="natural")(np.arange(n))
        output = np.stack(
            [quad if valid_quad(quad) else output[i] for i, quad in enumerate(output + corrections)]
        )
    for index, quad in keys.items():
        output[index] = quad
    return output.astype(np.float32)


def matrices(corners, reference):
    return np.stack([cv2.getPerspectiveTransform(corners[reference], quad) for quad in corners])


def track_points(reader, query, reference, path, device, progress, cancel):
    """Track from the same clean reference across the whole clip."""
    import torch
    from cotracker.predictor import CoTrackerPredictor

    model = (
        CoTrackerPredictor(checkpoint=str(path), offline=True, window_len=60, v2=False)
        .to(device)
        .eval()
    )
    total = reader.metadata.frame_count
    tracks = np.zeros((total, len(query), 2), dtype=np.float32)
    visible = np.zeros((total, len(query)), dtype=bool)
    h, w = reader.metadata.height, reader.metadata.width
    target_w, target_h = min(w, 640), min(h, 480)
    scale = np.array([target_w / w, target_h / h], dtype=np.float32)
    seeds = query * scale

    def read_frame(index):
        check_cancel(cancel)
        return cv2.resize(
            reader.read_frame(index)[:, :, :3], (target_w, target_h), interpolation=cv2.INTER_AREA
        )

    anchor = read_frame(reference)

    def predict(indices, anchor_time, backward):
        frames = np.empty((len(indices), target_h, target_w, 3), dtype=np.uint8)
        for offset, index in enumerate(indices):
            frames[offset] = anchor if index == reference else read_frame(index)
        check_cancel(cancel)
        video = torch.from_numpy(frames).permute(0, 3, 1, 2)[None].to(device, dtype=torch.float32)
        queries = np.column_stack((np.full(len(seeds), anchor_time, dtype=np.float32), seeds))
        prediction, confidence = model(
            video, queries=torch.from_numpy(queries)[None].to(device), backward_tracking=backward
        )
        check_cancel(cancel)
        return prediction[0].float().cpu().numpy() / scale, confidence[0].cpu().numpy() > 0.5

    if total <= 180:
        progress("CoTracker3 全片离线轨迹", 0, total)
        tracks, visible = predict(range(total), reference, reference > 0)
        progress("CoTracker3 全片离线轨迹", total, total)
    else:
        done = 1
        step = 59 if device == "cuda" else 29
        for order in (range(reference + 1, total), range(reference - 1, -1, -1)):
            for start in range(0, len(order), step):
                indices = list(order[start : start + step])
                predicted, flags = predict([reference, *indices], 0, False)
                tracks[indices], visible[indices] = predicted[1:], flags[1:]
                done += len(indices)
                progress("CoTracker3 参考帧锚定轨迹", done, total)

    tracks[reference], visible[reference] = query, True
    return tracks, visible
