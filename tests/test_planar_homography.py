import cv2
import numpy as np
from types import SimpleNamespace

from vfx_tracker.ai.planar_tracker import (
    edit_trajectory,
    estimate_geometry,
    fit_corners,
    matrices,
    repair_reference_corners,
    sample_points,
    track_points,
)


def test_occlusion_and_locked_frames():
    x, y = np.meshgrid(np.linspace(25, 175, 12), np.linspace(20, 115, 10))
    origin = np.column_stack((x.ravel(), y.ravel())).astype(np.float32)
    quad = np.array([[20, 15], [180, 15], [180, 120], [20, 120]], np.float32)
    track, expected, hand, visibility = [], [], [], []
    for step in range(9):
        transform = np.array(
            [[1, 0.004 * step, 2 * step], [-0.003 * step, 1, 1.1 * step], [0.000025 * step, 0, 1]]
        )
        xy = cv2.perspectiveTransform(origin[None], transform)[0]
        expected.append(cv2.perspectiveTransform(quad[None], transform)[0])
        mask = np.zeros((180, 240), np.uint8)
        flags = np.ones(len(xy), bool)
        if step:
            # Occlude over half the points while retaining the two outside edges.
            mask[:, 59 + step : 146 + step] = 255
            moved = (xy[:, 0] >= 59 + step) & (xy[:, 0] < 146 + step)
            xy[moved] += [1, 16]
            flags[4::11] = False
            xy[4::11] += [12, 3]
        track.append(xy)
        visibility.append(flags)
        hand.append(mask)
    predicted, accepted = estimate_geometry(
        np.array(track), np.array(visibility), 0, quad, np.array(hand)
    )
    assert np.linalg.norm(predicted - expected, axis=2).max() < 1.5
    assert accepted[4].sum() < origin.shape[0] / 2
    correction = predicted[4] + [3, 2]
    edited = edit_trajectory(predicted, {4: correction}, 0, 5)
    np.testing.assert_allclose(edited[4], correction)
    np.testing.assert_allclose(edited[0], quad)
    np.testing.assert_allclose(
        cv2.perspectiveTransform(quad[None], matrices(edited, 0)[4])[0], correction
    )


def test_fit_corners_orders_vertices():
    expected = np.array([[18, 20], [113, 12], [101, 88], [28, 94]], np.int32)
    mask = cv2.fillConvexPoly(np.zeros((120, 130), np.uint8), expected, 255)
    np.testing.assert_allclose(fit_corners(mask), expected, atol=2)


def test_bezel_edges_reconstruct_corner_hidden_by_hand_without_changing_mask():
    outline = np.array(
        [
            [1602, 608],
            [876, 669],
            [844, 1124],
            [1347, 1081],
            [1237, 963],
            [1234, 943],
            [1270, 920],
            [1356, 937],
            [1405, 968],
            [1516, 1011],
            [1568, 1010],
            [1544, 894],
            [1457, 812],
            [1426, 823],
            [1383, 877],
            [1353, 897],
            [1325, 898],
            [1299, 874],
            [1380, 732],
            [1530, 649],
            [1611, 646],
        ],
        np.int32,
    )
    mask = cv2.fillPoly(np.zeros((1440, 2560), np.uint8), [outline], 255)
    before = mask.copy()
    corners = fit_corners(mask)
    np.testing.assert_allclose(corners[2], [1709, 1049], atol=12)
    np.testing.assert_array_equal(mask, before)
    assert mask[1049, 1709] == 0
    assert repair_reference_corners(mask, corners + 10) is None


def test_narrow_inlier_span_uses_similarity(monkeypatch):
    quad = np.array([[10, 10], [200, 10], [200, 115], [10, 115]], np.float32)
    cells = np.array([(x, y) for x in range(20, 60, 10) for y in (20, 46, 77, 102)], np.float32)
    shifted = cells + [4, -7]
    unreliable = np.array([[1, 0.14, 4], [0, 1, -7], [0, 0, 1]], np.float64)
    monkeypatch.setattr(
        cv2, "findHomography", lambda *args: (unreliable, np.ones((len(cells), 1), np.uint8))
    )
    track, _ = estimate_geometry(
        np.stack((cells, shifted)).astype(np.float32), np.ones((2, len(cells))), 0, quad
    )
    np.testing.assert_allclose(track[1], quad + [4, -7], atol=1e-3)


def test_sampling_favors_bezel_excluding_hand_and_display_interior():
    rng = np.random.default_rng(2)
    image = rng.integers(0, 255, (150, 220, 3), np.uint8)
    screen = np.zeros((150, 220), np.uint8)
    screen[35:115, 45:175] = 255
    hand = np.zeros_like(screen)
    hand[:, 140:] = 255
    points, ring = sample_points(image, screen, hand)
    assert ring.mean() >= 0.8
    assert np.all(points[:, 0] < 140)
    x, y = points[ring].T
    assert not np.any((x > 51) & (x < 169) & (y > 41) & (y < 109))


def test_offline_tracking_anchors_every_chunk_to_clean_reference(monkeypatch):
    import cotracker.predictor
    import torch

    calls = []

    class OfflineModel:
        def __init__(self, **options):
            assert options["offline"] and options["window_len"] == 60

        def to(self, device):
            return self

        def eval(self):
            return self

        def __call__(self, video, queries, backward_tracking):
            calls.append((video[0, :, 0, 0, 0].tolist(), queries.clone(), backward_tracking))
            shape = (1, video.shape[1], queries.shape[1])
            return torch.full((*shape, 2), 7.0), torch.ones(shape)

    class Reader:
        metadata = SimpleNamespace(width=12, height=12, frame_count=51)

        def read_frame(self, index):
            return np.full((12, 12, 3), index, np.uint8)

    monkeypatch.setattr(cotracker.predictor, "CoTrackerPredictor", OfflineModel)
    query = np.array([[4, 6], [3, 5]], np.float32)
    reader = Reader()
    track_points(reader, query, 25, "unused", "cpu", lambda *args: None, None)
    frames, seeds, backward = calls.pop()
    assert frames == list(range(51)) and backward
    assert seeds[0, :, 0].tolist() == [25, 25]
    reader.metadata.frame_count = 188
    track_points(reader, query, 42, "unused", "cpu", lambda *args: None, None)
    assert len(calls) > 2
    for frames, seeds, backward in calls:
        assert frames[0] == 42 and not backward and seeds[0, :, 0].tolist() == [0, 0]
        np.testing.assert_array_equal(seeds[0, :, 1:].numpy(), query)
