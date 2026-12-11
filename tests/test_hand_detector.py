import cv2
import numpy as np

from vfx_tracker.ai.hand_detector import (
    _guarded_motion_assist,
    _landmark_cue_score,
    fill_hand_holes,
)


def test_small_glove_hole_filled_but_open_finger_gap_kept():
    mask = np.zeros((110, 110), dtype=np.uint8)
    mask[16:97, 14:101] = 255
    mask[40:48, 45:54] = 0
    mask[16:44, 24:30] = 0
    fill_hand_holes(mask)
    assert mask[44, 48] == 255
    assert mask[30, 27] == 0 and mask[10, 10] == 0


def scene():
    image = np.full((128, 128, 3), 70, np.uint8)
    screen = np.zeros((128, 128), np.uint8)
    screen[32:96, 32:96] = 1
    image[32:96, 32:96] = (20, 80, 180)
    return image, screen


def test_display_animation_does_not_create_motion_assistance():
    before, screen = scene()
    after = before.copy()
    after[38:90, 38:90] = (220, 30, 30)
    points = _guarded_motion_assist(
        after, cv2.cvtColor(before, cv2.COLOR_RGB2GRAY), screen, np.array([[64, 64]], np.float32)
    )
    assert points == []


def test_global_camera_change_is_rejected():
    before, screen = scene()
    after = np.roll(before, 10, axis=1)
    points = _guarded_motion_assist(
        after, cv2.cvtColor(before, cv2.COLOR_RGB2GRAY), screen, np.array([[34, 60]], np.float32)
    )
    assert points == []


def test_crossing_glove_adds_point_outside_screen_near_landmark():
    before, screen = scene()
    after = before.copy()
    cv2.rectangle(after, (20, 48), (51, 78), (8, 10, 12), -1)
    anchor = np.array([[38, 62]], np.float32)
    points = _guarded_motion_assist(after, cv2.cvtColor(before, cv2.COLOR_RGB2GRAY), screen, anchor)
    assert points
    x, y = points[0]
    assert screen[round(y), round(x)] == 0
    assert (x - anchor[0, 0]) ** 2 + (y - anchor[0, 1]) ** 2 <= 22**2


def test_local_glove_cues_rank_above_unchanged_display_landmark():
    before, screen = scene()
    after = before.copy()
    cv2.rectangle(after, (22, 48), (48, 78), (8, 10, 12), -1)
    previous = cv2.cvtColor(before, cv2.COLOR_RGB2GRAY)
    glove = _landmark_cue_score(after, previous, screen, np.array([[38, 62]], np.float32))
    display = _landmark_cue_score(after, previous, screen, np.array([[75, 62]], np.float32))
    assert glove > display + 1
