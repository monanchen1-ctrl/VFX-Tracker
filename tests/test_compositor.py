from dataclasses import replace
import numpy as np
from vfx_tracker.compositor import compose
from vfx_tracker.config import BackgroundMode, CompositionSettings, FitMode, Mode, RegionAction

RED = [220, 20, 10]
GREEN = [0, 255, 0]
BLUE = [0, 40, 240]


def cfg(mode=Mode.CUTOUT, **kwargs):
    return replace(CompositionSettings(mode=mode, feather=0, insert_feather=0, choke=0), **kwargs)


def frame():
    return np.full((5, 5, 3), RED, np.uint8)


def masks():
    screen = np.zeros((5, 5), np.uint8)
    screen[2, 2] = 255
    obj = np.zeros((5, 5), np.uint8)
    obj[1:4, 1:4] = 255
    hand = np.zeros((5, 5), np.uint8)
    hand[2, 2] = 255
    return screen, obj, hand


def test_cutout_keep_background_green_region_and_hand_foreground():
    screen, _, hand = masks()
    hand[2, 2] = 0
    hand[2, 1] = 255
    screen[2, 1:3] = 255
    out = compose(
        frame(), cfg(region_action=RegionAction.GREEN), screen_mask=screen, hand_mask=hand
    )
    assert out[2, 2].tolist() == GREEN + [255]
    assert out[2, 1].tolist() == RED + [255]
    assert out[0, 0].tolist() == RED + [255]


def test_cutout_keep_background_transparent_region_and_mp4_flatten():
    screen, _, _ = masks()
    setting = cfg(region_action=RegionAction.TRANSPARENT)
    alpha = compose(frame(), setting, screen_mask=screen, transparent=True)
    flat = compose(frame(), setting, screen_mask=screen, transparent=False)
    assert alpha[2, 2, 3] == 0 and alpha[0, 0].tolist() == RED + [255]
    assert flat[2, 2].tolist() == GREEN + [255]


def test_cutout_keep_selection_green_and_transparent_background():
    screen, obj, _ = masks()
    green = compose(
        frame(),
        cfg(background=BackgroundMode.GREEN, region_action=RegionAction.KEEP_SELECTION),
        screen_mask=screen,
        object_mask=obj,
    )
    clear = compose(
        frame(),
        cfg(background=BackgroundMode.TRANSPARENT, region_action=RegionAction.KEEP_SELECTION),
        screen_mask=screen,
        object_mask=obj,
        transparent=True,
    )
    assert green[0, 0].tolist() == GREEN + [255] and green[2, 2].tolist() == RED + [255]
    assert clear[0, 0, 3] == 0 and clear[2, 2].tolist() == RED + [255]


def test_combination_e_transparent_outer_envelope_and_green_selected_region():
    screen, obj, _ = masks()
    out = compose(
        frame(),
        cfg(background=BackgroundMode.TRANSPARENT, region_action=RegionAction.GREEN),
        screen_mask=screen,
        object_mask=obj,
        transparent=True,
    )
    assert out[0, 0, 3] == 0
    assert out[1, 1].tolist() == RED + [255]
    assert out[2, 2].tolist() == GREEN + [255]


def test_non_keep_background_falls_back_to_selected_envelope_without_object():
    screen, _, _ = masks()
    out = compose(
        frame(),
        cfg(background=BackgroundMode.TRANSPARENT, region_action=RegionAction.GREEN),
        screen_mask=screen,
        transparent=True,
    )
    assert out[0, 0, 3] == 0 and out[2, 2].tolist() == GREEN + [255]


def pip(background, transparent=True, hand=None):
    screen, obj, _ = masks()
    screen[1:4, 1:4] = 255
    insert = np.full((3, 3, 4), BLUE + [255], np.uint8)
    corners = np.array([[1, 1], [3, 1], [3, 3], [1, 3]], np.float32)
    return compose(
        frame(),
        cfg(Mode.PICTURE_IN_PICTURE, background=background, fit=FitMode.STRETCH),
        object_mask=obj,
        screen_mask=screen,
        hand_mask=hand,
        insert=insert,
        corners=corners,
        transparent=transparent,
    )


def test_picture_in_picture_keep_green_and_transparent_backgrounds():
    keep = pip(BackgroundMode.KEEP_BG)
    green = pip(BackgroundMode.GREEN)
    clear = pip(BackgroundMode.TRANSPARENT)
    assert keep[0, 0].tolist() == RED + [255] and keep[2, 2].tolist() == BLUE + [255]
    assert green[0, 0].tolist() == GREEN + [255] and green[2, 2].tolist() == BLUE + [255]
    assert clear[0, 0, 3] == 0 and clear[1, 1, :3].tolist() == BLUE


def test_picture_in_picture_hand_is_always_foreground():
    hand = np.zeros((5, 5), np.uint8)
    hand[2, 2] = 255
    out = pip(BackgroundMode.TRANSPARENT, hand=hand)
    assert out[2, 2].tolist() == RED + [255]


def test_insert_feather_changes_quad_edge_without_dark_halo():
    source = np.full((64, 64, 3), RED, np.uint8)
    insert = np.full((32, 32, 4), BLUE + [255], np.uint8)
    screen = np.zeros((64, 64), np.uint8)
    screen[12:52, 12:52] = 255
    corners = np.array([[12, 12], [51, 12], [51, 51], [12, 51]], np.float32)
    sharp = compose(
        source,
        cfg(Mode.PICTURE_IN_PICTURE, insert_feather=0),
        screen_mask=screen,
        insert=insert,
        corners=corners,
    )
    soft = compose(
        source,
        cfg(Mode.PICTURE_IN_PICTURE, insert_feather=9),
        screen_mask=screen,
        insert=insert,
        corners=corners,
    )
    assert np.mean(np.abs(soft[12:20, 20:44].astype(int) - sharp[12:20, 20:44].astype(int))) > 5
    assert soft[..., :3].min() >= min(source.min(), insert[..., :3].min())


def test_strict_pip_fills_screen_beyond_quad_and_keeps_occlusion():
    screen = np.zeros((32, 44), np.uint8)
    screen[4:27, 5:40] = 255
    source = np.full((*screen.shape, 3), RED, np.uint8)
    insert = np.full((12, 16, 4), BLUE + [255], np.uint8)
    hand = np.zeros_like(screen)
    hand[11:16, 32:37] = 255
    corners = np.array([[10, 8], [34, 8], [34, 21], [10, 21]], np.float32)
    output = compose(
        source,
        cfg(Mode.PICTURE_IN_PICTURE),
        screen_mask=screen,
        hand_mask=hand,
        insert=insert,
        corners=corners,
    )
    occupied = (screen > 0) & (hand == 0)
    assert np.all(output[occupied, :3] == BLUE)
    assert np.all(output[~occupied, :3] == RED)
