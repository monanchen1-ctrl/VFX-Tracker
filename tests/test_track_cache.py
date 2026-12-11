from types import SimpleNamespace

import numpy as np
import pytest

from vfx_tracker import project_state
from vfx_tracker.ai.model_manager import Cancelled
from vfx_tracker.config import Layer
from vfx_tracker.project_state import TrackCache


def test_large_masks_remain_disk_backed_after_save_and_load(tmp_path, monkeypatch):
    monkeypatch.setattr(project_state, "MASK_RAM_LIMIT", 1024)
    reader = SimpleNamespace(metadata=SimpleNamespace(frame_count=7, height=35, width=44))
    mask = TrackCache.allocate_mask(reader)
    assert isinstance(mask, np.memmap) and not mask[0].any()
    mask[4, 10:20, 12:24] = 255
    cache = TrackCache("source", {Layer.HAND: mask})
    cache.update_hand_frames()
    path = tmp_path / "大遮罩.npz"
    cache.save(path)
    reopened = TrackCache.load(path, "source")
    assert isinstance(reopened.masks[Layer.HAND], np.memmap)
    assert not reopened.masks[Layer.HAND].flags.writeable
    np.testing.assert_array_equal(reopened.masks[Layer.HAND][4], mask[4])
    np.testing.assert_array_equal(np.flatnonzero(reopened.hand_frames), [4])


def test_cancelled_cache_save_preserves_previous_file(tmp_path):
    path = tmp_path / "cache.npz"
    masks = np.zeros((3, 20, 30), dtype=np.uint8)
    TrackCache("source", {Layer.SCREEN: masks}).save(path)
    before = path.read_bytes()

    def cancelled():
        raise Cancelled("取消保存")

    with pytest.raises(Cancelled):
        TrackCache("source", {Layer.SCREEN: 255 - masks}).save(path, check=cancelled)
    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path]
