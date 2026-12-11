from types import SimpleNamespace

import numpy as np
import torch

from vfx_tracker.ai.model_manager import ModelManager, SAM_LARGE, SAM_SMALL
from vfx_tracker.ai.sam2_engine import propagate_layer
from vfx_tracker.config import Prompt, SamVariant


def test_exact_mask_has_priority_and_reverse_starts_with_clean_memory():
    class Reader:
        metadata = SimpleNamespace(frame_count=5, height=20, width=24)

        def read_frame(self, index):
            return np.full((20, 24, 3), index, np.uint8)

    class Predictor:
        image_size, max_obj_ptrs_in_encoder, num_maskmem = 32, 4, 2

        def init_state(self, path, **options):
            return {"cached_features": {}, "output_dict_per_obj": {}, "frames_tracked_per_obj": {}}

        def add_new_mask(self, state, frame_idx, obj_id, mask):
            self.seed = (frame_idx, obj_id, mask)
            state["output_dict_per_obj"][0] = {"non_cond_frame_outputs": {}}
            state["frames_tracked_per_obj"][0] = {}

        def propagate_in_video(self, state, start_frame_idx, reverse):
            history = state["output_dict_per_obj"][0]["non_cond_frame_outputs"]
            directional = state["frames_tracked_per_obj"][0]
            assert not history and not directional
            for index in (
                range(start_frame_idx - 1, -1, -1) if reverse else range(start_frame_idx, 5)
            ):
                history[index] = "directional-output"
                directional[index] = reverse
                yield index, [1], torch.ones((1, 1, 20, 24))

    model = Predictor()
    mask = np.zeros((20, 24), np.uint8)
    mask[4:17, 8:16] = 255
    result = propagate_layer(
        model,
        Reader(),
        {2: Prompt((8, 4, 16, 17))},
        2,
        "seed",
        lambda *args: None,
        None,
        seed_masks={2: mask},
    )
    assert model.seed[:2] == (2, 1)
    np.testing.assert_array_equal(model.seed[2], mask > 127)
    np.testing.assert_array_equal(result[2], mask)
    assert np.all(result[[0, 1, 3, 4]] == 255)


def test_auto_sam_selects_local_large_and_falls_back_to_small(tmp_path, monkeypatch):
    manager = ModelManager(tmp_path)
    assert manager.select_sam(SamVariant.AUTO) == SAM_SMALL
    monkeypatch.setattr(manager, "_right_size", lambda file: file == SAM_LARGE)
    assert manager.select_sam(SamVariant.AUTO) == SAM_LARGE
    assert manager.select_sam(SamVariant.SMALL) == SAM_SMALL
