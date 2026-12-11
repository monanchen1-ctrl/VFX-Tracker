from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from ..config import ROOT, SamVariant
from .model_manager import SAM_CONFIGS, check_cancel


def _arguments(prompt):
    points = np.asarray(prompt.points, dtype=np.float32).reshape(-1, 3)
    return dict(
        point_coords=points[:, :2].copy() if len(points) else None,
        point_labels=points[:, 2].astype(np.int32) if len(points) else None,
        box=np.asarray(prompt.box, dtype=np.float32) if prompt.box is not None else None,
    )


def predict_frame(
    orchestrator,
    image,
    image_key,
    prompt,
    progress,
    cancel,
    *,
    variant=SamVariant.AUTO,
    seed_mask=None,
):
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    if not prompt.seeded and seed_mask is None:
        return np.zeros(image.shape[:2], dtype=np.uint8)
    checkpoint = orchestrator.models.select_sam(variant)
    path = orchestrator.models.ensure(checkpoint, progress, cancel)
    with orchestrator.stage(release_preview=False) as device:
        check_cancel(cancel)
        if orchestrator.preview is None or orchestrator.preview[0] != checkpoint:
            orchestrator.preview = None
            orchestrator.release()
            predictor = SAM2ImagePredictor(
                build_sam2(
                    SAM_CONFIGS[checkpoint], str(path), device=device, apply_postprocessing=False
                )
            )
            orchestrator.preview = checkpoint, predictor, None
        _, predictor, existing = orchestrator.preview
        if existing != image_key:
            predictor.set_image(np.ascontiguousarray(image[:, :, :3]))
            orchestrator.preview = checkpoint, predictor, image_key
        mask_input = None
        if seed_mask is not None:
            resized = cv2.resize(
                seed_mask.astype(np.float32) / 255, (256, 256), interpolation=cv2.INTER_AREA
            )
            mask_input = ((resized - 0.5) * 16)[None]
        masks, scores, _ = predictor.predict(
            **_arguments(prompt),
            mask_input=mask_input,
            multimask_output=seed_mask is None and prompt.box is None,
        )
        return (masks[scores.argmax()] > 0).astype(np.uint8) * 255


class SamFrames:
    def __init__(self, reader, indices, size):
        import torch

        self.reader = reader
        self.indices = indices
        self.size = size
        self.mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
        self.std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]

    def __getitem__(self, index):
        import torch

        image = self.reader.read_frame(self.indices[index])[:, :, :3]
        resized = cv2.resize(image, (self.size, self.size), interpolation=cv2.INTER_LINEAR)
        return (torch.from_numpy(resized).permute(2, 0, 1).float() / 255.0 - self.mean) / self.std


def propagate_layer(
    model, reader, prompts, reference, label, progress, cancel, *, output=None, seed_masks=None
):
    """Track both ways with per-frame prompt corrections and lazy frame decoding."""
    count = reader.metadata.frame_count
    result = (
        output
        if output is not None
        else np.zeros((count, reader.metadata.height, reader.metadata.width), dtype=np.uint8)
    )
    prompts = {i: prompt for i, prompt in prompts.items() if 0 <= i < count and prompt.seeded}
    seed_masks = {
        i: mask
        for i, mask in (seed_masks or {}).items()
        if 0 <= i < count and mask.shape == result.shape[1:] and mask.any()
    }
    keyframes = sorted(prompts.keys() | seed_masks.keys())
    if not keyframes:
        return result
    start = min(keyframes, key=lambda index: abs(index - reference))
    scratch = ROOT / ".cache"
    scratch.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=scratch) as temporary:
        first_bgr = cv2.cvtColor(reader.read_frame(start)[:, :, :3], cv2.COLOR_RGB2BGR)
        success, buffer = cv2.imencode(".jpg", first_bgr)
        if not success:
            raise OSError("无法初始化 SAM 2.1 视频帧")
        buffer.tofile(Path(temporary) / "0.jpg")
        state = model.init_state(temporary, offload_video_to_cpu=True, offload_state_to_cpu=True)
    state["images"] = SamFrames(reader, range(count), model.image_size)
    state["num_frames"] = count
    state["cached_features"].clear()
    for index in keyframes:
        check_cancel(cancel)
        if index in seed_masks:
            model.add_new_mask(state, frame_idx=index, obj_id=1, mask=(seed_masks[index] > 127))
            continue
        args = _arguments(prompts[index])
        model.add_new_points_or_box(
            state,
            frame_idx=index,
            obj_id=1,
            points=args["point_coords"],
            labels=args["point_labels"],
            box=args["box"],
            clear_old_points=True,
        )
    horizon = max(32, model.max_obj_ptrs_in_encoder + model.num_maskmem)
    done = 0
    history = state["output_dict_per_obj"][0]["non_cond_frame_outputs"]
    for reverse in (False, True):
        if reverse:
            history.clear()
            state["frames_tracked_per_obj"][0].clear()
        iterator = model.propagate_in_video(state, start_frame_idx=start, reverse=reverse)
        for index, _, logits in iterator:
            check_cancel(cancel)
            if index in seed_masks:
                result[index] = seed_masks[index]
            else:
                result[index] = (
                    (logits[0, 0] > 0).to(dtype=logits.dtype).mul_(255).byte().cpu().numpy()
                )
            history.pop(index + horizon if reverse else index - horizon, None)
            done += int(not reverse or index != start)
            progress(label, min(done, count), count)
    return result
