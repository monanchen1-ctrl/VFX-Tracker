import cv2
import numpy as np

from .model_manager import check_cancel


def guided_alpha(rgb, mask, radius=6):
    if not mask.any() or mask.min() == 255:
        return mask.copy()
    guide = cv2.cvtColor(rgb[:, :, :3], cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    alpha = mask.astype(np.float32) / 255
    kernel = (radius * 2 + 1, radius * 2 + 1)

    def mean(value):
        return cv2.blur(value, kernel)

    mean_i, mean_a = mean(guide), mean(alpha)
    coefficient = (mean(guide * alpha) - mean_i * mean_a) / (
        mean(guide * guide) - mean_i**2 + 0.001
    )
    intercept = mean_a - coefficient * mean_i
    return np.rint(np.clip(mean(coefficient) * guide + mean(intercept), 0, 1) * 255).astype(
        np.uint8
    )


def refine_layer(reader, masks, reference, model, device, label, progress, cancel):
    if model is None:
        for index in range(len(masks)):
            check_cancel(cancel)
            masks[index] = guided_alpha(reader.read_frame(index), masks[index])
            progress(label, index + 1, len(masks))
        return

    import torch
    from matanyone2 import InferenceCore
    from omegaconf import OmegaConf

    seeded = np.flatnonzero(np.any(masks, axis=(1, 2)))
    if not len(seeded):
        return
    start = int(seeded[np.argmin(abs(seeded - reference))])
    cfg = OmegaConf.create(OmegaConf.to_container(model.cfg, resolve=True))
    cfg.max_internal_size = -1
    limit = 720 if device == "cuda" else 480
    done = 0
    for indices in (range(start, int(seeded[-1]) + 1), range(start, int(seeded[0]) - 1, -1)):
        processor = None
        for index in indices:
            check_cancel(cancel)
            if not masks[index].any():
                processor = None
            else:
                rgb = np.ascontiguousarray(reader.read_frame(index)[:, :, :3])
                h, w = rgb.shape[:2]
                scale = min(1, limit / min(h, w), 1280 / max(h, w))
                size = (max(1, round(w * scale)), max(1, round(h * scale)))
                if size != (w, h):
                    rgb = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
                image = torch.from_numpy(rgb).permute(2, 0, 1).to(device, dtype=torch.float32) / 255
                if processor is None:
                    processor = InferenceCore(model, cfg=cfg, device=device)
                    resized = cv2.resize(masks[index], size, interpolation=cv2.INTER_NEAREST)
                    seed = torch.from_numpy(resized).to(device, dtype=torch.float32)
                    processor.step(image, seed, objects=[1])
                    prediction = processor.step(image, first_frame_pred=True)
                else:
                    prediction = processor.step(image)
                if index != start or indices.step > 0:
                    alpha = processor.output_prob_to_mask(prediction).float().cpu().numpy()
                    alpha = cv2.resize(alpha, (w, h), interpolation=cv2.INTER_LINEAR)
                    support = cv2.dilate(
                        (masks[index] > 127).astype(np.uint8), np.ones((25, 25), np.uint8)
                    )
                    masks[index] = np.rint(np.clip(alpha, 0, 1) * support * 255).astype(np.uint8)
            done += int(index != start or indices.step > 0)
            progress(label, done, len(masks))
