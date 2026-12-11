from threading import Event
from time import monotonic

import numpy as np
from PySide6.QtCore import QThread, Signal

from ..ai.model_manager import Cancelled, check_cancel
from ..ai.pipeline import run_hand_detection, run_tracking, selected_region_layer
from ..ai.reference_matcher import match_reference_image
from ..ai.sam2_engine import predict_frame
from ..compositor.engine import compose
from ..config import Layer, Mode, RegionAction, SamVariant
from ..media.exporter import ExportCancelled, VideoExporter
from ..media.reader import MediaScanCancelled, VideoReader


class Worker(QThread):
    progress = Signal(str, int, int)

    def __init__(self, operation, parent=None):
        super().__init__(parent)
        self.operation = operation
        self.cancel = Event()
        self.result = None
        self.error = None
        self.cancelled = False

    def run(self):
        try:
            self.result = self.operation(self.progress.emit, self.cancel)
        except (Cancelled, ExportCancelled, MediaScanCancelled):
            self.cancelled = True
        except Exception as error:
            self.error = str(error)


class SingleFramePromptWorker(Worker):
    def __init__(
        self,
        engine,
        frame,
        image_key,
        prompt,
        parent=None,
        *,
        variant=SamVariant.AUTO,
        seed_mask=None,
    ):
        super().__init__(
            lambda progress, cancel: predict_frame(
                engine,
                frame,
                image_key,
                prompt,
                progress,
                cancel,
                variant=variant,
                seed_mask=seed_mask,
            ),
            parent,
        )


class ReferenceMatchWorker(Worker):
    def __init__(self, source, path, index, parent=None, *, mark_color=None):
        def match(progress, cancel):
            with source.fork(cancel=cancel) as reader:
                return match_reference_image(
                    reader,
                    path,
                    current_frame=index,
                    progress=progress,
                    cancel=cancel,
                    mark_color=mark_color,
                )

        super().__init__(match, parent)


class ModelDownloadWorker(Worker):
    file_completed = Signal(str)

    def __init__(self, manager, files, parent=None):
        self.current_file = files[0].name

        def download(progress, cancel):
            for file in files:
                self.current_file = file.name
                manager.ensure(file, progress, cancel)
                self.file_completed.emit(file.name)

        super().__init__(download, parent)


class HandDetectionWorker(Worker):
    def __init__(self, engine, state, cache, source, parent=None):
        def scan(progress, cancel):
            with source.fork(cancel=cancel) as reader:
                return run_hand_detection(engine, reader, state, cache, progress, cancel)

        super().__init__(scan, parent)


class FullTrackingPipelineWorker(Worker):
    def __init__(self, engine, state, cache, parent=None, *, source=None, screen_only=False):
        def track(progress, cancel):
            import torch

            device = engine.device()
            last_sample = 0.0
            status = "CPU"

            def track_progress(stage, current, total):
                nonlocal last_sample, status
                now = monotonic()
                if device == "cuda" and now - last_sample >= 0.25:
                    allocated = torch.cuda.memory_allocated() / (1024**2)
                    capacity = torch.cuda.get_device_properties(0).total_memory / (1024**2)
                    status = f"CUDA · 显存 {allocated:.0f}/{capacity:.0f} MiB"
                    last_sample = now
                progress(f"{stage}  |  {status}", current, total)

            with (
                source.fork(cancel=cancel)
                if source is not None
                else VideoReader(state.source, exact_index=True, cancel=cancel)
            ) as reader:
                return run_tracking(
                    engine, reader, state, cache, track_progress, cancel, screen_only=screen_only
                )

        super().__init__(track, parent)


def render_frame(
    reader,
    insert_reader,
    state,
    cache,
    trajectory,
    index,
    transparent,
    mask_overrides=None,
    *,
    corners_override=None,
):
    frame = reader.read_frame(index)
    masks = {} if cache is None else cache.masks
    frame_masks = {layer: masks[layer][index] for layer in Layer if layer in masks}
    if mask_overrides is not None:
        frame_masks.update(mask_overrides)
    corners = corners_override
    if corners is None and trajectory is not None:
        corners = trajectory[index]
    insert = None
    if (
        state.composition.mode == Mode.PICTURE_IN_PICTURE
        and insert_reader is not None
        and corners is not None
    ):
        insert = insert_reader.frame_at_time(
            reader.timestamp(index), state.time_strategy, state.offset_seconds
        )
    object_mask = frame_masks.get(Layer.OBJECT)
    screen_mask = frame_masks.get(Layer.SCREEN)
    if state.composition.mode == Mode.CUTOUT:
        selected = frame_masks.get(selected_region_layer(state, cache))
        if state.composition.region_action == RegionAction.KEEP_SELECTION:
            object_mask = selected
        else:
            screen_mask = selected
    return compose(
        frame,
        state.composition,
        object_mask=object_mask,
        screen_mask=screen_mask,
        hand_mask=frame_masks.get(Layer.HAND),
        insert=insert,
        corners=corners,
        transparent=transparent,
    )


class ExportWorker(Worker):
    def __init__(self, state, path, cache, trajectory, parent=None, *, source=None, insert=None):
        def export(progress, cancel):
            with (
                source.fork(cancel=cancel)
                if source is not None
                else VideoReader(state.source, exact_index=True, cancel=cancel)
            ) as reader:
                insert_reader = (
                    insert.fork(cancel=cancel)
                    if insert is not None
                    else VideoReader(state.insert, exact_index=True, cancel=cancel)
                    if state.insert
                    else None
                )
                start = monotonic()
                count = reader.metadata.frame_count

                def frames():
                    for index in range(count):
                        check_cancel(cancel)
                        yield np.ascontiguousarray(
                            render_frame(
                                reader,
                                insert_reader,
                                state,
                                cache,
                                trajectory,
                                index,
                                state.export.format.transparent,
                            )
                        )

                def update(done):
                    fps = done / max(0.001, monotonic() - start)
                    eta = (count - done) / fps
                    progress(f"渲染导出 · {fps:.1f} FPS · 剩余约 {eta:.0f} 秒", done, count)

                try:
                    result = VideoExporter().export(
                        frames,
                        path,
                        fps=reader.metadata.fps,
                        format=state.export.format,
                        source_audio=state.source,
                        insert_audio=state.insert or None,
                        audio_strategy=state.export.audio,
                        source_volume=state.export.source_volume,
                        insert_volume=state.export.insert_volume,
                        crf=state.export.crf,
                        progress=update,
                        cancel=cancel,
                    )
                    if result.cancelled:
                        raise Cancelled("导出已取消")
                    return result.output_path
                finally:
                    if insert_reader is not None:
                        insert_reader.close()

        super().__init__(export, parent)
