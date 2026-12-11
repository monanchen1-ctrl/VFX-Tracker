import os
from contextlib import nullcontext
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from time import monotonic, sleep

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog, QFileDialog, QMessageBox

from vfx_tracker.ai import pipeline
from vfx_tracker.ai.model_manager import CO, ModelFile, ModelManager, check_cancel
from vfx_tracker.config import (
    AudioStrategy,
    BackgroundMode,
    ExportFormat,
    Layer,
    Mode,
    Prompt,
    RegionAction,
)
from vfx_tracker.media import VideoExporter, VideoReader
from vfx_tracker.project_state import TrackCache
from vfx_tracker.ui.main_window import MainWindow
from vfx_tracker.ui.model_download import ModelDownloadDialog
from vfx_tracker.ui.workers import ExportWorker, Worker


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def wait_for_worker(app, window):
    limit = monotonic() + 12
    while window.worker is not None and monotonic() < limit:
        app.processEvents()
        sleep(0.005)
    assert window.worker is None, window.statusBar().currentMessage()


def test_window_reopens_and_exports_cached_project(app, tmp_path):
    frames = np.full((4, 32, 40, 3), (155, 33, 22), np.uint8)
    source = tmp_path / "原始 源.mp4"
    VideoExporter().export(frames, source, fps=24, format=ExportFormat.MP4, prefer_hardware=False)
    window = MainWindow()
    try:
        window.load_source(str(source))
        wait_for_worker(app, window)
        assert window.reader.metadata.frame_count == 4
        window.timeline.seek(2)
        window.set_reference()
        window.modes[Mode.CUTOUT].click()
        window.settings.region_action_combo.setCurrentIndex(
            window.settings.region_action_combo.findData(RegionAction.TRANSPARENT)
        )
        assert window.state.export.format == ExportFormat.MOV
        window.state.prompts[Layer.SCREEN][2] = Prompt(points=[(12, 12, 1)])
        screen = np.zeros((4, 32, 40), np.uint8)
        screen[:, 5:25, 5:35] = 255
        hand = np.zeros_like(screen)
        hand[:, 10:19, 16:25] = 255
        window.cache = TrackCache(masks={Layer.SCREEN: screen, Layer.HAND: hand})
        window._markers()
        path = tmp_path / "跟踪 工程.vfxproj"
        window.project_path = path
        window.save_project()
        wait_for_worker(app, window)
        window.cache = None
        window.load_project(path)
        wait_for_worker(app, window)
        assert window.cache.masks.keys() == {Layer.SCREEN, Layer.HAND}
        assert window.state.reference == 2 and window.state.current == 2
        assert window.state.prompts[Layer.SCREEN][2].seeded
        assert window.timeline.reference_frame == 2
        window.view.setCurrentIndex(2)
        window.settings.format_combo.setCurrentIndex(
            window.settings.format_combo.findData(ExportFormat.MOV)
        )
        assert window.state.export.format == ExportFormat.MOV
        window.state.export.audio = AudioStrategy.MUTE
        output = tmp_path / "挖孔.mov"
        paths = []
        window._job(
            ExportWorker(window.state, output, window.cache, None, window),
            paths.append,
            "导出",
        )
        wait_for_worker(app, window)
        assert paths == [output], window.statusBar().currentMessage()
        with VideoReader(output, exact_index=True) as rendered:
            alpha = rendered.read_frame(2)[:, :, 3]
            assert alpha[7, 7] == 0
            assert alpha[14, 21] == 255
            assert alpha[0, 0] == 255
        window.view.setCurrentIndex(1)
        window.settings.region_action_combo.setCurrentIndex(
            window.settings.region_action_combo.findData(RegionAction.KEEP_SELECTION)
        )
        window.settings.background_combo.setCurrentIndex(
            window.settings.background_combo.findData(BackgroundMode.TRANSPARENT)
        )
        assert window.cache.masks.keys() == {Layer.SCREEN, Layer.HAND}
        assert window.canvas._frame[7, 7, 3] == 255
        assert window.canvas._frame[0, 0, 3] == 0
    finally:
        window.close()


def test_cancelled_job_does_not_apply_result(app):
    window = MainWindow()
    callbacks = []

    def operation(progress, cancel):
        cancel.wait(3)
        check_cancel(cancel)
        return "late result"

    window._job(Worker(operation, window), callbacks.append, "准备")
    window.cancel_job()
    wait_for_worker(app, window)
    assert not callbacks
    assert window.statusBar().currentMessage() == "操作已取消"
    window.close()


def test_model_download_dialog_resumes_and_restarts_requested_action(app, tmp_path, monkeypatch):
    data = bytes(range(64))
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            requests.append(self.headers.get("Range"))
            self.send_response(206)
            self.send_header("Content-Range", "bytes 11-63/64")
            self.send_header("Content-Length", str(len(data) - 11))
            self.end_headers()
            self.wfile.write(data[11:])

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        window = MainWindow()
        try:
            file = ModelFile(
                "sample.bin",
                f"http://127.0.0.1:{server.server_port}/model",
                len(data),
                sha256(data).hexdigest(),
            )
            part = tmp_path / "sample.bin.part"
            part.write_bytes(data[:11])
            window.engine.models = ModelManager(tmp_path)
            monkeypatch.setattr(
                ModelDownloadDialog, "exec", lambda self: QDialog.DialogCode.Accepted
            )
            resumed = []
            assert window._wait_for_models([file], lambda: resumed.append(True))
            wait_for_worker(app, window)
            assert requests == ["bytes=11-"]
            assert (tmp_path / file.name).read_bytes() == data and not part.exists()
            assert resumed == [True]
        finally:
            window.close()
            server.shutdown()
            thread.join(timeout=2)


@pytest.mark.parametrize(
    ("mode", "label", "action", "layer"),
    [
        (Mode.CUTOUT, "抠除为绿幕", RegionAction.GREEN, Layer.SCREEN),
        (Mode.CUTOUT, "抠除为透明", RegionAction.TRANSPARENT, Layer.SCREEN),
        (Mode.CUTOUT, "保留选中物品", RegionAction.KEEP_SELECTION, Layer.OBJECT),
        (Mode.CUTOUT, "取消", None, None),
        (Mode.PICTURE_IN_PICTURE, None, None, Layer.SCREEN),
    ],
)
def test_reference_import_uses_manual_selection(
    app, tmp_path, monkeypatch, mode, label, action, layer
):
    root = Path(__file__).resolve().parents[1]
    video_file = root / "samples" / "case1_prop_screen.mp4"
    ref_file = root / "samples" / "case1_screen_ref.jpg"
    if not video_file.is_file() or not ref_file.is_file():
        pytest.skip("Optional local sample media not bundled in the open-source repository.")
    reference = str(ref_file)
    exec_dialog = QMessageBox.exec
    dialogs = []

    def select(dialog):
        title = dialog.windowTitle()
        dialogs.append((title, dialog.defaultButton().text(), {b.text() for b in dialog.buttons()}))
        button_text = "参考图 / 遮罩（自动识别框选）" if title == "选择图片用途" else label
        button = next((b for b in dialog.buttons() if b.text() == button_text), None)
        QTimer.singleShot(0, button.click if button is not None else dialog.reject)
        return exec_dialog(dialog)

    window = MainWindow()
    try:
        window.load_source(str(root / "samples" / "case1_prop_screen.mp4"))
        wait_for_worker(app, window)
        window.timeline.seek(3)
        window.modes[mode].click()
        # Start with the opposite operation for green so a stale setting cannot satisfy this case.
        initial_action = (
            RegionAction.TRANSPARENT if action == RegionAction.GREEN else RegionAction.GREEN
        )
        window.settings.region_action_combo.setCurrentIndex(
            window.settings.region_action_combo.findData(initial_action)
        )
        window.settings.format_combo.setCurrentIndex(
            window.settings.format_combo.findData(ExportFormat.MP4)
        )
        assert window.state.composition.background == BackgroundMode.KEEP_BG
        monkeypatch.setattr(QMessageBox, "exec", select)
        if action == RegionAction.TRANSPARENT:
            window._drop_image(reference)
            assert dialogs[0][0] == "选择图片用途"
        else:
            monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: (reference, ""))
            window.reference_image_button.click()
        if mode == Mode.PICTURE_IN_PICTURE:
            assert not dialogs
            wait_for_worker(app, window)
            assert window.state.composition.mode == mode
            assert window.state.composition.region_action == initial_action
            assert window.state.reference == window.state.current == 0
            assert window.state.reference_masks[layer][0][900, 1080] == 255
            assert np.asarray(window.state.initial_corners).shape == (4, 2)
            return
        assert dialogs[-1] == (
            "选择参考图选区处理",
            "取消",
            {"抠除为绿幕", "抠除为透明", "保留选中物品", "取消"},
        )
        if action is None:
            assert window.worker is None and not window.state.reference_masks
            assert not any(window.state.prompts.values())
            assert window.state.current == 3
            assert window.state.composition.region_action == initial_action
            assert window.state.composition.background == BackgroundMode.KEEP_BG
            return

        wait_for_worker(app, window)
        assert window.state.composition.mode == Mode.CUTOUT
        assert window.state.composition.region_action == action
        assert window.active_layer == layer
        assert window.state.reference == window.state.current == 0
        assert window.state.reference_masks[layer][0][900, 1080] == 255
        assert window.view.currentIndex() == 1
        rendered = window.canvas._frame
        assert rendered is not None
        original = window.reader.read_frame(0)
        if action in (RegionAction.GREEN, RegionAction.TRANSPARENT):
            assert window.state.composition.background == BackgroundMode.KEEP_BG
            np.testing.assert_array_equal(rendered[100, 100, :3], original[100, 100])
            if action == RegionAction.GREEN:
                assert rendered[900, 1080].tolist() == [0, 255, 0, 255]
            else:
                assert rendered[900, 1080, 3] == 0 and rendered[100, 100, 3] == 255
                assert window.state.export.format == ExportFormat.MOV
            return

        assert window.state.composition.background == BackgroundMode.GREEN
        np.testing.assert_array_equal(rendered[900, 1080, :3], original[900, 1080])
        assert rendered[100, 100, :3].tolist() == [0, 255, 0]
        window.settings.background_combo.setCurrentIndex(
            window.settings.background_combo.findData(BackgroundMode.TRANSPARENT)
        )
        assert window.state.export.format == ExportFormat.MOV
        assert window.canvas._frame[100, 100, 3] == 0
        assert window.canvas._frame[900, 1080, 3] == 255
        assert window.worker is None
        path = tmp_path / "参考种子.vfxproj"
        window.project_path = path
        window.save_project()
        wait_for_worker(app, window)
        assert "reference_masks" not in path.read_text(encoding="utf-8")
        window.load_project(path)
        wait_for_worker(app, window)
        assert window.state.reference_masks[Layer.OBJECT][0][900, 1080] == 255
        assert window.canvas._frame[100, 100, 3] == 0
        window.settings.region_action_combo.setCurrentIndex(
            window.settings.region_action_combo.findData(RegionAction.GREEN)
        )
        window.settings.background_combo.setCurrentIndex(
            window.settings.background_combo.findData(BackgroundMode.KEEP_BG)
        )
        assert window.canvas._frame[900, 1080, :3].tolist() == [0, 255, 0]
        np.testing.assert_array_equal(window.canvas._frame[100, 100, :3], original[100, 100])
    finally:
        window.close()


def test_modes_delete_key_and_unload_media(app, tmp_path):
    frames = np.full((4, 32, 40, 3), (155, 33, 22), np.uint8)
    source = tmp_path / "main.mp4"
    insert = tmp_path / "insert.mp4"
    for path in (source, insert):
        VideoExporter().export(frames, path, fps=24, format=ExportFormat.MP4, prefer_hardware=False)
    window = MainWindow()
    try:
        window.show()
        assert [button.text() for button in window.modes.values()] == [
            "抠物品",
            "画中画",
        ]
        window.load_source(str(source))
        wait_for_worker(app, window)
        window.load_insert(str(insert))
        wait_for_worker(app, window)
        window.modes[Mode.PICTURE_IN_PICTURE].click()
        assert window.state.auto_hand
        window.timeline.seek(2)
        mask = np.ones((32, 40), np.uint8) * 255
        window.state.prompts[Layer.OBJECT][1] = Prompt((3, 4, 32, 28))
        window.state.reference_masks = {Layer.SCREEN: {2: mask}}
        window.preview_masks[Layer.SCREEN, 2] = mask
        window.state.initial_corners = [[1, 1], [30, 1], [30, 24], [1, 24]]
        window.state.overrides[1] = window.state.initial_corners
        window.cache = TrackCache(masks={Layer.SCREEN: np.broadcast_to(mask, (4, 32, 40))})
        window._update_trajectory()
        window._markers()
        initial_zoom = window.canvas.transform().m11()
        window.canvas.scale(1.5, 1.5)
        window.timeline.setFocus()
        QTest.keyClick(window.timeline, Qt.Key.Key_F)
        assert window.canvas.transform().m11() == pytest.approx(initial_zoom)
        QTest.keyClick(window.timeline, Qt.Key.Key_Delete)
        assert not any(window.state.prompts.values()) and not window.state.reference_masks
        assert (
            not window.preview_masks
            and not window.state.overrides
            and window.state.initial_corners is None
        )
        assert (
            window.cache is None
            and window.trajectory is None
            and window.timeline.reference_frame is None
        )
        np.testing.assert_array_equal(window.canvas._frame, window.reader.read_frame(2))
        window.remove_insert_button.click()
        assert (
            window.insert_reader is None and window.state.insert == "" and window.reader is not None
        )
        window.remove_source_button.click()
        assert window.reader is None and window.state.source == "" and window.canvas._frame is None
        assert window.timeline.frame_count == 0 and window.media_label.text() == "尚未导入媒资"
        assert source.is_file() and insert.is_file()
    finally:
        window.close()


def test_pip_preview_follows_each_screen_mask_after_replacing_main_video(app, tmp_path):
    first_source, next_source, first_insert, next_insert = (
        tmp_path / name for name in ("主视频1.mp4", "主视频2.mp4", "贴入1.mp4", "贴入2.mp4")
    )
    for path, color in (
        (first_source, (30, 40, 50)),
        (next_source, (70, 80, 90)),
        (first_insert, (220, 30, 30)),
        (next_insert, (30, 30, 220)),
    ):
        frames = np.full((3, 72, 96, 3), color, np.uint8)
        VideoExporter().export(frames, path, fps=24, format=ExportFormat.MP4, prefer_hardware=False)
    reference_quad = np.array([[10, 10], [42, 10], [42, 32], [10, 32]], np.float32)
    moved_quad = reference_quad + [35, 26]
    screens = np.zeros((3, 72, 96), np.uint8)
    screens[0, 10:33, 10:43] = 255
    screens[1, 36:59, 45:78] = 255

    window = MainWindow()
    try:
        window.load_source(str(first_source))
        wait_for_worker(app, window)
        window.modes[Mode.PICTURE_IN_PICTURE].click()
        window.load_insert(str(first_insert))
        wait_for_worker(app, window)
        window.state.initial_corners = reference_quad.tolist()
        window.cache = TrackCache(corners=np.repeat(reference_quad[None], 3, axis=0))
        window._update_trajectory()
        window.load_source(str(next_source))
        wait_for_worker(app, window)
        assert window.state.composition.mode == Mode.PICTURE_IN_PICTURE
        assert window.state.insert == str(first_insert)
        assert window.cache is None and window.trajectory is None
        assert window.state.initial_corners is None and window.canvas._corners is None

        window.state.initial_corners = reference_quad.tolist()
        window.cache = TrackCache(masks={Layer.SCREEN: screens})
        window._update_trajectory()
        window.view.setCurrentIndex(1)
        np.testing.assert_allclose(window.canvas._corners, reference_quad)
        assert window.canvas._frame[20, 25, 0] > 200
        window.timeline.seek(1)
        np.testing.assert_allclose(window.canvas._corners, moved_quad, atol=1)
        assert window.canvas._frame[48, 60, 0] > 200
        original = window.reader.read_frame(1)
        np.testing.assert_array_equal(window.canvas._frame[20, 25, :3], original[20, 25])

        window.load_insert(str(next_insert))
        wait_for_worker(app, window)
        np.testing.assert_allclose(window.canvas._corners, moved_quad, atol=1)
        assert window.canvas._frame[48, 60, 2] > 200
        window.timeline.seek(2)
        assert window.canvas._corners is None
        np.testing.assert_array_equal(window.canvas._frame, window.reader.read_frame(2))
    finally:
        window.close()


def test_pip_track_button_reuses_screen_and_hand_mats(app, tmp_path, monkeypatch):
    source = tmp_path / "屏幕主视频.mp4"
    frames = np.full((3, 72, 96, 3), (70, 80, 90), np.uint8)
    VideoExporter().export(frames, source, fps=24, format=ExportFormat.MP4, prefer_hardware=False)
    screens = np.zeros(frames.shape[:3], np.uint8)
    screens[:, 10:52, 10:60] = 255
    hands = np.zeros_like(screens)
    hands[:, 40:62, 48:62] = 255
    calls = []

    def track(reader, query, reference, path, device, progress, cancel):
        calls.append(reader.metadata.frame_count)
        points = np.repeat(query[None], reader.metadata.frame_count, axis=0)
        return points, np.ones(points.shape[:2], bool)

    def unexpected_segmentation(*args, **kwargs):
        pytest.fail("The cached screen matte should be reused")

    monkeypatch.setattr(pipeline, "ROOT", tmp_path)
    monkeypatch.setattr(pipeline, "track_points", track)
    monkeypatch.setattr(pipeline, "_segment", unexpected_segmentation)
    window = MainWindow()
    try:
        window.show()
        assert not window.track_insert_button.isVisible()
        window.modes[Mode.PICTURE_IN_PICTURE].click()
        window.load_source(str(source))
        wait_for_worker(app, window)
        window.cache = TrackCache(
            window.state.source_id(), {Layer.SCREEN: screens, Layer.HAND: hands}
        )
        model_requests = []
        monkeypatch.setattr(
            window.engine.models, "missing", lambda files: model_requests.extend(files) or []
        )
        monkeypatch.setattr(window.engine.models, "ensure", lambda file, *args: tmp_path / file.name)
        monkeypatch.setattr(window.engine, "device", lambda: "cpu")
        monkeypatch.setattr(window.engine, "stage", lambda: nullcontext("cpu"))
        assert window.track_insert_button.isVisible()
        window.track_insert_button.click()
        wait_for_worker(app, window)
        assert model_requests == [CO] and calls == [3]
        assert window.cache.masks[Layer.SCREEN] is screens
        assert window.cache.masks[Layer.HAND] is hands
        assert window.trajectory.shape == (3, 4, 2)
        assert "全片贴图轨迹已更新" in window.statusBar().currentMessage()
    finally:
        window.close()
