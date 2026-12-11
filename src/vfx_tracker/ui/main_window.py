from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtGui import QDesktopServices, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from ..ai.model_manager import (
    HAND,
    MAT_CONFIG,
    MAT_MODEL,
    PipelineOrchestrator,
    check_cancel,
)
from ..ai.pipeline import required_layers, required_models, selected_region_layer
from ..ai.planar_tracker import (
    edit_trajectory,
    fit_corners,
    repair_reference_corners,
    valid_quad,
)
from ..config import (
    APP_NAME,
    BackgroundMode,
    ExportFormat,
    Layer,
    Mode,
    Prompt,
    ReferenceColor,
    RegionAction,
    ROOT,
)
from ..media.reader import VideoReader
from ..project_state import ProjectState
from .canvas_view import CanvasView
from .model_download import ModelDownloadDialog
from .panels import REGION_ACTION_LABELS, SettingsPanel
from .timeline_widget import TimelineWidget
from .workers import (
    ExportWorker,
    FullTrackingPipelineWorker,
    HandDetectionWorker,
    ModelDownloadWorker,
    ReferenceMatchWorker,
    SingleFramePromptWorker,
    Worker,
    render_frame,
)


VIDEO_FILTER = "视频 (*.mp4 *.mov *.mkv *.avi *.webm)"
INSERT_FILTER = "视频或图片 (*.mp4 *.mov *.mkv *.avi *.webm *.png *.jpg *.jpeg *.webp *.bmp)"
REFERENCE_FILTER = "参考图片 (*.png *.jpg *.jpeg *.webp *.bmp)"
REFERENCE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
LABELS = {
    Layer.OBJECT: "物品主体",
    Layer.SCREEN: "屏幕 / 局部",
    Layer.HAND: "手部防遮挡",
}
COLORS = {
    Layer.OBJECT: (35, 165, 255),
    Layer.SCREEN: (40, 220, 110),
    Layer.HAND: (255, 116, 67),
}


def _button(text, parent_layout, action):
    button = QPushButton(text)
    button.clicked.connect(action)
    parent_layout.addWidget(button)
    return button


def _ranges(flags):
    edges = np.diff(np.r_[False, flags, False].astype(np.int8))
    return [
        (int(start), int(end) - 1)
        for start, end in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))
    ]


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP_NAME)
        self.resize(1440, 900)
        self.setMinimumSize(960, 650)
        self.setAcceptDrops(True)
        self.state = ProjectState()
        self.engine = PipelineOrchestrator()
        self.reader = self.insert_reader = self.cache = self.trajectory = None
        self.project_path = self.export_path = None
        self.worker = self.on_result = None
        self.download_dialog = None
        self.closing = False
        self.active_layer = Layer.SCREEN
        self.preview_masks = {}
        self.pending_prompt = None
        self._build()
        self._sync_controls()
        self._describe_media()
        self.statusBar().showMessage("导入主视频开始标注")

    def _build(self):
        root = QWidget()
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        toolbar = QHBoxLayout()
        layout.addLayout(toolbar)
        self.source_button = _button("导入主视频", toolbar, self.import_source)
        self.insert_button = _button("导入贴入素材", toolbar, self.import_insert)
        self.open_button = _button("打开工程", toolbar, self.open_project)
        self.save_button = _button("保存工程", toolbar, self.save_project)
        toolbar.addStretch(1)
        group = QButtonGroup(self)
        self.modes = {}
        for mode, label in (
            (Mode.CUTOUT, "抠物品"),
            (Mode.PICTURE_IN_PICTURE, "画中画"),
        ):
            button = QPushButton(label)
            button.setCheckable(True)
            group.addButton(button)
            button.clicked.connect(
                lambda checked, choice=mode: self.change_mode(choice) if checked else None
            )
            toolbar.addWidget(button)
            self.modes[mode] = button

        splitter = QSplitter()
        layout.addWidget(splitter, 1)
        left = QWidget()
        left.setObjectName("sidePanel")
        left_layout = QVBoxLayout(left)
        left_scroll = QScrollArea()
        left_scroll.setMinimumWidth(255)
        left_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        left_scroll.setWidgetResizable(True)
        left_scroll.setWidget(left)
        splitter.addWidget(left_scroll)
        media = QGroupBox("媒资")
        self.media_group = media
        media_layout = QVBoxLayout(media)
        self.media_label = QLabel()
        self.media_label.setWordWrap(True)
        media_layout.addWidget(self.media_label)
        media_controls = QHBoxLayout()
        media_layout.addLayout(media_controls)
        self.remove_source_button = _button("删除主视频", media_controls, self.remove_source)
        self.remove_insert_button = _button("删除贴入素材", media_controls, self.remove_insert)
        left_layout.addWidget(media)
        layers = QGroupBox("跟踪图层")
        layers_layout = QVBoxLayout(layers)
        selectors = QButtonGroup(self)
        self.layers, self.visibility = {}, {}
        for layer, label in LABELS.items():
            row = QHBoxLayout()
            layers_layout.addLayout(row)
            choice = QRadioButton(label)
            selectors.addButton(choice)
            choice.toggled.connect(
                lambda checked, value=layer: self._activate_layer(value) if checked else None
            )
            row.addWidget(choice, 1)
            visible = QCheckBox("显示")
            visible.setChecked(True)
            visible.toggled.connect(self.refresh)
            row.addWidget(visible)
            self.layers[layer], self.visibility[layer] = choice, visible
        self.clear_button = _button("清除本帧标注", layers_layout, self.clear_prompt)
        self.clear_selection_button = _button("清空选中区域", layers_layout, self.clear_selection)
        color_layout = QHBoxLayout()
        color_layout.addWidget(QLabel("参考图抠出颜色"))
        self.reference_color = QComboBox()
        self.reference_color.addItem("纯绿色", ReferenceColor.GREEN.value)
        self.reference_color.addItem("纯白色", ReferenceColor.WHITE.value)
        self.reference_color.currentIndexChanged.connect(self._reference_color_changed)
        color_layout.addWidget(self.reference_color, 1)
        layers_layout.addLayout(color_layout)
        self.reference_image_button = _button(
            "导入参考图 / 遮罩…", layers_layout, self.import_reference_image
        )
        self.reference_image_button.setToolTip("导入参考图 / 遮罩（支持首帧或中间帧）")
        self.fit_button = _button("自动拟合屏幕四角", layers_layout, self.fit_screen)
        left_layout.addWidget(layers)
        tracking = QGroupBox("AI 跟踪")
        tracking_layout = QVBoxLayout(tracking)
        self.hand = QCheckBox("全片跟踪时检测手部")
        self.hand.toggled.connect(lambda checked: setattr(self.state, "auto_hand", checked))
        tracking_layout.addWidget(self.hand)
        self.hand_scan_button = _button("自动检测手部遮挡", tracking_layout, self.start_hand_scan)
        self.reference_button = _button("设为参考关键帧", tracking_layout, self.set_reference)
        self.track_button = _button("运行全片 AI 跟踪", tracking_layout, self.start_tracking)
        self.track_button.setObjectName("primary")
        self.track_insert_button = _button(
            "全片贴图跟踪", tracking_layout, lambda: self.start_tracking(screen_only=True)
        )
        self.track_insert_button.setToolTip("按主视频的屏幕遮罩重算全片透视轨迹，可更换贴入素材。")
        self.cancel_button = _button("取消后台任务", tracking_layout, self.cancel_job)
        self.progress = QProgressBar()
        self.progress.setTextVisible(True)
        tracking_layout.addWidget(self.progress)
        left_layout.addWidget(tracking)
        left_layout.addStretch(1)

        center = QWidget()
        center_layout = QVBoxLayout(center)
        center_layout.setContentsMargins(6, 0, 6, 0)
        splitter.addWidget(center)
        tools = QHBoxLayout()
        center_layout.addLayout(tools)
        self.canvas = CanvasView()
        self.canvas.box_selected.connect(self.add_box)
        self.canvas.point_selected.connect(self.add_point)
        self.canvas.corners_edited.connect(self.edit_corners)
        self.tool_control = QComboBox()
        for tool, label in (
            ("box", "框选"),
            ("points", "正负点选"),
            ("corners", "四角透视"),
            ("pan", "抓手"),
        ):
            self.tool_control.addItem(label, tool)
        self.tool_control.currentIndexChanged.connect(
            lambda: self.canvas.set_tool(self.tool_control.currentData())
        )
        self.canvas.set_tool("box")
        tools.addWidget(self.tool_control)
        _button("适配画布  F", tools, self.canvas.fit_to_window)
        self.clear_canvas_button = _button("清空选中区域", tools, self.clear_selection)
        tools.addStretch(1)
        self.view = QComboBox()
        self.view.addItems(["原图标注", "合成预览", "Alpha 检查"])
        self.view.currentIndexChanged.connect(self.refresh)
        tools.addWidget(self.view)
        self.overlay = QCheckBox("轨迹与网格")
        self.overlay.toggled.connect(self.refresh)
        tools.addWidget(self.overlay)
        center_layout.addWidget(self.canvas, 1)
        timeline = QHBoxLayout()
        center_layout.addLayout(timeline)
        self.timeline = TimelineWidget()
        self.timeline.frame_changed.connect(self.seek)
        self.timeline.delete_override.connect(self.delete_override)
        _button("首帧", timeline, lambda: self.timeline.seek(0))
        _button("上一帧", timeline, lambda: self.timeline.step(-1))
        self.play = _button("播放", timeline, self.toggle_play)
        self.timeline.playback_toggled.connect(
            lambda playing: self.play.setText("暂停" if playing else "播放")
        )
        _button("下一帧", timeline, lambda: self.timeline.step(1))
        _button(
            "尾帧",
            timeline,
            lambda: (
                self.timeline.seek(self.reader.metadata.frame_count - 1) if self.reader else None
            ),
        )
        timeline.addStretch()
        self.clock = QLabel("—")
        timeline.addWidget(self.clock)
        center_layout.addWidget(self.timeline)

        self.settings = SettingsPanel()
        self.settings.changed.connect(self.settings_changed)
        self.settings.export_requested.connect(self.start_export)
        self.settings.reveal_requested.connect(self.reveal_export)
        right = QWidget()
        right.setMinimumWidth(285)
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.settings)
        self.settings.layout().removeWidget(self.settings.export_group)
        right_layout.addWidget(scroll, 1)
        right_layout.addWidget(self.settings.export_group)
        splitter.addWidget(right)
        splitter.setSizes([255, 845, 300])
        splitter.setStretchFactor(1, 1)
        for key, operation in (
            ("Ctrl+O", self.open_project),
            ("Ctrl+S", self.save_project),
            ("F", self.canvas.fit_to_window),
            ("Delete", self.clear_selection),
            ("Left", lambda: self.timeline.step(-1)),
            ("Right", lambda: self.timeline.step(1)),
        ):
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.activated.connect(operation)

    def _sync_controls(self):
        self.modes[self.state.composition.mode].setChecked(True)
        self.settings.sync(self.state)
        self.reference_color.setCurrentIndex(
            self.reference_color.findData(self.state.reference_color.value)
        )
        self.hand.setChecked(self.state.auto_hand)
        self.layers[self.active_layer].setChecked(True)
        busy = self.worker is not None
        self.track_insert_button.setVisible(self.state.composition.mode == Mode.PICTURE_IN_PICTURE)
        self.cancel_button.setEnabled(busy)
        self.remove_source_button.setEnabled(self.reader is not None and not busy)
        self.remove_insert_button.setEnabled(self.insert_reader is not None and not busy)
        for button in (self.source_button, self.insert_button, self.open_button):
            button.setEnabled(not busy)
        for button in (
            self.save_button,
            self.track_button,
            self.track_insert_button,
            self.hand_scan_button,
            self.settings.export_button,
            self.reference_button,
            self.reference_image_button,
            self.fit_button,
            self.clear_button,
            self.clear_selection_button,
            self.clear_canvas_button,
        ):
            button.setEnabled(self.reader is not None and not busy)
        self.settings.reveal_button.setEnabled(self.export_path is not None)

    def change_mode(self, mode):
        if self.state.composition.mode != mode and mode == Mode.PICTURE_IN_PICTURE:
            self.state.auto_hand = True
        self.state.composition.mode = mode
        if (
            self.state.composition.requests_transparency
            and self.state.export.format == ExportFormat.MP4
        ):
            self.state.export.format = ExportFormat.MOV
        self.layers[self._target_layer()].setChecked(True)
        self._sync_controls()
        self.refresh()

    def _activate_layer(self, layer):
        self.active_layer = layer
        self.refresh()

    def _target_layer(self):
        return selected_region_layer(self.state, self.cache)

    def _reference_color_changed(self):
        self.state.reference_color = ReferenceColor(self.reference_color.currentData())

    def settings_changed(self):
        smooth = self.state.smooth
        old_target = self._target_layer()
        self.settings.apply(self.state)
        if old_target != self._target_layer():
            self.layers[self._target_layer()].setChecked(True)
        if smooth != self.state.smooth:
            self._update_trajectory()
        self.refresh()

    def toggle_play(self):
        if self.reader is not None:
            self.timeline.toggle_play()

    def seek(self, index):
        self.state.current = index
        self.refresh()

    def set_reference(self):
        if self.reader is not None and self.state.reference != self.state.current:
            self.state.reference = self.state.current
            self.state.initial_corners = None
            self._update_trajectory()
            self._markers(False)
            self.refresh()

    def import_source(self):
        path, _ = QFileDialog.getOpenFileName(self, "导入主视频", str(ROOT), VIDEO_FILTER)
        if path:
            self.load_source(path)

    def load_source(self, path):
        if self.worker is not None:
            return

        def loaded(reader):
            state = ProjectState(source=str(Path(path).resolve()))
            state.composition.mode = self.state.composition.mode
            if state.composition.mode == Mode.PICTURE_IN_PICTURE:
                state.auto_hand = self.state.auto_hand
            self._set_source(reader, state, None)

        self._job(
            Worker(
                lambda progress, cancel: VideoReader(path, exact_index=True, cancel=cancel),
                self,
            ),
            loaded,
            "正在索引主视频",
        )

    def import_insert(self):
        path, _ = QFileDialog.getOpenFileName(self, "导入贴入素材", str(ROOT), INSERT_FILTER)
        if path:
            self.load_insert(path)

    def load_insert(self, path):
        if self.worker is not None:
            return
        self._job(
            Worker(
                lambda progress, cancel: VideoReader(path, exact_index=True, cancel=cancel),
                self,
            ),
            lambda reader: self._set_insert(reader, path),
            "正在索引贴入素材",
        )

    def _set_source(self, reader, state, cache, keep_insert=True):
        if self.reader is not None:
            self.reader.close()
        if keep_insert and self.insert_reader is not None:
            state.insert = self.state.insert
        self.reader, self.state, self.cache = reader, state, cache
        self.project_path = None
        self.preview_masks.clear()
        self.pending_prompt = None
        self.active_layer = self._target_layer()
        meta = self.reader.metadata
        self.state.current = int(np.clip(self.state.current, 0, meta.frame_count - 1))
        self.state.reference = int(np.clip(self.state.reference, 0, meta.frame_count - 1))
        ref = self.state.reference
        seed = self.state.reference_masks.get(Layer.SCREEN, {}).get(ref)
        repaired = None
        if (
            seed is not None
            and self.state.initial_corners is not None
            and ref not in self.state.overrides
        ):
            try:
                repaired = repair_reference_corners(seed, self.state.initial_corners)
            except ValueError:
                repaired = None
        if repaired is not None:
            self.state.initial_corners = repaired.tolist()
            if self.cache is not None:
                self.cache.corners = self.cache.homographies = None
                self.cache.points = self.cache.visible = None
        self.timeline.set_media(meta.frame_count, float(meta.fps))
        self.timeline.set_frame(self.state.current)
        self._update_trajectory()
        self._markers()
        self._describe_media()
        self._sync_controls()
        self.refresh()
        self.canvas.fit_to_window()
        if repaired is not None:
            self.statusBar().showMessage(
                "已修正旧工程的遮挡角点。全片透视轨迹需要重新跟踪。", 12000
            )

    def _set_insert(self, reader, path):
        if self.insert_reader is not None:
            self.insert_reader.close()
        self.insert_reader = reader
        self.state.insert = str(Path(path).resolve()) if path else ""
        self._describe_media()
        self._sync_controls()
        self.refresh()

    def remove_insert(self):
        if self.worker is None and self.insert_reader is not None:
            self._set_insert(None, None)

    def remove_source(self):
        if self.worker is not None or self.reader is None:
            return
        self.clear_selection()
        self.reader.close()
        self.reader = None
        self.state = ProjectState(insert=self.state.insert)
        self.project_path = self.export_path = None
        self.active_layer = Layer.SCREEN
        self.timeline.set_media(0, 24.0)
        self.timeline.set_frame(0)
        self.canvas.clear_frame()
        self.clock.clear()
        self._describe_media()
        self._sync_controls()
        self.statusBar().showMessage("主视频已卸载")

    def clear_selection(self):
        if self.worker is not None or self.reader is None:
            return
        self.timeline.toggle_play(False)
        self.state.prompts = {layer: {} for layer in Layer}
        self.state.reference_masks.clear()
        self.state.initial_corners = None
        self.state.overrides.clear()
        self.state.reference = self.state.current
        self.preview_masks.clear()
        self.pending_prompt = None
        self.cache = self.trajectory = None
        self.cache_ranges, self.hand_ranges = [], []
        self.timeline.set_markers()
        self.view.setCurrentIndex(1)
        self.refresh()
        self.statusBar().showMessage("已清空选区和跟踪缓存", 5000)

    def _describe_media(self):
        messages = []
        for label, reader, path in (
            ("主视频", self.reader, self.state.source),
            ("贴入素材", self.insert_reader, self.state.insert),
        ):
            if reader is not None:
                meta = reader.metadata
                audio = "有音轨" if meta.has_audio else "无音轨"
                messages.append(
                    f"{label}  {Path(path).name}\n{meta.width} × {meta.height} · {float(meta.fps):.3g} FPS\n{meta.frame_count} 帧 · {meta.duration:.2f} 秒 · {audio}"
                )
        label = "\n\n".join(messages) if messages else "尚未导入媒资"
        self.media_label.setText(label)
        self.media_label.setMinimumHeight(
            self.media_label.fontMetrics().lineSpacing() * (label.count("\n") + 2)
        )
        self.media_group.setMinimumHeight(self.media_label.minimumHeight() + 64)
        self.media_label.setToolTip(label)

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls() and self.worker is None:
            event.acceptProposedAction()

    def dropEvent(self, event):
        path = event.mimeData().urls()[0].toLocalFile()
        suffix = Path(path).suffix.lower()
        if suffix == ".vfxproj":
            self.load_project(Path(path))
        elif suffix in REFERENCE_SUFFIXES:
            self._drop_image(path)
        elif event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            self.load_insert(path)
        else:
            self.load_source(path)
        event.acceptProposedAction()

    def _drop_image(self, path):
        if self.reader is None:
            self.statusBar().showMessage("请先导入主视频，再拖入参考图或贴入素材", 8000)
            return
        choice = QMessageBox(self)
        choice.setWindowTitle("选择图片用途")
        choice.setText("将此图片作为参考图 / 遮罩，还是画中画贴入素材？")
        reference = choice.addButton(
            "参考图 / 遮罩（自动识别框选）", QMessageBox.ButtonRole.AcceptRole
        )
        insert = choice.addButton("画中画贴入素材", QMessageBox.ButtonRole.ActionRole)
        choice.addButton(QMessageBox.StandardButton.Cancel)
        choice.setDefaultButton(reference)
        choice.exec()
        if choice.clickedButton() is reference:
            self.load_reference_image(path)
        elif choice.clickedButton() is insert:
            self.change_mode(Mode.PICTURE_IN_PICTURE)
            self.load_insert(path)

    def import_reference_image(self):
        if self.reader is None or self.worker is not None:
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "导入参考图 / 遮罩", str(ROOT), REFERENCE_FILTER
        )
        if path:
            self.load_reference_image(path)

    def load_reference_image(self, path):
        if self.reader is None or self.worker is not None:
            return

        action = None
        if self.state.composition.mode == Mode.CUTOUT:
            dialog = QMessageBox(self)
            dialog.setWindowTitle("选择参考图选区处理")
            dialog.setText("怎样处理参考图标出的区域？")
            dialog.setInformativeText("导入后仍可在右侧调整「抠除区域」和「背景选项」。")
            choices = {
                dialog.addButton(label, QMessageBox.ButtonRole.ActionRole): value
                for value, label in REGION_ACTION_LABELS.items()
            }
            cancel = dialog.addButton(QMessageBox.StandardButton.Cancel)
            cancel.setText("取消")
            dialog.setDefaultButton(cancel)
            dialog.setEscapeButton(cancel)
            dialog.exec()
            action = choices.get(dialog.clickedButton())
            dialog.deleteLater()
            if action is None:
                return

        layer = Layer.OBJECT if action == RegionAction.KEEP_SELECTION else Layer.SCREEN

        def matched(result):
            index = result.frame_index
            settings = self.state.composition
            if action is not None:
                action_changed = settings.region_action != action
                settings.region_action = action
                if (
                    action == RegionAction.KEEP_SELECTION
                    and settings.background == BackgroundMode.KEEP_BG
                ):
                    settings.background = BackgroundMode.GREEN
                if (
                    action_changed
                    and settings.requests_transparency
                    and self.state.export.format == ExportFormat.MP4
                ):
                    self.state.export.format = ExportFormat.MOV

            self.active_layer = layer
            self.state.reference = index
            self.state.prompts[layer][index] = Prompt(result.box, result.points)
            self.state.reference_masks.setdefault(layer, {})[index] = result.mask
            self.preview_masks.pop((layer, index), None)
            if self.cache is not None:
                self.cache.masks.pop(layer, None)
                if layer == Layer.SCREEN:
                    self.cache.corners = self.cache.homographies = None
                    self.cache.points = self.cache.visible = None
            if layer == Layer.SCREEN:
                self.state.initial_corners = (
                    result.corners.tolist() if result.corners is not None else None
                )
            self._sync_controls()
            self._update_trajectory()
            self._markers()
            self.timeline.seek(index)
            self.layers[layer].setChecked(True)
            self.visibility[layer].setChecked(True)
            self.view.setCurrentIndex(1)
            self.refresh()
            treatment = (
                f"选区处理：{REGION_ACTION_LABELS[action]}"
                if action is not None
                else "已提取贴入选区"
            )
            self.statusBar().showMessage(f"已定位第 {index} 帧（从 0 计）。{treatment}。", 12000)

        self._job(
            ReferenceMatchWorker(
                self.reader,
                path,
                self.state.current,
                self,
                mark_color=self.state.reference_color,
            ),
            matched,
            "正在匹配参考图及提取遮罩",
        )

    def _job(self, worker, callback, label):
        self.timeline.toggle_play(False)
        self.worker, self.on_result = worker, callback
        worker.finished.connect(self._finished)
        worker.progress.connect(self._progress)
        self.progress.setRange(0, 0)
        self.statusBar().showMessage(label)
        self._sync_controls()
        worker.start()

    def _progress(self, stage, current, total):
        self.progress.setRange(0, 100)
        self.progress.setValue(round(100 * current / max(1, total)))
        self.statusBar().showMessage(stage)
        if isinstance(self.worker, ModelDownloadWorker) and stage.startswith("下载 "):
            self.download_dialog.update_progress(stage.removeprefix("下载 "), current, total)

    def cancel_job(self):
        if self.worker is not None:
            self.pending_prompt = None
            self.worker.cancel.set()
            self.statusBar().showMessage("正在取消，请等待当前操作退出")

    def _finished(self):
        worker, callback = self.worker, self.on_result
        self.worker = self.on_result = None
        if isinstance(worker, ModelDownloadWorker):
            dialog, self.download_dialog = self.download_dialog, None
            if worker.cancelled:
                dialog.finish_cancelled()
            elif worker.error is not None:
                dialog.set_error(worker.current_file, worker.error)
            else:
                dialog.finish_success()
                dialog.close()
        self.progress.setRange(0, 100)
        self.progress.setValue(0 if worker.cancelled or worker.error is not None else 100)
        if worker.cancelled:
            self.statusBar().showMessage("操作已取消", 5000)
        elif worker.error is not None:
            self.statusBar().showMessage(worker.error, 12000)
        else:
            self.statusBar().showMessage("操作完成", 3500)
            try:
                callback(worker.result)
            except (OSError, ValueError, RuntimeError, IndexError) as error:
                self.statusBar().showMessage(str(error), 12000)
        worker.deleteLater()
        self._sync_controls()
        if self.closing:
            QTimer.singleShot(0, self.close)
        elif self.pending_prompt and self.worker is None:
            pending, self.pending_prompt = self.pending_prompt, None
            self._preview(*pending)

    def closeEvent(self, event):
        if self.worker is not None:
            self.closing = True
            self.cancel_job()
            event.ignore()
            return
        self.timeline.toggle_play(False)
        for reader in (self.reader, self.insert_reader):
            if reader is not None:
                reader.close()
        self.engine.preview = None
        event.accept()

    def _current_prompt(self):
        return self.state.prompts[self.active_layer].setdefault(self.state.current, Prompt())

    def add_box(self, box):
        if self.reader is None or (
            self.worker is not None and not isinstance(self.worker, SingleFramePromptWorker)
        ):
            return
        x1, y1, x2, y2 = box
        w, h = self.reader.metadata.width, self.reader.metadata.height
        x1, y1, x2, y2 = np.clip([x1, y1, x2, y2], 0, [w - 1, h - 1, w - 1, h - 1])
        if x2 - x1 > 2 and y2 - y1 > 2:
            self._current_prompt().box = (float(x1), float(y1), float(x2), float(y2))
            self._preview(self.active_layer, self.state.current)

    def add_point(self, x, y, label):
        if self.reader is None or (
            self.worker is not None and not isinstance(self.worker, SingleFramePromptWorker)
        ):
            return
        if not (0 <= x < self.reader.metadata.width and 0 <= y < self.reader.metadata.height):
            return
        prompt = self._current_prompt()
        distance = 7 / max(self.canvas.transform().m11(), 0.1)
        near = next(
            (
                i
                for i, (px, py, _) in enumerate(prompt.points)
                if np.hypot(px - x, py - y) < distance
            ),
            None,
        )
        if near is None:
            prompt.points.append((x, y, label))
        else:
            prompt.points.pop(near)
        self._preview(self.active_layer, self.state.current)

    def clear_prompt(self):
        self.state.prompts[self.active_layer].pop(self.state.current, None)
        seed = self.state.reference_masks.get(self.active_layer, {}).pop(self.state.current, None)
        if (
            seed is not None
            and self.active_layer == Layer.SCREEN
            and self.state.current == self.state.reference
        ):
            self.state.initial_corners = None
            self._update_trajectory()
        self.preview_masks.pop((self.active_layer, self.state.current), None)
        self.refresh()

    def _wait_for_models(self, files, resume):
        missing = self.engine.models.missing(files)
        if not missing:
            return False
        dialog = ModelDownloadDialog(missing, self.engine.models.root, self)
        if dialog.exec() != dialog.DialogCode.Accepted:
            dialog.deleteLater()
            return True
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        dialog.set_running()
        self.download_dialog = dialog
        worker = ModelDownloadWorker(self.engine.models, missing, self)
        worker.file_completed.connect(dialog.mark_complete)
        dialog.cancellation_requested.connect(self.cancel_job)
        self._job(
            worker,
            lambda result: resume() if not self.closing else None,
            "正在下载模型权重",
        )
        dialog.show()
        return True

    def _preview(self, layer, index):
        self.refresh()
        if self.worker is not None:
            self.pending_prompt = layer, index
            return
        prompt = self.state.prompts[layer].get(index)
        seed_mask = self.state.reference_masks.get(layer, {}).get(index)
        if prompt is None or (not prompt.seeded and seed_mask is None):
            self.preview_masks.pop((layer, index), None)
            self.refresh()
            return
        variant = self.state.sam_variant
        if self._wait_for_models(
            [self.engine.models.select_sam(variant)],
            lambda: self._preview(layer, index),
        ):
            return
        frame = self.reader.read_frame(index)
        key = (self.state.source, index)

        def preview_ready(mask):
            if seed_mask is not None and mask.any():
                self.state.reference_masks[layer][index] = mask
            self.preview_masks[layer, index] = mask
            while len(self.preview_masks) > 12:
                self.preview_masks.pop(next(iter(self.preview_masks)))
            self.refresh()

        self._job(
            SingleFramePromptWorker(
                self.engine,
                frame,
                key,
                deepcopy(prompt),
                self,
                variant=variant,
                seed_mask=seed_mask,
            ),
            preview_ready,
            "SAM 2.1 · 单帧分割",
        )

    def _mask(self, layer, index):
        mask = self.preview_masks.get((layer, index))
        if mask is not None:
            return mask
        seed = self.state.reference_masks.get(layer, {}).get(index)
        if seed is not None:
            return seed
        if self.cache is not None and layer in self.cache.masks:
            return self.cache.masks[layer][index]
        return None

    def fit_screen(self):
        screen = self._mask(Layer.SCREEN, self.state.current)
        if screen is None:
            self.statusBar().showMessage("请先切换到屏幕 / 局部层，框选或点选屏幕", 8000)
            return
        try:
            self.edit_corners(fit_corners(screen))
            self.tool_control.setCurrentIndex(self.tool_control.findData("corners"))
        except ValueError as error:
            self.statusBar().showMessage(str(error), 8000)

    def edit_corners(self, quad):
        if self.reader is None or not valid_quad(quad):
            self.refresh()
            return
        quad = np.asarray(quad, dtype=np.float32).tolist()
        if self.cache is None or self.cache.corners is None:
            self.state.reference = self.state.current
            self.state.initial_corners = quad
        else:
            self.state.overrides[self.state.current] = quad
            if self.state.current == self.state.reference:
                self.state.initial_corners = quad
        self._update_trajectory()
        self._markers(False)
        self.refresh()

    def delete_override(self, index):
        self.state.overrides.pop(index, None)
        if index == self.state.reference:
            self.state.initial_corners = None
        self._update_trajectory()
        self._markers(False)
        self.refresh()

    def _update_trajectory(self):
        self.trajectory = None
        if self.cache is not None and self.cache.corners is not None:
            self.trajectory = edit_trajectory(
                self.cache.corners,
                self.state.overrides,
                self.state.reference,
                self.state.smooth,
            )

    def _frame_corners(self, index):
        if self.state.composition.mode != Mode.PICTURE_IN_PICTURE:
            return None
        if self.trajectory is not None:
            return self.trajectory[index]
        if index == self.state.reference and self.state.initial_corners is not None:
            return np.asarray(self.state.initial_corners, dtype=np.float32)
        # A screen-only tracking cache still provides a preview of the current frame.
        screen = self._mask(Layer.SCREEN, index)
        if screen is not None:
            try:
                return fit_corners(screen)
            except ValueError:
                return None
        return None

    def _markers(self, recalculate=True):
        if recalculate:
            masks = self.cache.masks if self.cache else {}
            self.cache_ranges = []
            self.hand_ranges = []
            mask = masks.get(Layer.SCREEN, masks.get(Layer.OBJECT))
            if mask is not None:
                self.cache_ranges = [(0, len(mask) - 1)]
            if Layer.HAND in masks:
                if self.cache.hand_frames is None:
                    self.cache.update_hand_frames()
                self.hand_ranges = _ranges(self.cache.hand_frames)
        self.timeline.set_markers(
            self.state.reference,
            self.cache_ranges,
            self.hand_ranges,
            self.state.overrides,
        )

    def refresh(self):
        if self.reader is None:
            return
        index = self.state.current
        image = self.reader.read_frame(index)
        mode = self.view.currentIndex()
        corners = self._frame_corners(index)
        if mode == 0:
            image = np.ascontiguousarray(image[:, :, :3]).copy()
            for layer in Layer:
                if not self.visibility[layer].isChecked():
                    continue
                mask = self._mask(layer, index)
                if mask is not None:
                    alpha = mask.astype(np.float32)[:, :, None] * (0.36 / 255)
                    image = np.rint(
                        image * (1 - alpha) + np.asarray(COLORS[layer], np.float32) * alpha
                    ).astype(np.uint8)
        elif self._can_preview(index, corners):
            overrides = {
                layer: self.state.reference_masks[layer][index]
                for layer in self.state.reference_masks
                if index in self.state.reference_masks[layer]
            }
            overrides.update(
                {
                    layer: self.preview_masks[layer, index]
                    for layer in Layer
                    if (layer, index) in self.preview_masks
                }
            )
            image = render_frame(
                self.reader,
                self.insert_reader,
                self.state,
                self.cache,
                self.trajectory,
                index,
                True,
                overrides,
                corners_override=corners,
            )
        if mode == 2:
            alpha = (
                image[:, :, 3] if image.shape[2] == 4 else np.full(image.shape[:2], 255, np.uint8)
            )
            image = cv2.cvtColor(alpha, cv2.COLOR_GRAY2RGB)
        self.canvas.set_frame(image, checker=mode == 1)
        self.canvas.set_annotations(
            self.state.prompts[self.active_layer].get(index) if mode == 0 else None,
            corners,
        )
        show = self.overlay.isChecked()
        points = None
        centers = None
        if show and self.trajectory is not None:
            centers = self.trajectory[:: max(1, len(self.trajectory) // 250)].mean(axis=1)
            if self.cache is not None and self.cache.points is not None:
                points = np.column_stack((self.cache.points[index], self.cache.visible[index]))
        self.canvas.set_overlay(centers, points, show)
        current = self.reader.timestamp(index)
        self.clock.setText(
            f"{index + 1} / {self.reader.metadata.frame_count} 帧  ·  {current:.2f} 秒"
        )

    def _can_preview(self, index, corners):
        mode = self.state.composition.mode
        if mode == Mode.PICTURE_IN_PICTURE and (
            corners is None or self.insert_reader is None
        ):
            return False
        return all(
            self._mask(layer, index) is not None
            for layer in required_layers(self.state, self.cache)
            if layer != Layer.HAND
        )

    def start_tracking(self, *, screen_only=False):
        if self.reader is None or self.worker is not None:
            return
        if self._wait_for_models(
            required_models(self.state, self.engine.models, self.cache, screen_only=screen_only),
            lambda: self.start_tracking(screen_only=screen_only),
        ):
            return

        def tracked(cache):
            self.cache = cache
            if screen_only:
                self.preview_masks = {
                    key: mask for key, mask in self.preview_masks.items() if key[0] != Layer.SCREEN
                }
                self.view.setCurrentIndex(1)
            else:
                self.preview_masks.clear()
            self._update_trajectory()
            self._markers()
            self.refresh()
            if screen_only:
                self.statusBar().showMessage("全片贴图轨迹已更新，换贴入素材时可继续使用。", 10000)

        job = FullTrackingPipelineWorker(
            self.engine,
            deepcopy(self.state),
            self.cache,
            self,
            source=self.reader,
            screen_only=screen_only,
        )
        self._job(job, tracked, "正在启动全片贴图跟踪" if screen_only else "正在启动 AI 跟踪")

    def start_hand_scan(self):
        if self.reader is None or self.worker is not None:
            return
        files = [HAND, self.engine.models.select_sam(self.state.sam_variant)]
        if self.state.precise:
            files.extend((MAT_CONFIG, MAT_MODEL))
        if self._wait_for_models(files, self.start_hand_scan):
            return

        def scanned(cache):
            self.cache = cache
            self.preview_masks = {
                key: value for key, value in self.preview_masks.items() if key[0] != Layer.HAND
            }
            self.layers[Layer.HAND].setChecked(True)
            self.view.setCurrentIndex(0)
            self._markers()
            self.refresh()
            active = cache.hand_frames is not None and cache.hand_frames.any()
            message = "手部层已更新" if active else "没有检测到可用手部，可在手部层手动点选"
            self.statusBar().showMessage(message, 8000)

        job = HandDetectionWorker(self.engine, deepcopy(self.state), self.cache, self.reader, self)
        self._job(job, scanned, "正在准备手部遮挡扫描")

    def start_export(self):
        if self.reader is None or self.worker is not None:
            return
        masks = {} if self.cache is None else self.cache.masks
        if any(
            layer not in masks
            for layer in required_layers(self.state, self.cache)
            if layer != Layer.HAND
        ):
            self.statusBar().showMessage("当前模式缺少缓存图层，请先运行全片跟踪", 8000)
            return
        if self.state.composition.mode == Mode.PICTURE_IN_PICTURE:
            if self.insert_reader is None:
                self.statusBar().showMessage("请先导入贴入素材", 8000)
                return
            if self.trajectory is None:
                self.statusBar().showMessage("请先点击「全片贴图跟踪」生成透视轨迹", 8000)
                return
        if (
            self.state.composition.requests_transparency
            and self.state.export.format == ExportFormat.MP4
        ):
            if not self._confirm_transparent_export():
                return
        kind = self.state.export.format.value
        default = ROOT / ("透明序列" if kind == "png" else f"合成结果.{kind}")
        path, _ = QFileDialog.getSaveFileName(
            self,
            "选择 PNG 序列目录名称" if kind == "png" else "导出视频",
            str(default),
            "目录名称 (*)" if kind == "png" else f"{kind.upper()} (*.{kind})",
        )
        if not path:
            return
        if kind != "png" and Path(path).suffix.lower() != f".{kind}":
            path += f".{kind}"

        def exported(result):
            self.export_path = result
            self.statusBar().showMessage(f"导出完成 · {result}", 12000)

        self._job(
            ExportWorker(
                deepcopy(self.state),
                path,
                self.cache,
                self.trajectory,
                self,
                source=self.reader,
                insert=self.insert_reader,
            ),
            exported,
            "正在准备导出",
        )

    def _confirm_transparent_export(self):
        choice = QMessageBox(self)
        choice.setWindowTitle("选择透明导出方式")
        choice.setText("MP4 不支持透明通道。请选择 MOV 保留透明效果，或按幕布色填充后导出 MP4。")
        mov = choice.addButton("改用 MOV", QMessageBox.ButtonRole.AcceptRole)
        flattened = choice.addButton("按纯色底导出 MP4", QMessageBox.ButtonRole.ActionRole)
        choice.addButton(QMessageBox.StandardButton.Cancel)
        choice.setDefaultButton(mov)
        choice.exec()
        if choice.clickedButton() is mov:
            self.state.export.format = ExportFormat.MOV
            self.settings.sync(self.state)
            return True
        return choice.clickedButton() is flattened

    def reveal_export(self):
        if self.export_path is not None:
            directory = self.export_path if self.export_path.is_dir() else self.export_path.parent
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(directory)))

    def save_project(self):
        if self.reader is None or self.worker is not None:
            return
        path = self.project_path
        if path is None:
            name, _ = QFileDialog.getSaveFileName(
                self, "保存工程", str(ROOT / "跟踪工程.vfxproj"), "VFX 工程 (*.vfxproj)"
            )
            if not name:
                return
            path = Path(name) if name.lower().endswith(".vfxproj") else Path(name + ".vfxproj")
        state, cache = deepcopy(self.state), self.cache

        def save(progress, cancel):
            check_cancel(cancel)
            state.save(path, cache, check=lambda: check_cancel(cancel))
            return path

        self._job(
            Worker(save, self),
            lambda result: setattr(self, "project_path", result),
            "正在保存工程与跟踪缓存",
        )

    def open_project(self):
        if self.worker is None:
            path, _ = QFileDialog.getOpenFileName(
                self, "打开工程", str(ROOT), "VFX 工程 (*.vfxproj)"
            )
            if path:
                self.load_project(Path(path))

    def load_project(self, path):
        if self.worker is not None:
            return

        def load(progress, cancel):
            state, cache = ProjectState.load(path, check=lambda: check_cancel(cancel))
            source = VideoReader(state.source, exact_index=True, cancel=cancel)
            try:
                insert = (
                    VideoReader(state.insert, exact_index=True, cancel=cancel)
                    if state.insert
                    else None
                )
            except Exception:
                source.close()
                raise
            return state, cache, source, insert

        def loaded(result):
            state, cache, source, insert = result
            if self.insert_reader is not None:
                self.insert_reader.close()
            self.insert_reader = insert
            self._set_source(source, state, cache, keep_insert=False)
            self.project_path = path

        self._job(Worker(load, self), loaded, "正在读取工程、媒资与缓存")
