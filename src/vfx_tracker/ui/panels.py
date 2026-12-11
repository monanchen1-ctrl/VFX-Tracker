"""Mode-aware composition and export settings panel."""

from __future__ import annotations

from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from vfx_tracker.config import (
    AudioStrategy,
    BackgroundMode,
    ExportFormat,
    FitMode,
    Mode,
    RegionAction,
    SamVariant,
    TimeStrategy,
)

REGION_ACTION_LABELS = {
    RegionAction.GREEN: "抠除为绿幕",
    RegionAction.TRANSPARENT: "抠除为透明",
    RegionAction.KEEP_SELECTION: "保留选中物品",
}


def _combo(entries) -> QComboBox:
    combo = QComboBox()
    for label, value in entries:
        combo.addItem(label, value)
    return combo


class SettingsPanel(QWidget):
    """Right-side controls that read and write :class:`ProjectState`."""

    changed = Signal()
    export_requested = Signal()
    reveal_requested = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._syncing = False
        self._mode = Mode.CUTOUT
        self._chroma = (0, 255, 0)
        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(8)

        self.composition_group = QGroupBox("合成参数")
        composition = QFormLayout(self.composition_group)
        self.keep_hand_check = QCheckBox("连带保留握持手部")
        composition.addRow(self.keep_hand_check)
        self.background_combo = _combo(
            [
                ("保留原背景", BackgroundMode.KEEP_BG),
                ("纯绿色背景", BackgroundMode.GREEN),
                ("透明背景", BackgroundMode.TRANSPARENT),
            ]
        )
        composition.addRow("背景选项", self.background_combo)
        self.region_action_combo = _combo(
            (label, value) for value, label in REGION_ACTION_LABELS.items()
        )
        composition.addRow("抠除区域", self.region_action_combo)
        self.chroma_button = QPushButton()
        composition.addRow("幕布颜色", self.chroma_button)
        self.choke_spin = QSpinBox()
        self.choke_spin.setRange(-10, 10)
        self.choke_spin.setSuffix(" px")
        composition.addRow("边缘收缩/扩张", self.choke_spin)
        self.feather_spin = QDoubleSpinBox()
        self.feather_spin.setRange(0, 10)
        self.feather_spin.setDecimals(1)
        self.feather_spin.setSingleStep(0.5)
        self.feather_spin.setSuffix(" px")
        self.feather_label = QLabel("主体外缘羽化")
        composition.addRow(self.feather_label, self.feather_spin)
        root.addWidget(self.composition_group)

        self.planar_group = QGroupBox("屏幕贴入")
        planar = QFormLayout(self.planar_group)
        self.fit_combo = _combo(
            [
                ("等比裁切铺满", FitMode.COVER),
                ("四角拉伸铺满", FitMode.STRETCH),
                ("等比完整居中", FitMode.CONTAIN),
            ]
        )
        planar.addRow("尺寸适配", self.fit_combo)
        self.strict_screen_check = QCheckBox("严格贴合 AI 屏幕边界")
        planar.addRow(self.strict_screen_check)
        self.opacity_slider = QSlider(Qt.Orientation.Horizontal)
        self.opacity_slider.setRange(0, 100)
        self.opacity_label = QLabel("100%")
        opacity_row = QWidget()
        opacity_layout = QHBoxLayout(opacity_row)
        opacity_layout.setContentsMargins(0, 0, 0, 0)
        opacity_layout.addWidget(self.opacity_slider)
        opacity_layout.addWidget(self.opacity_label)
        planar.addRow("贴入不透明度", opacity_row)
        self.radius_spin = QDoubleSpinBox()
        self.radius_spin.setRange(0, 60)
        self.radius_spin.setSuffix(" px")
        planar.addRow("圆角半径", self.radius_spin)
        self.insert_feather_spin = QDoubleSpinBox()
        self.insert_feather_spin.setRange(0, 10)
        self.insert_feather_spin.setDecimals(1)
        self.insert_feather_spin.setSingleStep(0.5)
        self.insert_feather_spin.setSuffix(" px")
        planar.addRow("贴片边缘羽化", self.insert_feather_spin)
        root.addWidget(self.planar_group)

        self.time_group = QGroupBox("贴入素材时间")
        timing = QFormLayout(self.time_group)
        self.time_combo = _combo(
            [
                ("循环播放", TimeStrategy.LOOP),
                ("末帧定格", TimeStrategy.FREEZE),
                ("起始帧偏移", TimeStrategy.OFFSET),
            ]
        )
        timing.addRow("时长策略", self.time_combo)
        self.offset_spin = QDoubleSpinBox()
        self.offset_spin.setRange(0, 86400)
        self.offset_spin.setDecimals(3)
        self.offset_spin.setSuffix(" s")
        timing.addRow("起始偏移", self.offset_spin)
        root.addWidget(self.time_group)

        self.tracking_group = QGroupBox("跟踪与精修")
        tracking = QFormLayout(self.tracking_group)
        self.sam_variant_combo = _combo(
            [
                ("自动（本地 Large 优先）", SamVariant.AUTO),
                ("Large · 高精度", SamVariant.LARGE),
                ("Small · 低显存", SamVariant.SMALL),
            ]
        )
        tracking.addRow("SAM 2.1 模型", self.sam_variant_combo)
        self.smooth_spin = QSpinBox()
        self.smooth_spin.setRange(1, 99)
        self.smooth_spin.setSingleStep(2)
        tracking.addRow("轨迹平滑窗口", self.smooth_spin)
        self.precise_check = QCheckBox("MatAnyone 2 精细抠像")
        tracking.addRow(self.precise_check)
        root.addWidget(self.tracking_group)

        self.export_group = QGroupBox("导出")
        exporting = QFormLayout(self.export_group)
        self.format_combo = _combo(
            [
                ("MP4 · H.264", ExportFormat.MP4),
                ("MOV · ProRes 4444", ExportFormat.MOV),
                ("WebM · VP9 Alpha", ExportFormat.WEBM),
                ("PNG RGBA 序列", ExportFormat.PNG),
            ]
        )
        exporting.addRow("格式", self.format_combo)
        self.transparency_label = QLabel()
        self.transparency_label.setWordWrap(True)
        exporting.addRow("Alpha", self.transparency_label)
        self.audio_combo = _combo(
            [
                ("保留源视频", AudioStrategy.SOURCE),
                ("仅贴入视频", AudioStrategy.INSERT),
                ("双轨混音", AudioStrategy.MIX),
                ("静音", AudioStrategy.MUTE),
            ]
        )
        exporting.addRow("音频", self.audio_combo)
        self.source_volume_spin = QSpinBox()
        self.source_volume_spin.setRange(0, 150)
        self.source_volume_spin.setSuffix(" %")
        exporting.addRow("源视频音量", self.source_volume_spin)
        self.insert_volume_spin = QSpinBox()
        self.insert_volume_spin.setRange(0, 150)
        self.insert_volume_spin.setSuffix(" %")
        exporting.addRow("贴入音量", self.insert_volume_spin)
        self.crf_spin = QSpinBox()
        self.crf_spin.setRange(0, 51)
        exporting.addRow("CRF", self.crf_spin)
        buttons = QWidget()
        button_layout = QHBoxLayout(buttons)
        button_layout.setContentsMargins(0, 0, 0, 0)
        self.export_button = QPushButton("开始导出")
        self.export_button.setObjectName("primaryButton")
        self.reveal_button = QPushButton("打开位置")
        button_layout.addWidget(self.export_button)
        button_layout.addWidget(self.reveal_button)
        exporting.addRow(buttons)
        root.addWidget(self.export_group)
        root.addStretch(1)

        self._value_widgets = [
            self.keep_hand_check,
            self.background_combo,
            self.region_action_combo,
            self.choke_spin,
            self.feather_spin,
            self.fit_combo,
            self.strict_screen_check,
            self.opacity_slider,
            self.radius_spin,
            self.insert_feather_spin,
            self.time_combo,
            self.offset_spin,
            self.smooth_spin,
            self.precise_check,
            self.sam_variant_combo,
            self.format_combo,
            self.audio_combo,
            self.source_volume_spin,
            self.insert_volume_spin,
            self.crf_spin,
        ]
        for widget in self._value_widgets:
            if widget in (self.background_combo, self.region_action_combo):
                continue
            signal = (
                getattr(widget, "valueChanged", None)
                or getattr(widget, "currentIndexChanged", None)
                or getattr(widget, "toggled", None)
            )
            signal.connect(self._on_value_changed)
        self.background_combo.currentIndexChanged.connect(self._on_transparency_choice)
        self.region_action_combo.currentIndexChanged.connect(self._on_transparency_choice)
        self.chroma_button.clicked.connect(self._choose_chroma)
        self.export_button.clicked.connect(self.export_requested)
        self.reveal_button.clicked.connect(self.reveal_requested)
        self._refresh_color()
        self._update_dependencies()

    def _on_value_changed(self, *args) -> None:
        self.opacity_label.setText(f"{self.opacity_slider.value()}%")
        self._update_dependencies()
        if not self._syncing:
            self.changed.emit()

    def _update_dependencies(self) -> None:
        is_offset = self.time_combo.currentData() == TimeStrategy.OFFSET
        self.offset_spin.setEnabled(is_offset)
        audio = AudioStrategy(self.audio_combo.currentData())
        format_ = ExportFormat(self.format_combo.currentData())
        has_audio = format_ != ExportFormat.PNG
        self.audio_combo.setEnabled(has_audio)
        self.source_volume_spin.setEnabled(
            has_audio and audio in (AudioStrategy.SOURCE, AudioStrategy.MIX)
        )
        self.insert_volume_spin.setEnabled(
            has_audio and audio in (AudioStrategy.INSERT, AudioStrategy.MIX)
        )
        requests_alpha = self._requests_transparency()
        if requests_alpha and format_ == ExportFormat.MP4:
            self.transparency_label.setText(
                "⚠ MP4 不支持透明通道；将按幕布色铺底，或改用 MOV / WebM / PNG"
            )
            self.transparency_label.setStyleSheet("color: #F59E0B")
        else:
            self.transparency_label.setText("保留透明通道" if format_.transparent else "无透明选项")
            self.transparency_label.setStyleSheet("")
        self.crf_spin.setEnabled(format_ == ExportFormat.MP4)
        self.radius_spin.setEnabled(not self.strict_screen_check.isChecked())
        self.chroma_button.setEnabled(
            self.background_combo.currentData() == BackgroundMode.GREEN
            or (
                self._mode == Mode.CUTOUT
                and self.region_action_combo.currentData() == RegionAction.GREEN
            )
            or (requests_alpha and format_ == ExportFormat.MP4)
        )
        external_feather = (
            self._mode == Mode.CUTOUT
            or self.background_combo.currentData() != BackgroundMode.KEEP_BG
        )
        self.feather_label.setVisible(external_feather)
        self.feather_spin.setVisible(external_feather)
        keep_selection = (
            self._mode == Mode.CUTOUT
            and self.region_action_combo.currentData() == RegionAction.KEEP_SELECTION
        )
        self.keep_hand_check.setEnabled(keep_selection)

    def _requests_transparency(self) -> bool:
        return self.background_combo.currentData() == BackgroundMode.TRANSPARENT or (
            self._mode == Mode.CUTOUT
            and self.region_action_combo.currentData() == RegionAction.TRANSPARENT
        )

    def _on_transparency_choice(self, *args) -> None:
        if self._syncing:
            return
        self._syncing = True
        try:
            if (
                self._mode == Mode.CUTOUT
                and self.region_action_combo.currentData() == RegionAction.KEEP_SELECTION
                and self.background_combo.currentData() == BackgroundMode.KEEP_BG
            ):
                self._set_combo(self.background_combo, BackgroundMode.GREEN)
            if (
                self._requests_transparency()
                and self.format_combo.currentData() == ExportFormat.MP4
            ):
                self._set_combo(self.format_combo, ExportFormat.MOV)
        finally:
            self._syncing = False
        self._update_dependencies()
        self.changed.emit()

    def _choose_chroma(self) -> None:
        color = QColorDialog.getColor(QColor(*self._chroma), self, "选择幕布颜色")
        if color.isValid():
            self._chroma = (color.red(), color.green(), color.blue())
            self._refresh_color()
            if not self._syncing:
                self.changed.emit()

    def _refresh_color(self) -> None:
        r, g, b = self._chroma
        self.chroma_button.setText(f"#{r:02X}{g:02X}{b:02X}")
        foreground = "#000000" if (r * 299 + g * 587 + b * 114) > 150000 else "#FFFFFF"
        self.chroma_button.setStyleSheet(f"background: rgb({r},{g},{b}); color: {foreground}")

    @staticmethod
    def _set_combo(combo: QComboBox, value) -> None:
        index = combo.findData(value)
        if index >= 0:
            combo.setCurrentIndex(index)

    def sync(self, state) -> None:
        """Populate controls without emitting ``changed``."""
        self._syncing = True
        blockers = [QSignalBlocker(widget) for widget in self._value_widgets]
        try:
            composition, export = state.composition, state.export
            self.keep_hand_check.setChecked(composition.keep_hand)
            self._chroma = tuple(composition.chroma)
            self._refresh_color()
            self.choke_spin.setValue(composition.choke)
            self.feather_spin.setValue(composition.feather)
            self._set_combo(self.fit_combo, composition.fit)
            self._set_combo(self.background_combo, composition.background)
            self._set_combo(self.region_action_combo, composition.region_action)
            self.strict_screen_check.setChecked(composition.strict_screen)
            self.opacity_slider.setValue(round(composition.opacity * 100))
            self.opacity_label.setText(f"{self.opacity_slider.value()}%")
            self.radius_spin.setValue(composition.radius)
            self.insert_feather_spin.setValue(composition.insert_feather)
            self._set_combo(self.time_combo, state.time_strategy)
            self.offset_spin.setValue(state.offset_seconds)
            self.smooth_spin.setValue(state.smooth)
            self.precise_check.setChecked(state.precise)
            self._set_combo(self.sam_variant_combo, state.sam_variant)
            self._set_combo(self.format_combo, export.format)
            self._set_combo(self.audio_combo, export.audio)
            self.source_volume_spin.setValue(round(export.source_volume * 100))
            self.insert_volume_spin.setValue(round(export.insert_volume * 100))
            self.crf_spin.setValue(export.crf)
        finally:
            del blockers
            self._syncing = False
        mode = state.composition.mode
        self._mode = mode
        picture = mode == Mode.PICTURE_IN_PICTURE
        self.planar_group.setVisible(picture)
        self.time_group.setVisible(picture)
        self.region_action_combo.setVisible(not picture)
        label = self.composition_group.layout().labelForField(self.region_action_combo)
        if label is not None:
            label.setVisible(not picture)
        self.keep_hand_check.setVisible(not picture)
        self._update_dependencies()

    def apply(self, state) -> None:
        """Update a ``ProjectState`` in place from the current controls."""
        composition, export = state.composition, state.export
        composition.keep_hand = self.keep_hand_check.isChecked()
        composition.chroma = self._chroma
        composition.choke = self.choke_spin.value()
        composition.feather = self.feather_spin.value()
        composition.insert_feather = self.insert_feather_spin.value()
        composition.fit = FitMode(self.fit_combo.currentData())
        composition.background = BackgroundMode(self.background_combo.currentData())
        composition.region_action = RegionAction(self.region_action_combo.currentData())
        composition.strict_screen = self.strict_screen_check.isChecked()
        composition.opacity = self.opacity_slider.value() / 100.0
        composition.radius = self.radius_spin.value()
        state.time_strategy = TimeStrategy(self.time_combo.currentData())
        state.offset_seconds = self.offset_spin.value()
        state.smooth = self.smooth_spin.value()
        state.precise = self.precise_check.isChecked()
        state.sam_variant = SamVariant(self.sam_variant_combo.currentData())
        export.format = ExportFormat(self.format_combo.currentData())
        export.audio = AudioStrategy(self.audio_combo.currentData())
        export.source_volume = self.source_volume_spin.value() / 100.0
        export.insert_volume = self.insert_volume_spin.value() / 100.0
        export.crf = self.crf_spin.value()
