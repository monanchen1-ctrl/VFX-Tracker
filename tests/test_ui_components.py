import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication
from PySide6.QtWidgets import QGraphicsLineItem, QGraphicsSimpleTextItem

from vfx_tracker.config import Prompt
from vfx_tracker.config import (
    AudioStrategy,
    BackgroundMode,
    ExportFormat,
    Mode,
    RegionAction,
    SamVariant,
    TimeStrategy,
)
from vfx_tracker.project_state import ProjectState
from vfx_tracker.ui import CanvasView, TimelineWidget
from vfx_tracker.ui.panels import SettingsPanel


@pytest.fixture(scope="session")
def app():
    return QApplication.instance() or QApplication([])


def mouse_event(kind, point, button, buttons=None):
    return QMouseEvent(
        kind,
        point,
        point,
        button,
        button if buttons is None else buttons,
        Qt.KeyboardModifier.NoModifier,
    )


def test_canvas_frame_annotations_and_coordinate_signals(app):
    view = CanvasView()
    view.resize(320, 240)
    view.show()
    view.set_frame(np.zeros((100, 200, 3), np.uint8))
    view.set_annotations(
        Prompt(box=(10, 10, 40, 40), points=[(20, 20, 1)]),
        np.array([[10, 10], [100, 10], [100, 80], [10, 80]]),
    )
    assert view.scene().sceneRect().size().toTuple() == (200.0, 100.0)
    selected = []
    view.point_selected.connect(lambda x, y, label: selected.append((x, y, label)))
    view.set_tool("points")
    viewport_point = view.mapFromScene(50, 40)
    view.mousePressEvent(
        mouse_event(QMouseEvent.Type.MouseButtonPress, viewport_point, Qt.MouseButton.LeftButton)
    )
    assert selected and selected[0][2] == 1
    assert abs(selected[0][0] - 50) < 1 and abs(selected[0][1] - 40) < 1


def test_canvas_box_and_corner_edit_signals(app):
    view = CanvasView()
    view.resize(300, 200)
    view.show()
    view.set_frame(np.zeros((100, 100, 3), np.uint8))
    boxes = []
    view.box_selected.connect(boxes.append)
    view.set_tool("box")
    a, b = view.mapFromScene(10, 20), view.mapFromScene(60, 70)
    view.mousePressEvent(
        mouse_event(QMouseEvent.Type.MouseButtonPress, a, Qt.MouseButton.LeftButton)
    )
    view.mouseMoveEvent(
        mouse_event(
            QMouseEvent.Type.MouseMove, b, Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton
        )
    )
    view.mouseReleaseEvent(
        mouse_event(QMouseEvent.Type.MouseButtonRelease, b, Qt.MouseButton.LeftButton)
    )
    assert np.allclose(boxes[0], (10, 20, 60, 70), atol=1)
    corners = np.array([[10, 10], [80, 10], [80, 80], [10, 80]], np.float32)
    view.set_annotations(None, corners)
    edited = []
    view.corners_edited.connect(edited.append)
    view.set_tool("corners")
    a, b = view.mapFromScene(10, 10), view.mapFromScene(15, 17)
    view.mousePressEvent(
        mouse_event(QMouseEvent.Type.MouseButtonPress, a, Qt.MouseButton.LeftButton)
    )
    view.mouseMoveEvent(
        mouse_event(
            QMouseEvent.Type.MouseMove, b, Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton
        )
    )
    view.mouseReleaseEvent(
        mouse_event(QMouseEvent.Type.MouseButtonRelease, b, Qt.MouseButton.LeftButton)
    )
    assert np.allclose(edited[0][0], (15, 17), atol=1)


def test_canvas_annotation_glyphs_crosses_and_perspective_grid(app):
    view = CanvasView()
    view.set_frame(np.zeros((100, 120, 3), np.uint8))
    prompt = Prompt(points=[(15, 15, 1), (25, 25, 0)])
    corners = np.array([[10, 10], [100, 14], [90, 80], [18, 88]], np.float32)
    view.set_annotations(prompt, corners)
    view.set_overlay([(10, 10), (20, 20)], [(30, 30, 1), (40, 40, 0)], True)
    labels = {
        item.text()
        for item in view._annotation_group.childItems()
        if isinstance(item, QGraphicsSimpleTextItem)
    }
    assert {"TL", "TR", "BR", "BL", "+", "−"} <= labels
    grid = [item for item in view._overlay_group.childItems() if item.data(0) == "perspective-grid"]
    crosses = [
        item for item in view._overlay_group.childItems() if item.data(0) == "occluded-point"
    ]
    assert len(grid) == 6 and len(crosses) == 2
    old_lines = [
        (item.line().x1(), item.line().y1(), item.line().x2(), item.line().y2()) for item in grid
    ]
    view._corners[0] = (5, 3)
    view._redraw_overlay()
    new_grid = [
        item for item in view._overlay_group.childItems() if item.data(0) == "perspective-grid"
    ]
    new_lines = [
        (item.line().x1(), item.line().y1(), item.line().x2(), item.line().y2())
        for item in new_grid
    ]
    assert old_lines != new_lines


def test_timeline_seek_step_markers_and_playback(app):
    timeline = TimelineWidget()
    timeline.resize(500, 80)
    timeline.set_media(10, 25)
    emitted = []
    timeline.frame_changed.connect(emitted.append)
    timeline.set_frame(4)
    timeline.step(1)
    timeline.step(-2)
    assert timeline.current_frame == 3 and emitted[-1] == 3
    timeline.set_markers(2, [(1, 8)], [(3, 4)], [6])
    assert timeline.reference_frame == 2 and timeline.override_indices == {6}
    states = []
    timeline.playback_toggled.connect(states.append)
    timeline.toggle_play(True)
    assert timeline.is_playing and timeline._timer.interval() == 40
    timeline.toggle_play(False)
    assert states == [True, False]


def test_timeline_delete_override(app):
    timeline = TimelineWidget()
    timeline.resize(500, 80)
    timeline.set_media(10, 24)
    timeline.set_markers(override_indices=[5])
    deleted = []
    timeline.delete_override.connect(deleted.append)
    x = timeline._x_for_frame(5)
    event = QMouseEvent(
        QMouseEvent.Type.MouseButtonPress,
        QPoint(int(x), 25),
        QPoint(int(x), 25),
        Qt.MouseButton.RightButton,
        Qt.MouseButton.RightButton,
        Qt.KeyboardModifier.NoModifier,
    )
    timeline.mousePressEvent(event)
    assert deleted == [5]


def test_settings_panel_sync_apply_and_mode_visibility(app):
    state = ProjectState()
    state.composition.mode = Mode.PICTURE_IN_PICTURE
    state.composition.background = BackgroundMode.TRANSPARENT
    state.composition.opacity = 0.73
    state.time_strategy = TimeStrategy.OFFSET
    state.offset_seconds = 1.25
    state.export.format = ExportFormat.MOV
    state.export.audio = AudioStrategy.MIX
    state.sam_variant = SamVariant.LARGE
    state.composition.feather = 4.0
    state.composition.insert_feather = 9.0
    panel = SettingsPanel()
    changes = []
    panel.changed.connect(lambda: changes.append(1))
    panel.sync(state)
    assert not changes and panel.planar_group.isVisibleTo(panel)
    assert panel.opacity_slider.value() == 73 and panel.offset_spin.isEnabled()
    assert panel.feather_spin.value() == 4.0
    assert panel.insert_feather_spin.value() == 9.0
    assert panel.sam_variant_combo.currentData() == SamVariant.LARGE
    assert panel.feather_spin.isVisibleTo(panel)
    panel.opacity_slider.setValue(65)
    panel.source_volume_spin.setValue(125)
    panel.apply(state)
    assert changes and state.composition.opacity == 0.65 and state.export.source_volume == 1.25
    panel.background_combo.setCurrentIndex(panel.background_combo.findData(BackgroundMode.KEEP_BG))
    assert not panel.feather_spin.isVisible()
    panel.insert_feather_spin.setValue(6.5)
    panel.apply(state)
    assert state.composition.insert_feather == 6.5 and state.composition.feather == 4.0
    state.composition.mode = Mode.CUTOUT
    state.composition.region_action = RegionAction.GREEN
    state.composition.background = BackgroundMode.KEEP_BG
    state.export.format = ExportFormat.MP4
    panel.sync(state)
    assert not panel.planar_group.isVisible()
    assert panel.region_action_combo.isVisibleTo(panel)
    # Choosing transparency auto-upgrades MP4 exactly at choice time.
    panel.region_action_combo.setCurrentIndex(
        panel.region_action_combo.findData(RegionAction.TRANSPARENT)
    )
    assert panel.format_combo.currentData() == ExportFormat.MOV
    # A deliberate manual MP4 choice remains selected and displays a warning.
    panel.format_combo.setCurrentIndex(panel.format_combo.findData(ExportFormat.MP4))
    assert (
        panel.format_combo.currentData() == ExportFormat.MP4
        and "不支持透明" in panel.transparency_label.text()
    )
    # KEEP_SELECTION cannot pair with KEEP_BG; it coherently switches to green.
    panel.region_action_combo.setCurrentIndex(
        panel.region_action_combo.findData(RegionAction.KEEP_SELECTION)
    )
    assert panel.background_combo.currentData() == BackgroundMode.GREEN
    panel.apply(state)
    assert state.composition.region_action == RegionAction.KEEP_SELECTION
