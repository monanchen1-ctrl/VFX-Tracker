"""Zoomable annotation canvas used by the main editor window."""

from __future__ import annotations

from typing import Any

import numpy as np
import cv2
from PySide6.QtCore import QPoint, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QImage, QMouseEvent, QPainter, QPen, QPixmap, QWheelEvent
from PySide6.QtWidgets import (
    QGraphicsEllipseItem,
    QGraphicsItem,
    QGraphicsItemGroup,
    QGraphicsLineItem,
    QGraphicsPixmapItem,
    QGraphicsRectItem,
    QGraphicsScene,
    QGraphicsSimpleTextItem,
    QGraphicsView,
    QLabel,
)


class CanvasView(QGraphicsView):
    """Image canvas with box, point, four-corner and pan tools.

    All emitted coordinates are image/scene coordinates, independent of zoom.
    """

    box_selected = Signal(object)
    point_selected = Signal(float, float, int)
    corners_edited = Signal(object)

    TOOLS = {"box", "points", "corners", "pan"}

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setScene(QGraphicsScene(self))
        self.setBackgroundBrush(QColor("#111113"))
        self.setRenderHints(
            QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform
        )
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._pixmap_item = QGraphicsPixmapItem()
        self.scene().addItem(self._pixmap_item)
        self._annotation_group = QGraphicsItemGroup()
        self._overlay_group = QGraphicsItemGroup()
        self.scene().addItem(self._annotation_group)
        self.scene().addItem(self._overlay_group)
        self._tool = "pan"
        self._frame: np.ndarray | None = None
        self._show_checker = False
        checker = QPixmap(32, 32)
        checker.fill(QColor("#c4c4c4"))
        painter = QPainter(checker)
        painter.fillRect(0, 0, 16, 16, QColor("#e9e9e9"))
        painter.fillRect(16, 16, 16, 16, QColor("#e9e9e9"))
        painter.end()
        self._checker_brush = QBrush(checker)
        self._prompt: Any = None
        self._corners: np.ndarray | None = None
        self._box_start: QPointF | None = None
        self._box_preview: QGraphicsRectItem | None = None
        self._drag_corner: int | None = None
        self._panning = False
        self._pan_position = QPoint()
        self._trajectory: Any = None
        self._points: Any = None
        self._overlays_visible = True
        self._space_pan = False
        self._magnifier = QLabel(self.viewport())
        self._magnifier.setFixedSize(132, 132)
        self._magnifier.setStyleSheet("border: 2px solid #3B82F6; background: #18181B")
        self._magnifier.hide()

    @property
    def tool(self) -> str:
        return self._tool

    def set_tool(self, tool: str) -> None:
        if tool not in self.TOOLS:
            raise ValueError(f"unknown canvas tool: {tool}")
        self._tool = tool
        self.setCursor(
            Qt.CursorShape.OpenHandCursor if tool == "pan" else Qt.CursorShape.CrossCursor
        )

    def set_frame(self, rgb: np.ndarray, *, checker: bool = False) -> None:
        array = np.asarray(rgb)
        if array.ndim != 3 or array.shape[2] not in (3, 4) or array.dtype != np.uint8:
            raise ValueError("frame must be a uint8 RGB or RGBA image")
        self._frame = np.ascontiguousarray(array.copy())
        self._show_checker = checker and array.shape[2] == 4
        h, w, channels = self._frame.shape
        fmt = QImage.Format.Format_RGB888 if channels == 3 else QImage.Format.Format_RGBA8888
        image = QImage(self._frame.data, w, h, self._frame.strides[0], fmt).copy()
        self._pixmap_item.setPixmap(QPixmap.fromImage(image))
        self.scene().setSceneRect(QRectF(0, 0, w, h))
        if self.transform().m11() == 1.0:
            self.fit_to_window()

    def clear_frame(self) -> None:
        self._frame = None
        self._show_checker = False
        self._pixmap_item.setPixmap(QPixmap())
        self.scene().setSceneRect(QRectF())
        self.resetTransform()
        self.set_annotations()
        self.set_overlay()

    def drawBackground(self, painter: QPainter, rect: QRectF) -> None:
        super().drawBackground(painter, rect)
        if self._show_checker:
            painter.fillRect(
                rect.intersected(self._pixmap_item.boundingRect()), self._checker_brush
            )

    def fit_to_window(self) -> None:
        if not self._pixmap_item.pixmap().isNull():
            self.fitInView(self._pixmap_item.boundingRect(), Qt.AspectRatioMode.KeepAspectRatio)

    def reset_zoom(self) -> None:
        self.resetTransform()

    def set_annotations(self, prompt: Any = None, corners: Any = None) -> None:
        self._prompt = prompt
        self._clear_group(self._annotation_group)
        box = getattr(prompt, "box", None) if prompt is not None else None
        points = getattr(prompt, "points", ()) if prompt is not None else ()
        if isinstance(prompt, dict):
            box, points = prompt.get("box"), prompt.get("points", ())
        if box is not None:
            x1, y1, x2, y2 = box
            self._annotation_group.addToGroup(
                QGraphicsRectItem(QRectF(QPointF(x1, y1), QPointF(x2, y2)).normalized())
            )
            self._annotation_group.childItems()[-1].setPen(QPen(QColor("#3B82F6"), 2))
        for point in points:
            x, y, label = point
            item = QGraphicsEllipseItem(x - 4, y - 4, 8, 8)
            item.setBrush(QBrush(QColor("#22C55E" if label > 0 else "#EF4444")))
            item.setPen(QPen(Qt.PenStyle.NoPen))
            self._annotation_group.addToGroup(item)
            glyph = QGraphicsSimpleTextItem("+" if label > 0 else "−")
            glyph.setBrush(QColor("#FFFFFF"))
            glyph.setPos(x - 4.5, y - 9)
            glyph.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
            self._annotation_group.addToGroup(glyph)
        self._corners = (
            None if corners is None else np.asarray(corners, np.float32).reshape(4, 2).copy()
        )
        self._draw_corners()
        self._redraw_overlay()

    def set_overlay(self, trajectory: Any = None, points: Any = None, visible: bool = True) -> None:
        self._trajectory, self._points = trajectory, points
        self._overlays_visible = bool(visible)
        self._redraw_overlay()

    def set_overlays_visible(self, visible: bool) -> None:
        self._overlays_visible = bool(visible)
        self._overlay_group.setVisible(self._overlays_visible)

    def _clear_group(self, group: QGraphicsItemGroup) -> None:
        for child in group.childItems():
            group.removeFromGroup(child)
            self.scene().removeItem(child)

    def _draw_corners(self) -> None:
        if self._corners is None:
            return
        pen = QPen(QColor("#FBBF24"), 2)
        names = ("TL", "TR", "BR", "BL")
        for index, point in enumerate(self._corners):
            nxt = self._corners[(index + 1) % 4]
            line = QGraphicsLineItem(point[0], point[1], nxt[0], nxt[1])
            line.setPen(pen)
            self._annotation_group.addToGroup(line)
            handle = QGraphicsEllipseItem(point[0] - 5, point[1] - 5, 10, 10)
            handle.setBrush(QColor("#FBBF24"))
            handle.setPen(QPen(QColor("#18181B"), 1))
            self._annotation_group.addToGroup(handle)
            label = QGraphicsSimpleTextItem(names[index])
            label.setBrush(QColor("#FBBF24"))
            label.setPos(point[0] + 7, point[1] - 16)
            label.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
            self._annotation_group.addToGroup(label)

    def _redraw_annotations(self) -> None:
        corners = None if self._corners is None else self._corners.copy()
        # Corner dragging never discards prompt graphics; only corner graphics
        # are rebuilt by retaining non-yellow prompt items through a full redraw
        # in the caller. During a drag, drawing the polygon in the foreground is
        # enough to provide immediate feedback.
        self.viewport().update()

    def _redraw_overlay(self) -> None:
        self._clear_group(self._overlay_group)
        if self._corners is not None:
            source = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32)
            matrix = cv2.getPerspectiveTransform(source, self._corners.astype(np.float32))
            grid_pen = QPen(QColor(96, 165, 250, 150), 1, Qt.PenStyle.DashLine)
            # A 4x4 perspective grid has three interior divisions per axis.
            for fraction in (0.25, 0.5, 0.75):
                unit_lines = (
                    np.array([[[fraction, 0], [fraction, 1]]], np.float32),
                    np.array([[[0, fraction], [1, fraction]]], np.float32),
                )
                for unit_line in unit_lines:
                    endpoints = cv2.perspectiveTransform(unit_line, matrix)[0]
                    item = QGraphicsLineItem(*endpoints[0], *endpoints[1])
                    item.setPen(grid_pen)
                    item.setData(0, "perspective-grid")
                    self._overlay_group.addToGroup(item)
        if self._trajectory is not None:
            trajectory = np.asarray(self._trajectory, np.float32).reshape(-1, 2)
            pen = QPen(QColor(59, 130, 246, 210), 2)
            for a, b in zip(trajectory[:-1], trajectory[1:]):
                item = QGraphicsLineItem(a[0], a[1], b[0], b[1])
                item.setPen(pen)
                self._overlay_group.addToGroup(item)
        if self._points is not None:
            for point in self._points:
                x, y = point[:2]
                visible = bool(point[2]) if len(point) > 2 else True
                if visible:
                    dot = QGraphicsEllipseItem(x - 2.5, y - 2.5, 5, 5)
                    dot.setBrush(QColor("#22C55E"))
                    dot.setPen(QPen(Qt.PenStyle.NoPen))
                    dot.setData(0, "visible-point")
                    self._overlay_group.addToGroup(dot)
                else:
                    cross_pen = QPen(QColor("#EF4444"), 2)
                    for x1, y1, x2, y2 in (
                        (x - 3, y - 3, x + 3, y + 3),
                        (x - 3, y + 3, x + 3, y - 3),
                    ):
                        cross = QGraphicsLineItem(x1, y1, x2, y2)
                        cross.setPen(cross_pen)
                        cross.setData(0, "occluded-point")
                        self._overlay_group.addToGroup(cross)
        self._overlay_group.setVisible(self._overlays_visible)

    def wheelEvent(self, event: QWheelEvent) -> None:
        factor = 1.2 if event.angleDelta().y() > 0 else 1 / 1.2
        current = self.transform().m11()
        target = current * factor
        if 0.1 <= target <= 8.0:
            self.scale(factor, factor)
        event.accept()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        pos = self.mapToScene(event.position().toPoint())
        middle_pan = event.button() == Qt.MouseButton.MiddleButton
        if middle_pan or (
            (self._tool == "pan" or self._space_pan) and event.button() == Qt.MouseButton.LeftButton
        ):
            self._panning = True
            self._pan_position = event.position().toPoint()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return
        if self._tool == "box" and event.button() == Qt.MouseButton.LeftButton:
            self._box_start = pos
            self._box_preview = QGraphicsRectItem(QRectF(pos, pos))
            self._box_preview.setPen(QPen(QColor("#3B82F6"), 2, Qt.PenStyle.DashLine))
            self.scene().addItem(self._box_preview)
            event.accept()
            return
        if self._tool == "points" and event.button() in (
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.RightButton,
        ):
            self.point_selected.emit(
                pos.x(), pos.y(), 1 if event.button() == Qt.MouseButton.LeftButton else 0
            )
            event.accept()
            return
        if (
            self._tool == "corners"
            and event.button() == Qt.MouseButton.LeftButton
            and self._corners is not None
        ):
            distances = np.linalg.norm(self._corners - [pos.x(), pos.y()], axis=1)
            tolerance = 12.0 / max(self.transform().m11(), 1e-6)
            index = int(np.argmin(distances))
            if distances[index] <= tolerance:
                self._drag_corner = index
                self._magnifier.show()
                self._update_magnifier(pos)
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        pos = self.mapToScene(event.position().toPoint())
        if self._panning:
            delta = event.position().toPoint() - self._pan_position
            self._pan_position = event.position().toPoint()
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - delta.x())
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - delta.y())
            return
        if self._box_start is not None and self._box_preview is not None:
            self._box_preview.setRect(QRectF(self._box_start, pos).normalized())
            return
        if self._drag_corner is not None and self._corners is not None:
            self._corners[self._drag_corner] = (pos.x(), pos.y())
            self._update_magnifier(pos)
            self._redraw_overlay()
            self.viewport().update()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._panning:
            self._panning = False
            self.setCursor(
                Qt.CursorShape.OpenHandCursor if self._tool == "pan" else Qt.CursorShape.CrossCursor
            )
            return
        if self._box_start is not None and self._box_preview is not None:
            rect = self._box_preview.rect().normalized()
            self.scene().removeItem(self._box_preview)
            self._box_preview = None
            self._box_start = None
            if rect.width() >= 1 and rect.height() >= 1:
                self.box_selected.emit((rect.left(), rect.top(), rect.right(), rect.bottom()))
            return
        if self._drag_corner is not None:
            self._drag_corner = None
            self._magnifier.hide()
            edited = self._corners.copy()
            self.set_annotations(self._prompt, edited)
            self.corners_edited.emit(edited)
            return
        super().mouseReleaseEvent(event)

    def _update_magnifier(self, scene_pos: QPointF) -> None:
        if self._frame is None:
            return
        x, y = round(scene_pos.x()), round(scene_pos.y())
        h, w = self._frame.shape[:2]
        r = 16
        x0, y0, x1, y1 = max(0, x - r), max(0, y - r), min(w, x + r + 1), min(h, y + r + 1)
        crop = np.ascontiguousarray(self._frame[y0:y1, x0:x1])
        if crop.size == 0:
            return
        fmt = QImage.Format.Format_RGB888 if crop.shape[2] == 3 else QImage.Format.Format_RGBA8888
        image = QImage(crop.data, crop.shape[1], crop.shape[0], crop.strides[0], fmt).copy()
        pixmap = QPixmap.fromImage(image).scaled(
            128, 128, Qt.AspectRatioMode.IgnoreAspectRatio, Qt.TransformationMode.FastTransformation
        )
        painter = QPainter(pixmap)
        painter.setPen(QPen(QColor("#FBBF24"), 1))
        painter.drawLine(64, 0, 64, 128)
        painter.drawLine(0, 64, 128, 64)
        painter.end()
        self._magnifier.setPixmap(pixmap)
        self._magnifier.move(max(4, self.viewport().width() - 140), 8)

    def drawForeground(self, painter: QPainter, rect: QRectF) -> None:
        super().drawForeground(painter, rect)
        if self._drag_corner is not None and self._corners is not None:
            painter.setPen(QPen(QColor("#FBBF24"), 2 / max(self.transform().m11(), 1e-6)))
            for index in range(4):
                a, b = self._corners[index], self._corners[(index + 1) % 4]
                painter.drawLine(QPointF(*a), QPointF(*b))

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_F:
            self.fit_to_window()
            event.accept()
            return
        if event.key() == Qt.Key.Key_Space and not event.isAutoRepeat():
            self._space_pan = True
            self.setCursor(Qt.CursorShape.OpenHandCursor)
            event.accept()
            return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_Space and not event.isAutoRepeat():
            self._space_pan = False
            self.setCursor(
                Qt.CursorShape.OpenHandCursor if self._tool == "pan" else Qt.CursorShape.CrossCursor
            )
            event.accept()
            return
        super().keyReleaseEvent(event)
