"""Compact frame-accurate timeline with semantic range markers."""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QKeyEvent, QMouseEvent, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QWidget


class TimelineWidget(QWidget):
    frame_changed = Signal(int)
    delete_override = Signal(int)
    playback_toggled = Signal(bool)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(78)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.frame_count = 0
        self.fps = 24.0
        self.current_frame = 0
        self.reference_frame: int | None = None
        self.cache_ranges: list[tuple[int, int]] = []
        self.hand_ranges: list[tuple[int, int]] = []
        self.override_indices: set[int] = set()
        self._playing = False
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._advance)

    @property
    def is_playing(self) -> bool:
        return self._playing

    def set_media(self, count: int, fps: float) -> None:
        if count < 0 or fps <= 0:
            raise ValueError("count must be non-negative and fps must be positive")
        self.frame_count, self.fps = int(count), float(fps)
        self.current_frame = min(self.current_frame, max(0, self.frame_count - 1))
        self._timer.setInterval(max(1, round(1000.0 / self.fps)))
        self.update()

    def set_frame(self, index: int) -> None:
        index = max(0, min(int(index), max(0, self.frame_count - 1)))
        if index != self.current_frame:
            self.current_frame = index
            self.frame_changed.emit(index)
        self.update()

    def seek(self, index: int) -> None:
        self.set_frame(index)

    def step(self, delta: int) -> None:
        self.set_frame(self.current_frame + int(delta))

    def toggle_play(self, playing: bool | None = None) -> None:
        desired = not self._playing if playing is None else bool(playing)
        if desired == self._playing:
            return
        self._playing = desired
        if desired and self.frame_count > 0:
            self._timer.start()
        else:
            self._timer.stop()
        self.playback_toggled.emit(desired)
        self.update()

    def set_markers(
        self, reference=None, cache_ranges=(), hand_ranges=(), override_indices=()
    ) -> None:
        self.reference_frame = None if reference is None else int(reference)
        self.cache_ranges = [(int(a), int(b)) for a, b in cache_ranges]
        self.hand_ranges = [(int(a), int(b)) for a, b in hand_ranges]
        self.override_indices = {int(value) for value in override_indices}
        self.update()

    def _advance(self) -> None:
        if self.current_frame + 1 >= self.frame_count:
            self.toggle_play(False)
            return
        self.set_frame(self.current_frame + 1)

    def _x_for_frame(self, frame: int) -> float:
        usable = max(1, self.width() - 16)
        return 8.0 if self.frame_count <= 1 else 8.0 + usable * frame / (self.frame_count - 1)

    def _frame_for_x(self, x: float) -> int:
        if self.frame_count <= 1:
            return 0
        fraction = (x - 8.0) / max(1, self.width() - 16)
        return round(max(0.0, min(1.0, fraction)) * (self.frame_count - 1))

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor("#18181B"))
        y = 34
        painter.setPen(QPen(QColor("#52525B"), 2))
        painter.drawLine(8, y, self.width() - 8, y)
        for ranges, color, top in (
            (self.cache_ranges, QColor("#3B82F6"), 48),
            (self.hand_ranges, QColor("#F59E0B"), 59),
        ):
            painter.setPen(QPen(color, 6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            for start, end in ranges:
                painter.drawLine(self._x_for_frame(start), top, self._x_for_frame(end), top)
        if self.reference_frame is not None:
            x = self._x_for_frame(self.reference_frame)
            painter.setPen(QPen(QColor("#FBBF24"), 2))
            painter.drawLine(x, 12, x, 43)
            painter.drawText(QPointF(x + 3, 13), "★")
        painter.setBrush(QColor("#A855F7"))
        painter.setPen(Qt.PenStyle.NoPen)
        for frame in self.override_indices:
            x = self._x_for_frame(frame)
            painter.drawPolygon(
                QPolygonF([QPointF(x, 20), QPointF(x + 5, 25), QPointF(x, 30), QPointF(x - 5, 25)])
            )
        x = self._x_for_frame(self.current_frame)
        painter.setPen(QPen(QColor("#EF4444"), 2))
        painter.drawLine(x, 7, x, self.height() - 7)
        painter.setPen(QColor("#E4E4E7"))
        painter.drawText(
            8,
            self.height() - 3,
            f"{self.current_frame + 1 if self.frame_count else 0} / {self.frame_count}",
        )
        painter.drawText(self.width() - 70, self.height() - 3, "▶" if not self._playing else "❚❚")

    def mousePressEvent(self, event: QMouseEvent) -> None:
        self.setFocus()
        frame = self._frame_for_x(event.position().x())
        if event.button() == Qt.MouseButton.RightButton:
            if self.override_indices:
                nearest = min(
                    self.override_indices,
                    key=lambda value: abs(self._x_for_frame(value) - event.position().x()),
                )
                if abs(self._x_for_frame(nearest) - event.position().x()) <= 8:
                    self.delete_override.emit(nearest)
            return
        if event.button() == Qt.MouseButton.LeftButton:
            self.set_frame(frame)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if event.buttons() & Qt.MouseButton.LeftButton:
            self.set_frame(self._frame_for_x(event.position().x()))

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_Left:
            self.step(-1)
            event.accept()
            return
        if event.key() == Qt.Key.Key_Right:
            self.step(1)
            event.accept()
            return
        if event.key() == Qt.Key.Key_Home:
            self.set_frame(0)
            event.accept()
            return
        if event.key() == Qt.Key.Key_End:
            self.set_frame(self.frame_count - 1)
            event.accept()
            return
        if event.key() == Qt.Key.Key_Space:
            self.toggle_play()
            event.accept()
            return
        super().keyPressEvent(event)
