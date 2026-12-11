"""Detailed authorization and progress UI for model checkpoint downloads.

The dialog deliberately performs no network I/O.  A controller authorizes the
download with ``exec()``, then can reuse the same instance in running mode and
connect worker signals to the public slots below.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import Qt, Signal, Slot
from PySide6.QtGui import QCloseEvent, QDesktopServices
from PySide6.QtCore import QUrl
from PySide6.QtWidgets import (
    QDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)


def _size_text(size: int) -> str:
    value = float(max(0, size))
    for unit in ("B", "KiB", "MiB", "GiB"):
        if value < 1024 or unit == "GiB":
            return f"{value:.0f} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} GiB"


@dataclass
class _Row:
    file: object
    target: Path
    part: Path
    progress: QProgressBar
    status: QLabel
    source: QPushButton


class ModelDownloadDialog(QDialog):
    """Authorize checkpoint downloads and display resumable progress.

    ``files`` items must expose ``name``, ``url`` and ``size``.  Existing part
    files count as resumable only when their size is between zero and the
    expected size (inclusive), matching :class:`ModelManager` semantics.
    """

    cancellation_requested = Signal()

    def __init__(self, files, root, parent=None) -> None:
        super().__init__(parent)
        self.files = tuple(files)
        self.root = Path(root)
        self.rows: dict[str, _Row] = {}
        self._running = False
        self._cancel_pending = False
        self.setWindowTitle("模型权重下载")
        self.setMinimumWidth(720)
        self.setModal(True)

        layout = QVBoxLayout(self)
        self.summary_label = QLabel(
            "以下 AI 模型权重尚未就绪。确认后将从官方来源下载，已完成的 .part 文件会自动断点续传。"
        )
        self.summary_label.setWordWrap(True)
        layout.addWidget(self.summary_label)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        content = QWidget()
        grid = QGridLayout(content)
        for column, title in enumerate(("模型", "来源", "大小", "目标位置", "进度 / 状态")):
            heading = QLabel(f"<b>{title}</b>")
            grid.addWidget(heading, 0, column)
        for row_index, file in enumerate(self.files, 1):
            target = self.root / file.name
            part = target.with_suffix(target.suffix + ".part")
            done = part.stat().st_size if part.is_file() else 0
            if done < 0 or done > int(file.size):
                done = 0
            name = QLabel(str(file.name))
            name.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            source = QPushButton("打开官方链接")
            source.setToolTip(str(file.url))
            source.setFlat(True)
            source.clicked.connect(
                lambda checked=False, url=str(file.url): QDesktopServices.openUrl(QUrl(url))
            )
            size = QLabel(_size_text(int(file.size)))
            destination = QLabel(str(target.parent))
            destination.setToolTip(str(target))
            destination.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            progress = QProgressBar()
            progress.setRange(0, max(1, int(file.size)))
            progress.setValue(done)
            progress.setFormat(f"{_size_text(done)} / {_size_text(int(file.size))}  %p%")
            status = QLabel("可续传" if done else "等待授权")
            stack = QWidget()
            stack_layout = QVBoxLayout(stack)
            stack_layout.setContentsMargins(0, 0, 0, 0)
            stack_layout.setSpacing(2)
            stack_layout.addWidget(progress)
            stack_layout.addWidget(status)
            grid.addWidget(name, row_index, 0)
            grid.addWidget(source, row_index, 1)
            grid.addWidget(size, row_index, 2)
            grid.addWidget(destination, row_index, 3)
            grid.addWidget(stack, row_index, 4)
            self.rows[str(file.name)] = _Row(file, target, part, progress, status, source)
        grid.setColumnStretch(3, 1)
        grid.setColumnStretch(4, 2)
        scroll.setWidget(content)
        layout.addWidget(scroll, 1)

        self.manual_hint = QLabel(
            f"下载失败时，可从上方官方链接手动下载并放入：<code>{self.root}</code>"
        )
        self.manual_hint.setWordWrap(True)
        layout.addWidget(self.manual_hint)
        self.overall_status = QLabel("等待用户授权")
        layout.addWidget(self.overall_status)

        buttons = QHBoxLayout()
        self.authorize_button = QPushButton("授权并开始下载")
        self.authorize_button.setDefault(True)
        self.cancel_button = QPushButton("取消")
        buttons.addStretch(1)
        buttons.addWidget(self.authorize_button)
        buttons.addWidget(self.cancel_button)
        layout.addLayout(buttons)
        self.authorize_button.clicked.connect(self.authorize)
        self.cancel_button.clicked.connect(self.reject)

    @property
    def running(self) -> bool:
        return self._running

    @property
    def cancel_pending(self) -> bool:
        return self._cancel_pending

    @Slot()
    def authorize(self) -> None:
        """Finish the authorization phase with standard ``Accepted`` result."""
        if not self._running:
            self.accept()

    @Slot()
    def set_running(self) -> None:
        """Switch the authorized dialog into reusable nonblocking progress mode."""
        self._running = True
        self._cancel_pending = False
        self.setModal(False)
        self.setResult(0)
        self.authorize_button.hide()
        self.cancel_button.setText("安全取消")
        self.cancel_button.setEnabled(True)
        self.overall_status.setText("正在准备下载…")
        for row in self.rows.values():
            if row.progress.value() < row.progress.maximum():
                row.status.setText("等待下载")

    @Slot(str, int, int)
    def update_progress(self, name: str, done: int, total: int = 0) -> None:
        row = self._row(name)
        expected = int(total) if total > 0 else int(row.file.size)
        done = max(0, min(int(done), expected))
        row.progress.setRange(0, max(1, expected))
        row.progress.setValue(done)
        row.progress.setFormat(f"{_size_text(done)} / {_size_text(expected)}  %p%")
        row.status.setText("正在下载")
        self.overall_status.setText(f"正在下载 {name}")

    @Slot(str, str)
    def set_file_status(self, name: str, text: str) -> None:
        self._row(name).status.setText(text)
        self.overall_status.setText(text)

    @Slot(str)
    def mark_complete(self, name: str) -> None:
        row = self._row(name)
        row.progress.setValue(row.progress.maximum())
        row.status.setText("已完成并校验")

    @Slot(str, str)
    def set_error(self, name: str, message: str) -> None:
        row = self._row(name)
        row.status.setText("下载失败")
        self._running = False
        self._cancel_pending = False
        self.cancel_button.setText("关闭")
        self.cancel_button.setEnabled(True)
        self.overall_status.setText(
            f"{name} 下载失败：{message}\n请使用官方链接手动下载到 {row.target}"
        )

    @Slot()
    def finish_success(self) -> None:
        self._running = False
        self._cancel_pending = False
        self.overall_status.setText("全部模型下载并校验完成")
        self.cancel_button.setText("关闭")
        self.cancel_button.setEnabled(True)

    @Slot()
    def finish_cancelled(self) -> None:
        self._running = False
        self._cancel_pending = False
        self.overall_status.setText("下载已安全取消，已下载的 .part 文件将在下次续传")
        self.cancel_button.setText("关闭")
        self.cancel_button.setEnabled(True)

    def reject(self) -> None:
        if self._running:
            if not self._cancel_pending:
                self._cancel_pending = True
                self.cancel_button.setEnabled(False)
                self.overall_status.setText("正在安全取消，请稍候…")
                self.cancellation_requested.emit()
            return
        super().reject()

    def closeEvent(self, event: QCloseEvent) -> None:
        if self._running:
            self.reject()
            event.ignore()
            return
        super().closeEvent(event)

    def _row(self, name: str) -> _Row:
        try:
            return self.rows[str(name)]
        except KeyError as error:
            raise KeyError(f"unknown model file: {name}") from error
