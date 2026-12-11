import os
from dataclasses import dataclass

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication, QDialog

from vfx_tracker.ui.model_download import ModelDownloadDialog


@dataclass(frozen=True)
class File:
    name: str
    url: str
    size: int


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def test_part_progress_and_authorization(tmp_path, app):
    file = File("nested/model.bin", "https://example.test/model", 100)
    part = tmp_path / "nested/model.bin.part"
    part.parent.mkdir()
    part.write_bytes(b"x" * 25)
    dialog = ModelDownloadDialog([file], tmp_path)
    assert dialog.rows[file.name].progress.value() == 25
    dialog.authorize()
    assert dialog.result() == QDialog.DialogCode.Accepted


def test_progress_complete_and_safe_cancel(tmp_path, app):
    file = File("model.bin", "https://example.test/model", 100)
    dialog = ModelDownloadDialog([file], tmp_path)
    dialog.set_running()
    dialog.update_progress(file.name, 40, 100)
    assert dialog.rows[file.name].progress.value() == 40 and dialog.running
    requested = []
    dialog.cancellation_requested.connect(lambda: requested.append(True))
    dialog.reject()
    dialog.reject()
    assert requested == [True] and dialog.cancel_pending and not dialog.cancel_button.isEnabled()
    dialog.finish_cancelled()
    assert not dialog.running and dialog.cancel_button.isEnabled()
    dialog.set_running()
    dialog.mark_complete(file.name)
    assert dialog.running and "校验" in dialog.rows[file.name].status.text()
    dialog.finish_success()
    assert not dialog.running and "完成" in dialog.overall_status.text()


def test_invalid_oversize_part_is_not_resumed(tmp_path, app):
    file = File("model.bin", "https://example.test/model", 10)
    (tmp_path / "model.bin.part").write_bytes(b"x" * 11)
    dialog = ModelDownloadDialog([file], tmp_path)
    assert dialog.rows[file.name].progress.value() == 0
