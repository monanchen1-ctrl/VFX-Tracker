import argparse
import io
import multiprocessing
import os
from pathlib import Path
import sys

from PySide6.QtCore import QTimer
from PySide6.QtGui import QColor, QFont, QFontDatabase, QIcon, QPalette
from PySide6.QtWidgets import QApplication

from .config import APP_NAME, BUNDLE_DIR, ROOT
from .ui.main_window import MainWindow


THEME = """
QMainWindow, QWidget { background: #18181b; color: #eeeef0; }
QStatusBar, QWidget#sidePanel, QGroupBox { background: #222225; }
QGroupBox { border: 1px solid #3b3b42; border-radius: 6px; margin-top: 13px; padding: 9px 5px 5px; }
QGroupBox::title { subcontrol-origin: margin; left: 8px; padding: 0 5px; color: #d6d6de; }
QLabel, QCheckBox, QRadioButton { background: transparent; }
QPushButton, QComboBox, QSpinBox, QDoubleSpinBox { background: #29292d; border: 1px solid #42424b; border-radius: 5px; padding: 5px 8px; }
QPushButton:hover, QComboBox:hover { border-color: #3b82f6; }
QPushButton:checked, QPushButton#primary, QPushButton#primaryButton { background: #205cc7; color: white; border-color: #3b82f6; }
QPushButton:disabled { color: #8d8d98; background: #212125; }
QProgressBar { border: 1px solid #42424b; border-radius: 4px; text-align: center; }
QProgressBar::chunk { background: #2468d8; border-radius: 3px; }
QSplitter::handle { background: #313137; width: 3px; }
QScrollArea, QGraphicsView { border: 1px solid #323239; }
"""


def configure_app(app):
    app.setStyle("Fusion")
    palette = QPalette()
    for role, color in {
        QPalette.ColorRole.Window: "#18181b",
        QPalette.ColorRole.WindowText: "#eeeef0",
        QPalette.ColorRole.Base: "#222225",
        QPalette.ColorRole.AlternateBase: "#27272a",
        QPalette.ColorRole.Text: "#eeeef0",
        QPalette.ColorRole.Button: "#29292d",
        QPalette.ColorRole.ButtonText: "#eeeef0",
        QPalette.ColorRole.Highlight: "#3b82f6",
        QPalette.ColorRole.HighlightedText: "#ffffff",
    }.items():
        palette.setColor(role, QColor(color))
    app.setPalette(palette)
    app.setStyleSheet(THEME)
    families = QFontDatabase.families()
    for family in ("Microsoft YaHei UI", "Microsoft YaHei", "Noto Sans CJK SC", "SimSun"):
        if family in families:
            app.setFont(QFont(family, 10))
            return
    font_path = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / "msyh.ttc"
    if font_path.is_file():
        font_id = QFontDatabase.addApplicationFont(str(font_path))
        loaded = QFontDatabase.applicationFontFamilies(font_id)
        if loaded:
            app.setFont(QFont(loaded[0], 10))


def _ensure_standard_streams() -> None:
    """Prevent tqdm/Hydra/logging crashes when running as a windowed (--noconsole) EXE."""
    if sys.stdout is not None and sys.stderr is not None:
        return
    stream = None
    try:
        cache_dir = ROOT / ".cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        stream = (cache_dir / "runtime.log").open("a", encoding="utf-8", buffering=1)
    except OSError:
        stream = io.StringIO()
    if sys.stdout is None:
        sys.stdout = stream
    if sys.stderr is None:
        sys.stderr = stream


def _locate_icon() -> Path | None:
    for candidate in (
        ROOT / "assets" / "app_icon.ico",
        BUNDLE_DIR / "assets" / "app_icon.ico",
        Path(__file__).resolve().parents[2] / "assets" / "app_icon.ico",
    ):
        if candidate.is_file():
            return candidate
    return None


def _verify_bundle() -> int:
    """Self-test all packaged AI models, Hydra configs, MediaPipe, and FFmpeg inside frozen EXE."""
    from tempfile import TemporaryDirectory
    import mediapipe as mp
    import numpy as np
    import torch
    from cotracker.predictor import CoTrackerPredictor
    from matanyone2 import MatAnyone2
    from sam2.build_sam import build_sam2

    from .ai.model_manager import CO, HAND, MAT_MODEL, SAM_CONFIGS, SAM_SMALL
    from .config import CHECKPOINTS, ExportFormat
    from .media.exporter import VideoExporter

    report = ROOT / ".cache" / "verify_bundle.txt"
    report.parent.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sam = build_sam2(
        SAM_CONFIGS[SAM_SMALL], str(CHECKPOINTS / SAM_SMALL.name), device=device, apply_postprocessing=False
    )
    del sam
    co = CoTrackerPredictor(checkpoint=str(CHECKPOINTS / CO.name), offline=True, window_len=60, v2=False)
    del co
    mat = MatAnyone2.from_pretrained(str((CHECKPOINTS / MAT_MODEL.name).parent), local_files_only=True)
    del mat
    opts = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=(CHECKPOINTS / HAND.name).read_bytes()),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
    )
    with mp.tasks.vision.HandLandmarker.create_from_options(opts):
        pass
    with TemporaryDirectory(dir=report.parent) as tmp:
        frames = [np.zeros((32, 32, 4), dtype=np.uint8) for _ in range(2)]
        VideoExporter().export(frames, Path(tmp) / "ok.mov", fps=24, format=ExportFormat.MOV)
        VideoExporter().export(frames, Path(tmp) / "ok.mp4", fps=24, format=ExportFormat.MP4, prefer_hardware=False)
    report.write_text(f"BUNDLE_OK device={device} title={APP_NAME}\n", encoding="utf-8")
    return 0


def main():
    _ensure_standard_streams()
    os.environ.setdefault("SAM2_BUILD_CUDA", "0")
    parser = argparse.ArgumentParser(description=APP_NAME)
    parser.add_argument(
        "--smoke-test", action="store_true", help="启动并自动退出以检查桌面运行环境"
    )
    parser.add_argument(
        "--verify-bundle", action="store_true", help="校验打包环境下的全部 AI 模型与编解码组件"
    )
    args, _ = parser.parse_known_args()
    if args.verify_bundle:
        return _verify_bundle()
    app = QApplication(sys.argv[:1])
    app.setApplicationName(APP_NAME)
    app.setApplicationDisplayName(APP_NAME)
    icon_path = _locate_icon()
    if icon_path is not None:
        app.setWindowIcon(QIcon(str(icon_path)))
    configure_app(app)
    window = MainWindow()
    if icon_path is not None:
        window.setWindowIcon(QIcon(str(icon_path)))
    window.show()
    if args.smoke_test:
        QTimer.singleShot(250, window.close)
    return app.exec()


if __name__ == "__main__":
    multiprocessing.freeze_support()
    raise SystemExit(main())
