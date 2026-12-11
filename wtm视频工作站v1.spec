# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller production spec for wtm视频工作站v1 (Windows 64-bit GPU/CPU)."""

from pathlib import Path
from PyInstaller.utils.hooks import (
    collect_data_files,
    collect_dynamic_libs,
    collect_submodules,
)

ROOT = Path(SPECPATH).resolve()

datas = [
    (str(ROOT / "assets" / "app_icon.ico"), "assets"),
]
for pkg in ("sam2", "matanyone2", "hydra", "omegaconf", "mediapipe", "imageio_ffmpeg"):
    datas += collect_data_files(pkg)

binaries = []
for pkg in ("mediapipe", "av"):
    binaries += collect_dynamic_libs(pkg)

hiddenimports = [
    "scipy.interpolate",
    "scipy.signal",
    "scipy.ndimage",
    "kornia",
    "safetensors",
    "safetensors.torch",
    "timm",
    "einops",
    "iopath",
    "easydict",
    "tqdm",
    "PIL._tkinter_finder",
]
for pkg in (
    "vfx_tracker",
    "sam2",
    "matanyone2",
    "cotracker",
    "hydra",
    "omegaconf",
    "imageio_ffmpeg",
):
    hiddenimports += collect_submodules(pkg)

a = Analysis(
    [str(ROOT / "packaging" / "launch_wtm.py")],
    pathex=[str(ROOT / "src")],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["pytest", "_pytest", "IPython", "jupyter", "notebook", "tkinter"],
    noarchive=False,
    optimize=0,
    module_collection_mode={
        "sam2": "pyz+py",
        "matanyone2": "pyz+py",
        "hydra": "pyz+py",
        "omegaconf": "pyz+py",
        "imageio_ffmpeg": "pyz+py",
    },
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="wtm视频工作站v1",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=str(ROOT / "assets" / "app_icon.ico"),
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="wtm视频工作站v1",
)
