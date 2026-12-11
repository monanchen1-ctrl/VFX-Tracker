# VFX Tracker

**English** | [简体中文](README.zh-CN.md)

[![Platform](https://img.shields.io/badge/Platform-Windows%2010%2F11%20x64-0078D6?style=flat-square)](#requirements)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square)](#requirements)
[![UI](https://img.shields.io/badge/UI-PySide6%20Native-41CD52?style=flat-square)](#project-structure)
[![License](https://img.shields.io/badge/Code%20License-MIT-blue?style=flat-square)](LICENSE)

**VFX Tracker** is a native Windows 10/11 desktop workstation for **AI video object matting, localized screen keying, and perspective-tracked screen replacement (picture-in-picture) with automatic hand occlusion protection**.

Built with native **PySide6** (zero local web server or localhost socket issues) and **PyAV / FFmpeg**, it unifies **SAM 2.1**, **CoTracker3**, **MatAnyone 2**, and **MediaPipe** into a single local workflow optimized for consumer 8 GB VRAM GPUs.

---

## Demo

### Perspective Screen Replacement with Hand Occlusion Protection

<p align="center">
  <img src="docs/assets/demo-screen-replace.gif" alt="VFX Tracker Perspective Screen Replacement Demo" width="540" />
</p>

### Native Windows Workstation UI

<p align="center">
  <img src="docs/assets/ui-preview.png" alt="VFX Tracker Desktop UI" width="900" />
</p>

---

## Key Features

- **Dual Workflows (Object Cutout & Screen Picture-in-Picture)**
  - **Object Cutout**: Click, box-select, or import a painted reference frame/mask on any frame to key out a region to green screen / transparency, or isolate the selected subject.
  - **Perspective Screen Replacement**: Automatically tracks 4-corner planar homography and warps insert video/image seamlessly onto phone, tablet, or monitor screens (`Cover` / `Stretch` / `Contain`, edge feathering, strict screen mask clipping).
- **Automatic Hand Occlusion Protection**
  - Combines MediaPipe Hand Landmarker and SAM 2.1 to automatically detect and preserve foreground hands passing over the replaced screen.
- **Reference Frame Auto-Matching**
  - Import green/white painted reference frames, Alpha PNGs, or binary masks; VFX Tracker automatically locates the matching video frame and propagates masks bidirectionally.
- **Transparent Video Export & Audio Mixing**
  - Exports **H.264 MP4** (NVENC with automatic `libx264` fallback), **ProRes 4444 MOV (with Alpha)**, **VP9 Alpha WebM**, and **RGBA PNG Sequences**.
  - Flexible audio strategies: Source, Insert, Mix, or Mute.
- **Project Persistence & Low-VRAM Friendly**
  - Save/reopen `.vfxproj` projects and tweak compositing/feather parameters in real time without re-running inference.
  - Memory-mapped mask caches, bounded decode caches, and staged GPU memory release verified on 8 GB VRAM GPUs.
- **Resumable Model Downloads with SHA-256 Verification**
  - Pretrained weights are downloaded on demand from official upstream hosts with HTTP Range resume and SHA-256 verification.

---

## Requirements

- Windows 10 / 11 (64-bit)
- Python 3.12 (64-bit, with the `py` launcher enabled)
- NVIDIA GPU with CUDA 12.8-compatible driver recommended (8 GB+ VRAM); CPU fallback is also supported
- 16 GB+ system RAM recommended

---

## Quick Start

### 1. One-Click Environment Setup

Run `setup_env.bat` from the repository root:

```bat
setup_env.bat
```

This creates `.venv`, installs PyTorch (CUDA 12.8), application dependencies, and pinned versions of `SAM 2`, `CoTracker`, and `MatAnyone2` (with `SAM2_BUILD_CUDA=0` so no Visual Studio C++ toolchain is required).

For CPU-only machines:

```bat
setup_env.bat cpu
```

### 2. Launch

```bat
run_app.bat
```

### 3. Run Unit Tests

```bat
.venv\Scripts\python.exe -m pytest
```

*(Note: Integration tests that require local private footage automatically skip when `samples/` is absent.)*

---

## Pretrained Models (Downloaded On Demand)

No model weights are bundled in this repository. Required weights are fetched automatically into `checkpoints/` when first used:

| File | Upstream Model | Role |
| --- | --- | --- |
| `sam2.1_hiera_small.pt` / `sam2.1_hiera_large.pt` | Meta SAM 2.1 | Interactive segmentation & bidirectional propagation |
| `scaled_offline.pth` | Meta CoTracker3 | Offline point tracking for planar 4-corner homography |
| `matanyone2/config.json` & `model.safetensors` | MatAnyone 2 | Fine-grained video alpha matte refinement |
| `hand_landmarker.task` | Google MediaPipe | Foreground hand occlusion detection |

---

## Acknowledgments

VFX Tracker stands on the shoulders of remarkable open-source AI models and libraries:

- **[SAM 2 (Segment Anything Model 2)](https://github.com/facebookresearch/sam2)** — Meta AI Research (FAIR) (Apache-2.0 License)
- **[CoTracker3](https://github.com/facebookresearch/co-tracker)** — Meta AI & Oxford VGG (Apache-2.0 License)
- **[MatAnyone 2](https://github.com/pq-yang/MatAnyone2)** — Peiqing Yang, Shangchen Zhou, Kai Hao, Qingyi Tao (S-Lab, NTU & SenseTime Research) (**S-Lab License 1.0 — Non-Commercial Use Only**)
- **[MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker)** — Google MediaPipe Team (Apache-2.0 License)
- **Core Open-Source Libraries**: [PyTorch](https://pytorch.org/), [PySide6](https://www.qt.io/qt-for-python), [PyAV](https://github.com/PyAV-Org/PyAV), [FFmpeg](https://ffmpeg.org/), [OpenCV](https://opencv.org/), [Kornia](https://github.com/kornia/kornia), [SciPy](https://scipy.org/), [NumPy](https://numpy.org/), and [Pillow](https://python-pillow.org/).

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for full upstream attributions and license details.

---

## License

- Original application code in this repository is licensed under the **[MIT License](LICENSE)**.
- Third-party AI models and libraries installed at setup/runtime remain governed by their own licenses. In particular, **MatAnyone 2 is under S-Lab License 1.0 (non-commercial use only)**. Please check [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) before any commercial deployment.
