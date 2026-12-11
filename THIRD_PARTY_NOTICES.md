# Third-Party Models & Open-Source Notices

VFX Tracker is built on top of outstanding open-source AI models and multimedia libraries. This repository does **not** redistribute pretrained model weights; weights are downloaded directly from their official upstream hosts on demand and verified via SHA-256.

Please respect and comply with the licenses of every upstream model and dependency listed below.

---

## 1. Upstream AI Models

### Segment Anything Model 2 (SAM 2 / SAM 2.1)
- **Authors / Organization**: Meta AI Research (FAIR)
- **Repository**: https://github.com/facebookresearch/sam2
- **License**: Apache License 2.0
- **Usage**: Interactive object/screen segmentation and bidirectional video mask propagation (`sam2.1_hiera_small.pt`, `sam2.1_hiera_large.pt`).

### CoTracker3
- **Authors / Organization**: Nikita Karaev, Ignacio Rocco, Benjamin Graham, Natalia Neverova, Andrea Vedaldi, Christian Rupprecht (Meta AI / Visual Geometry Group, Oxford)
- **Repository**: https://github.com/facebookresearch/co-tracker
- **License**: Apache License 2.0 (see upstream `LICENSE` and `LICENSE_MODEL` for model weights terms)
- **Usage**: Offline dense point tracking for robust planar homography and 4-corner screen tracking (`scaled_offline.pth`).

### MatAnyone 2
- **Authors / Organization**: Peiqing Yang, Shangchen Zhou, Kai Hao, Qingyi Tao (S-Lab, Nanyang Technological University & SenseTime Research)
- **Repository**: https://github.com/pq-yang/MatAnyone2
- **Model Hub**: https://huggingface.co/PeiqingYang/MatAnyone2
- **License**: **S-Lab License 1.0 (Non-Commercial Purpose Only)**
- **Usage**: High-precision video alpha matte refinement (`matanyone2/config.json`, `matanyone2/model.safetensors`).
- **Important**: Commercial redistribution or commercial use of MatAnyone 2 code/weights requires separate permission from the MatAnyone 2 authors.

### MediaPipe Hand Landmarker
- **Authors / Organization**: Google MediaPipe Team
- **Project Page**: https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker
- **License**: Apache License 2.0
- **Usage**: Automatic foreground hand occlusion detection (`hand_landmarker.task`).

---

## 2. Core Libraries & Frameworks

- **PyTorch & TorchVision** — BSD-3-Clause License — https://pytorch.org/
- **PySide6 (Qt for Python)** — LGPLv3 / GPLv3 / Commercial — https://www.qt.io/qt-for-python
- **PyAV** — BSD-3-Clause License — https://github.com/PyAV-Org/PyAV
- **FFmpeg / imageio-ffmpeg** — LGPLv2.1+ / GPLv2+ — https://ffmpeg.org/
- **OpenCV (`opencv-contrib-python`)** — Apache License 2.0 — https://opencv.org/
- **SciPy & NumPy** — BSD-3-Clause License
- **Kornia** — Apache License 2.0
- **Pillow** — HPND / MIT-CMU License
- **Hydra / OmegaConf / timm / einops / safetensors** — Respective MIT / Apache 2.0 / BSD licenses
