# VFX Tracker

[English](README.en.md) | **简体中文**

[![Platform](https://img.shields.io/badge/Platform-Windows%2010%2F11%20x64-0078D6?style=flat-square)](#环境要求)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square)](#环境要求)
[![UI](https://img.shields.io/badge/UI-PySide6%20Native-41CD52?style=flat-square)](#技术架构)
[![License](https://img.shields.io/badge/Code%20License-MIT-blue?style=flat-square)](LICENSE)

**VFX Tracker** 是一款面向 Windows 10/11 的本地原生桌面工具，专为**视频物品抠像、局部屏幕挖孔、以及带透视跟踪与手部遮挡保护的屏幕视频替换（画中画贴片）**打造。

界面与后台任务基于 **PySide6** 原生构建（不依赖本地 Web 服务，避免本机代理回环冲突），视频编解码与透明通道导出基于 **PyAV / FFmpeg**，并串联了 **SAM 2.1 + CoTracker3 + MatAnyone 2 + MediaPipe** 四大开源视觉模型，支持 8GB 显存消费级显卡稳定运行。

---

## 效果演示

### 屏幕透视跟踪与画中画贴片（含手部遮挡保护）

<p align="center">
  <img src="docs/assets/demo-screen-replace.gif" alt="VFX Tracker 屏幕透视替换演示" width="540" />
</p>

### Windows 原生工作台界面

<p align="center">
  <img src="docs/assets/ui-preview.png" alt="VFX Tracker 原生桌面界面" width="900" />
</p>

---

## 核心特性

- **双工作模式（抠物品 / 画中画屏幕贴片）**
  - **抠物品模式**：支持在任意清晰中间帧点选、框选或导入参考图/遮罩，一键选择「抠除为绿幕」「抠除为透明」或「保留选中物品」。
  - **画中画贴片模式**：自动追踪平面四角透视轨迹，将贴入视频/图片自然贴合到手机、平板或显示屏区域（支持 `Cover` / `Stretch` / `Contain`、边缘羽化及严控屏幕边界），背景可保留原貌、填绿或透明。
- **手部遮挡自动保护**
  - 内置 MediaPipe 手部检测与 SAM 2.1 协同分割，自动提取前景手部遮挡层并叠加在贴入画面上方，也可一键独立刷新手部层并复用已有屏幕轨迹。
- **参考图自动定位参考帧**
  - 支持导入纯绿 / 纯白涂色参考图、带透明通道的 Alpha PNG 或二值遮罩，自动在原视频中匹配对应帧号与目标区域，不限首帧，支持双向传播。
- **专业级透明通道导出与音频保留**
  - 原生支持导出 **H.264 MP4**（优先 NVENC，自动回退 libx264）、**ProRes 4444 MOV（带 Alpha）**、**VP9 Alpha WebM** 与 **RGBA PNG 序列**。
  - 音频支持「源视频 / 贴入视频 / 混音 / 静音」策略。
- **工程持久化与低显存优化**
  - 支持 `.vfxproj` 工程保存与重开，跟踪缓存复用后可实时反复微调合成与羽化参数而无需重跑推理。
  - 支持按需流式解码缓存、大遮罩磁盘映射（memmap）与分阶段显存释放，8GB 显存显卡（如 RTX 5060）实测可稳定完成全链路推理。
- **模型按需断点续传 + SHA-256 校验**
  - 首次使用对应功能时自动从官方源下载模型到 `checkpoints/`，支持 HTTP Range 断点续传与 SHA-256 完整性校验。

---

## 环境要求

- **操作系统**：Windows 10 / 11（64 位）
- **Python**：Python 3.12（64 位，安装时勾选 Python Launcher `py`）
- **显卡**：推荐 NVIDIA GPU（驱动支持 CUDA 12.8，8GB+ 显存），也支持纯 CPU 回退模式
- **内存**：建议 16 GB 及以上
- **网络**：首次配置环境与下载开源模型权重时需要联网

---

## 快速开始

### 1. 一键配置环境

在项目根目录双击运行 `setup_env.bat`，或在终端执行：

```bat
setup_env.bat
```

脚本会自动完成：
1. 创建独立的 Python 3.12 虚拟环境 `.venv`；
2. 安装官方 PyTorch CUDA 12.8 版本（`torch` / `torchvision`）；
3. 安装应用依赖及锁定版本的 `SAM 2`、`CoTracker`、`MatAnyone2`（自动设置 `SAM2_BUILD_CUDA=0`，无需本机安装 Visual Studio C++ 编译器）。

> 如果本机没有 NVIDIA 显卡，可使用 CPU 模式安装：
> ```bat
> setup_env.bat cpu
> ```

### 2. 启动应用

```bat
run_app.bat
```

或激活虚拟环境后运行：

```bat
.venv\Scripts\activate
python -m vfx_tracker.main
```

### 3. 打包为独立 Windows 程序（可选）

安装 PyInstaller 后，直接运行：

```bat
build_release.bat
```

---

## 基本使用流程

1. **导入素材**：拖入或选择主视频（需要贴片时再导入贴入视频/图片）。
2. **标注目标**：
   - 在画面清晰的任意帧选择对应图层（物体 / 屏幕 / 手部），用鼠标点选或拖拽框选；
   - 或直接导入涂绿/涂白参考图、Alpha PNG、二值遮罩，由程序自动定位对应帧。
3. **运行全片跟踪**：点击开始全片跟踪（可勾选同步检测手部遮挡），等待生成逐帧遮罩与平面四角轨迹。
4. **合成与微调**：切换预览模式（合成 / Alpha / 棋盘格透明预览），按需调节羽化、边缘收缩、圆角、绿幕色值或手动修正关键帧四角。
5. **一键导出**：选择 MP4 / ProRes 4444 MOV / VP9 Alpha WebM / PNG 序列及音轨策略完成渲染。

> 常用快捷键：`Delete` 清空当前选中区域，`F` 适配画布缩放。

---

## 自动下载的开源模型清单

模型权重不会随本代码仓库分发，首次运行对应功能时将自动下载至 `checkpoints/` 并进行文件大小与 SHA-256 校验：

| 权重文件 | 来源模型 | 用途 |
| --- | --- | --- |
| `sam2.1_hiera_small.pt` / `sam2.1_hiera_large.pt` | Meta SAM 2.1 | 交互式分割与全片双向传播 |
| `scaled_offline.pth` | Meta CoTracker3 | 离线稠密点跟踪与平面四角单应性求解 |
| `matanyone2/config.json` & `model.safetensors` | MatAnyone 2 | 边缘精细 Alpha 抠像精修 |
| `hand_landmarker.task` | Google MediaPipe | 前景手部遮挡区域检测 |

---

## 项目结构

```text
VFX-Tracker/
├── assets/                     # 应用图标资源
├── packaging/                  # PyInstaller 启动入口
├── scripts/
│   └── install_models.py       # 锁定版本 AI 推理包自动安装脚本
├── src/vfx_tracker/
│   ├── ai/                     # SAM 2.1 / CoTracker3 / MatAnyone2 / MediaPipe / 参考帧匹配引擎
│   ├── compositor/             # 透视变形、多层合成与 Alpha 羽化引擎
│   ├── media/                  # 基于 PyAV/FFmpeg 的流式读写与透明通道导出
│   ├── ui/                     # PySide6 原生界面、画布、时间轴、下载器与后台线程
│   ├── config.py               # 枚举、路径与参数定义
│   ├── project_state.py        # .vfxproj 工程读写与磁盘映射缓存管理
│   └── main.py                 # 应用入口
├── tests/                      # pytest 自动化测试套件
├── pyproject.toml
├── setup_env.bat               # 一键环境配置脚本
├── run_app.bat                 # 启动脚本
└── build_release.bat           # PyInstaller 独立打包脚本
```

---

## 运行测试

```bat
.venv\Scripts\python.exe -m pytest
```

> 说明：公开仓库不包含任何个人测试视频素材，少数依赖本地样本的集成测试会在未检测到 `samples/` 时自动跳过，核心算法与 UI 单元测试均可直接通过。

---

## 致谢（Acknowledgments）

本项目的实现离不开以下优秀的开源 AI 模型与开源社区项目，特此诚挚致谢：

- **[SAM 2 (Segment Anything Model 2)](https://github.com/facebookresearch/sam2)** — Meta AI Research (FAIR)，提供强大的视频交互分割与跨帧记忆传播能力（Apache-2.0 License）。
- **[CoTracker3](https://github.com/facebookresearch/co-tracker)** — Meta AI & Oxford VGG，提供稳健的离线稠密点轨迹跟踪能力，使复杂遮挡与运动下的平面四角贴片成为可能（Apache-2.0 License）。
- **[MatAnyone 2](https://github.com/pq-yang/MatAnyone2)** — Peiqing Yang, Shangchen Zhou, Kai Hao, Qingyi Tao (NTU S-Lab & SenseTime Research)，提供高质量的视频 Alpha 边缘精修能力（**S-Lab License 1.0，仅限非商业用途**）。
- **[MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker)** — Google MediaPipe Team，提供轻量的手部关键点检测能力（Apache-2.0 License）。
- **核心开源库**：[PyTorch](https://pytorch.org/)、[PySide6 (Qt for Python)](https://www.qt.io/qt-for-python)、[PyAV](https://github.com/PyAV-Org/PyAV)、[FFmpeg](https://ffmpeg.org/)、[OpenCV](https://opencv.org/)、[Kornia](https://github.com/kornia/kornia)、[SciPy](https://scipy.org/)、[NumPy](https://numpy.org/)、[Pillow](https://python-pillow.org/)。

完整上游声明与许可证详情请参阅 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

---

## 开源协议（License）

- 本仓库中的原创应用源码采用 **[MIT License](LICENSE)** 开源。
- 安装和运行时自动拉取的第三方 AI 模型与推理框架遵循各自的上游协议。特别提醒：**MatAnyone 2 遵循 S-Lab License 1.0（非商业用途许可）**，如需用于商业场景，请务必事先联系上游作者获取商业授权或替换为其他可商用精修方案。
