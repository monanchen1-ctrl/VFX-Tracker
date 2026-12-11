@echo off
setlocal EnableExtensions
pushd "%~dp0"

set "PYTHONUTF8=1"
set "PIP_DISABLE_PIP_VERSION_CHECK=1"
set "SAM2_BUILD_CUDA=0"
if not exist ".cache\temp" mkdir ".cache\temp"
set "PIP_CACHE_DIR=%CD%\.cache\pip"
set "TEMP=%CD%\.cache\temp"
set "TMP=%TEMP%"
set "TORCH_INDEX=https://download.pytorch.org/whl/cu128"
if /I "%~1"=="cpu" set "TORCH_INDEX=https://download.pytorch.org/whl/cpu"
if not "%~1"=="" if /I not "%~1"=="cpu" (
  echo [ERROR] Unknown option: %~1
  echo Usage: setup_env.bat [cpu]
  goto :fail
)

where py >nul 2>nul || (
  echo [ERROR] Python launcher not found. Install 64-bit Python 3.12 first.
  goto :fail
)
if not exist ".venv\Scripts\python.exe" (
  echo [1/6] Creating Python 3.12 virtual environment...
  py -3.12 -m venv ".venv" || goto :fail
) else (
  echo [1/6] Reusing .venv
)
set "PY=.venv\Scripts\python.exe"

"%PY%" -c "import sys; raise SystemExit(0 if sys.version_info[:2] == (3, 12) else 1)" || (
  echo [ERROR] Existing .venv is not Python 3.12. Rename or remove it, then retry.
  goto :fail
)

echo [2/6] Updating packaging tools...
"%PY%" -m pip install --upgrade pip setuptools wheel || goto :fail

echo [3/6] Installing PyTorch from %TORCH_INDEX% ...
if /I "%~1"=="cpu" (
  "%PY%" -m pip install "torch==2.11.0+cpu" "torchvision==0.26.0+cpu" --index-url "%TORCH_INDEX%" || goto :fail
) else (
  "%PY%" -m pip install "torch==2.11.0+cu128" "torchvision==0.26.0+cu128" --index-url "%TORCH_INDEX%" || goto :fail
)

echo [4/6] Installing application and Windows runtime dependencies...
"%PY%" -m pip install -e ".[test]" || goto :fail
"%PY%" -m pip install imageio kornia safetensors hydra-core "huggingface-hub==0.36.2" omegaconf iopath einops timm tqdm easydict || goto :fail

echo [5/6] Installing pinned AI engines without compiling custom CUDA extensions...
"%PY%" scripts\install_models.py || goto :fail

echo [6/6] Checking core imports...
"%PY%" -c "import torch, torchvision, av, cv2, PySide6, scipy, imageio, kornia, safetensors, hydra, huggingface_hub, mediapipe, matanyone2; from sam2.build_sam import build_sam2; from cotracker.predictor import CoTrackerPredictor; print('Python', __import__('sys').version.split()[0]); print('Torch', torch.__version__, 'CUDA available:', torch.cuda.is_available())" || goto :fail

echo.
echo Setup complete. Start with run_app.bat
popd
exit /b 0

:fail
echo.
echo Setup failed. Review the first error above.
popd
exit /b 1
