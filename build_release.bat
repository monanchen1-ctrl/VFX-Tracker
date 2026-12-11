@echo off
chcp 65001 >nul
setlocal EnableExtensions
pushd "%~dp0"

set "PYTHONUTF8=1"
set "SAM2_BUILD_CUDA=0"

if not exist ".venv\Scripts\python.exe" (
  echo [ERROR] 未找到 .venv 虚拟环境，请先运行 setup_env.bat。
  popd
  exit /b 1
)

echo [1/3] 正在通过 PyInstaller 构建独立程序包 wtm视频工作站v1 ...
".venv\Scripts\python.exe" -m PyInstaller --noconfirm --clean "wtm视频工作站v1.spec" || goto :fail

echo [2/3] 正在同步核心 AI 模型权重至发布目录 checkpoints\ ...
set "DIST_DIR=dist\wtm视频工作站v1"
if not exist "%DIST_DIR%\checkpoints\matanyone2" mkdir "%DIST_DIR%\checkpoints\matanyone2"
for %%F in (sam2.1_hiera_large.pt sam2.1_hiera_small.pt scaled_offline.pth hand_landmarker.task) do (
  if exist "checkpoints\%%F" copy /Y "checkpoints\%%F" "%DIST_DIR%\checkpoints\%%F" >nul
)
for %%F in (config.json model.safetensors) do (
  if exist "checkpoints\matanyone2\%%F" copy /Y "checkpoints\matanyone2\%%F" "%DIST_DIR%\checkpoints\matanyone2\%%F" >nul
)

echo [3/3] 正在执行独立 EXE 启动冒烟自检 ...
"%DIST_DIR%\wtm视频工作站v1.exe" --smoke-test || goto :fail

echo.
echo [SUCCESS] 打包完成！发布目录位于：%CD%\dist\wtm视频工作站v1
popd
exit /b 0

:fail
echo.
echo [ERROR] 打包过程中出现错误，请检查上方输出日志。
popd
exit /b 1
