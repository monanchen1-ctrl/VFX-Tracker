@echo off
setlocal EnableExtensions
pushd "%~dp0"
set "PYTHONUTF8=1"
set "SAM2_BUILD_CUDA=0"
set "PYTHONPATH=%~dp0src"

if not exist ".venv\Scripts\python.exe" (
  echo [ERROR] .venv not found. Run setup_env.bat first.
  popd
  exit /b 1
)

".venv\Scripts\python.exe" -m vfx_tracker.main %*
set "APP_EXIT=%ERRORLEVEL%"
if not "%APP_EXIT%"=="0" echo [ERROR] Application exited with code %APP_EXIT%.
popd
exit /b %APP_EXIT%
