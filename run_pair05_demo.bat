@echo off
setlocal
cd /d "%~dp0"
set "PAIR_PYTHON=%~dp0.venv\Scripts\python.exe"
if not exist "%PAIR_PYTHON%" set "PAIR_PYTHON=%~dp0..\.venv\Scripts\python.exe"
if not exist "%PAIR_PYTHON%" (
    echo ERROR: Project Python environment was not found.
    pause
    exit /b 1
)
echo 05 + 06 camera and virtual CAD demo. C = camera, V = simulation, Q = quit.
"%PAIR_PYTHON%" -u "%~dp0scripts\pair05_demo.py" --preview-uncalibrated --show %*
if errorlevel 1 (
    echo Demo failed. Please keep the error message above.
    pause
    exit /b 1
)
