@echo off
setlocal
cd /d "%~dp0"
set "PYTHON=%~dp0.venv\Scripts\python.exe"
if not exist "%PYTHON%" set "PYTHON=%~dp0..\.venv\Scripts\python.exe"
if not exist "%PYTHON%" (
    echo ERROR: Project Python environment was not found.
    pause
    exit /b 1
)
echo Starting latest v4 rotation model + predicted masks + CAD position fitting.
echo Close other camera windows first. Press Q to quit this preview.
echo No camera calibration: explicit uncalibrated preview with estimated distances.
"%PYTHON%" "%~dp0scripts\cad_pose_demo.py" --preview-uncalibrated --show %*
if errorlevel 1 (
    echo.
    echo Startup failed. Keep the error message above for diagnosis.
    pause
    exit /b 1
)
