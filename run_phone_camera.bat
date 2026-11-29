@echo off
setlocal
cd /d "%~dp0"
set "PHONE_PYTHON=%~dp0.venv\Scripts\python.exe"
if not exist "%PHONE_PYTHON%" set "PHONE_PYTHON=%~dp0..\.venv\Scripts\python.exe"
if not exist "%PHONE_PYTHON%" (
    echo ERROR: Project Python environment was not found.
    pause
    exit /b 1
)
echo Phone camera to PC recognition. Connect to the same Wi-Fi and scan the QR code.
"%PHONE_PYTHON%" -u "%~dp0scripts\phone_pair05_demo.py" --show --full-frame %*
if errorlevel 1 (
    echo Phone camera demo failed. Keep the error message above.
    pause
    exit /b 1
)
