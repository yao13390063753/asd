@echo off
setlocal
cd /d "%~dp0"
echo This opens TCP 8443 only for the local subnet. Windows administrator approval is required.
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\request_phone_camera_firewall.ps1"
if errorlevel 1 (
    echo The firewall rule was not enabled. No need to disable Windows Firewall.
) else (
    echo Ready. The phone can connect to this PC on local TCP port 8443.
)
pause
