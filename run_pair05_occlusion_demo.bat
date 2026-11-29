@echo off
setlocal
cd /d "%~dp0"
if not exist "final_results\pair05_occlusion\replay\synthetic_hand_occlusion.avi" (
    echo Synthetic replay missing. Extract the runtime asset ZIP at this repository root.
    echo Or generate it with: python scripts\build_pair05_occlusion_replay.py
    pause
    exit /b 1
)
call "%~dp0run_pair05_demo.bat" --source "final_results/pair05_occlusion/replay/synthetic_hand_occlusion.avi" --calibration "final_results/pair05_occlusion/replay/camera.yaml" --synthetic-input --loop-video --full-frame %*
