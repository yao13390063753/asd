@echo off
setlocal
cd /d "%~dp0"
if not exist "final_results\pair05_real_best.pt" (
    echo ERROR: Real-video adaptation weight is missing: final_results\pair05_real_best.pt
    pause
    exit /b 1
)
echo Experimental real-video model. Original demo and weights are preserved.
call "%~dp0run_pair05_demo.bat" --seg-weights final_results/pair05_real_best.pt %*
