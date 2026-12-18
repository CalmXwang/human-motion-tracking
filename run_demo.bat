@echo off
setlocal
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" goto dependencies
py -3 -c "import sys" >nul 2>&1
if not errorlevel 1 (
    py -3 -m venv .venv
) else (
    python -c "import sys" >nul 2>&1
    if errorlevel 1 (
        echo Python 3 is required. Install Python and run this file again.
        goto failed
    )
    python -m venv .venv
)
if errorlevel 1 goto failed

:dependencies
".venv\Scripts\python.exe" -c "import cv2, numpy, matplotlib, markdown, reportlab" >nul 2>&1
if errorlevel 1 (
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 goto failed
)

if /I "%~1"=="--all-trackers" goto all_trackers
".venv\Scripts\python.exe" src\improved_mean_shift_tracker.py %*
if errorlevel 1 goto failed
exit /b 0

:all_trackers
".venv\Scripts\python.exe" src\demo_all_trackers.py %2 %3 %4 %5 %6 %7 %8 %9
if errorlevel 1 goto failed
exit /b 0

:failed
echo.
echo The demo could not start. See the error above and README.md.
pause
exit /b 1
