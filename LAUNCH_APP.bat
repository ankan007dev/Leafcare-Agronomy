@echo off
title LeafCare AI - One-Click Launcher
cd /d "%~dp0"

echo ========================================================
echo   LeafCare AI - Smart Agriculture Plant Disease System
echo ========================================================
echo.

where python >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python was not found in PATH. Please install Python 3.10+ and retry.
    pause
    exit /b 1
)

python scripts\launch.py
if errorlevel 1 (
    echo.
    echo [ERROR] LeafCare AI exited with an error. Check messages above.
    pause
)
