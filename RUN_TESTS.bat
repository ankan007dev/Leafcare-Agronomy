@echo off
title LeafCare AI - Automated Test Suite
cd /d "%~dp0"

echo Running LeafCare AI verification tests...
python tests\test_pipeline.py
echo.
pause
