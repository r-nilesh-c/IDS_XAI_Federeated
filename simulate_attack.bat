@echo off
TITLE FedXAI-IDS Live Cyberattack Simulator
echo ================================================================
echo         FedXAI-IDS: Live Attack & Traffic Simulator
echo ================================================================
echo.

if exist ".venv\Scripts\python.exe" (
    set "PYTHON_EXE=.venv\Scripts\python.exe"
) else (
    set "PYTHON_EXE=python"
)

%PYTHON_EXE% simulate_attack.py --interactive

pause
