@echo off
TITLE FedXAI-IDS Central FL Server
echo ================================================================
echo           FedXAI-IDS: Central Server (Aggregation Node)
echo ================================================================
echo.

if exist ".venv\Scripts\python.exe" (
    set "PYTHON_EXE=.venv\Scripts\python.exe"
) else (
    set "PYTHON_EXE=python"
)

echo Starting Central FastAPI Server on http://0.0.0.0:5000 ...
%PYTHON_EXE% run_server.py

pause
