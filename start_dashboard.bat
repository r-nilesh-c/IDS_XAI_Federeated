@echo off
TITLE FedXAI-IDS Server Fleet Dashboard
echo ================================================================
echo           FedXAI-IDS: Server Fleet & Device Monitor
echo ================================================================
echo.

if exist ".venv\Scripts\python.exe" (
    set "STREAMLIT_EXE=.venv\Scripts\streamlit.exe"
) else (
    set "STREAMLIT_EXE=streamlit"
)

echo Starting Streamlit Monitoring Dashboard...
%STREAMLIT_EXE% run dashboard/server_dashboard.py --server.port 8501

pause
