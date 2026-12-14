@echo off
TITLE FedXAI-IDS Edge Client & XAI Dashboard
echo ================================================================
echo         FedXAI-IDS: Edge Client & XAI Inspector Dashboard
echo ================================================================
echo.

if exist ".venv\Scripts\streamlit.exe" (
    set "STREAMLIT_EXE=.venv\Scripts\streamlit.exe"
) else (
    set "STREAMLIT_EXE=streamlit"
)

echo Starting Streamlit Client & XAI Dashboard on http://localhost:8502 ...
%STREAMLIT_EXE% run dashboard/client_dashboard.py --server.port 8502

pause
