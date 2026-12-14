@echo off
TITLE FedXAI-IDS Docker Clients Launcher
echo ================================================================
echo           FedXAI-IDS: Distributed Docker Clients Launcher
echo ================================================================
echo.

docker info >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Docker daemon is not running or 'docker' command was not found.
    echo Please make sure Docker Desktop is installed, opened, and running.
    echo.
    pause
    exit /b 1
)

echo [INFO] Docker detected. Checking partitioned client data...
if not exist "data\clients\client_1_cicids2018.csv" (
    echo [WARNING] Client data files not found in data\clients\
    echo Generating client partitions now...
    python split_data.py --num-clients 3 --samples-per-client 50000 --type non_iid
)

echo [INFO] Building and starting Docker client containers...
echo Communicating with Server at: http://host.docker.internal:5000
echo.
docker compose up --build

pause
