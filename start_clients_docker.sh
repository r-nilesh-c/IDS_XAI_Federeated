#!/bin/bash
# ==============================================================================
# FedXAI-IDS: Distributed Docker Clients Launcher (Linux / macOS / WSL)
# ==============================================================================
set -e

echo "================================================================"
echo "          FedXAI-IDS: Distributed Docker Clients Launcher       "
echo "================================================================"
echo ""

if ! command -v docker &> /dev/null; then
    echo "[ERROR] Docker command not found. Please install and start Docker."
    exit 1
fi

echo "[INFO] Checking partitioned client data..."
if [ ! -f "data/clients/client_1_cicids2018.csv" ]; then
    echo "[WARNING] Client data files not found in data/clients/"
    echo "Generating client partitions now..."
    python3 split_data.py --num-clients 3 --samples-per-client 50000 --type non_iid
fi

echo "[INFO] Building and starting Docker client containers..."
echo "Communicating with Server at: http://host.docker.internal:5000"
echo ""
docker compose up --build
