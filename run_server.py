"""
FedXAI-IDS  —  Central FL Server Launcher
==========================================
Run this script on the central server machine to launch the REST API
coordination service and Trimmed Mean aggregator.

Usage:
    python run_server.py
    python run_server.py --port 5000 --min-clients 3
"""

import argparse
import uvicorn
from fl_server.config import HOST, PORT, MIN_CLIENTS_PER_ROUND
import fl_server.config as s_cfg


def main():
    parser = argparse.ArgumentParser(description="FedXAI-IDS Central FL Server")
    parser.add_argument("--host", type=str, default=HOST, help="Host interface to bind (0.0.0.0 for LAN)")
    parser.add_argument("--port", type=int, default=PORT, help="Port to listen on")
    parser.add_argument("--min-clients", type=int, default=MIN_CLIENTS_PER_ROUND, help="Minimum client updates before aggregation")

    args = parser.parse_args()
    s_cfg.MIN_CLIENTS_PER_ROUND = args.min_clients

    print("=" * 70)
    print("      FedXAI-IDS: Central Federated Learning Coordination Server      ")
    print(f"      Listening on        : http://{args.host}:{args.port}")
    print(f"      Min Clients / Round : {args.min_clients}")
    print(f"      API Documentation   : http://{args.host}:{args.port}/docs")
    print("=" * 70)

    uvicorn.run(
        "fl_server.server_app:app",
        host=args.host,
        port=args.port,
        reload=False,
        timeout_keep_alive=60,
    )


if __name__ == "__main__":
    main()
