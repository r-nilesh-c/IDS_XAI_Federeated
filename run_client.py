"""
FedXAI-IDS  —  Federated Edge Client Launcher
==============================================
Run this script on each edge device (laptop, Raspberry Pi, workstation)
to connect to the central FL server and participate in training rounds.

Usage:
    python run_client.py
    python run_client.py --server-url http://192.168.1.100:5000 --client-name edge-laptop
"""

from fl_client.client_app import main

if __name__ == "__main__":
    main()
