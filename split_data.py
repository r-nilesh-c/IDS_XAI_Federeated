"""
FedXAI-IDS  —  Dataset Partitioner Launcher
=============================================
Splits the CICIDS2018 dataset across client devices.

Usage:
    python split_data.py
    python split_data.py --num-clients 3 --samples-per-client 50000 --type non_iid --alpha 0.5
    python split_data.py --num-clients 4 --samples-per-client 0   # unlimited (full dataset)
"""

from src.split_dataset import main

if __name__ == "__main__":
    main()
