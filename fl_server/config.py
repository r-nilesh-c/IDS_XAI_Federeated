"""
FedXAI-IDS  —  Central FL Server Configuration
================================================
Defines network, aggregation, and dataset coordination settings.
"""

import os
from src.config import get_config

cfg = get_config()

# ── Network Binding ───────────────────────────────────────────────────────────
HOST = "0.0.0.0"                            # Listen on all network interfaces
PORT = 5000                                 # REST API Port

# ── Federated Learning Orchestration ──────────────────────────────────────────
NUM_ROUNDS = int(os.environ.get("FL_NUM_ROUNDS", str(cfg.get("num_rounds", 10))))      # Total training rounds to execute
MIN_CLIENTS_PER_ROUND = int(os.environ.get("MIN_CLIENTS", "3"))                   # Require all 3 clients to submit
ROUND_TIMEOUT_SEC = int(os.environ.get("ROUND_TIMEOUT_SEC", "300"))                     # Max seconds to wait for clients
HEARTBEAT_TIMEOUT_SEC = int(os.environ.get("HEARTBEAT_TIMEOUT_SEC", "60"))              # Seconds before client marked inactive

# ── Byzantine-Robust Aggregation ──────────────────────────────────────────────
AGGREGATION_STRATEGY = "trimmed_mean"       # Options: "trimmed_mean", "fedavg"
BETA_TRIM = 0.1                             # Fraction (0.1 = 10%) of extreme updates to trim per side

# ── Model & Feature Selection Registry ────────────────────────────────────────
MODEL_ARCHITECTURE = "IDS_1DCNN"            # "IDS_1DCNN", "IDS_IoT_CNN", or "IDS_ResNet1D"
GLOBAL_MODEL_PATH = "data/global_ids_model.pt"
SERVER_METADATA_PATH = "data/fl_metadata.json"
BCOA_JSON_PATH = cfg["bcoa_json"]           # Single source of truth for BCOA features
LABEL_COL = cfg.get("label_col", "label_encoded")
