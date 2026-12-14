"""
FedXAI-IDS  —  Federated Client Configuration
===============================================
Configurable via environment variables (ideal for Docker containers)
with sensible fallbacks for local standalone script execution.
"""

import os

# ── Server Connection ─────────────────────────────────────────────────────────
# In Docker, host.docker.internal resolves to the host machine running the server
SERVER_URL = os.environ.get("SERVER_URL", "http://localhost:5000")
REQUEST_TIMEOUT = int(os.environ.get("REQUEST_TIMEOUT", "30"))

# ── Client Identity ───────────────────────────────────────────────────────────
CLIENT_NAME = os.environ.get("CLIENT_NAME", "edge-device-1")

# ── Local Dataset ─────────────────────────────────────────────────────────────
LOCAL_CSV_PATH = os.environ.get("CSV_PATH", "data/cicids2018.csv")
_max_samples_env = os.environ.get("MAX_SAMPLES")
MAX_SAMPLES = int(_max_samples_env) if (_max_samples_env and _max_samples_env.isdigit()) else None

# ── Training Hyperparameters ──────────────────────────────────────────────────
LOCAL_EPOCHS = int(os.environ.get("LOCAL_EPOCHS", "3"))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "128"))
LEARNING_RATE = float(os.environ.get("LEARNING_RATE", "0.001"))
WEIGHT_DECAY = float(os.environ.get("WEIGHT_DECAY", "1e-4"))
LOGIT_ADJ_TAU = float(os.environ.get("LOGIT_ADJ_TAU", "0.5"))

# ── Device Settings ───────────────────────────────────────────────────────────
# Containers typically run on CPU unless nvidia-container-toolkit is configured
USE_GPU = os.environ.get("USE_GPU", "False").lower() in ("true", "1", "yes")

# ── Polling & Resilience ──────────────────────────────────────────────────────
POLL_INTERVAL = int(os.environ.get("POLL_INTERVAL", "5"))
MAX_RETRIES = int(os.environ.get("MAX_RETRIES", "15"))
RETRY_DELAY = int(os.environ.get("RETRY_DELAY", "3"))
