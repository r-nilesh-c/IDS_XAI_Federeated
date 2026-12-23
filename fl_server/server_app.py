"""
FedXAI-IDS  —  Central FL Server REST API
==========================================
FastAPI application coordinating distributed edge clients:
  • Device registration and live heartbeat tracking
  • Single Source of Truth for BCOA feature list and class configuration
  • Global model weights distribution
  • Update collection and Byzantine-robust aggregation
  • Status endpoints for real-time monitoring dashboard
"""

import collections
import io
import json
import logging
import os
import threading
import time
import uuid
from typing import Dict, List, Optional, Any

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
import numpy as np
from pydantic import BaseModel
import torch
import uvicorn

from fl_server.aggregator import ModelAggregator
from fl_server.config import (
    BETA_TRIM,
    BCOA_JSON_PATH,
    GLOBAL_MODEL_PATH,
    HEARTBEAT_TIMEOUT_SEC,
    HOST,
    LABEL_COL,
    MIN_CLIENTS_PER_ROUND,
    MODEL_ARCHITECTURE,
    NUM_ROUNDS,
    PORT,
    SERVER_METADATA_PATH,
)
from src.feature_selection import run_bcoa_feature_selection
from src.model import IDS_1DCNN, IDS_IoT_CNN, IDS_ResNet1D

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [SERVER]: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("fl_server.app")

app = FastAPI(title="FedXAI-IDS Central FL Server", version="2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class RegisterPayload(BaseModel):
    client_name: str = "unnamed_device"
    client_ip: Optional[str] = None
    client_port: Optional[int] = None


class HeartbeatPayload(BaseModel):
    client_id: str
    client_name: Optional[str] = None
    client_ip: Optional[str] = None
    client_port: Optional[int] = None
    status: str = "alive"
    extra: Optional[Dict[str, Any]] = None


class AlertPayload(BaseModel):
    timestamp: float = 0.0
    device_name: str = "edge-device"
    client_id: Optional[str] = None
    source_ip: str = "unknown"
    target_ip: Optional[str] = None
    verdict: str = "ATTACK"
    threat_type: str = "Threat"
    confidence: float = 0.0
    is_attack: bool = True
    simulated_attack: Optional[str] = None
    xai_top_features: Optional[List[Dict[str, Any]]] = None
    xai_summary: Optional[str] = None


class ScalerStatsPayload(BaseModel):
    client_id: str
    sample_count: int
    feature_sum: List[float]
    feature_sum_sq: List[float]


class CentralServerState:
    """Maintains in-memory state for FL orchestration and dashboard monitoring."""

    def __init__(self):
        self.bcoa_features: List[str] = []
        self.scaler_mean: Optional[List[float]] = None
        self.scaler_scale: Optional[List[float]] = None
        self.scaler_ready: bool = False
        self.scaler_source: str = "pending_federated_clients"
        self.scaler_stats_by_client: Dict[str, Dict[str, Any]] = {}
        self.num_classes: int = 15
        self.num_features: int = 39
        self.current_round: int = 1
        self.total_rounds: int = NUM_ROUNDS
        self.status: str = "waiting"
        self.round_start_time: float = time.time()

        # Model & Aggregation
        self.aggregator = ModelAggregator(beta=BETA_TRIM)
        self.model: Optional[torch.nn.Module] = None
        self.current_weights: List[np.ndarray] = []

        # Registered clients: client_id -> dict
        self.clients: Dict[str, Dict[str, Any]] = {}
        self._client_seq: int = 0
        self.lock = threading.RLock()
        # Round updates: client_id -> (weights, num_samples, metrics)
        self.pending_updates: Dict[str, Dict[str, Any]] = {}
        # Historical round metrics
        self.round_history: List[Dict[str, Any]] = []
        # Fleet-wide IDS alerts history
        self.alerts_history: List[Dict[str, Any]] = []

    def initialize(self):
        """Loads BCOA features and initializes the global model."""
        # 1. Ensure BCOA selected features exist
        if not os.path.exists(BCOA_JSON_PATH):
            logger.info(f"BCOA feature JSON missing at {BCOA_JSON_PATH}. Running BCOA optimization...")
            run_bcoa_feature_selection()

        with open(BCOA_JSON_PATH, "r") as f:
            bcoa_data = json.load(f)
            self.bcoa_features = bcoa_data["selected_features"]
            self.num_features = len(self.bcoa_features)

        # 2. Determine number of classes from metadata or dataset
        if os.path.exists(SERVER_METADATA_PATH):
            with open(SERVER_METADATA_PATH, "r") as f:
                meta = json.load(f)
                self.num_classes = meta.get("num_classes", 15)
        else:
            self.num_classes = 15

        logger.info(
            f"BCOA Features Loaded ({self.num_features} features, {self.num_classes} classes)."
        )

        # 2b. Global StandardScaler is computed federatedly from client sufficient
        # statistics (count, sum, sum_sq) via POST /api/scaler-stats without reading raw client CSVs.
        self.scaler_mean = None
        self.scaler_scale = None
        self.scaler_ready = False
        self.scaler_source = "pending_federated_clients"
        self.scaler_stats_by_client.clear()

        # 3. Initialize PyTorch model architecture
        if MODEL_ARCHITECTURE == "IDS_IoT_CNN":
            self.model = IDS_IoT_CNN(input_dim=self.num_features, num_classes=self.num_classes)
        elif MODEL_ARCHITECTURE == "IDS_ResNet1D":
            self.model = IDS_ResNet1D(input_dim=self.num_features, num_classes=self.num_classes)
        else:
            self.model = IDS_1DCNN(input_dim=self.num_features, num_classes=self.num_classes)

        # Load existing checkpoint if compatible, else initialize fresh weights
        if os.path.exists(GLOBAL_MODEL_PATH):
            try:
                state_dict = torch.load(GLOBAL_MODEL_PATH, map_location="cpu")
                self.model.load_state_dict(state_dict, strict=False)
                logger.info(f"Loaded existing global weights from {GLOBAL_MODEL_PATH}")
            except Exception as e:
                logger.warning(f"Could not load checkpoint ({e}). Using initialized weights.")

        self.current_weights = [v.detach().cpu().numpy() for _, v in self.model.state_dict().items()]
        self.status = "training"


state = CentralServerState()
state.initialize()


# ── REST ENDPOINTS ────────────────────────────────────────────────────────────

@app.get("/")
@app.get("/api/status")
def server_status():
    """Health check endpoint to verify server is online."""
    return {
        "status": "online",
        "service": "FedXAI-IDS Central FL Server",
        "current_round": state.current_round,
        "total_rounds": state.total_rounds,
        "connected_clients": len(state.clients),
    }


def _resolve_client_endpoints(
    reported_ip: Optional[str],
    client_port: Optional[int],
    peer_ip: Optional[str],
) -> tuple[str, int, str, str]:
    """Compute effective IP, IDS port, dashboard display IP, and reachable IDS URL.

    Docker containers on the server host report bridge IPs (e.g. 172.28.0.x) or
    connect over loopback proxy, so their port-mapped IDS UI sits at localhost:<port>.
    Live remote machines on the LAN use their own LAN IP directly.
    """
    ip_addr = reported_ip or peer_ip or "unknown"
    if ip_addr in ("127.0.0.1", "127.0.1.1", "localhost") and peer_ip and peer_ip not in ("127.0.0.1", "::1", "localhost"):
        ip_addr = peer_ip

    host_port = client_port or 8000
    is_local_host_proxy = (
        peer_ip in ("127.0.0.1", "::1", "localhost")
        or ip_addr.startswith("172.28.")
        or ip_addr.startswith("172.17.")
        or ip_addr.startswith("127.")
    )

    if client_port:
        if is_local_host_proxy:
            display_ip = f"{ip_addr} (localhost:{host_port})"
            ids_url = f"http://localhost:{host_port}"
        else:
            display_ip = f"{ip_addr}:{host_port}"
            ids_url = f"http://{ip_addr}:{host_port}"
    else:
        display_ip = ip_addr
        ids_url = f"http://{ip_addr}:{host_port}"

    return ip_addr, host_port, display_ip, ids_url


@app.post("/api/register")
def register_client(payload: RegisterPayload, request: Request):
    """Registers a new edge device and provides its assigned client_id."""
    client_name = payload.client_name
    peer_ip = request.client.host if request.client else None
    ip_addr, host_port, display_ip, ids_url = _resolve_client_endpoints(
        payload.client_ip, payload.client_port, peer_ip
    )

    with state.lock:
        # Remove stale registrations for the same device name on container restart
        stale_ids = [cid for cid, c in state.clients.items() if c.get("client_name") == client_name]
        for old_id in stale_ids:
            state.clients.pop(old_id, None)
            state.pending_updates.pop(old_id, None)
            state.scaler_stats_by_client.pop(old_id, None)

        state._client_seq += 1
        client_id = f"client_{state._client_seq}_{uuid.uuid4().hex[:6]}"

        client_info = {
            "client_id": client_id,
            "client_name": client_name,
            "ip": display_ip,
            "raw_ip": ip_addr,
            "port": host_port,
            "ids_url": ids_url,
            "registered_at": time.time(),
            "last_heartbeat": time.time(),
            "status": "idle",
            "rounds_completed": 0,
            "latest_metrics": {},
        }
        state.clients[client_id] = client_info
        cur_round = state.current_round
        tot_rounds = state.total_rounds

    logger.info(f"Registered client '{client_name}' (ID: {client_id}, IP: {display_ip})")

    return {
        "client_id": client_id,
        "status": "registered",
        "current_round": cur_round,
        "total_rounds": tot_rounds,
        "message": f"Successfully registered with central FL server as {client_name}",
    }


@app.get("/api/config")
def get_global_config():
    """Returns globally agreed BCOA feature list and coordination parameters."""
    return {
        "feature_names": state.bcoa_features,
        "num_features": state.num_features,
        "num_classes": state.num_classes,
        "label_col": LABEL_COL,
        "model_architecture": MODEL_ARCHITECTURE,
        "num_rounds": state.total_rounds,
        "current_round": state.current_round,
        "scaler_ready": state.scaler_ready,
        "scaler_source": state.scaler_source,
        "scaler_clients_submitted": len(state.scaler_stats_by_client),
        "scaler_mean": state.scaler_mean,
        "scaler_scale": state.scaler_scale,
    }


@app.post("/api/scaler-stats")
def submit_scaler_stats(payload: ScalerStatsPayload):
    """Aggregates privacy-preserving client sufficient stats (n, sum, sum_sq) into global StandardScaler."""
    if payload.sample_count <= 0:
        raise HTTPException(status_code=400, detail="sample_count must be positive.")
    if len(payload.feature_sum) != state.num_features or len(payload.feature_sum_sq) != state.num_features:
        raise HTTPException(
            status_code=400,
            detail=f"Expected {state.num_features} feature stats, got sum={len(payload.feature_sum)} and sum_sq={len(payload.feature_sum_sq)}.",
        )

    s_arr = np.asarray(payload.feature_sum, dtype=np.float64)
    sq_arr = np.asarray(payload.feature_sum_sq, dtype=np.float64)
    if not (np.all(np.isfinite(s_arr)) and np.all(np.isfinite(sq_arr))):
        raise HTTPException(status_code=400, detail="Non-finite values in scaler statistics.")

    with state.lock:
        if payload.client_id not in state.clients:
            raise HTTPException(status_code=403, detail="Unregistered client ID.")

        state.clients[payload.client_id]["last_heartbeat"] = time.time()
        state.scaler_stats_by_client[payload.client_id] = {
            "count": int(payload.sample_count),
            "sum": s_arr,
            "sum_sq": sq_arr,
        }

        required = get_required_updates()
        if not state.scaler_ready and len(state.scaler_stats_by_client) >= required:
            total_count = sum(item["count"] for item in state.scaler_stats_by_client.values())
            total_sum = np.sum([item["sum"] for item in state.scaler_stats_by_client.values()], axis=0)
            total_sum_sq = np.sum([item["sum_sq"] for item in state.scaler_stats_by_client.values()], axis=0)

            global_mean = total_sum / float(total_count)
            global_var = np.maximum((total_sum_sq / float(total_count)) - np.square(global_mean), 0.0)
            global_std = np.sqrt(global_var)
            global_std = np.where(global_std < 1e-6, 1.0, global_std)

            state.scaler_mean = [float(x) for x in global_mean]
            state.scaler_scale = [float(x) for x in global_std]
            state.scaler_ready = True
            state.scaler_source = f"federated ({len(state.scaler_stats_by_client)} clients, {total_count:,} samples)"

            os.makedirs("data", exist_ok=True)
            with open("data/global_scaler.json", "w") as f:
                json.dump(
                    {
                        "source": "federated_client_stats",
                        "num_clients": len(state.scaler_stats_by_client),
                        "total_samples": int(total_count),
                        "features": state.bcoa_features,
                        "mean": state.scaler_mean,
                        "scale": state.scaler_scale,
                    },
                    f,
                )
            logger.info(
                f"Computed global StandardScaler federatedly from {len(state.scaler_stats_by_client)} clients "
                f"({total_count:,} total training flows)."
            )

        return {
            "status": "ready" if state.scaler_ready else "waiting",
            "scaler_ready": state.scaler_ready,
            "clients_submitted": len(state.scaler_stats_by_client),
            "required_clients": required,
            "scaler_mean": state.scaler_mean,
            "scaler_scale": state.scaler_scale,
        }


@app.get("/api/global-model")
def download_global_model():
    """Streams the current global model weights as a serialized .npz byte blob."""
    buf = io.BytesIO()
    np.savez(buf, **{f"arr_{i}": w for i, w in enumerate(state.current_weights)})
    buf.seek(0)

    headers = {
        "X-FL-Round": str(state.current_round),
        "X-FL-Architecture": MODEL_ARCHITECTURE,
        "Content-Disposition": f"attachment; filename=global_model_round_{state.current_round}.npz",
    }
    return Response(content=buf.read(), media_type="application/octet-stream", headers=headers)


def get_required_updates() -> int:
    """
    Dynamically computes expected updates based on all active registered clients.
    Ensures every active client in the fleet is collected before triggering aggregation.
    """
    now = time.time()
    active_count = sum(
        1 for c in state.clients.values()
        if (now - c.get("last_heartbeat", 0)) <= HEARTBEAT_TIMEOUT_SEC
    )
    return max(MIN_CLIENTS_PER_ROUND, active_count)


@app.post("/api/submit-update")
async def submit_update(metadata: str = Form(...), weights: UploadFile = File(...)):
    """Receives trained weights and metrics from an edge device."""
    try:
        meta_dict = json.loads(metadata)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid metadata JSON: {e}")

    client_id = meta_dict.get("client_id")
    round_number = meta_dict.get("round", state.current_round)
    num_samples = meta_dict.get("num_samples", 0)
    metrics = meta_dict.get("metrics", {})

    # Read binary .npz weights outside lock
    content = await weights.read()
    buf = io.BytesIO(content)
    npz = np.load(buf, allow_pickle=False)
    client_weights = [npz[k] for k in sorted(npz.files, key=lambda x: int(x.split("_")[1]))]
    npz.close()

    with state.lock:
        if client_id not in state.clients:
            raise HTTPException(status_code=403, detail="Unregistered client ID.")

        if state.status == "completed":
            return {"status": "rejected", "reason": "fl_completed", "current_round": state.current_round}

        if round_number != state.current_round:
            logger.warning(
                f"Stale update from {client_id} for round {round_number} (current: {state.current_round})"
            )
            return {"status": "rejected", "reason": "stale_round", "current_round": state.current_round}

        # Store update
        state.pending_updates[client_id] = {
            "weights": client_weights,
            "num_samples": num_samples,
            "metrics": metrics,
        }

        # Update client record
        state.clients[client_id]["status"] = "waiting_aggregation"
        state.clients[client_id]["last_heartbeat"] = time.time()
        state.clients[client_id]["latest_metrics"] = metrics
        state.clients[client_id]["rounds_completed"] += 1

        required = get_required_updates()
        logger.info(
            f"Update received from {client_id} ({meta_dict.get('client_name')}) "
            f"[{len(state.pending_updates)}/{required} updates collected for Round {state.current_round}]"
        )

        # Check if all active client updates are collected before aggregating
        if len(state.pending_updates) >= required:
            perform_aggregation()

        cur_round = state.current_round

    return {"status": "accepted", "round": cur_round}


def perform_aggregation():
    """Aggregates collected updates using Trimmed Mean and advances the FL round."""
    r = state.current_round
    state.status = "aggregating"
    logger.info(f"\n{'='*20} AGGREGATING ROUND {r} UPDATES ({len(state.pending_updates)} clients) {'='*20}")

    updates_list = [
        (data["weights"], data["num_samples"])
        for data in state.pending_updates.values()
    ]
    metrics_list = [
        (data["metrics"], data["num_samples"])
        for data in state.pending_updates.values()
    ]

    # Coordinate-wise Trimmed Mean aggregation
    aggregated_weights = state.aggregator.aggregate_weights(updates_list)
    aggregated_metrics = state.aggregator.aggregate_metrics(metrics_list)
    state.current_weights = aggregated_weights

    # Update PyTorch global model
    params_dict = zip(state.model.state_dict().keys(), aggregated_weights)
    new_state = collections.OrderedDict({k: torch.tensor(v) for k, v in params_dict})
    state.model.load_state_dict(new_state, strict=True)

    # Save global checkpoint
    os.makedirs(os.path.dirname(GLOBAL_MODEL_PATH), exist_ok=True)
    torch.save(state.model.state_dict(), GLOBAL_MODEL_PATH)

    logger.info(
        f"[ROUND {r} GLOBAL METRICS] Acc: {aggregated_metrics.get('accuracy', 0):.2%} | "
        f"Loss: {aggregated_metrics.get('test_loss', 0):.4f} | F1: {aggregated_metrics.get('f1', 0):.4f}"
    )

    # Log to history
    state.round_history.append({
        "round": r,
        "metrics": aggregated_metrics,
        "num_clients": len(state.pending_updates),
        "participating_clients": list(state.pending_updates.keys()),
        "timestamp": time.time(),
    })

    # Clear pending updates for next round and reset round timer
    state.pending_updates.clear()
    state.round_start_time = time.time()

    # Advance round
    if state.current_round < state.total_rounds:
        state.current_round += 1
        state.status = "training"
        logger.info(f"Advancing to Round {state.current_round}/{state.total_rounds}")
    else:
        state.status = "completed"
        logger.info("All FL rounds completed successfully!")


@app.get("/api/round-status")
def get_round_status(client_id: Optional[str] = None):
    """Returns the current FL round status."""
    with state.lock:
        registered = True
        if client_id:
            if client_id in state.clients:
                state.clients[client_id]["last_heartbeat"] = time.time()
            else:
                registered = False

        required = get_required_updates()

        # Check for round timeout fallback
        if (
            state.status == "training"
            and len(state.pending_updates) >= MIN_CLIENTS_PER_ROUND
            and (time.time() - state.round_start_time) > ROUND_TIMEOUT_SEC
        ):
            logger.warning(
                f"Round {state.current_round} timeout ({ROUND_TIMEOUT_SEC}s) reached with "
                f"{len(state.pending_updates)}/{required} updates. Triggering aggregation..."
            )
            perform_aggregation()

        return {
            "current_round": state.current_round,
            "total_rounds": state.total_rounds,
            "status": state.status,
            "updates_collected": len(state.pending_updates),
            "min_required_updates": required,
            "registered": registered,
        }


@app.post("/api/heartbeat")
def heartbeat(payload: HeartbeatPayload, request: Request):
    """Receives periodic liveness and status report from edge device."""
    client_id = payload.client_id
    with state.lock:
        if client_id not in state.clients:
            return {"status": "reregister"}
        state.clients[client_id]["last_heartbeat"] = time.time()
        state.clients[client_id]["status"] = payload.status
        if payload.client_ip or payload.client_port:
            peer_ip = request.client.host if request.client else None
            ip_addr, host_port, display_ip, ids_url = _resolve_client_endpoints(
                payload.client_ip or state.clients[client_id].get("raw_ip"),
                payload.client_port,
                peer_ip,
            )
            state.clients[client_id]["ip"] = display_ip
            state.clients[client_id]["raw_ip"] = ip_addr
            state.clients[client_id]["port"] = host_port
            state.clients[client_id]["ids_url"] = ids_url
        if payload.extra:
            state.clients[client_id]["extra"] = payload.extra
    return {"status": "ok"}


@app.post("/api/alerts")
def record_alert(alert: AlertPayload):
    """Receives intrusion detection alerts from edge clients."""
    record = alert.dict()
    if not record.get("timestamp"):
        record["timestamp"] = time.time()
    state.alerts_history.append(record)
    logger.warning(
        f"🚨 [FLEET THREAT DETECTED] Device: {alert.device_name} | "
        f"Threat: {alert.threat_type} ({alert.confidence:.2%}) | Source: {alert.source_ip}"
    )
    return {"status": "recorded", "alert_count": len(state.alerts_history)}


@app.get("/api/alerts")
def get_alerts(limit: int = 50):
    """Returns recent intrusion alerts for the SOC monitor."""
    return {
        "alerts": list(state.alerts_history[-limit:]),
        "total": len(state.alerts_history),
    }


@app.post("/api/reset")
def reset_server():
    """Resets round progression, updates, and client states to start a fresh FL run."""
    with state.lock:
        state.current_round = 1
        state.status = "training"
        state.pending_updates.clear()
        state.round_history.clear()
        state.alerts_history.clear()
        state.scaler_stats_by_client.clear()
        state.scaler_mean = None
        state.scaler_scale = None
        state.scaler_ready = False
        state.scaler_source = "pending_federated_clients"
        state.round_start_time = time.time()
        for c in state.clients.values():
            c["rounds_completed"] = 0
            c["status"] = "idle"
            c["latest_metrics"] = {}
    logger.info("Central FL Server state has been reset to Round 1.")
    return {"status": "ok", "message": "Server reset to Round 1."}


@app.get("/api/clients")
def get_connected_clients():
    """Returns connected devices and their operational status for the dashboard."""
    now = time.time()
    result = []
    with state.lock:
        for cid, cinfo in state.clients.items():
            is_active = (now - cinfo["last_heartbeat"]) <= HEARTBEAT_TIMEOUT_SEC
            info = dict(cinfo)
            info["is_active"] = is_active
            info["seconds_since_heartbeat"] = round(now - cinfo["last_heartbeat"], 1)
            result.append(info)
    return {"clients": result, "total": len(result)}


@app.get("/api/metrics")
def get_metrics_history():
    """Returns FL round performance history for dashboard visualization."""
    return {
        "current_round": state.current_round,
        "total_rounds": state.total_rounds,
        "status": state.status,
        "history": state.round_history,
    }


if __name__ == "__main__":
    uvicorn.run("fl_server.server_app:app", host=HOST, port=PORT, reload=False, timeout_keep_alive=60)
