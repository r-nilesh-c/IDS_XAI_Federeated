"""
FedXAI-IDS  —  Edge Client Live IDS Traffic Inspector, XAI Engine & Web UI
========================================================================
Lightweight FastAPI microservice running inside each edge client container:
  • Inspects incoming network traffic flows via local PyTorch IDS model
  • Computes local Explainable AI (XAI) feature attributions on-device
  • Logs security alerts and reports live intrusion events to Central SOC Server
  • Exposes local telemetry, Non-IID profile, and built-in Web Dashboard (/dashboard)
"""

import collections
import logging
import os
import threading
import time
from typing import Dict, List, Optional, Union, Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
import numpy as np
from pydantic import BaseModel
import requests
import torch
import uvicorn

from src.explainer import CICIDS2018_CLASS_NAMES, IDSExplainer
from fl_client.packet_sniffer import LivePacketSniffer

logger = logging.getLogger("fl_client.ids")

CLASS_NAMES_MAP = {idx: name for idx, name in enumerate(CICIDS2018_CLASS_NAMES)}


class FlowPacket(BaseModel):
    """Network flow sample payload for real-time intrusion inspection."""
    features: Union[Dict[str, float], List[float]]
    source_ip: Optional[str] = "192.168.1.100"
    target_ip: Optional[str] = None
    protocol: Optional[str] = "TCP"
    simulated_attack: Optional[str] = None


class LiveIDSState:
    """Maintains local inference model, XAI explainer, scaler, and threat telemetry."""

    def __init__(self):
        self.device_name: str = "edge-docker"
        self.client_id: Optional[str] = None
        self.client_ip: str = "127.0.0.1"
        self.host_port: int = 8000
        self.server_url: Optional[str] = None
        self.model: Optional[torch.nn.Module] = None
        self.explainer: Optional[IDSExplainer] = None
        self.scaler: Any = None
        self.background_data: Optional[np.ndarray] = None
        self.feature_names: List[str] = []
        self.model_arch: str = "IDS_1DCNN"
        self.torch_device = torch.device("cpu")
        self.lock = threading.Lock()

        # FL & Local Profile Telemetry
        self.fl_status: str = "initializing"
        self.current_round: int = 0
        self.total_rounds: int = 10
        self.class_distribution: Dict[str, int] = {}
        self.dataset_summary: Dict[str, Any] = {}
        self.round_history: List[Dict[str, Any]] = []

        # Live IDS Telemetry
        self.sniffer: Optional[LivePacketSniffer] = None
        self.total_inspected: int = 0
        self.total_benign: int = 0
        self.total_attacks: int = 0
        self.attack_counts: Dict[str, int] = collections.defaultdict(int)
        self.recent_alerts: collections.deque = collections.deque(maxlen=100)
        self.recent_events: collections.deque = collections.deque(maxlen=100)

        # Sliding window per source IP for live HTTP/TCP flood flow feature extraction
        self.flow_windows: Dict[str, collections.deque] = collections.defaultdict(
            lambda: collections.deque(maxlen=500)
        )

    def set_profile(
        self,
        model_arch: str,
        total_rounds: int,
        class_distribution: Optional[Dict[str, int]] = None,
        dataset_summary: Optional[Dict[str, Any]] = None,
        background_data: Optional[np.ndarray] = None,
    ):
        with self.lock:
            self.model_arch = model_arch
            self.total_rounds = total_rounds
            if class_distribution is not None:
                self.class_distribution = class_distribution
            if dataset_summary is not None:
                self.dataset_summary = dataset_summary
            if background_data is not None:
                self.background_data = background_data

    def record_round(self, round_num: int, train_metrics: Dict[str, float], eval_metrics: Dict[str, float]):
        with self.lock:
            self.current_round = round_num
            self.round_history.append(
                {
                    "round": round_num,
                    "train_loss": round(float(train_metrics.get("train_loss", 0.0)), 4),
                    "train_acc": round(float(train_metrics.get("train_acc", 0.0)), 4),
                    "test_loss": round(float(eval_metrics.get("loss", 0.0)), 4),
                    "accuracy": round(float(eval_metrics.get("accuracy", 0.0)), 4),
                    "f1": round(float(eval_metrics.get("f1", 0.0)), 4),
                    "recall": round(float(eval_metrics.get("recall", 0.0)), 4),
                }
            )

    def update_model(
        self,
        model: torch.nn.Module,
        scaler: Any,
        feature_names: List[str],
        device: torch.device = torch.device("cpu"),
        background_data: Optional[np.ndarray] = None,
    ):
        with self.lock:
            self.model = model
            self.scaler = scaler
            self.feature_names = feature_names
            self.torch_device = device
            if background_data is not None:
                self.background_data = background_data
            if self.model:
                self.model.eval()
                self.explainer = IDSExplainer(
                    model=self.model,
                    feature_names=self.feature_names,
                    class_names=CICIDS2018_CLASS_NAMES,
                    method="expected_gradients",
                )
        logger.info(f"Live IDS & XAI engine updated with active model ({len(feature_names)} features).")


ids_state = LiveIDSState()
app = FastAPI(title="FedXAI-IDS Edge Node Inspector", version="2.1")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/ids/health")
def health():
    return {
        "status": "online",
        "device_name": ids_state.device_name,
        "client_id": ids_state.client_id,
        "client_ip": ids_state.client_ip,
        "host_port": ids_state.host_port,
        "fl_status": ids_state.fl_status,
        "current_round": ids_state.current_round,
        "total_rounds": ids_state.total_rounds,
        "model_loaded": ids_state.model is not None,
        "xai_ready": ids_state.explainer is not None,
        "features_tracked": len(ids_state.feature_names),
        "total_inspected": ids_state.total_inspected,
        "total_attacks_detected": ids_state.total_attacks,
        "sniffer": ids_state.sniffer.get_status() if ids_state.sniffer else {"enabled": False, "status": "disabled"},
    }


@app.get("/api/ids/sniffer")
def sniffer_status():
    """Returns live Scapy packet capture & flow extraction telemetry."""
    if ids_state.sniffer is None:
        return {"enabled": False, "status": "not_initialized"}
    return ids_state.sniffer.get_status()


def _run_ml_and_xai(x_raw: np.ndarray):
    """Sanitizes, scales, classifies a [1, F] flow, and computes local XAI attributions."""
    x_raw = np.nan_to_num(x_raw, nan=0.0, posinf=0.0, neginf=0.0)
    if ids_state.scaler is not None:
        try:
            x_scaled = ids_state.scaler.transform(x_raw).astype(np.float32)
        except Exception:
            x_scaled = x_raw
    else:
        x_scaled = x_raw

    with ids_state.lock:
        if ids_state.explainer is not None:
            explanation = ids_state.explainer.explain_sample(
                sample_vector=x_scaled,
                background_data=ids_state.background_data,
                top_k=8,
                raw_vector=x_raw,
            )
            pred_idx = explanation["pred_class_idx"]
            pred_label = explanation["pred_label"]
            confidence = explanation["confidence"]
            probs_dict = explanation["all_probabilities"]
            top_features = explanation["top_features"]
            xai_summary = explanation["summary"]
        else:
            tensor_x = torch.tensor(x_scaled).to(ids_state.torch_device)
            with torch.no_grad():
                logits = ids_state.model(tensor_x)
                probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
            pred_idx = int(np.argmax(probs))
            confidence = float(probs[pred_idx])
            pred_label = CLASS_NAMES_MAP.get(pred_idx, f"Class_{pred_idx}")
            probs_dict = {CLASS_NAMES_MAP.get(i, f"Class_{i}"): float(p) for i, p in enumerate(probs)}
            top_features = []
            xai_summary = ""

    is_attack = pred_idx != 0
    return pred_idx, pred_label, confidence, is_attack, probs_dict, top_features, xai_summary


def _record_and_emit(
    pred_label: str,
    confidence: float,
    is_attack: bool,
    probs_dict: Dict[str, float],
    top_features: List[Dict[str, Any]],
    xai_summary: str,
    src_ip: str,
    target_ip: Optional[str] = None,
    simulated_attack: Optional[str] = None,
    traffic_source: str = "api_flow",
):
    ids_state.total_inspected += 1
    event_id = ids_state.total_inspected
    tgt = target_ip or f"{ids_state.client_ip}:{ids_state.host_port}"

    top_probs = {k: round(float(v), 4) for k, v in probs_dict.items() if v > 0.01}

    event_info = {
        "event_id": event_id,
        "timestamp": time.time(),
        "device_name": ids_state.device_name,
        "client_id": ids_state.client_id,
        "source_ip": src_ip,
        "target_ip": tgt,
        "traffic_source": traffic_source,
        "verdict": "ATTACK" if is_attack else "BENIGN",
        "threat_type": pred_label,
        "confidence": round(confidence, 4),
        "is_attack": is_attack,
        "simulated_attack": simulated_attack,
        "xai_summary": xai_summary,
        "xai_top_features": top_features,
        "top_probabilities": top_probs,
    }
    ids_state.recent_events.append(event_info)

    if is_attack:
        ids_state.total_attacks += 1
        ids_state.attack_counts[pred_label] += 1
        ids_state.recent_alerts.append(event_info)

        top_feat_line = ", ".join(
            f"{f['feature']} ({f['attribution']:+.3f})" for f in top_features[:3]
        )
        print("\n" + "!" * 70)
        print(f"🚨 [IDS INTRUSION DETECTED] Device: {ids_state.device_name} ({ids_state.client_ip})")
        print(f"   Threat Type   : {pred_label.upper()}")
        print(f"   Confidence    : {confidence:.2%}")
        print(f"   Source IP     : {src_ip}")
        if top_feat_line:
            print(f"   XAI Drivers   : {top_feat_line}")
        print("!" * 70 + "\n")

        if ids_state.server_url:
            threading.Thread(
                target=_report_alert_to_server,
                args=(ids_state.server_url, event_info),
                daemon=True,
            ).start()
    else:
        ids_state.total_benign += 1
        logger.info(f"✅ [TRAFFIC SAFE] Benign Flow from {src_ip} -> {tgt} (Conf: {confidence:.2%})")

    return {
        "event_id": event_id,
        "verdict": "ATTACK" if is_attack else "BENIGN",
        "threat_type": pred_label,
        "confidence": confidence,
        "is_attack": is_attack,
        "device": ids_state.device_name,
        "target_ip": tgt,
        "timestamp": event_info["timestamp"],
        "xai_summary": xai_summary,
        "xai_top_features": top_features,
        "top_probabilities": top_probs,
        "traffic_source": traffic_source,
    }


def _on_sniffed_flow(feat_dict: Dict[str, float], src_ip: str, dst_ip: str, dst_port: int, proto: int):
    """Callback invoked by LivePacketSniffer whenever a live network flow completes/flushes."""
    if ids_state.model is None or not ids_state.feature_names:
        return
    vec = [float(feat_dict.get(f, 0.0)) for f in ids_state.feature_names]
    x_raw = np.array(vec, dtype=np.float32).reshape(1, -1)
    _, pred_label, confidence, is_attack, probs_dict, top_features, xai_summary = _run_ml_and_xai(x_raw)
    _record_and_emit(
        pred_label=pred_label,
        confidence=confidence,
        is_attack=is_attack,
        probs_dict=probs_dict,
        top_features=top_features,
        xai_summary=xai_summary,
        src_ip=src_ip,
        target_ip=f"{dst_ip}:{dst_port}",
        traffic_source="live_packet_sniffer",
    )


@app.get("/")
@app.get("/ping")
async def live_http_traffic_sensor(request: Request):
    """
    Live HTTP endpoint simulating an exposed edge device service.
    When the Scapy packet sniffer is active, raw packets are already captured on eth0;
    otherwise falls back to HTTP sliding-window flow inspection.
    """
    if ids_state.sniffer and ids_state.sniffer.enabled:
        return {
            "edge_service": ids_state.device_name,
            "status": "monitored_by_live_packet_sniffer",
            "sniffer": ids_state.sniffer.get_status(),
        }
    src_ip = request.client.host if request.client else "unknown"
    now = time.time()
    win = ids_state.flow_windows[src_ip]
    content_len = int(request.headers.get("content-length") or 128)
    win.append((now, content_len))

    recent = [(t, b) for (t, b) in win if (now - t) <= 3.0]
    pkt_count = len(recent)
    duration_sec = max(recent[-1][0] - recent[0][0], 0.001) if pkt_count > 1 else 0.5
    duration_us = duration_sec * 1_000_000.0
    total_bytes = sum(b for _, b in recent)
    iats_us = [(recent[i][0] - recent[i - 1][0]) * 1_000_000.0 for i in range(1, pkt_count)]

    if ids_state.model is None:
        return {"service": ids_state.device_name, "status": "initializing_ids"}

    feat_map = {
        "Dst Port": float(ids_state.host_port),
        "Protocol": 6.0,
        "Flow Duration": float(duration_us),
        "TotLen Fwd Pkts": float(total_bytes),
        "TotLen Bwd Pkts": float(pkt_count * 64),
        "Fwd Pkt Len Max": float(max(b for _, b in recent)),
        "Flow Byts/s": float(total_bytes / duration_sec),
        "Fwd IAT Tot": float(duration_us),
        "Fwd IAT Std": float(np.std(iats_us)) if iats_us else 0.0,
        "Fwd IAT Min": float(min(iats_us)) if iats_us else float(duration_us),
        "Fwd Pkts/s": float(pkt_count / duration_sec),
        "Bwd Pkts/s": float(pkt_count / duration_sec),
        "Pkt Len Min": float(min(b for _, b in recent)),
        "Pkt Len Max": float(max(b for _, b in recent)),
        "Pkt Size Avg": float(total_bytes / max(pkt_count, 1)),
        "Subflow Fwd Pkts": float(pkt_count),
        "SYN Flag Cnt": 1.0 if pkt_count > 10 else 0.0,
        "ACK Flag Cnt": 1.0,
        "Init Fwd Win Byts": 8192.0,
        "Fwd Seg Size Min": 20.0,
    }
    vec = [float(feat_map.get(f, 0.0)) for f in ids_state.feature_names]
    x_raw = np.array(vec, dtype=np.float32).reshape(1, -1)

    _, pred_label, confidence, is_attack, probs_dict, top_features, xai_summary = _run_ml_and_xai(x_raw)
    result = _record_and_emit(
        pred_label=pred_label,
        confidence=confidence,
        is_attack=is_attack,
        probs_dict=probs_dict,
        top_features=top_features,
        xai_summary=xai_summary,
        src_ip=src_ip,
    )
    return {
        "edge_service": ids_state.device_name,
        "packets_in_window": pkt_count,
        "pkt_rate_per_sec": round(pkt_count / duration_sec, 2),
        "ids_verdict": result,
    }


@app.post("/api/ids/inspect")
async def inspect_flow(packet: FlowPacket, request: Request):
    """
    Real-time packet flow inspection endpoint with local XAI attribution.
    """
    if ids_state.model is None:
        raise HTTPException(status_code=503, detail="Local IDS model is not initialized yet.")

    raw_feats = packet.features
    if isinstance(raw_feats, dict):
        vec = [float(raw_feats.get(feat, 0.0)) for feat in ids_state.feature_names]
        x_raw = np.array(vec, dtype=np.float32).reshape(1, -1)
    elif isinstance(raw_feats, list):
        x_raw = np.array(raw_feats, dtype=np.float32).reshape(1, -1)
        if x_raw.shape[1] != len(ids_state.feature_names):
            raise HTTPException(
                status_code=400,
                detail=f"Expected {len(ids_state.feature_names)} features, got {x_raw.shape[1]}.",
            )
    else:
        raise HTTPException(status_code=400, detail="Invalid features format.")

    _, pred_label, confidence, is_attack, probs_dict, top_features, xai_summary = _run_ml_and_xai(x_raw)
    src_ip = packet.source_ip or (request.client.host if request.client else "unknown")

    return _record_and_emit(
        pred_label=pred_label,
        confidence=confidence,
        is_attack=is_attack,
        probs_dict=probs_dict,
        top_features=top_features,
        xai_summary=xai_summary,
        src_ip=src_ip,
        target_ip=packet.target_ip,
        simulated_attack=packet.simulated_attack,
    )


@app.get("/api/ids/stats")
def get_stats():
    """Returns local IDS detection metrics, alert log, and recent inspected flows with XAI."""
    return {
        "device_name": ids_state.device_name,
        "client_id": ids_state.client_id,
        "client_ip": ids_state.client_ip,
        "host_port": ids_state.host_port,
        "total_inspected": ids_state.total_inspected,
        "total_benign": ids_state.total_benign,
        "total_attacks": ids_state.total_attacks,
        "attack_breakdown": dict(ids_state.attack_counts),
        "recent_alerts": list(ids_state.recent_alerts),
        "recent_events": list(ids_state.recent_events),
        "sniffer": ids_state.sniffer.get_status() if ids_state.sniffer else {"enabled": False, "status": "disabled"},
    }


@app.get("/api/ids/profile")
def get_profile():
    """Returns edge client local FL training history, Non-IID dataset distribution, and model info."""
    return {
        "device_name": ids_state.device_name,
        "client_id": ids_state.client_id,
        "client_ip": ids_state.client_ip,
        "host_port": ids_state.host_port,
        "fl_status": ids_state.fl_status,
        "current_round": ids_state.current_round,
        "total_rounds": ids_state.total_rounds,
        "model_architecture": ids_state.model_arch,
        "feature_names": ids_state.feature_names,
        "dataset_summary": ids_state.dataset_summary,
        "class_distribution": ids_state.class_distribution,
        "round_history": ids_state.round_history,
    }


@app.get("/api/ids/explain/{event_id}")
def get_event_explanation(event_id: int):
    """Returns stored XAI feature attribution details for a specific flow event_id."""
    for ev in ids_state.recent_events:
        if ev.get("event_id") == event_id:
            return ev
    raise HTTPException(status_code=404, detail=f"Event #{event_id} not found in recent window.")


@app.get("/dashboard", response_class=HTMLResponse)
def client_web_dashboard():
    """Serves a self-contained real-time Edge Node & XAI Dashboard directly from the container."""
    return HTMLResponse(content=_CLIENT_DASHBOARD_HTML)


def _report_alert_to_server(server_url: str, alert_data: dict):
    """Sends threat detection notification (including XAI summary) back to central server SOC."""
    try:
        requests.post(f"{server_url.rstrip('/')}/api/alerts", json=alert_data, timeout=3)
    except Exception:
        pass


def start_ids_service(
    host: str = "0.0.0.0",
    port: int = 8000,
    device_name: str = "edge-docker",
    server_url: Optional[str] = None,
    client_id: Optional[str] = None,
    client_ip: str = "127.0.0.1",
    host_port: Optional[int] = None,
):
    """Starts the FastAPI IDS inspector and web UI in a dedicated background daemon thread."""
    ids_state.device_name = device_name
    ids_state.server_url = server_url
    ids_state.client_id = client_id
    ids_state.client_ip = client_ip
    ids_state.host_port = host_port or port

    # Start real-time Scapy packet sniffer if enabled
    enable_sniffer = os.environ.get("ENABLE_PACKET_SNIFFER", "true").lower() in ("true", "1", "yes")
    if enable_sniffer:
        sniff_port_only = os.environ.get("SNIFF_PORT_ONLY", "false").lower() in ("true", "1", "yes")
        sniffer = LivePacketSniffer(
            on_flow_ready=_on_sniffed_flow,
            ids_port=port,
            target_port_only=(port if sniff_port_only else None),
        )
        sniffer.start(
            iface=os.environ.get("SNIFF_IFACE") or None,
            client_ip=client_ip,
        )
        ids_state.sniffer = sniffer

    def _run():
        logger.info(f"Starting Live IDS & XAI service on http://{host}:{port} (/dashboard) ...")
        uvicorn.run(app, host=host, port=port, log_level="warning")

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()
    return thread


_CLIENT_DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>FedXAI-IDS | Edge Client Node & XAI Monitor</title>
  <style>
    :root {
      --bg: #0b1120; --card: #111827; --border: #1f2937;
      --text: #e5e7eb; --muted: #9ca3af; --accent: #38bdf8;
      --green: #22c55e; --red: #ef4444; --blue: #3b82f6; --amber: #f59e0b;
    }
    * { box-sizing: border-box; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
    body { margin: 0; background: var(--bg); color: var(--text); padding: 20px; }
    .container { max-width: 1280px; margin: 0 auto; }
    .header { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; margin-bottom: 18px; border-bottom: 1px solid var(--border); padding-bottom: 14px; }
    .title { font-size: 1.55rem; font-weight: 700; color: var(--accent); margin: 0; }
    .sub { color: var(--muted); font-size: 0.9rem; margin-top: 4px; }
    .badge { padding: 5px 12px; border-radius: 999px; font-size: 0.8rem; font-weight: 600; background: #1e293b; border: 1px solid var(--border); }
    .grid-kpi { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 12px; margin-bottom: 18px; }
    .card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }
    .kpi-label { color: var(--muted); font-size: 0.8rem; text-transform: uppercase; letter-spacing: .04em; }
    .kpi-val { font-size: 1.55rem; font-weight: 700; margin-top: 6px; }
    .grid-main { display: grid; grid-template-columns: 1.15fr 1fr; gap: 16px; margin-bottom: 16px; }
    @media (max-width: 960px) { .grid-main { grid-template-columns: 1fr; } }
    h3 { margin: 0 0 10px 0; font-size: 1.05rem; color: #f3f4f6; }
    table { width: 100%; border-collapse: collapse; font-size: 0.85rem; }
    th, td { text-align: left; padding: 8px 6px; border-bottom: 1px solid var(--border); }
    th { color: var(--muted); font-weight: 600; }
    tr.clickable:hover { background: #1e293b; cursor: pointer; }
    tr.selected { background: rgba(56, 189, 248, 0.14); }
    .pill-atk { background: rgba(239,68,68,.18); color: #fca5a5; padding: 2px 8px; border-radius: 6px; font-weight: 600; font-size: 0.78rem; }
    .pill-ok { background: rgba(34,197,94,.18); color: #86efac; padding: 2px 8px; border-radius: 6px; font-weight: 600; font-size: 0.78rem; }
    .xai-legend { display: flex; justify-content: space-between; align-items: center; font-size: 0.76rem; color: var(--muted); margin: 8px 0 10px 0; padding: 6px 10px; background: #0f172a; border-radius: 6px; border: 1px solid var(--border); gap: 8px; flex-wrap: wrap; }
    .legend-dot { display: inline-block; width: 9px; height: 9px; border-radius: 2px; margin-right: 5px; vertical-align: middle; }
    .xai-prob-row { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 10px; align-items: center; }
    .prob-pill { font-size: 0.76rem; padding: 3px 9px; border-radius: 999px; background: #0f172a; border: 1px solid var(--border); color: #cbd5e1; }
    .prob-pill.top-atk { border-color: rgba(239,68,68,.5); background: rgba(239,68,68,.15); color: #fca5a5; font-weight: 600; }
    .prob-pill.top-ok { border-color: rgba(34,197,94,.5); background: rgba(34,197,94,.15); color: #86efac; font-weight: 600; }
    .xai-bar-row { display: grid; grid-template-columns: minmax(175px, 1.15fr) 1fr 94px; align-items: center; gap: 10px; margin-bottom: 9px; font-size: 0.82rem; }
    .xai-feat-title { font-weight: 600; color: #e5e7eb; display: flex; align-items: center; justify-content: space-between; gap: 6px; }
    .xai-val-chip { font-family: monospace; font-size: 0.74rem; padding: 1px 6px; border-radius: 4px; background: #1e293b; color: #7dd3fc; border: 1px solid #334155; white-space: nowrap; }
    .xai-feat-sub { font-size: 0.72rem; color: var(--muted); margin-top: 1px; }
    .div-track { display: grid; grid-template-columns: 1fr 2px 1fr; align-items: center; background: #0f172a; border: 1px solid #1f2937; height: 18px; border-radius: 5px; overflow: hidden; }
    .div-half-left { display: flex; justify-content: flex-end; height: 100%; }
    .div-half-right { display: flex; justify-content: flex-start; height: 100%; }
    .div-axis { width: 2px; height: 100%; background: #475569; }
    .bar-fill-atk { background: linear-gradient(90deg, #dc2626, #ef4444); height: 100%; border-radius: 0 3px 3px 0; }
    .bar-fill-ok { background: linear-gradient(90deg, #16a34a, #22c55e); height: 100%; border-radius: 0 3px 3px 0; }
    .bar-fill-neg { background: linear-gradient(90deg, #60a5fa, #3b82f6); height: 100%; border-radius: 3px 0 0 3px; }
    .xai-impact { text-align: right; font-family: monospace; font-size: 0.76rem; font-weight: 600; white-space: nowrap; }
    .summary-box { background: #0f172a; border-left: 3px solid var(--accent); padding: 10px 12px; border-radius: 6px; font-size: 0.85rem; line-height: 1.45; margin-bottom: 10px; color: #cbd5e1; }
    .btn-mini { background: #1e293b; color: var(--accent); border: 1px solid #334155; border-radius: 6px; padding: 3px 9px; font-size: 0.75rem; cursor: pointer; }
    .btn-mini:hover { background: #334155; }
    .scroll-box { max-height: 360px; overflow-y: auto; }
    .dist-row { display: flex; justify-content: space-between; font-size: 0.82rem; padding: 4px 0; border-bottom: 1px dashed #1f2937; }
  </style>
</head>
<body>
  <div class="container">
    <div class="header">
      <div>
        <h1 class="title" id="devTitle">FedXAI-IDS Edge Client Dashboard</h1>
        <div class="sub" id="devSub">Loading edge device profile...</div>
      </div>
      <div>
        <span class="badge" id="flBadge">FL Status: --</span>
        <span class="badge" id="snifferBadge">Sniffer: --</span>
        <span class="badge" id="xaiBadge">XAI: Expected Gradients</span>
      </div>
    </div>

    <div class="grid-kpi">
      <div class="card"><div class="kpi-label">Flows Inspected</div><div class="kpi-val" id="kpiTotal">0</div></div>
      <div class="card"><div class="kpi-label">Benign Traffic</div><div class="kpi-val" style="color:var(--green)" id="kpiBenign">0</div></div>
      <div class="card"><div class="kpi-label">Intrusions Detected</div><div class="kpi-val" style="color:var(--red)" id="kpiAtk">0</div></div>
      <div class="card"><div class="kpi-label">FL Round Progress</div><div class="kpi-val" style="color:var(--accent)" id="kpiRound">- / -</div></div>
      <div class="card"><div class="kpi-label">Latest Local Acc</div><div class="kpi-val" id="kpiAcc">--</div></div>
    </div>

    <div class="grid-main">
      <div class="card">
        <h3>📡 Live Traffic & Detection Feed (Click any row for XAI)</h3>
        <div class="scroll-box">
          <table>
            <thead>
              <tr><th>#</th><th>Time</th><th>Source</th><th>Origin IP</th><th>Verdict</th><th>Classification</th><th>Conf</th></tr>
            </thead>
            <tbody id="eventsBody"></tbody>
          </table>
        </div>
      </div>

      <div class="card">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;gap:8px;">
          <h3 style="margin:0;">🔍 On-Device XAI Decision Breakdown</h3>
          <button class="btn-mini" id="followBtn" onclick="followLatest()" style="display:none;">Live Follow Latest</button>
        </div>
        <div class="xai-prob-row" id="xaiProbs"></div>
        <div class="summary-box" id="xaiSummary">Waiting for inspected traffic... Send flows or click an event on the left to inspect why the model made its decision.</div>
        <div class="xai-legend" id="xaiLegend">
          <span><span class="legend-dot" style="background:#3b82f6"></span>◀ Pushes AGAINST prediction (counter-evidence)</span>
          <span><span class="legend-dot" style="background:#ef4444"></span>Pushes FOR prediction (main evidence) ▶</span>
        </div>
        <div id="xaiBars"></div>
      </div>
    </div>

    <div class="grid-main">
      <div class="card">
        <h3>📈 Local FL Round Training History</h3>
        <div class="scroll-box" style="max-height:240px">
          <table>
            <thead><tr><th>Round</th><th>Train Acc</th><th>Test Acc</th><th>Test F1</th><th>Test Loss</th></tr></thead>
            <tbody id="roundsBody"></tbody>
          </table>
        </div>
      </div>
      <div class="card">
        <h3>🔒 Local Non-IID Dataset Distribution (Private to Device)</h3>
        <div class="scroll-box" style="max-height:240px" id="distBox">Loading...</div>
      </div>
    </div>
  </div>

<script>
let selectedEventId = null;
let autoFollowLatest = true;

function fmtTime(ts) {
  return new Date(ts * 1000).toLocaleTimeString();
}

function fmtRawVal(v) {
  const n = Number(v);
  if (!Number.isFinite(n)) return String(v);
  if (Math.abs(n) >= 1000) return n.toLocaleString(undefined, { maximumFractionDigits: 1 });
  return Number.isInteger(n) ? String(n) : n.toFixed(2);
}

function renderXAI(ev) {
  if (!ev) return;
  const verdictColor = ev.is_attack ? "#ef4444" : "#22c55e";
  const topProbs = Object.entries(ev.top_probabilities || {}).sort((a, b) => b[1] - a[1]);
  document.getElementById("xaiProbs").innerHTML = topProbs.map(([cls, p], idx) => {
    const clsStyle = idx === 0 ? (ev.is_attack ? "top-atk" : "top-ok") : "";
    return `<span class="prob-pill ${clsStyle}">${cls}: ${(p * 100).toFixed(1)}%</span>`;
  }).join("");

  document.getElementById("xaiSummary").innerHTML =
    `<strong>Event #${ev.event_id}</strong> (${ev.source_ip}) &mdash; ` +
    (ev.xai_summary || `Predicted <b>${ev.threat_type}</b> (${(ev.confidence*100).toFixed(1)}%)`);

  document.getElementById("xaiLegend").innerHTML =
    `<span><span class="legend-dot" style="background:#3b82f6"></span>◀ Pushes AGAINST '${ev.threat_type}'</span>` +
    `<span><span class="legend-dot" style="background:${verdictColor}"></span>Pushes FOR '${ev.threat_type}' ▶</span>`;

  const feats = ev.xai_top_features || [];
  if (!feats.length) {
    document.getElementById("xaiBars").innerHTML = "<div style='color:#9ca3af;font-size:.85rem'>No attribution vector available.</div>";
    return;
  }

  const maxAbs = Math.max(...feats.map(f => Math.abs(f.attribution)), 1e-6);
  const sumTopAbs = feats.reduce((acc, f) => acc + Math.abs(f.attribution), 0) || 1e-6;
  const posBarClass = ev.is_attack ? "bar-fill-atk" : "bar-fill-ok";

  document.getElementById("xaiBars").innerHTML = feats.map(f => {
    const attr = Number(f.attribution) || 0;
    const isPos = attr >= 0;
    const barPct = Math.min(100, Math.round((Math.abs(attr) / maxAbs) * 100));
    const sharePct = (f.influence_pct !== undefined) ? Number(f.influence_pct) : ((Math.abs(attr) / sumTopAbs) * 100);
    const featTitle = f.label || f.feature;
    const dispVal = f.display_val || fmtRawVal(f.raw_val);
    const subParts = [];
    if (featTitle !== f.feature) subParts.push(f.feature);
    if (f.level_hint) subParts.push(f.level_hint);
    const subText = subParts.join(" • ") || `z-score: ${(Number(f.val) || 0).toFixed(2)}`;
    const impactText = isPos ? `${sharePct.toFixed(1)}% FOR` : `${sharePct.toFixed(1)}% AGAINST`;
    const impactColor = isPos ? verdictColor : "#60a5fa";
    const tip = `${f.feature} = ${f.raw_val} | Expected Gradients logit shift: ${attr >= 0 ? "+" : ""}${attr.toFixed(4)}`;

    const leftBar = !isPos ? `<div class="bar-fill-neg" style="width:${barPct}%"></div>` : "";
    const rightBar = isPos ? `<div class="${posBarClass}" style="width:${barPct}%"></div>` : "";

    return `<div class="xai-bar-row" title="${tip}">
      <div>
        <div class="xai-feat-title"><span>${featTitle}</span><span class="xai-val-chip">${dispVal}</span></div>
        <div class="xai-feat-sub">${subText}</div>
      </div>
      <div class="div-track">
        <div class="div-half-left">${leftBar}</div>
        <div class="div-axis"></div>
        <div class="div-half-right">${rightBar}</div>
      </div>
      <div class="xai-impact" style="color:${impactColor}">${impactText}</div>
    </div>`;
  }).join("");
}

async function refreshAll() {
  try {
    const [statsRes, profRes] = await Promise.all([
      fetch("/api/ids/stats"),
      fetch("/api/ids/profile")
    ]);
    const stats = await statsRes.json();
    const prof = await profRes.json();

    document.getElementById("devTitle").textContent = `🖥️ ${prof.device_name} — Edge Client & XAI Monitor`;
    document.getElementById("devSub").textContent =
      `Container IP: ${prof.client_ip} | Host Port: ${prof.host_port} | Model: ${prof.model_architecture} | Client ID: ${prof.client_id || "pending"}`;
    document.getElementById("flBadge").textContent = `FL Status: ${(prof.fl_status || "unknown").toUpperCase()}`;
    const snf = stats.sniffer || {};
    document.getElementById("snifferBadge").textContent = snf.enabled
      ? `📡 Sniffer: ACTIVE (${snf.interface}) | Pkts: ${snf.packets_captured || 0}`
      : `📡 Sniffer: ${snf.status || "OFF"}`;

    document.getElementById("kpiTotal").textContent = stats.total_inspected;
    document.getElementById("kpiBenign").textContent = stats.total_benign;
    document.getElementById("kpiAtk").textContent = stats.total_attacks;
    document.getElementById("kpiRound").textContent = `${prof.current_round} / ${prof.total_rounds}`;

    const rh = prof.round_history || [];
    if (rh.length) {
      document.getElementById("kpiAcc").textContent = `${(rh[rh.length - 1].accuracy * 100).toFixed(2)}%`;
    }
    document.getElementById("roundsBody").innerHTML = rh.slice().reverse().map(r =>
      `<tr><td>${r.round}</td><td>${(r.train_acc*100).toFixed(2)}%</td><td>${(r.accuracy*100).toFixed(2)}%</td><td>${r.f1.toFixed(4)}</td><td>${r.test_loss.toFixed(4)}</td></tr>`
    ).join("");

    const dist = prof.class_distribution || {};
    document.getElementById("distBox").innerHTML = Object.entries(dist)
      .sort((a,b) => b[1] - a[1])
      .map(([k,v]) => `<div class="dist-row"><span>${k}</span><b>${v.toLocaleString()}</b></div>`).join("");

    const events = (stats.recent_events || []).slice().reverse();
    if (events.length && (autoFollowLatest || selectedEventId === null)) {
      selectedEventId = events[0].event_id;
    }
    document.getElementById("followBtn").style.display = autoFollowLatest ? "none" : "inline-block";
    const tbody = document.getElementById("eventsBody");
    tbody.innerHTML = events.map(ev => {
      const pill = ev.is_attack ? `<span class="pill-atk">ATTACK</span>` : `<span class="pill-ok">BENIGN</span>`;
      const srcTag = ev.traffic_source === "live_packet_sniffer" ? "📡 Packet" : "🧪 API";
      const sel = ev.event_id === selectedEventId ? "clickable selected" : "clickable";
      return `<tr class="${sel}" onclick="selectEvent(${ev.event_id})">
        <td>${ev.event_id}</td><td>${fmtTime(ev.timestamp)}</td><td>${srcTag}</td><td>${ev.source_ip}</td>
        <td>${pill}</td><td>${ev.threat_type}</td><td>${(ev.confidence*100).toFixed(1)}%</td>
      </tr>`;
    }).join("");

    const activeEv = events.find(e => e.event_id === selectedEventId) || events[0];
    if (activeEv) renderXAI(activeEv);
  } catch (e) {
    console.error("Refresh failed", e);
  }
}

async function selectEvent(id) {
  selectedEventId = id;
  autoFollowLatest = false;
  await refreshAll();
}

async function followLatest() {
  autoFollowLatest = true;
  selectedEventId = null;
  await refreshAll();
}

refreshAll();
setInterval(refreshAll, 3000);
</script>
</body>
</html>
"""
