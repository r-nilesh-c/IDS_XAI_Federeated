"""
FedXAI-IDS  —  Client ↔ Server HTTP Communication Module
==========================================================
Handles all REST API interactions between an edge client and the FL server:
  • Registration & heartbeats
  • Downloading the BCOA feature list and FL configuration
  • Downloading the current global model weights
  • Uploading locally-trained model weight updates + metrics
  • Polling for new round signals

Model weights are serialized as a list of NumPy arrays packed into a single
.npz byte stream — compact, lossless, and framework-agnostic.
"""

import io
import time
import logging
import numpy as np
import requests
from typing import Dict, List, Optional, Tuple, Any

from fl_client.config import (
    SERVER_URL,
    REQUEST_TIMEOUT,
    MAX_RETRIES,
    RETRY_DELAY,
)

logger = logging.getLogger("fl_client.communicator")


class ServerCommunicator:
    """
    Stateful HTTP client for a single FL edge device.
    
    Attributes:
        server_url:   Base URL of the FL server  (e.g. "http://192.168.1.100:5000")
        client_id:    Unique ID assigned by the server after registration
        client_name:  Human-readable device label
    """

    def __init__(
        self,
        server_url: str = SERVER_URL,
        client_name: str = "edge-device",
        client_ip: Optional[str] = None,
        client_port: Optional[int] = None,
    ):
        self.server_url = server_url.rstrip("/")
        self.client_name = client_name
        self.client_ip = client_ip
        self.client_port = client_port
        self.client_id: Optional[str] = None
        self._session = requests.Session()
        self._session.headers.update({
            "User-Agent": f"FedXAI-IDS-Client/{client_name}",
            # Avoid stale half-closed keep-alive sockets across Docker NAT (host.docker.internal)
            "Connection": "close",
        })

    # ── helpers ────────────────────────────────────────────────────────────────

    def _url(self, path: str) -> str:
        return f"{self.server_url}{path}"

    def _request(self, method: str, path: str, retries: int = MAX_RETRIES, **kwargs) -> requests.Response:
        """
        Fault-tolerant HTTP request with exponential backoff retries.
        """
        kwargs.setdefault("timeout", REQUEST_TIMEOUT)
        last_exc = None
        for attempt in range(1, retries + 1):
            try:
                resp = self._session.request(method, self._url(path), **kwargs)
                resp.raise_for_status()
                return resp
            except requests.exceptions.ConnectionError as e:
                last_exc = e
                wait = RETRY_DELAY * attempt
                logger.warning(
                    f"[Attempt {attempt}/{retries}] Connection error to {self.server_url} "
                    f"({type(e).__name__}). Retrying in {wait}s..."
                )
                time.sleep(wait)
            except requests.exceptions.HTTPError as e:
                # Don't retry on 4xx client errors (e.g. 400 Bad Request)
                if e.response is not None and 400 <= e.response.status_code < 500:
                    raise
                last_exc = e
                wait = RETRY_DELAY * attempt
                logger.warning(
                    f"[Attempt {attempt}/{retries}] Server error {e.response.status_code}. "
                    f"Retrying in {wait}s..."
                )
                time.sleep(wait)
            except requests.exceptions.Timeout as e:
                last_exc = e
                wait = RETRY_DELAY * attempt
                logger.warning(
                    f"[Attempt {attempt}/{retries}] Request timeout. Retrying in {wait}s..."
                )
                time.sleep(wait)
        raise ConnectionError(
            f"Failed to reach server at {self.server_url} after {retries} attempts."
        ) from last_exc

    # ── 1. Registration ────────────────────────────────────────────────────────

    def register(self) -> dict:
        """
        POST /api/register
        
        Registers this device with the FL server and receives a unique client_id
        plus current FL configuration metadata.
        
        Returns:
            Server response dict with keys: client_id, message, round, ...
        """
        payload = {
            "client_name": self.client_name,
            "client_ip": self.client_ip,
            "client_port": self.client_port,
        }
        resp = self._request("POST", "/api/register", json=payload)
        data = resp.json()
        self.client_id = data["client_id"]
        logger.info(f"Registered with server as '{self.client_name}' → client_id={self.client_id}")
        return data

    # ── 2. Fetch FL Configuration & BCOA Feature List ──────────────────────────

    def fetch_config(self) -> dict:
        """
        GET /api/config
        
        Downloads the FL configuration including:
          - BCOA-selected feature_names (ordered list)
          - num_classes
          - label_col
          - model_architecture (class name string)
          - current_round
        
        Returns:
            Config dict from server.
        """
        resp = self._request("GET", "/api/config")
        config = resp.json()
        logger.info(
            f"Fetched FL config: {config.get('num_features', '?')} features, "
            f"{config.get('num_classes', '?')} classes, "
            f"architecture={config.get('model_architecture', '?')}"
        )
        return config

    def submit_scaler_stats(
        self,
        sample_count: int,
        feature_sum: List[float],
        feature_sum_sq: List[float],
    ) -> dict:
        """
        POST /api/scaler-stats

        Submits local sufficient statistics (count, sum, sum-of-squares) so the
        server can compute the exact global StandardScaler without touching raw data.
        """
        if self.client_id is None:
            raise RuntimeError("Client not registered. Call register() first.")

        payload = {
            "client_id": self.client_id,
            "sample_count": int(sample_count),
            "feature_sum": feature_sum,
            "feature_sum_sq": feature_sum_sq,
        }
        resp = self._request("POST", "/api/scaler-stats", json=payload)
        return resp.json()

    # ── 3. Download Global Model Weights ──────────────────────────────────────

    def fetch_global_model(self) -> Tuple[List[np.ndarray], dict]:
        """
        GET /api/global-model
        
        Downloads the current global model parameters as a list of NumPy arrays.
        The response body is a .npz byte stream; metadata (round, architecture)
        is in the response headers.
        
        Returns:
            (weights_list, metadata_dict)
            weights_list: List[np.ndarray] — model state_dict values in order
            metadata_dict: dict with 'round', 'architecture', etc.
        """
        resp = self._request("GET", "/api/global-model")

        # Parse metadata from response headers
        metadata = {
            "round": int(resp.headers.get("X-FL-Round", 0)),
            "architecture": resp.headers.get("X-FL-Architecture", "unknown"),
        }

        # Deserialize .npz from raw bytes
        buf = io.BytesIO(resp.content)
        npz = np.load(buf, allow_pickle=False)
        weights = [npz[key] for key in sorted(npz.files, key=lambda k: int(k.split("_")[1]))]
        npz.close()

        logger.info(
            f"Downloaded global model (round {metadata['round']}): "
            f"{len(weights)} parameter tensors, "
            f"{sum(w.size for w in weights):,} total scalars"
        )
        return weights, metadata

    # ── 4. Submit Local Model Update ──────────────────────────────────────────

    @staticmethod
    def _serialize_weights(weights: List[np.ndarray]) -> bytes:
        """
        Packs a list of NumPy arrays into a single .npz byte blob.
        Keys are 'arr_0', 'arr_1', ... to preserve ordering.
        """
        buf = io.BytesIO()
        np.savez(buf, **{f"arr_{i}": w for i, w in enumerate(weights)})
        buf.seek(0)
        return buf.read()

    def submit_update(
        self,
        weights: List[np.ndarray],
        num_samples: int,
        metrics: Dict[str, Any],
        round_number: int,
    ) -> dict:
        """
        POST /api/submit-update
        
        Uploads locally-trained model weights and training metrics to the server.
        
        Args:
            weights:       List of NumPy arrays (model state_dict values in order)
            num_samples:   Number of training samples used
            metrics:       Dict of local training/eval metrics
            round_number:  Which FL round this update belongs to
        
        Returns:
            Server acknowledgement dict.
        """
        if self.client_id is None:
            raise RuntimeError("Client not registered. Call register() first.")

        serialized = self._serialize_weights(weights)

        import json
        meta_payload = json.dumps({
            "client_id": self.client_id,
            "client_name": self.client_name,
            "round": round_number,
            "num_samples": num_samples,
            "metrics": metrics,
        })

        # Multipart upload: metadata as form field, weights as file attachment
        files = {
            "weights": ("model_weights.npz", serialized, "application/octet-stream"),
        }
        data = {
            "metadata": meta_payload,
        }

        resp = self._request(
            "POST", "/api/submit-update",
            files=files,
            data=data,
            timeout=max(REQUEST_TIMEOUT, 60),  # Allow extra time for large uploads
        )
        result = resp.json()
        logger.info(
            f"Submitted update for round {round_number}: "
            f"{num_samples} samples, ack={result.get('status', '?')}"
        )
        return result

    # ── 5. Poll for Next Round ────────────────────────────────────────────────

    def poll_round_status(self) -> dict:
        """
        GET /api/round-status
        
        Checks the current FL round state on the server.
        
        Returns:
            Dict with keys: current_round, status ('waiting', 'training', 'aggregated', 'completed'), ...
        """
        params = {}
        if self.client_id:
            params["client_id"] = self.client_id
        resp = self._request("GET", "/api/round-status", params=params)
        return resp.json()

    # ── 6. Heartbeat ──────────────────────────────────────────────────────────

    def send_heartbeat(self, status: str = "alive", extra: dict = None) -> dict:
        """
        POST /api/heartbeat
        
        Sends a liveness signal so the server dashboard can track connected devices.
        
        Args:
            status: Device status string ('alive', 'training', 'idle', 'error')
            extra:  Optional dict of additional status info (CPU %, memory, etc.)
        """
        if self.client_id is None:
            raise RuntimeError("Client not registered. Call register() first.")

        payload = {
            "client_id": self.client_id,
            "client_name": self.client_name,
            "client_ip": self.client_ip,
            "client_port": self.client_port,
            "status": status,
        }
        if extra:
            payload["extra"] = extra

        resp = self._request("POST", "/api/heartbeat", json=payload)
        return resp.json()

    # ── Cleanup ────────────────────────────────────────────────────────────────

    def close(self):
        self._session.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
