"""
FedXAI-IDS  —  Explainable AI (XAI) Feature Attribution Module
==============================================================
Provides real-time local decision transparency for federated intrusion
detection predictions on edge clients and dashboards using pure-PyTorch
Expected Gradients (Integrated Gradients averaged over local client
baseline samples). Sub-20ms latency with zero external C/LLVM dependencies.
"""

from typing import Dict, List, Optional
import numpy as np
import torch
import torch.nn as nn

CICIDS2018_CLASS_NAMES = [
    "Benign",
    "Bot",
    "Brute Force -Web",
    "Brute Force -XSS",
    "DDOS attack-HOIC",
    "DDOS attack-LOIC-UDP",
    "DoS attacks-GoldenEye",
    "DoS attacks-Hulk",
    "DoS attacks-SlowHTTPTest",
    "DoS attacks-Slowloris",
    "FTP-BruteForce",
    "Infilteration",
    "SQL Injection",
    "DoS attacks-LOIC-HTTP",
    "SSH-Bruteforce",
]


FEATURE_METADATA = {
    "Dst Port": ("Destination Port", "port"),
    "Protocol": ("IP Protocol", "proto"),
    "Flow Duration": ("Flow Duration", "us"),
    "TotLen Fwd Pkts": ("Outbound Bytes Total", "bytes"),
    "TotLen Bwd Pkts": ("Inbound Bytes Total", "bytes"),
    "Fwd Pkt Len Max": ("Max Outbound Packet", "bytes"),
    "Bwd Pkt Len Min": ("Min Inbound Packet", "bytes"),
    "Bwd Pkt Len Mean": ("Avg Inbound Packet", "bytes"),
    "Bwd Pkt Len Std": ("Inbound Size Spread", "bytes"),
    "Flow Byts/s": ("Traffic Throughput", "rate_bytes"),
    "Fwd IAT Tot": ("Outbound Span Time", "us"),
    "Fwd IAT Std": ("Outbound Timing Jitter", "us"),
    "Fwd IAT Min": ("Min Outbound Gap", "us"),
    "Bwd IAT Tot": ("Inbound Span Time", "us"),
    "Bwd IAT Max": ("Max Inbound Gap", "us"),
    "Bwd IAT Min": ("Min Inbound Gap", "us"),
    "Fwd PSH Flags": ("Outbound PSH Flag", "flag"),
    "Bwd PSH Flags": ("Inbound PSH Flag", "flag"),
    "Fwd URG Flags": ("Outbound URG Flag", "flag"),
    "Bwd URG Flags": ("Inbound URG Flag", "flag"),
    "Fwd Header Len": ("Outbound Header Bytes", "bytes"),
    "Fwd Pkts/s": ("Outbound Packet Rate", "rate_pkt"),
    "Bwd Pkts/s": ("Inbound Packet Rate", "rate_pkt"),
    "Pkt Len Min": ("Min Packet Size", "bytes"),
    "Pkt Len Max": ("Max Packet Size", "bytes"),
    "Pkt Len Std": ("Packet Size Spread", "bytes"),
    "Pkt Len Var": ("Packet Size Variance", "num"),
    "SYN Flag Cnt": ("TCP SYN Flag", "flag"),
    "ACK Flag Cnt": ("TCP ACK Flag", "flag"),
    "URG Flag Cnt": ("TCP URG Flag", "flag"),
    "Down/Up Ratio": ("Download/Upload Ratio", "ratio"),
    "Pkt Size Avg": ("Avg Packet Size", "bytes"),
    "Bwd Blk Rate Avg": ("Inbound Bulk Rate", "rate_bytes"),
    "Subflow Fwd Pkts": ("Outbound Packets", "pkts"),
    "Init Fwd Win Byts": ("Initial TCP Window", "bytes"),
    "Fwd Seg Size Min": ("Min TCP Header Size", "bytes"),
    "Active Mean": ("Active Burst Avg", "us"),
    "Active Std": ("Active Burst Spread", "us"),
    "Active Max": ("Longest Active Burst", "us"),
}


def _format_feature_value(fname: str, raw_val: float) -> tuple[str, str]:
    """Returns (human_label, formatted_value_with_units) for a flow feature."""
    label, kind = FEATURE_METADATA.get(fname, (fname, "num"))
    val = float(raw_val)
    if kind == "port":
        return label, str(int(round(val)))
    if kind == "proto":
        proto_map = {6: "TCP (6)", 17: "UDP (17)", 1: "ICMP (1)"}
        return label, proto_map.get(int(round(val)), f"Proto {int(round(val))}")
    if kind == "flag":
        return label, "Set (1)" if val >= 0.5 else "Not set (0)"
    if kind == "us":
        if abs(val) >= 1_000_000:
            return label, f"{val / 1_000_000:.2f} s"
        if abs(val) >= 1_000:
            return label, f"{val / 1_000:.1f} ms"
        return label, f"{val:.0f} us"
    if kind == "bytes":
        if abs(val) >= 1_048_576:
            return label, f"{val / 1_048_576:.2f} MB"
        if abs(val) >= 1_024:
            return label, f"{val / 1_024:.1f} KB"
        return label, f"{val:.0f} B"
    if kind == "rate_bytes":
        if abs(val) >= 1_024:
            return label, f"{val / 1_024:.1f} KB/s"
        return label, f"{val:.0f} B/s"
    if kind == "rate_pkt":
        return label, f"{val:,.1f} pkt/s" if abs(val) < 100 else f"{val:,.0f} pkt/s"
    if kind == "pkts":
        return label, f"{int(round(val))} pkts"
    if kind == "ratio":
        return label, f"{val:.2f}x"
    return label, (f"{val:.0f}" if abs(val) >= 100 else f"{val:.2f}")


def _describe_zscore(z_val: float) -> str:
    """Translates standardized z-score into a concise relative-level hint."""
    if z_val >= 1.5:
        return "much higher than baseline"
    if z_val >= 0.4:
        return "above baseline"
    if z_val <= -1.5:
        return "much lower than baseline"
    if z_val <= -0.4:
        return "below baseline"
    return "near baseline"


class IDSExplainer:
    """
    Explainable AI (XAI) Feature Attribution Engine for FedXAI-IDS.

    Computes local feature attributions for a network flow prediction against a
    client-local background baseline, keeping all sensitive traffic data on the
    edge device.
    """

    def __init__(
        self,
        model: nn.Module,
        feature_names: List[str],
        class_names: Optional[List[str]] = None,
        method: str = "expected_gradients",
    ):
        self.model = model
        self.model.eval()
        self.feature_names = feature_names
        self.class_names = class_names if class_names else CICIDS2018_CLASS_NAMES
        self.method = method

    def _model_device(self) -> torch.device:
        try:
            return next(self.model.parameters()).device
        except StopIteration:
            return torch.device("cpu")

    def _to_tensor(self, data: np.ndarray) -> torch.Tensor:
        dev = self._model_device()
        if isinstance(data, np.ndarray):
            return torch.tensor(data, dtype=torch.float32, device=dev)
        return data.to(dev)

    def compute_expected_gradients(
        self,
        background_data: Optional[np.ndarray],
        sample_data: np.ndarray,
        target_class_idx: int,
        num_steps: int = 16,
    ) -> np.ndarray:
        """
        Computes Expected Gradients (Integrated Gradients averaged over local
        background reference flows) for the target predicted class logit.
        """
        self.model.eval()
        dev = self._model_device()

        if background_data is None or len(background_data) == 0:
            bg_arr = np.zeros((1, sample_data.shape[1]), dtype=np.float32)
        else:
            if len(background_data) > num_steps:
                idx = np.linspace(0, len(background_data) - 1, num_steps, dtype=int)
                bg_arr = background_data[idx].astype(np.float32)
            else:
                repeats = int(np.ceil(num_steps / len(background_data)))
                bg_arr = np.tile(background_data, (repeats, 1))[:num_steps].astype(np.float32)

        x_t = torch.tensor(sample_data[0:1], dtype=torch.float32, device=dev)
        bg_t = torch.tensor(bg_arr, dtype=torch.float32, device=dev)

        alphas = torch.linspace(0.05, 0.95, len(bg_t), device=dev).unsqueeze(1)
        interpolated = bg_t + alphas * (x_t - bg_t)
        interpolated.requires_grad_(True)

        self.model.zero_grad(set_to_none=True)
        logits = self.model(interpolated)
        target_logits = logits[:, target_class_idx].sum()
        target_logits.backward()

        grads = interpolated.grad.detach()
        diff = (x_t - bg_t).detach()
        attributions = (grads * diff).mean(dim=0).cpu().numpy()
        return attributions

    def explain_sample(
        self,
        sample_vector: np.ndarray,
        background_data: Optional[np.ndarray] = None,
        top_k: int = 8,
        raw_vector: Optional[np.ndarray] = None,
    ) -> Dict:
        """
        Explains a single standardized network flow vector and returns top-k
        feature attributions plus a plain-English security rationale.
        """
        if sample_vector.ndim == 1:
            sample_vector = sample_vector.reshape(1, -1)

        sample_tensor = self._to_tensor(sample_vector)
        self.model.eval()
        with torch.no_grad():
            logits = self.model(sample_tensor)
            probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
            pred_class_idx = int(np.argmax(probs))

        pred_label = (
            self.class_names[pred_class_idx]
            if pred_class_idx < len(self.class_names)
            else f"Class_{pred_class_idx}"
        )
        confidence = float(probs[pred_class_idx])

        class_attr = self.compute_expected_gradients(
            background_data=background_data,
            sample_data=sample_vector,
            target_class_idx=pred_class_idx,
        )

        total_abs_attr = float(np.sum(np.abs(class_attr))) or 1e-8

        feature_importance = []
        for i, fname in enumerate(self.feature_names):
            attr_val = float(class_attr[i])
            z_val = float(sample_vector[0, i])
            raw_val = (
                float(raw_vector.reshape(-1)[i])
                if raw_vector is not None
                else z_val
            )
            label, display_val = _format_feature_value(fname, raw_val)
            influence_pct = round((abs(attr_val) / total_abs_attr) * 100.0, 1)
            level_hint = _describe_zscore(z_val)
            feature_importance.append(
                {
                    "feature": fname,
                    "label": label,
                    "display_val": display_val,
                    "level_hint": level_hint,
                    "direction": "supports" if attr_val >= 0 else "opposes",
                    "influence_pct": influence_pct,
                    "val": z_val,
                    "raw_val": raw_val,
                    "attribution": attr_val,
                    "shap_val": attr_val,
                    "abs_shap": abs(attr_val),
                }
            )

        feature_importance.sort(key=lambda x: x["abs_shap"], reverse=True)
        top_features = feature_importance[:top_k]

        supporting = [f for f in top_features if f["attribution"] > 0][:3]
        opposing = [f for f in top_features if f["attribution"] < 0][:2]

        if supporting:
            sup_desc = ", ".join(
                f"{f['label']} = {f['display_val']} ({f['influence_pct']:.0f}%)"
                for f in supporting
            )
            summary = (
                f"Classified as '{pred_label}' ({confidence:.1%} confidence). "
                f"Main evidence FOR '{pred_label}': {sup_desc}."
            )
        else:
            summary = (
                f"Classified as '{pred_label}' ({confidence:.1%} confidence) based on baseline flow match."
            )

        if opposing:
            opp_desc = ", ".join(
                f"{f['label']} = {f['display_val']}" for f in opposing
            )
            summary += f" Counter-evidence AGAINST '{pred_label}': {opp_desc}."

        all_probs = {
            (self.class_names[i] if i < len(self.class_names) else f"Class_{i}"): float(probs[i])
            for i in range(len(probs))
        }

        return {
            "pred_class_idx": pred_class_idx,
            "pred_label": pred_label,
            "confidence": confidence,
            "method": self.method,
            "summary": summary,
            "all_probabilities": all_probs,
            "top_features": top_features,
        }


if __name__ == "__main__":
    from src.model import IDS_IoT_CNN

    model = IDS_IoT_CNN(input_dim=39, num_classes=15)
    bg = np.random.randn(20, 39).astype(np.float32)
    sample = np.random.randn(1, 39).astype(np.float32)
    f_names = [f"Feature_{i}" for i in range(39)]

    explainer = IDSExplainer(model, f_names, CICIDS2018_CLASS_NAMES)
    explanation = explainer.explain_sample(sample, bg, top_k=5)
    print(f"[XAI CHECK] {explanation['summary']}")
