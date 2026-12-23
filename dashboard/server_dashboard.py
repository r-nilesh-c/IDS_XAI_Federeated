"""
FedXAI-IDS  —  Server Operations & Device Monitoring Dashboard
================================================================
Streamlit dashboard for the server administrator to monitor:
  • Real-time connected edge devices and their heartbeats
  • FL round progression, update collections & Trimmed Mean aggregation
  • Global model performance trends (Accuracy, F1-Score, Loss)
  • Single Source of Truth BCOA feature agreement
"""

import os
import random
import sys
import time
import pandas as pd
import requests
import streamlit as st
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from simulate_attack import load_profiles, send_flow_sample

st.set_page_config(
    page_title="FedXAI-IDS | Server Node Monitor",
    page_icon="🖥️",
    layout="wide",
    initial_sidebar_state="expanded",
)

SERVER_API_URL = os.environ.get("FL_SERVER_URL", "http://localhost:5000")


def fetch_api(endpoint: str, timeout: int = 5):
    """Fetches JSON data from the FL Server API."""
    try:
        resp = requests.get(f"{SERVER_API_URL}{endpoint}", timeout=timeout)
        if resp.status_code == 200:
            return resp.json()
    except Exception:
        pass
    return None


# Custom styling
st.markdown(
    """
<style>
    .header-title {
        font-size: 2.2rem;
        font-weight: 700;
        background: linear-gradient(90deg, #1e3c72 0%, #2a5298 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .status-badge-active {
        background-color: #2ecc71;
        color: white;
        padding: 4px 10px;
        border-radius: 12px;
        font-size: 0.85rem;
        font-weight: bold;
    }
    .status-badge-training {
        background-color: #f39c12;
        color: white;
        padding: 4px 10px;
        border-radius: 12px;
        font-size: 0.85rem;
        font-weight: bold;
    }
    .status-badge-inactive {
        background-color: #e74c3c;
        color: white;
        padding: 4px 10px;
        border-radius: 12px;
        font-size: 0.85rem;
        font-weight: bold;
    }
</style>
""",
    unsafe_allow_html=True,
)

st.markdown('<div class="header-title">🖥️ FedXAI-IDS Central Server Monitor</div>', unsafe_allow_html=True)
st.caption("Live Fleet Management, Byzantine Defense Aggregation & Model Coordination")

# Sidebar
st.sidebar.title("Server Controls")
st.sidebar.markdown(f"**Target Server:** `{SERVER_API_URL}`")

auto_refresh = st.sidebar.checkbox("Auto-Refresh (every 5s)", value=True)
if st.sidebar.button("🔄 Manual Refresh"):
    st.rerun()

if st.sidebar.button("⏮️ Reset FL Training (Round 1)"):
    try:
        r = requests.post(f"{SERVER_API_URL}/api/reset", timeout=5)
        if r.status_code == 200:
            st.sidebar.success("FL Server reset to Round 1!")
            time.sleep(1)
            st.rerun()
    except Exception as e:
        st.sidebar.error(f"Reset failed: {e}")

# Check server connectivity
round_status = fetch_api("/api/round-status")
config_info = fetch_api("/api/config")
clients_info = fetch_api("/api/clients")
metrics_info = fetch_api("/api/metrics")
alerts_info = fetch_api("/api/alerts?limit=100")

if not round_status or not config_info:
    st.error(
        f"⚠️ Cannot connect to FL Server at `{SERVER_API_URL}`. "
        "Please ensure `python -m fl_server.server_app` is running on the server machine."
    )
    if auto_refresh:
        time.sleep(5)
        st.rerun()
    st.stop()

# Server KPI Top Row
current_round = round_status.get("current_round", 1)
total_rounds = round_status.get("total_rounds", 10)
fl_status = round_status.get("status", "waiting")
collected = round_status.get("updates_collected", 0)
min_req = round_status.get("min_required_updates", 2)
num_connected = clients_info.get("total", 0) if clients_info else 0
total_alerts = alerts_info.get("total", 0) if alerts_info else 0

kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)
with kpi1:
    st.metric("FL Round", f"{current_round} / {total_rounds}", delta=f"Status: {fl_status.upper()}")
with kpi2:
    st.metric("Connected Devices", f"{num_connected}", delta=f"{num_connected} Registered")
with kpi3:
    st.metric("Round Updates Collected", f"{collected} / {min_req}", delta="Trimmed Mean Ready" if collected >= min_req else "Waiting for clients")
with kpi4:
    num_bcoa = config_info.get("num_features", 39)
    st.metric("Agreed BCOA Features", f"{num_bcoa} Features", delta="Globally Synchronized")
with kpi5:
    st.metric("Threats Detected (IDS)", f"{total_alerts}", delta="Live Monitoring Active" if fl_status == "completed" else "Pre-Trained / Training")

st.markdown("---")

tab1, tab2, tab3, tab4 = st.tabs([
    "📱 Connected Edge Devices",
    "📈 FL Convergence & Round Analytics",
    "🧬 BCOA Feature Agreement Roster",
    "🛡️ Live IDS & Attack Simulator",
])

# ── TAB 1: CONNECTED DEVICES ──────────────────────────────────────────────────
with tab1:
    st.subheader("Registered Client Devices Fleet")
    clients_list = clients_info.get("clients", []) if clients_info else []

    if not clients_list:
        st.info("No edge client devices have connected yet. Run `python -m fl_client.client_app` on client machines.")
    else:
        device_rows = []
        for c in clients_list:
            is_active = c.get("is_active", False)
            status_text = c.get("status", "unknown")
            last_seen = c.get("seconds_since_heartbeat", 0)
            metrics = c.get("latest_metrics", {})

            acc = f"{metrics.get('accuracy', 0):.2%}" if "accuracy" in metrics else "N/A"
            loss = f"{metrics.get('test_loss', 0):.4f}" if "test_loss" in metrics else "N/A"
            f1 = f"{metrics.get('f1', 0):.4f}" if "f1" in metrics else "N/A"
            extra = c.get("extra") or {}

            ids_base = c.get("ids_url") or (f"http://localhost:{c.get('port')}" if c.get("port") else None)
            device_rows.append({
                "Device Name": c.get("client_name"),
                "Client ID": c.get("client_id"),
                "IP / Host Port": c.get("ip"),
                "Client Web UI": f"{ids_base}/dashboard" if ids_base else "N/A",
                "Status": "🟢 Active" if is_active else "🔴 Offline",
                "Work State": status_text.upper(),
                "Last Heartbeat": f"{last_seen}s ago",
                "Rounds Done": c.get("rounds_completed", 0),
                "IDS Inspected": extra.get("ids_inspected", 0),
                "IDS Alerts": extra.get("ids_attacks", 0),
                "Latest Accuracy": acc,
                "Latest F1": f1,
                "Latest Loss": loss,
            })

        df_devices = pd.DataFrame(device_rows)
        st.dataframe(df_devices, use_container_width=True)

# ── TAB 2: CONVERGENCE & METRICS ──────────────────────────────────────────────
with tab2:
    st.subheader("Global Model Performance Across FL Rounds")
    history = metrics_info.get("history", []) if metrics_info else []

    if not history:
        st.info("No rounds aggregated yet. Once clients submit updates and aggregation runs, convergence charts will appear here.")
    else:
        history_rows = []
        for h in history:
            m = h.get("metrics", {})
            history_rows.append({
                "Round": h.get("round"),
                "Accuracy": m.get("accuracy", 0.0),
                "F1-Score": m.get("f1", 0.0),
                "Precision": m.get("precision", 0.0),
                "Recall": m.get("recall", 0.0),
                "Test Loss": m.get("test_loss", 0.0),
                "Clients": h.get("num_clients", 0),
            })
        df_hist = pd.DataFrame(history_rows)

        c_plot1, c_plot2 = st.columns(2)
        with c_plot1:
            fig, ax = plt.subplots(figsize=(6, 3.5))
            ax.plot(df_hist["Round"], df_hist["Accuracy"], marker="o", label="Global Accuracy", color="#2ecc71", linewidth=2)
            ax.plot(df_hist["Round"], df_hist["F1-Score"], marker="s", label="Global F1", color="#3498db", linewidth=2)
            ax.set_xlabel("FL Round")
            ax.set_ylabel("Score")
            ax.set_ylim(0, 1.05)
            ax.grid(True, linestyle="--", alpha=0.6)
            ax.legend()
            ax.set_title("Global Accuracy & F1-Score Progression", fontweight="bold")
            st.pyplot(fig)

        with c_plot2:
            fig2, ax2 = plt.subplots(figsize=(6, 3.5))
            ax2.plot(df_hist["Round"], df_hist["Test Loss"], marker="^", label="Global Test Loss", color="#e74c3c", linewidth=2)
            ax2.set_xlabel("FL Round")
            ax2.set_ylabel("CrossEntropy Loss")
            ax2.grid(True, linestyle="--", alpha=0.6)
            ax2.legend()
            ax2.set_title("Global Loss Convergence", fontweight="bold")
            st.pyplot(fig2)

        st.markdown("#### Round Aggregation History")
        st.dataframe(df_hist, use_container_width=True)

# ── TAB 3: BCOA FEATURE AGREEMENT ─────────────────────────────────────────────
with tab3:
    st.subheader("Globally Enforced BCOA Feature Selection")
    st.write(
        "To prevent feature dimension mismatches during server aggregation, the server acts as the "
        "Single Source of Truth. All connected edge devices receive and align to this exact list."
    )
    bcoa_list = config_info.get("feature_names", [])
    col_b1, col_b2 = st.columns([1, 2])
    with col_b1:
        st.info(f"**Total Features Selected:** {len(bcoa_list)}")
        st.success(f"**Target Classes:** {config_info.get('num_classes')}")
        st.write(f"**Model Architecture:** `{config_info.get('model_architecture')}`")
        st.write(f"**Target Label Column:** `{config_info.get('label_col')}`")
    with col_b2:
        st.write(pd.DataFrame({"Agreed Feature Index": range(1, len(bcoa_list) + 1), "Feature Name": bcoa_list}))

# ── TAB 4: LIVE IDS ALERTS & ATTACK SIMULATOR ─────────────────────────────────
with tab4:
    st.subheader("🛡️ Real-Time Edge IDS Monitoring & Cyberattack Simulator")
    st.write(
        "Simulate real CICIDS2018 network traffic or cyberattacks directly against any running Docker edge client "
        "and observe its trained federated PyTorch IDS detect and classify threats in real time."
    )

    col_sim, col_feed = st.columns([1, 1.4])

    with col_sim:
        st.markdown("#### 🎯 Launch Simulated Traffic / Attack")
        clients_list = clients_info.get("clients", []) if clients_info else []
        target_options = {}
        for c in clients_list:
            cname = c.get("client_name", "edge")
            cid_url = c.get("ids_url") or f"http://localhost:{c.get('port', 8001)}"
            target_options[f"{cname} ({c.get('ip')})"] = cid_url

        if not target_options:
            target_options = {
                "edge-docker-1 (localhost:8001)": "http://localhost:8001",
                "edge-docker-2 (localhost:8002)": "http://localhost:8002",
                "edge-docker-3 (localhost:8003)": "http://localhost:8003",
            }

        selected_target_label = st.selectbox("Target Docker Client:", list(target_options.keys()))
        selected_target_url = target_options[selected_target_label]

        try:
            profiles = load_profiles()
            scenario_choices = ["Mixed Traffic Burst (Benign + Attacks)"] + list(profiles.keys())
        except Exception:
            profiles = {}
            scenario_choices = ["Unavailable (generate data/attack_profiles.json)"]

        selected_scenario = st.selectbox("Traffic / Attack Scenario:", scenario_choices)
        flow_count = st.slider("Number of Network Flows to Send:", min_value=1, max_value=25, value=6)

        if st.button("🚀 Transmit Traffic to Docker Client", type="primary"):
            if not profiles:
                st.error("Attack profiles file missing.")
            else:
                avail_attacks = [k for k in profiles.keys() if k.lower() != "benign"]
                sim_results = []
                try:
                    for idx in range(flow_count):
                        if selected_scenario.startswith("Mixed Traffic"):
                            lbl = "Benign" if random.random() < 0.3 else random.choice(avail_attacks)
                        else:
                            lbl = selected_scenario
                        feats = random.choice(profiles[lbl])
                        res = send_flow_sample(selected_target_url, lbl, feats)
                        top_xai = res.get("xai_top_features", [])
                        if top_xai:
                            t0 = top_xai[0]
                            top_drv = (
                                f"{t0.get('label', t0['feature'])}={t0['display_val']} ({t0['influence_pct']:.0f}%)"
                                if "display_val" in t0 and "influence_pct" in t0
                                else f"{t0['feature']} ({t0['attribution']:+.3f})"
                            )
                        else:
                            top_drv = "N/A"
                        sim_results.append({
                            "#": idx + 1,
                            "Sent Traffic": lbl,
                            "ML Verdict": res.get("verdict"),
                            "Detected Class": res.get("threat_type"),
                            "Confidence": f"{res.get('confidence', 0):.2%}",
                            "Top XAI Driver": top_drv,
                        })
                    st.session_state["last_sim_results"] = sim_results
                    st.session_state["last_sim_target"] = selected_target_label
                    st.success(f"Transmitted {flow_count} flows to {selected_target_label}!")
                except Exception as exc:
                    st.error(f"Could not reach client IDS at `{selected_target_url}`: {exc}")

        if "last_sim_results" in st.session_state:
            st.markdown(f"**Latest Simulation Results ({st.session_state.get('last_sim_target', '')}):**")
            st.dataframe(pd.DataFrame(st.session_state["last_sim_results"]), use_container_width=True)

    with col_feed:
        st.markdown("#### 🚨 Live SOC Fleet Threat Alerts Feed")
        alerts_list = alerts_info.get("alerts", []) if alerts_info else []
        if not alerts_list:
            st.info("No intrusion alerts detected yet. Launch a simulated attack on the left or run `python simulate_attack.py`.")
        else:
            alert_rows = []
            for a in reversed(alerts_list[-30:]):
                ts_str = time.strftime("%H:%M:%S", time.localtime(a.get("timestamp", time.time())))
                top_xai = a.get("xai_top_features", [])
                if top_xai:
                    t0 = top_xai[0]
                    top_driver = (
                        f"{t0.get('label', t0['feature'])}={t0['display_val']} ({t0['influence_pct']:.0f}%)"
                        if "display_val" in t0 and "influence_pct" in t0
                        else f"{t0['feature']} ({t0['attribution']:+.3f})"
                    )
                else:
                    top_driver = "N/A"
                alert_rows.append({
                    "Time": ts_str,
                    "Monitored Device": a.get("device_name"),
                    "Source IP": a.get("source_ip"),
                    "Target IP": a.get("target_ip"),
                    "Detected Threat": a.get("threat_type"),
                    "Confidence": f"{a.get('confidence', 0):.2%}",
                    "Top XAI Driver": top_driver,
                    "Status": "🚨 DETECTED",
                })
            st.dataframe(pd.DataFrame(alert_rows), use_container_width=True)

            df_alerts = pd.DataFrame(alerts_list)
            if "threat_type" in df_alerts.columns:
                counts = df_alerts["threat_type"].value_counts()
                fig_a, ax_a = plt.subplots(figsize=(6, 2.8))
                counts.plot(kind="barh", color="#e74c3c", ax=ax_a)
                ax_a.set_xlabel("Alert Count")
                ax_a.set_title("Detected Attack Types Across Docker Fleet", fontweight="bold")
                ax_a.grid(axis="x", linestyle="--", alpha=0.5)
                st.pyplot(fig_a)

if auto_refresh:
    time.sleep(5)
    st.rerun()
