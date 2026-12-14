"""
FedXAI-IDS  —  Edge Client Node & Explainable AI (XAI) Dashboard
================================================================
Streamlit dashboard for inspecting an individual edge client device:
  • Real-time local IDS flow monitoring & intrusion alerts
  • On-device XAI (Expected Gradients) feature attribution explanations
  • Local Non-IID dataset distribution & per-round FL convergence
"""

import os
import random
import sys
import time
import matplotlib.pyplot as plt
import pandas as pd
import requests
import seaborn as sns
import streamlit as st

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from simulate_attack import load_profiles, send_flow_sample

st.set_page_config(
    page_title="FedXAI-IDS | Edge Client & XAI Dashboard",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

SERVER_API_URL = os.environ.get("FL_SERVER_URL", "http://localhost:5000")

st.markdown(
    """
<style>
    .client-header {
        font-size: 2.1rem;
        font-weight: 700;
        background: linear-gradient(90deg, #0ea5e9 0%, #2563eb 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .xai-rationale {
        background-color: rgba(14, 165, 233, 0.12);
        border-left: 4px solid #0ea5e9;
        padding: 12px 16px;
        border-radius: 6px;
        margin-bottom: 14px;
        font-size: 0.96rem;
    }
</style>
""",
    unsafe_allow_html=True,
)


def fetch_json(url: str, timeout: int = 4):
    try:
        r = requests.get(url, timeout=timeout)
        if r.status_code == 200:
            return r.json()
    except Exception:
        pass
    return None


st.markdown('<div class="client-header">🔍 FedXAI-IDS Edge Client & XAI Inspector</div>', unsafe_allow_html=True)
st.caption("Local Real-Time Intrusion Monitoring, On-Device XAI Explanations & Non-IID Device Telemetry")

# Sidebar: Client Target Discovery
st.sidebar.title("Edge Client Selector")

discovered_clients = {}
srv_clients = fetch_json(f"{SERVER_API_URL}/api/clients")
if srv_clients and srv_clients.get("clients"):
    for c in srv_clients["clients"]:
        cname = c.get("client_name", "edge")
        curl = c.get("ids_url") or f"http://localhost:{c.get('port', 8001)}"
        discovered_clients[f"{cname} ({c.get('ip')})"] = curl
else:
    discovered_clients = {
        "edge-docker-1 (localhost:8001)": "http://localhost:8001",
        "edge-docker-2 (localhost:8002)": "http://localhost:8002",
        "edge-docker-3 (localhost:8003)": "http://localhost:8003",
    }

selected_label = st.sidebar.selectbox("Select Edge Node:", list(discovered_clients.keys()))
client_url = st.sidebar.text_input("Client API Endpoint:", value=discovered_clients[selected_label]).rstrip("/")
st.sidebar.markdown(f"[🌐 Open Container Built-in UI]({client_url}/dashboard)")

auto_refresh = st.sidebar.checkbox("Auto-Refresh (every 5s)", value=True)
if st.sidebar.button("🔄 Refresh Now"):
    st.rerun()

# Fetch live state from chosen Docker client
health = fetch_json(f"{client_url}/api/ids/health")
stats = fetch_json(f"{client_url}/api/ids/stats")
profile = fetch_json(f"{client_url}/api/ids/profile")

if not health or not stats or not profile:
    st.error(
        f"⚠️ Cannot connect to Edge Client IDS at `{client_url}`.\n\n"
        "Make sure Docker clients are running (`docker compose up --build`) with ports `8001`–`8003` exposed."
    )
    if auto_refresh:
        time.sleep(5)
        st.rerun()
    st.stop()

# Top KPI Row
kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)
with kpi1:
    st.metric("Edge Device", profile.get("device_name", "edge"), delta=f"IP: {profile.get('client_ip')}")
with kpi2:
    st.metric(
        "FL Round",
        f"{profile.get('current_round', 0)} / {profile.get('total_rounds', 10)}",
        delta=f"{str(profile.get('fl_status', 'idle')).upper()}",
    )
with kpi3:
    snf = stats.get("sniffer", {})
    snf_tag = f"Sniffer: {snf.get('packets_captured', 0):,} pkts" if snf.get("enabled") else "Sniffer: Off"
    st.metric("Flows Inspected", f"{stats.get('total_inspected', 0):,}", delta=snf_tag)
with kpi4:
    st.metric("Benign Traffic", f"{stats.get('total_benign', 0):,}")
with kpi5:
    st.metric("Intrusions Detected", f"{stats.get('total_attacks', 0):,}")

st.markdown("---")

tab_xai, tab_feed, tab_privacy = st.tabs([
    "🔍 Explainable AI (XAI) Threat Inspector",
    "📡 Live Local Traffic & Alert Log",
    "🔒 Local Non-IID Privacy & FL History",
])

events = list(reversed(stats.get("recent_events", [])))

# ── TAB 1: EXPLAINABLE AI (XAI) INSPECTOR ─────────────────────────────────────
with tab_xai:
    col_ctrl, col_viz = st.columns([1, 1.8])

    with col_ctrl:
        st.subheader("Select or Simulate Flow")
        try:
            profiles_data = load_profiles()
            scen_list = ["Mixed (Random Attack or Benign)"] + list(profiles_data.keys())
        except Exception:
            profiles_data = {}
            scen_list = []

        if scen_list:
            chosen_scen = st.selectbox("Quick Test Traffic Sample:", scen_list)
            if st.button("🧪 Send & Explain Sample Now", type="primary"):
                if chosen_scen.startswith("Mixed"):
                    lbl = random.choice(list(profiles_data.keys()))
                else:
                    lbl = chosen_scen
                feats = random.choice(profiles_data[lbl])
                res = send_flow_sample(client_url, lbl, feats)
                st.session_state["selected_xai_event_id"] = res.get("event_id")
                st.success(f"Sent `{lbl}` → ML Predicted `{res.get('threat_type')}` ({res.get('confidence', 0):.2%})")
                stats = fetch_json(f"{client_url}/api/ids/stats") or stats
                events = list(reversed(stats.get("recent_events", [])))

        if not events:
            st.info("No flows inspected yet on this client. Send a test sample above or run `simulate_attack.py`.")
        else:
            event_options = {
                f"#{ev['event_id']} | {ev['verdict']} — {ev['threat_type']} ({ev['confidence']:.1%}) [{ev['source_ip']}]": ev
                for ev in events
            }
            default_idx = 0
            target_eid = st.session_state.get("selected_xai_event_id")
            if target_eid is not None:
                for i, ev in enumerate(events):
                    if ev.get("event_id") == target_eid:
                        default_idx = i
                        break

            chosen_ev_label = st.selectbox("Select Inspected Flow Event:", list(event_options.keys()), index=default_idx)
            selected_ev = event_options[chosen_ev_label]

            st.markdown("#### Flow Summary")
            st.write(f"**Event ID:** `#{selected_ev.get('event_id')}`")
            st.write(f"**Source IP:** `{selected_ev.get('source_ip')}`")
            st.write(f"**Target Device:** `{selected_ev.get('target_ip')}`")
            st.write(f"**ML Verdict:** `{selected_ev.get('verdict')}`")
            st.write(f"**Classification:** `{selected_ev.get('threat_type')}` (`{selected_ev.get('confidence', 0):.2%}`)")
            if selected_ev.get("simulated_attack"):
                st.write(f"**Ground Truth Label:** `{selected_ev.get('simulated_attack')}`")

    with col_viz:
        st.subheader("On-Device XAI Feature Attribution")
        if not events:
            st.info("XAI attribution charts will appear as soon as traffic reaches this edge node.")
        else:
            st.markdown(
                f'<div class="xai-rationale">💡 <b>XAI Rationale:</b> {selected_ev.get("xai_summary", "N/A")}</div>',
                unsafe_allow_html=True,
            )

            top_feats = selected_ev.get("xai_top_features", [])
            if top_feats:
                df_xai = pd.DataFrame(top_feats)
                fig_xai, ax_xai = plt.subplots(figsize=(7.5, 3.8))
                bar_colors = ["#ef4444" if v >= 0 else "#3b82f6" for v in df_xai["attribution"]]
                sns.barplot(data=df_xai, x="attribution", y="feature", palette=bar_colors, ax=ax_xai)
                ax_xai.axvline(0, color="#94a3b8", linestyle="--", linewidth=1)
                ax_xai.set_xlabel("Attribution Score (+ pushes toward prediction, - pushes away)")
                ax_xai.set_ylabel("BCOA Network Feature")
                ax_xai.set_title(
                    f"Top Feature Drivers for '{selected_ev.get('threat_type')}' (Event #{selected_ev.get('event_id')})",
                    fontweight="bold",
                )
                ax_xai.grid(axis="x", linestyle=":", alpha=0.5)
                st.pyplot(fig_xai)

                with st.expander("📋 Raw Feature Values & Exact Attributions"):
                    disp_df = df_xai[["feature", "raw_val", "val", "attribution"]].rename(
                        columns={
                            "feature": "BCOA Feature",
                            "raw_val": "Raw Flow Value",
                            "val": "Scaled Input",
                            "attribution": "XAI Attribution",
                        }
                    )
                    st.dataframe(disp_df, use_container_width=True)

            top_probs = selected_ev.get("top_probabilities", {})
            if top_probs:
                df_prob = pd.DataFrame(
                    {"Class": list(top_probs.keys()), "Probability": list(top_probs.values())}
                ).sort_values("Probability", ascending=False)
                fig_p, ax_p = plt.subplots(figsize=(7.5, 2.4))
                p_colors = ["#22c55e" if c == "Benign" else "#ef4444" for c in df_prob["Class"]]
                sns.barplot(data=df_prob, x="Probability", y="Class", palette=p_colors, ax=ax_p)
                ax_p.set_xlim(0, 1.0)
                ax_p.set_title("Model Class Confidence Distribution", fontweight="bold")
                st.pyplot(fig_p)

# ── TAB 2: LIVE LOCAL TRAFFIC & ALERT LOG ─────────────────────────────────────
with tab_feed:
    st.subheader(f"Recent Network Flows on {profile.get('device_name')}")
    if not events:
        st.info("No network flows recorded yet.")
    else:
        rows = []
        for ev in events:
            top_xai = ev.get("xai_top_features", [])
            top_driver = f"{top_xai[0]['feature']} ({top_xai[0]['attribution']:+.3f})" if top_xai else "N/A"
            rows.append(
                {
                    "Event #": ev.get("event_id"),
                    "Time": time.strftime("%H:%M:%S", time.localtime(ev.get("timestamp", time.time()))),
                    "Capture": "📡 Live Packet" if ev.get("traffic_source") == "live_packet_sniffer" else "🧪 API Flow",
                    "Source IP": ev.get("source_ip"),
                    "Verdict": "🚨 ATTACK" if ev.get("is_attack") else "✅ BENIGN",
                    "Classification": ev.get("threat_type"),
                    "Confidence": f"{ev.get('confidence', 0):.2%}",
                    "Top XAI Feature": top_driver,
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True)

    atk_counts = stats.get("attack_breakdown", {})
    if atk_counts:
        st.markdown("#### Detected Intrusion Types on This Client")
        s_atk = pd.Series(atk_counts).sort_values(ascending=True)
        fig_b, ax_b = plt.subplots(figsize=(7, 3))
        s_atk.plot(kind="barh", color="#ef4444", ax=ax_b)
        ax_b.set_xlabel("Count")
        ax_b.grid(axis="x", linestyle="--", alpha=0.5)
        st.pyplot(fig_b)

# ── TAB 3: LOCAL PRIVACY & FL HISTORY ─────────────────────────────────────────
with tab_privacy:
    col_l1, col_l2 = st.columns(2)
    with col_l1:
        st.subheader("Local FL Training Convergence")
        rh = profile.get("round_history", [])
        if not rh:
            st.info("Waiting for first local FL round to finish.")
        else:
            df_rh = pd.DataFrame(rh)
            fig_r, ax_r = plt.subplots(figsize=(6, 3.3))
            ax_r.plot(df_rh["round"], df_rh["accuracy"], marker="o", label="Local Test Acc", color="#22c55e")
            ax_r.plot(df_rh["round"], df_rh["f1"], marker="s", label="Local F1", color="#0ea5e9")
            ax_r.set_xlabel("FL Round")
            ax_r.set_ylabel("Score")
            ax_r.set_ylim(0, 1.05)
            ax_r.legend()
            ax_r.grid(True, linestyle="--", alpha=0.5)
            st.pyplot(fig_r)
            st.dataframe(df_rh, use_container_width=True)

    with col_l2:
        st.subheader("Private Non-IID Data Partition (Stays On-Device)")
        dist = profile.get("class_distribution", {})
        if not dist:
            st.info("No local class distribution metadata reported.")
        else:
            s_dist = pd.Series(dist).sort_values(ascending=True)
            fig_d, ax_d = plt.subplots(figsize=(6, 3.8))
            s_dist.plot(kind="barh", color="#3b82f6", ax=ax_d)
            ax_d.set_xlabel("Samples")
            ax_d.set_title("Local Dataset Label Skew", fontweight="bold")
            ax_d.grid(axis="x", linestyle="--", alpha=0.5)
            st.pyplot(fig_d)
            ds_sum = profile.get("dataset_summary", {})
            if ds_sum:
                st.caption(
                    f"CSV: `{ds_sum.get('csv_path')}` | Total: `{ds_sum.get('total_rows', 0):,}` "
                    f"(Train: `{ds_sum.get('train_samples', 0):,}`, Val: `{ds_sum.get('val_samples', 0):,}`, Test: `{ds_sum.get('test_samples', 0):,}`)"
                )

if auto_refresh:
    time.sleep(5)
    st.rerun()
