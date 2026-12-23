"""
FedXAI-IDS  —  Live Network Packet Sniffer & CICFlowMeter Feature Extractor
===========================================================================
Captures real IP/TCP/UDP/ICMP packets arriving on the Docker container's
network interface (`eth0`) using Scapy AF_PACKET sockets, aggregates packets
into bidirectional 5-tuple flows, and computes all 39 CICIDS2018 BCOA
features in CICFlowMeter units (microseconds, payload lengths, header sizes,
TCP flags, and window sizes) for real-time PyTorch + XAI classification.
"""

import logging
import os
import threading
import time
from typing import Callable, Dict, List, Optional, Any

import numpy as np

logger = logging.getLogger("fl_client.sniffer")

try:
    from scapy.all import AsyncSniffer, IP, TCP, UDP, ICMP, Raw, conf, get_if_list  # type: ignore
    _SCAPY_AVAILABLE = True
except Exception as _imp_err:
    AsyncSniffer = None
    IP = TCP = UDP = ICMP = Raw = conf = get_if_list = None
    _SCAPY_AVAILABLE = False
    _SCAPY_IMPORT_ERR = str(_imp_err)


_SKIP_HTTP_MARKERS = (
    b"/api/ids/",
    b"GET /dashboard",
    b"GET /favicon.ico",
    b'"xai_top_features"',
    b'"attack_breakdown"',
)


class FlowAccumulator:
    """Tracks packet statistics for a single bidirectional 5-tuple network flow."""

    def __init__(self, flow_key: tuple, src_ip: str, dst_ip: str, src_port: int, dst_port: int, proto: int, ts: float):
        self.flow_key = flow_key
        self.src_ip = src_ip
        self.dst_ip = dst_ip
        self.src_port = src_port
        self.dst_port = dst_port
        self.proto = proto

        self.start_ts = ts
        self.last_ts = ts
        self.skip_flow = False

        self.all_lens: List[int] = []
        self.fwd_ts: List[float] = []
        self.bwd_ts: List[float] = []
        self.fwd_lens: List[int] = []
        self.bwd_lens: List[int] = []

        self.fwd_hdr_bytes: int = 0
        self.fwd_seg_min: Optional[int] = None
        self.init_fwd_win: Optional[int] = None

        self.fwd_psh: int = 0
        self.bwd_psh: int = 0
        self.fwd_urg: int = 0
        self.bwd_urg: int = 0
        self.syn_cnt: int = 0
        self.ack_cnt: int = 0
        self.urg_cnt: int = 0
        self.terminated: bool = False

    def add_packet(
        self,
        ts: float,
        pkt_src_ip: str,
        pkt_src_port: int,
        payload_len: int,
        hdr_len: int,
        tcp_flags: int = 0,
        tcp_win: Optional[int] = None,
        raw_payload: bytes = b"",
    ):
        if raw_payload:
            for marker in _SKIP_HTTP_MARKERS:
                if marker in raw_payload:
                    self.skip_flow = True
                    return

        self.last_ts = max(self.last_ts, ts)
        self.all_lens.append(payload_len)

        is_fwd = (pkt_src_ip == self.src_ip and pkt_src_port == self.src_port)

        if is_fwd:
            self.fwd_ts.append(ts)
            self.fwd_lens.append(payload_len)
            self.fwd_hdr_bytes += hdr_len
            if self.fwd_seg_min is None or hdr_len < self.fwd_seg_min:
                self.fwd_seg_min = hdr_len
            if self.init_fwd_win is None and tcp_win is not None:
                self.init_fwd_win = tcp_win
        else:
            self.bwd_ts.append(ts)
            self.bwd_lens.append(payload_len)

        if self.proto == 6:  # TCP
            # Flags: FIN=0x01, SYN=0x02, RST=0x04, PSH=0x08, ACK=0x10, URG=0x20
            if tcp_flags & 0x02:
                self.syn_cnt += 1
            if tcp_flags & 0x10:
                self.ack_cnt += 1
            if tcp_flags & 0x20:
                self.urg_cnt += 1
                if is_fwd:
                    self.fwd_urg += 1
                else:
                    self.bwd_urg += 1
            if tcp_flags & 0x08:
                if is_fwd:
                    self.fwd_psh += 1
                else:
                    self.bwd_psh += 1
            if tcp_flags & 0x01 or tcp_flags & 0x04:
                self.terminated = True

    @property
    def packet_count(self) -> int:
        return len(self.all_lens)

    def to_feature_dict(self) -> Dict[str, float]:
        """Extracts CICFlowMeter-compatible feature dictionary for all 39 BCOA features."""
        dur_sec = max(self.last_ts - self.start_ts, 0.0005)
        dur_us = dur_sec * 1_000_000.0

        tot_fwd_len = float(sum(self.fwd_lens))
        tot_bwd_len = float(sum(self.bwd_lens))

        fwd_max = float(max(self.fwd_lens)) if self.fwd_lens else 0.0
        bwd_min = float(min(self.bwd_lens)) if self.bwd_lens else 0.0
        bwd_mean = float(np.mean(self.bwd_lens)) if self.bwd_lens else 0.0
        bwd_std = float(np.std(self.bwd_lens, ddof=1)) if len(self.bwd_lens) > 1 else 0.0

        all_arr = np.array(self.all_lens, dtype=np.float64) if self.all_lens else np.array([0.0])
        pkt_min = float(np.min(all_arr))
        pkt_max = float(np.max(all_arr))
        pkt_std = float(np.std(all_arr, ddof=1)) if len(all_arr) > 1 else 0.0
        pkt_var = float(pkt_std ** 2)
        pkt_avg = float(np.mean(all_arr))

        # Inter-arrival times (microseconds)
        if len(self.fwd_ts) > 1:
            fwd_iats = np.diff(np.array(self.fwd_ts)) * 1_000_000.0
            fwd_iat_tot = float((self.fwd_ts[-1] - self.fwd_ts[0]) * 1_000_000.0)
            fwd_iat_std = float(np.std(fwd_iats, ddof=1)) if len(fwd_iats) > 1 else 0.0
            fwd_iat_min = float(np.min(fwd_iats))
        else:
            fwd_iat_tot = fwd_iat_std = fwd_iat_min = 0.0

        if len(self.bwd_ts) > 1:
            bwd_iats = np.diff(np.array(self.bwd_ts)) * 1_000_000.0
            bwd_iat_tot = float((self.bwd_ts[-1] - self.bwd_ts[0]) * 1_000_000.0)
            bwd_iat_max = float(np.max(bwd_iats))
            bwd_iat_min = float(np.min(bwd_iats))
        else:
            bwd_iat_tot = bwd_iat_max = bwd_iat_min = 0.0

        fwd_pkts_s = float(len(self.fwd_lens)) / dur_sec
        bwd_pkts_s = float(len(self.bwd_lens)) / dur_sec
        flow_byts_s = (tot_fwd_len + tot_bwd_len) / dur_sec
        down_up_ratio = float(len(self.bwd_lens) // len(self.fwd_lens)) if self.fwd_lens else 0.0

        # Active burst stats (idle gap threshold = 5s)
        all_ts = sorted(self.fwd_ts + self.bwd_ts)
        active_bursts = []
        if len(all_ts) > 1:
            burst_start = all_ts[0]
            prev = all_ts[0]
            for t in all_ts[1:]:
                if (t - prev) > 5.0:
                    if prev > burst_start:
                        active_bursts.append((prev - burst_start) * 1_000_000.0)
                    burst_start = t
                prev = t
            if len(active_bursts) > 0 and prev > burst_start:
                active_bursts.append((prev - burst_start) * 1_000_000.0)

        act_mean = float(np.mean(active_bursts)) if active_bursts else 0.0
        act_std = float(np.std(active_bursts, ddof=1)) if len(active_bursts) > 1 else 0.0
        act_max = float(np.max(active_bursts)) if active_bursts else 0.0

        bwd_blk_rate = (tot_bwd_len / dur_sec) if len(self.bwd_lens) >= 4 else 0.0

        return {
            "Dst Port": float(self.dst_port),
            "Protocol": float(self.proto),
            "Flow Duration": float(dur_us),
            "TotLen Fwd Pkts": tot_fwd_len,
            "TotLen Bwd Pkts": tot_bwd_len,
            "Fwd Pkt Len Max": fwd_max,
            "Bwd Pkt Len Min": bwd_min,
            "Bwd Pkt Len Mean": bwd_mean,
            "Bwd Pkt Len Std": bwd_std,
            "Flow Byts/s": float(flow_byts_s),
            "Fwd IAT Tot": fwd_iat_tot,
            "Fwd IAT Std": fwd_iat_std,
            "Fwd IAT Min": fwd_iat_min,
            "Bwd IAT Tot": bwd_iat_tot,
            "Bwd IAT Max": bwd_iat_max,
            "Bwd IAT Min": bwd_iat_min,
            "Fwd PSH Flags": 1.0 if self.fwd_psh > 0 else 0.0,
            "Bwd PSH Flags": 0.0,  # Always 0 in CICFlowMeter CICIDS2018
            "Fwd URG Flags": 1.0 if self.fwd_urg > 0 else 0.0,
            "Bwd URG Flags": 0.0,  # Always 0 in CICFlowMeter CICIDS2018
            "Fwd Header Len": float(self.fwd_hdr_bytes),
            "Fwd Pkts/s": float(fwd_pkts_s),
            "Bwd Pkts/s": float(bwd_pkts_s),
            "Pkt Len Min": pkt_min,
            "Pkt Len Max": pkt_max,
            "Pkt Len Std": pkt_std,
            "Pkt Len Var": pkt_var,
            "SYN Flag Cnt": 1.0 if self.syn_cnt > 0 else 0.0,
            "ACK Flag Cnt": 1.0 if self.ack_cnt > 0 else 0.0,
            "URG Flag Cnt": 1.0 if self.urg_cnt > 0 else 0.0,
            "Down/Up Ratio": down_up_ratio,
            "Pkt Size Avg": pkt_avg,
            "Bwd Blk Rate Avg": float(bwd_blk_rate),
            "Subflow Fwd Pkts": float(len(self.fwd_lens)),
            "Init Fwd Win Byts": float(self.init_fwd_win if self.init_fwd_win is not None else -1.0),
            "Fwd Seg Size Min": float(self.fwd_seg_min if self.fwd_seg_min is not None else 0.0),
            "Active Mean": act_mean,
            "Active Std": act_std,
            "Active Max": act_max,
        }


class LivePacketSniffer:
    """
    Captures live packets on the edge container interface and flushes completed
    or windowed flows to the PyTorch + XAI IDS callback.
    """

    def __init__(
        self,
        on_flow_ready: Callable[[Dict[str, float], str, str, int, int], None],
        ignore_ports: Optional[set] = None,
        ids_port: int = 8000,
        target_port_only: Optional[int] = None,
        flush_interval: float = 1.5,
        idle_timeout: float = 2.5,
        max_flow_packets: int = 150,
    ):
        self.on_flow_ready = on_flow_ready
        self.ignore_ports = ignore_ports or {5000, 53, 5353}
        self.ids_port = ids_port
        self.target_port_only = target_port_only
        self.flush_interval = flush_interval
        self.idle_timeout = idle_timeout
        self.max_flow_packets = max_flow_packets

        self._lock = threading.Lock()
        self._flows: Dict[tuple, FlowAccumulator] = {}
        self._skipped_flows: Dict[tuple, float] = {}
        self._closed_flows: Dict[tuple, float] = {}
        self._sniffer = None
        self._running = False
        self._flusher_thread: Optional[threading.Thread] = None

        # Sniffer health metrics
        self.enabled: bool = False
        self.status_message: str = "not_started"
        self.packets_captured: int = 0
        self.flows_analyzed: int = 0
        self.interface_name: str = "auto"

    def _process_packet(self, pkt):
        if IP not in pkt:
            return
        ip_layer = pkt[IP]
        src_ip = ip_layer.src
        dst_ip = ip_layer.dst
        proto = int(ip_layer.proto)
        ts = float(getattr(pkt, "time", time.time()))

        if src_ip == "127.0.0.1" and dst_ip == "127.0.0.1":
            return

        src_port = 0
        dst_port = 0
        hdr_len = 0
        payload_len = 0
        tcp_flags = 0
        tcp_win = None
        raw_bytes = b""

        ip_tot_len = int(getattr(ip_layer, "len", len(ip_layer)) or len(ip_layer))
        ip_hdr_len = int(getattr(ip_layer, "ihl", 5) or 5) * 4

        if TCP in pkt:
            tcp_layer = pkt[TCP]
            src_port = int(tcp_layer.sport)
            dst_port = int(tcp_layer.dport)
            hdr_len = int(getattr(tcp_layer, "dataofs", 5) or 5) * 4
            payload_len = max(0, ip_tot_len - ip_hdr_len - hdr_len)
            tcp_flags = int(tcp_layer.flags)
            tcp_win = int(tcp_layer.window)
            if Raw in pkt:
                raw_bytes = bytes(pkt[Raw].load)[:160]
        elif UDP in pkt:
            udp_layer = pkt[UDP]
            src_port = int(udp_layer.sport)
            dst_port = int(udp_layer.dport)
            hdr_len = 8
            payload_len = max(0, int(getattr(udp_layer, "len", 8) or 8) - 8)
        elif ICMP in pkt:
            hdr_len = 8
            payload_len = max(0, ip_tot_len - ip_hdr_len - 8)
        else:
            return

        if src_port in self.ignore_ports or dst_port in self.ignore_ports:
            return

        if self.target_port_only is not None:
            if src_port != self.target_port_only and dst_port != self.target_port_only:
                return

        self.packets_captured += 1

        # Bidirectional canonical 5-tuple key
        ep_a = (src_ip, src_port)
        ep_b = (dst_ip, dst_port)
        flow_key = (min(ep_a, ep_b), max(ep_a, ep_b), proto)

        flush_now: Optional[FlowAccumulator] = None
        with self._lock:
            skip_until = self._skipped_flows.get(flow_key)
            if skip_until is not None and ts < skip_until:
                # Renew expiry while persistent dashboard keep-alive socket stays active
                self._skipped_flows[flow_key] = ts + 60.0
                return

            acc = self._flows.get(flow_key)
            if acc is None:
                # Ignore trailing TCP FIN/ACK teardown packets on a just-closed flow unless a fresh SYN starts
                closed_until = self._closed_flows.get(flow_key)
                if closed_until is not None:
                    if ts < closed_until and proto == 6 and not (tcp_flags & 0x02):
                        return
                    self._closed_flows.pop(flow_key, None)

                # Ignore orphaned outbound response packets or isolated FIN/RST/ACK teardowns
                if proto == 6 and (src_port == self.ids_port or (tcp_flags & 0x05)):
                    return
                acc = FlowAccumulator(flow_key, src_ip, dst_ip, src_port, dst_port, proto, ts)
                self._flows[flow_key] = acc
            acc.add_packet(
                ts=ts,
                pkt_src_ip=src_ip,
                pkt_src_port=src_port,
                payload_len=min(payload_len, 1460),
                hdr_len=hdr_len,
                tcp_flags=tcp_flags,
                tcp_win=tcp_win,
                raw_payload=raw_bytes,
            )
            if acc.skip_flow:
                self._flows.pop(flow_key, None)
                self._skipped_flows[flow_key] = ts + 60.0
                return

            if acc.terminated and acc.packet_count >= 2:
                flush_now = self._flows.pop(flow_key, None)
                self._closed_flows[flow_key] = ts + 3.0
            elif acc.packet_count >= self.max_flow_packets:
                flush_now = self._flows.pop(flow_key, None)

        if flush_now is not None:
            self._emit_flow(flush_now)

    def _emit_flow(self, acc: FlowAccumulator):
        if acc.skip_flow or acc.packet_count == 0:
            return
        # Ignore isolated 1-packet FIN/RST teardown noise (not an active flow or SYN probe)
        if acc.packet_count == 1 and acc.terminated:
            return
        try:
            feats = acc.to_feature_dict()
            self.flows_analyzed += 1
            self.on_flow_ready(feats, acc.src_ip, acc.dst_ip, acc.dst_port, acc.proto)
        except Exception as e:
            logger.debug(f"Flow analysis error: {e}")

    def _flush_loop(self):
        while self._running:
            time.sleep(0.5)
            now = time.time()
            to_flush: List[FlowAccumulator] = []
            with self._lock:
                for sk in [k for k, exp in self._skipped_flows.items() if now >= exp]:
                    self._skipped_flows.pop(sk, None)
                for ck in [k for k, exp in self._closed_flows.items() if now >= exp]:
                    self._closed_flows.pop(ck, None)
                for key in list(self._flows.keys()):
                    acc = self._flows[key]
                    age = now - acc.start_ts
                    idle = now - acc.last_ts
                    if idle >= self.idle_timeout or (age >= self.flush_interval and acc.packet_count >= 2):
                        to_flush.append(self._flows.pop(key))
            for acc in to_flush:
                self._emit_flow(acc)

    def _select_sniff_interface(
        self, iface: Optional[str] = None, client_ip: Optional[str] = None
    ) -> tuple[Any, str]:
        """Select the capture interface(s) cleanly across Linux/Docker and Windows."""
        if iface:
            return iface, str(iface)

        # On Windows, passing all \Device\NPF_{...} virtual/disconnected adapters fails;
        # bind specifically to the active interface matching client_ip (or Scapy's default iface).
        if os.name == "nt":
            ifaces_obj = getattr(conf, "ifaces", None)
            iface_list = list(ifaces_obj.values()) if hasattr(ifaces_obj, "values") else []

            if client_ip and not client_ip.startswith("127."):
                for dev in iface_list:
                    dev_ip = getattr(dev, "ip", None)
                    ips_map = getattr(dev, "ips", None)
                    ipv4s = ips_map.get(4, []) if isinstance(ips_map, dict) else []
                    if dev_ip == client_ip or client_ip in ipv4s:
                        label = getattr(dev, "name", None) or getattr(dev, "description", None) or str(dev)
                        return dev, f"{label} ({client_ip})"

            default_dev = getattr(conf, "iface", None)
            label = getattr(default_dev, "name", None) or str(default_dev)
            return default_dev, label

        if get_if_list is not None:
            ifaces = [i for i in get_if_list() if i != "lo"]
            if ifaces:
                return ifaces, ",".join(ifaces)

        return None, str(getattr(conf, "iface", "auto"))

    def start(self, iface: Optional[str] = None, client_ip: Optional[str] = None) -> bool:
        if not _SCAPY_AVAILABLE:
            self.enabled = False
            self.status_message = f"scapy_unavailable: {_SCAPY_IMPORT_ERR}"
            logger.warning(f"LivePacketSniffer disabled ({self.status_message})")
            return False

        try:
            sniff_iface, chosen_iface = self._select_sniff_interface(iface=iface, client_ip=client_ip)
            self.interface_name = chosen_iface
            self._running = True
            # Avoid kernel BPF `filter=` so Scapy uses pure AF_PACKET without needing libpcap.so;
            # port 5000 / DNS noise is filtered cleanly in Python via self.ignore_ports.
            self._sniffer = AsyncSniffer(
                iface=sniff_iface,
                lfilter=lambda p: IP in p,
                prn=self._process_packet,
                store=False,
            )
            self._sniffer.start()
            time.sleep(0.25)
            sniffer_alive = bool(
                getattr(self._sniffer, "running", False)
                and (
                    getattr(self._sniffer, "thread", None) is None
                    or self._sniffer.thread.is_alive()
                )
            )
            if not sniffer_alive:
                inner_err = getattr(self._sniffer, "exception", None)
                detail = f": {inner_err}" if inner_err else ""
                hint = (
                    " (Windows requires Npcap installed in WinPcap API-compatible mode and Administrator privileges, or SNIFF_IFACE override)"
                    if os.name == "nt"
                    else ""
                )
                raise RuntimeError(f"AsyncSniffer thread exited immediately after startup{detail}{hint}")

            self._flusher_thread = threading.Thread(target=self._flush_loop, daemon=True)
            self._flusher_thread.start()
            self.enabled = True
            self.status_message = f"active_sniffing ({chosen_iface})"
            logger.info(f"📡 LivePacketSniffer active on interface '{chosen_iface}' (ignore_ports={sorted(self.ignore_ports)})")
            return True
        except Exception as e:
            self._running = False
            self.enabled = False
            self.status_message = f"sniffer_error: {type(e).__name__}: {e}"
            logger.warning(f"LivePacketSniffer failed to start ({self.status_message}). HTTP/API inspection still active.")
            return False

    def stop(self):
        self._running = False
        if self._sniffer is not None:
            try:
                self._sniffer.stop()
            except Exception:
                pass
        self.enabled = False
        self.status_message = "stopped"

    def get_status(self) -> Dict[str, Any]:
        return {
            "enabled": self.enabled,
            "status": self.status_message,
            "interface": self.interface_name,
            "packets_captured": self.packets_captured,
            "flows_analyzed": self.flows_analyzed,
            "active_flows": len(self._flows),
        }
