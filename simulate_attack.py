"""
FedXAI-IDS  —  Live Network Traffic & Cyberattack Simulator
===========================================================
Simulates realistic benign and malicious CICIDS2018 network flows against
running Docker edge clients so you can watch the federated ML IDS model
detect, classify, and block intrusions in real time.

Usage examples:
    python simulate_attack.py --target edge-1 --attack "DDOS attack-HOIC" --count 10
    python simulate_attack.py --target edge-2 --attack mixed --count 15
    python simulate_attack.py --port 8001 --attack "SSH-Bruteforce" --count 5
    python simulate_attack.py --interactive
"""

import argparse
import json
import os
import random
import sys
import time
from typing import Dict, List

import requests

PROFILES_PATH = "data/attack_profiles.json"

CLIENT_TARGETS = {
    "edge-1": "http://localhost:8001",
    "edge-docker-1": "http://localhost:8001",
    "edge-2": "http://localhost:8002",
    "edge-docker-2": "http://localhost:8002",
    "edge-3": "http://localhost:8003",
    "edge-docker-3": "http://localhost:8003",
}

FAKE_ATTACKER_IPS = [
    "185.220.101.42",
    "45.155.205.91",
    "103.87.172.14",
    "91.132.147.203",
    "194.26.135.88",
]

FAKE_BENIGN_IPS = [
    "10.0.1.15",
    "10.0.1.24",
    "192.168.10.52",
]


def load_profiles(path: str = PROFILES_PATH) -> Dict[str, List[dict]]:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Attack profiles not found at '{path}'. Ensure data/attack_profiles.json exists."
        )
    with open(path, "r") as f:
        return json.load(f)


def resolve_target_url(target: str, port: int = None, url: str = None) -> str:
    if url:
        return url.rstrip("/")
    if port:
        return f"http://localhost:{port}"
    return CLIENT_TARGETS.get(target.lower(), "http://localhost:8001")


def send_flow_sample(
    target_url: str,
    attack_label: str,
    features: dict,
    source_ip: str = None,
) -> dict:
    is_benign = attack_label.lower() == "benign"
    src_ip = source_ip or random.choice(FAKE_BENIGN_IPS if is_benign else FAKE_ATTACKER_IPS)
    payload = {
        "features": features,
        "source_ip": src_ip,
        "protocol": "TCP",
        "simulated_attack": attack_label,
    }
    resp = requests.post(f"{target_url}/api/ids/inspect", json=payload, timeout=5)
    resp.raise_for_status()
    return resp.json()


def run_simulation(
    target_url: str,
    attack_type: str,
    count: int = 10,
    delay: float = 0.4,
):
    profiles = load_profiles()
    available_attacks = [k for k in profiles.keys() if k.lower() != "benign"]

    print("=" * 72)
    print("       FedXAI-IDS  —  Real-Time Cyberattack Traffic Simulator       ")
    print("=" * 72)
    print(f"  Target Client Endpoint : {target_url}")
    print(f"  Traffic Scenario       : {attack_type}")
    print(f"  Flows to Transmit      : {count}")
    print("=" * 72)

    # Check if client IDS is reachable
    try:
        health = requests.get(f"{target_url}/api/ids/health", timeout=4).json()
        print(
            f"[CONNECTED] Device '{health.get('device_name')}' online "
            f"(Model Loaded: {health.get('model_loaded')}, "
            f"Features: {health.get('features_tracked')})\n"
        )
    except Exception as e:
        print(f"[ERROR] Cannot reach Docker client IDS at {target_url}: {e}")
        print("Make sure Docker containers are running (`docker compose up`) with ports 8001-8003 exposed.")
        sys.exit(1)

    detected_attacks = 0
    matched_exact = 0

    for i in range(1, count + 1):
        if attack_type.lower() == "mixed":
            # 35% Benign, 65% varied attacks
            if random.random() < 0.35:
                chosen_label = "Benign"
            else:
                chosen_label = random.choice(available_attacks)
        elif attack_type.lower() == "random":
            chosen_label = random.choice(available_attacks)
        else:
            # Fuzzy case-insensitive match
            matches = [k for k in profiles.keys() if attack_type.lower() in k.lower()]
            if not matches:
                print(f"[ERROR] Unknown attack '{attack_type}'. Available: {list(profiles.keys())}")
                sys.exit(1)
            chosen_label = matches[0]

        sample_features = random.choice(profiles[chosen_label])
        result = send_flow_sample(target_url, chosen_label, sample_features)

        verdict = result["verdict"]
        pred = result["threat_type"]
        conf = result["confidence"]
        if verdict == "ATTACK":
            detected_attacks += 1
        if pred.lower() == chosen_label.lower():
            matched_exact += 1

        icon = "🚨 ATTACK DETECTED" if verdict == "ATTACK" else "✅ BENIGN"
        print(
            f"[{i:02d}/{count:02d}] Sent: {chosen_label:<24} -> "
            f"{icon} | ML Verdict: {pred:<24} (Conf: {conf:.2%})"
        )
        time.sleep(delay)

    print("\n" + "-" * 72)
    print(f"Simulation Complete: {count} flows sent | {detected_attacks} flagged as attacks | Exact label match: {matched_exact}/{count}")
    print("-" * 72)


def interactive_menu():
    profiles = load_profiles()
    classes = list(profiles.keys())

    print("\n" + "=" * 65)
    print("   FedXAI-IDS Interactive Attack Simulation Console")
    print("=" * 65)
    print("Select Target Docker Client:")
    print("  1. edge-docker-1 (http://localhost:8001 | IP 172.28.0.11)")
    print("  2. edge-docker-2 (http://localhost:8002 | IP 172.28.0.12)")
    print("  3. edge-docker-3 (http://localhost:8003 | IP 172.28.0.13)")
    choice = input("\nEnter client choice [1-3, default=1]: ").strip() or "1"
    port_map = {"1": 8001, "2": 8002, "3": 8003}
    target_url = f"http://localhost:{port_map.get(choice, 8001)}"

    print("\nSelect Traffic / Attack Scenario:")
    print("  0. Mixed Traffic Burst (Benign + Random Cyberattacks)")
    for idx, cls_name in enumerate(classes, 1):
        print(f"  {idx}. {cls_name}")

    atk_choice = input("\nEnter scenario number [default=0]: ").strip() or "0"
    if atk_choice == "0":
        attack_type = "mixed"
    else:
        try:
            attack_type = classes[int(atk_choice) - 1]
        except Exception:
            attack_type = "mixed"

    count_str = input("Number of flows to send [default=10]: ").strip() or "10"
    count = int(count_str) if count_str.isdigit() else 10

    run_simulation(target_url=target_url, attack_type=attack_type, count=count, delay=0.35)


def main():
    parser = argparse.ArgumentParser(description="FedXAI-IDS Network Attack Simulator")
    parser.add_argument("--target", type=str, default="edge-1", help="Target client name (edge-1, edge-2, edge-3)")
    parser.add_argument("--port", type=int, default=None, help="Target host port (8001, 8002, 8003)")
    parser.add_argument("--url", type=str, default=None, help="Explicit target URL (e.g. http://localhost:8001)")
    parser.add_argument("--attack", type=str, default="mixed", help="Attack type name, 'Benign', 'mixed', or 'random'")
    parser.add_argument("--count", type=int, default=10, help="Number of flows to transmit")
    parser.add_argument("--delay", type=float, default=0.35, help="Delay between flows in seconds")
    parser.add_argument("--interactive", action="store_true", help="Launch interactive attack console")

    args = parser.parse_args()
    if args.interactive:
        interactive_menu()
    else:
        target_url = resolve_target_url(args.target, args.port, args.url)
        run_simulation(
            target_url=target_url,
            attack_type=args.attack,
            count=args.count,
            delay=args.delay,
        )


if __name__ == "__main__":
    main()
