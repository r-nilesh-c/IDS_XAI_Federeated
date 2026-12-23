"""
FedXAI-IDS  —  Standalone Federated Client Application
========================================================
Main execution script for edge client devices.

Workflow:
  1. Connects to the central FL Server and registers device identity.
  2. Downloads the globally agreed BCOA feature list and class configuration.
  3. Extracts & orders local dataset features to strictly match BCOA list.
  4. Enters the FL training loop:
       • Downloads current global model weights
       • Trains locally with LogitAdjustedLoss &  evaluates performance
       • Submits weights & metrics back to server
       • Polls/waits for server aggregation and next round signal
"""
 
import argparse
import logging
import os
import socket
import sys
import time
from urllib.parse import urlparse

from fl_client.communicator import ServerCommunicator
from fl_client.config import (
    CLIENT_NAME,
    LOCAL_CSV_PATH,
    LOCAL_EPOCHS,
    MAX_SAMPLES,
    POLL_INTERVAL,
    SERVER_URL,
)
from fl_client.ids_service import ids_state, start_ids_service
from fl_client.trainer import LocalDatasetManager, LocalTrainer, set_model_parameters

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [%(name)s]: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("fl_client.main")


def _resolve_local_ip(server_url: str = None) -> str:
    """Resolve outbound local IP used to reach the FL server (avoids 127.0.1.1 on Linux)."""
    if server_url:
        try:
            parsed = urlparse(server_url)
            target_host = parsed.hostname
            target_port = parsed.port or (443 if parsed.scheme == "https" else 80)
            if target_host and target_host not in ("localhost", "127.0.0.1"):
                with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                    s.connect((target_host, target_port))
                    return s.getsockname()[0]
        except Exception:
            pass
    try:
        return socket.gethostbyname(socket.gethostname())
    except Exception:
        return "127.0.0.1"


def run_client(
    server_url: str = SERVER_URL,
    client_name: str = CLIENT_NAME,
    csv_path: str = LOCAL_CSV_PATH,
    local_epochs: int = LOCAL_EPOCHS,
    max_samples: int = MAX_SAMPLES,
    ids_port: int = None,
):
    client_ip = os.environ.get("CLIENT_IP") or _resolve_local_ip(server_url)
    resolved_ids_port = int(ids_port) if ids_port is not None else int(os.environ.get("IDS_PORT", "8000"))
    host_port = int(os.environ.get("HOST_PORT", str(resolved_ids_port)))
    ids_port = resolved_ids_port

    print("=" * 65)
    print("      FedXAI-IDS: Distributed Federated Edge Client Node       ")
    print(f"      Device Name : {client_name}")
    print(f"      Server URL  : {server_url}")
    print(f"      Network IP  : {client_ip} (Host Port: {host_port})")
    print(f"      Dataset CSV : {csv_path}")
    if max_samples:
        print(f"      Max Samples : {max_samples:,}")
    print("=" * 65)

    # Launch background IDS traffic listener microservice
    start_ids_service(
        host="0.0.0.0",
        port=ids_port,
        device_name=client_name,
        server_url=server_url,
        client_ip=client_ip,
        host_port=host_port,
    )

    communicator = ServerCommunicator(
        server_url=server_url,
        client_name=client_name,
        client_ip=client_ip,
        client_port=host_port,
    )

    try:
        # 1. Register with Server
        logger.info("[STEP 1] Registering device with FL Server...")
        reg_info = communicator.register()
        client_id = reg_info.get("client_id")
        ids_state.client_id = client_id
        logger.info(f"Successfully registered. Assigned Client ID: {client_id}")

        # 2. Fetch Global FL Configuration & BCOA Feature List
        logger.info("[STEP 2] Downloading global configuration & BCOA feature list...")
        server_cfg = communicator.fetch_config()

        bcoa_features = server_cfg["feature_names"]
        num_classes = server_cfg["num_classes"]
        label_col = server_cfg.get("label_col", "label_encoded")
        model_arch = server_cfg.get("model_architecture", "IDS_1DCNN")
        total_rounds = server_cfg.get("num_rounds", 10)

        logger.info(
            f"Global Configuration Received:\n"
            f"  • Architecture    : {model_arch}\n"
            f"  • BCOA Features   : {len(bcoa_features)} features agreed upon\n"
            f"  • Target Classes  : {num_classes}\n"
            f"  • Total FL Rounds : {total_rounds}"
        )

        # 3. Load Local Data & Compute Privacy-Preserving Federated StandardScaler
        logger.info("[STEP 3] Aligning local dataset with global BCOA feature set...")
        preloaded = LocalDatasetManager.load_sanitized_features_and_labels(
            csv_path=csv_path,
            bcoa_feature_names=bcoa_features,
            label_col=label_col,
            max_samples=max_samples,
        )
        _, X_raw, _ = preloaded

        scaler_mean = server_cfg.get("scaler_mean")
        scaler_scale = server_cfg.get("scaler_scale")
        if scaler_mean is None or scaler_scale is None or not server_cfg.get("scaler_ready", False):
            sc_count, sc_sum, sc_sum_sq = LocalDatasetManager.compute_local_scaler_stats(X_raw)
            logger.info(
                f"Submitting local scaler sufficient stats (n={sc_count:,}) to FL Server..."
            )
            sc_resp = communicator.submit_scaler_stats(sc_count, sc_sum, sc_sum_sq)
            scaler_mean = sc_resp.get("scaler_mean")
            scaler_scale = sc_resp.get("scaler_scale")

            if not sc_resp.get("scaler_ready", False):
                logger.info(
                    f"Waiting for peer clients to submit local scaler stats "
                    f"({sc_resp.get('clients_submitted', 0)}/{sc_resp.get('required_clients', '?')})..."
                )
            while scaler_mean is None or scaler_scale is None:
                communicator.send_heartbeat(status="scaler_sync")
                time.sleep(2)
                cfg_poll = communicator.fetch_config()
                if cfg_poll.get("scaler_ready") and cfg_poll.get("scaler_mean") and cfg_poll.get("scaler_scale"):
                    scaler_mean = cfg_poll["scaler_mean"]
                    scaler_scale = cfg_poll["scaler_scale"]
                    logger.info(f"Global federated StandardScaler received ({cfg_poll.get('scaler_source')}).")
                    break

        dataloaders, class_priors, num_train_samples = LocalDatasetManager.prepare_client_dataloaders(
            csv_path=csv_path,
            bcoa_feature_names=bcoa_features,
            label_col=label_col,
            num_classes=num_classes,
            max_samples=max_samples,
            scaler_mean=scaler_mean,
            scaler_scale=scaler_scale,
            preloaded_data=preloaded,
        )

        # 4. Initialize Local Model Trainer & Hook Live IDS Engine
        logger.info(f"[STEP 4] Initializing local trainer ({model_arch})...")
        trainer = LocalTrainer(
            input_dim=len(bcoa_features),
            num_classes=num_classes,
            class_priors=class_priors,
            model_arch=model_arch,
        )
        # Register initial model and scaler with live background traffic inspector
        try:
            init_weights, _ = communicator.fetch_global_model()
            set_model_parameters(trainer.model, init_weights, trainer.device)
        except Exception:
            pass

        ids_state.set_profile(
            model_arch=model_arch,
            total_rounds=total_rounds,
            class_distribution=getattr(LocalDatasetManager, "last_class_distribution", {}),
            dataset_summary=getattr(LocalDatasetManager, "last_dataset_summary", {}),
            background_data=getattr(LocalDatasetManager, "last_background", None),
        )
        ids_state.update_model(
            model=trainer.model,
            scaler=getattr(LocalDatasetManager, "last_scaler", None),
            feature_names=bcoa_features,
            device=trainer.device,
            background_data=getattr(LocalDatasetManager, "last_background", None),
        )

        # 5. Distributed FL Training Loop
        logger.info("[STEP 5] Entering Distributed Federated Learning Loop...")
        last_participated_round = -1
        final_model_synced = False

        while True:
            # Poll server state
            status_data = communicator.poll_round_status()
            if status_data.get("registered") is False:
                logger.warning("Server does not recognize client_id; re-registering...")
                reg_info = communicator.register()
                client_id = reg_info.get("client_id")
                ids_state.client_id = client_id

            current_round = status_data.get("current_round", 0)
            fl_status = status_data.get("status", "waiting")
            ids_state.fl_status = fl_status
            ids_state.current_round = current_round

            if fl_status == "completed":
                if not final_model_synced:
                    try:
                        final_weights, _ = communicator.fetch_global_model()
                        set_model_parameters(trainer.model, final_weights, trainer.device)
                        ids_state.update_model(
                            model=trainer.model,
                            scaler=getattr(LocalDatasetManager, "last_scaler", None),
                            feature_names=bcoa_features,
                            device=trainer.device,
                        )
                    except Exception as sync_err:
                        logger.warning(f"Could not sync final global weights: {sync_err}")
                    final_model_synced = True
                    logger.info(
                        f"\n{'='*65}\n"
                        f"[FL COMPLETE] Federated Training completed after {current_round} rounds!\n"
                        f"Device '{client_name}' entering ACTIVE REAL-TIME IDS MONITORING MODE...\n"
                        f"Container IP: {client_ip}:{ids_port} | Dashboard: http://localhost:{host_port}/dashboard\n"
                        f"{'='*65}\n"
                    )

                communicator.send_heartbeat(
                    status="ids_monitoring",
                    extra={
                        "round": current_round,
                        "mode": "active_ids",
                        "port": host_port,
                        "ids_inspected": ids_state.total_inspected,
                        "ids_attacks": ids_state.total_attacks,
                    },
                )
                time.sleep(POLL_INTERVAL)
                continue

            # Handle server reset back to Round 1
            if current_round == 1 and last_participated_round > 1:
                logger.info("[RESET DETECTED] Server reset to Round 1. Resuming FL training...")
                last_participated_round = -1
                final_model_synced = False
                ids_state.round_history.clear()

            # If server is ready for training on a new round we haven't done yet
            if fl_status in ("training", "in_progress", "active") and current_round > last_participated_round:
                logger.info(f"\n{'='*25} FL ROUND {current_round}/{total_rounds} {'='*25}")

                # Download latest aggregated global model weights
                logger.info("Downloading latest global model parameters...")
                global_weights, meta = communicator.fetch_global_model()

                # Report status
                communicator.send_heartbeat(
                    status="training",
                    extra={"round": current_round, "samples": num_train_samples},
                )

                # Local training
                logger.info(f"Training locally for {local_epochs} epochs...")
                t_start = time.time()
                updated_weights, n_samples, train_metrics = trainer.train_round(
                    train_loader=dataloaders["train"],
                    global_weights=global_weights,
                    epochs=local_epochs,
                )
                t_train = time.time() - t_start

                # Update live IDS engine with fresh weights from this round
                ids_state.update_model(
                    model=trainer.model,
                    scaler=getattr(LocalDatasetManager, "last_scaler", None),
                    feature_names=bcoa_features,
                    device=trainer.device,
                )

                # Local evaluation on test partition
                logger.info("Evaluating updated local model on test partition...")
                eval_metrics = trainer.evaluate(dataloaders["test"])
                ids_state.record_round(current_round, train_metrics, eval_metrics)
                logger.info(
                    f"Round {current_round} Local Results ({t_train:.1f}s):\n"
                    f"  • Train Loss : {train_metrics['train_loss']:.4f} | Train Acc : {train_metrics['train_acc']:.2%}\n"
                    f"  • Test Loss  : {eval_metrics['loss']:.4f} | Test Acc  : {eval_metrics['accuracy']:.2%}\n"
                    f"  • Test F1    : {eval_metrics['f1']:.4f} | Recall    : {eval_metrics['recall']:.2%}"
                )

                # Combine metrics for server submission
                combined_metrics = {
                    "train_loss": train_metrics["train_loss"],
                    "train_acc": train_metrics["train_acc"],
                    "test_loss": eval_metrics["loss"],
                    "accuracy": eval_metrics["accuracy"],
                    "precision": eval_metrics["precision"],
                    "recall": eval_metrics["recall"],
                    "f1": eval_metrics["f1"],
                    "train_time_sec": round(t_train, 2),
                }

                # Submit weights and metrics back to server
                logger.info("Uploading local model updates to FL server...")
                ack = communicator.submit_update(
                    weights=updated_weights,
                    num_samples=n_samples,
                    metrics=combined_metrics,
                    round_number=current_round,
                )
                logger.info(f"Server acknowledged update: {ack.get('status', 'OK')}")

                last_participated_round = current_round
                communicator.send_heartbeat(status="waiting_aggregation", extra={"round": current_round})

            else:
                # Wait for next round or server aggregation
                waiting_status = "waiting_aggregation" if (current_round == last_participated_round) else "idle"
                communicator.send_heartbeat(status=waiting_status, extra={"round": current_round})
                time.sleep(POLL_INTERVAL)

    except KeyboardInterrupt:
        logger.info("\nReceived keyboard interrupt. Gracefully disconnecting...")
        try:
            communicator.send_heartbeat(status="disconnected")
        except Exception:
            pass
    except Exception as e:
        logger.error(f"Fatal error during client operation: {e}", exc_info=True)
        try:
            communicator.send_heartbeat(status="error", extra={"error": str(e)})
        except Exception:
            pass
        sys.exit(1)
    finally:
        communicator.close()
        logger.info("Client session closed.")


def main():
    parser = argparse.ArgumentParser(description="FedXAI-IDS Distributed Edge Client")
    parser.add_argument("--server-url", type=str, default=SERVER_URL, help="FL Aggregation Server URL")
    parser.add_argument("--client-name", type=str, default=CLIENT_NAME, help="Human-readable device name")
    parser.add_argument("--csv-path", type=str, default=LOCAL_CSV_PATH, help="Path to local client CSV dataset")
    parser.add_argument("--epochs", type=int, default=LOCAL_EPOCHS, help="Local epochs per round")
    parser.add_argument("--max-samples", type=int, default=MAX_SAMPLES, help="Max rows to read from CSV (None = all)")
    parser.add_argument("--ids-port", type=int, default=None, help="Local port for this client's IDS & XAI dashboard (default: IDS_PORT env or 8000)")

    args = parser.parse_args()
    run_client(
        server_url=args.server_url,
        client_name=args.client_name,
        csv_path=args.csv_path,
        local_epochs=args.epochs,
        max_samples=args.max_samples,
        ids_port=args.ids_port,
    )


if __name__ == "__main__":
    main()
