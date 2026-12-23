"""
FedXAI-IDS  —  Edge Client Local Trainer Module
=================================================
Handles data loading, feature alignment with server BCOA features,
local PyTorch training with LogitAdjustedLoss, and evaluation.
"""

import collections
import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from src.model import IDS_1DCNN, IDS_IoT_CNN, IDS_ResNet1D, LogitAdjustedLoss
from fl_client.config import (
    BATCH_SIZE,
    LEARNING_RATE,
    LOCAL_EPOCHS,
    LOGIT_ADJ_TAU,
    USE_GPU,
    WEIGHT_DECAY,
)

logger = logging.getLogger("fl_client.trainer")


def get_device(use_gpu: bool = USE_GPU) -> torch.device:
    """Detects and returns optimal torch device."""
    if use_gpu and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def set_model_parameters(model: nn.Module, parameters: List[np.ndarray], device: torch.device):
    """
    Loads parameter arrays (received from server) into model state_dict.
    """
    params_dict = zip(model.state_dict().keys(), parameters)
    state_dict = collections.OrderedDict({k: torch.tensor(v).to(device) for k, v in params_dict})
    model.load_state_dict(state_dict, strict=True)


def get_model_parameters(model: nn.Module) -> List[np.ndarray]:
    """
    Extracts PyTorch model state_dict values as a list of NumPy arrays.
    """
    return [val.detach().cpu().numpy() for _, val in model.state_dict().items()]


class LocalDatasetManager:
    """
    Loads local edge client CSV data and strictly filters/orders feature columns
    according to the globally agreed BCOA feature list sent by the server.
    """

    @staticmethod
    def load_sanitized_features_and_labels(
        csv_path: str,
        bcoa_feature_names: List[str],
        label_col: str,
        max_samples: Optional[int] = None,
    ) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
        """Reads CSV once, validates BCOA schema, and returns (df, sanitized_X_float64, y_int64)."""
        logger.info(f"Loading local dataset from {csv_path} (max_samples={max_samples})...")
        read_kwargs = {"low_memory": False}
        if max_samples:
            read_kwargs["nrows"] = max_samples
        df = pd.read_csv(csv_path, **read_kwargs)

        missing = [f for f in bcoa_feature_names if f not in df.columns]
        if missing:
            raise ValueError(
                f"Client dataset is missing {len(missing)} BCOA features specified by server: {missing[:5]}..."
            )
        if label_col not in df.columns:
            raise ValueError(f"Label column '{label_col}' not found in client CSV.")

        feat_df = df[bcoa_feature_names].copy()
        for col in bcoa_feature_names:
            feat_df[col] = pd.to_numeric(feat_df[col], errors="coerce")
        feat_df = feat_df.replace([np.inf, -np.inf], np.nan).fillna(0.0)
        X_raw = np.nan_to_num(feat_df.values.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        y = pd.to_numeric(df[label_col], errors="coerce").fillna(0).values.astype(np.int64)
        return df, X_raw, y

    @staticmethod
    def compute_local_scaler_stats(
        X_raw: np.ndarray,
        test_size: float = 0.2,
        seed: int = 42,
    ) -> Tuple[int, List[float], List[float]]:
        """Computes local (count, sum, sum_sq) over local training rows only (zero test leakage, zero raw data shared)."""
        indices = np.arange(len(X_raw))
        train_idx, _ = train_test_split(indices, test_size=test_size, random_state=seed)
        X_tr = np.asarray(X_raw[train_idx], dtype=np.float64)
        sample_count = int(X_tr.shape[0])
        feat_sum = np.sum(X_tr, axis=0).tolist()
        feat_sum_sq = np.sum(np.square(X_tr), axis=0).tolist()
        return sample_count, feat_sum, feat_sum_sq

    @staticmethod
    def prepare_client_dataloaders(
        csv_path: str,
        bcoa_feature_names: List[str],
        label_col: str,
        num_classes: int,
        batch_size: int = BATCH_SIZE,
        test_size: float = 0.2,
        max_samples: Optional[int] = None,
        seed: int = 42,
        scaler_mean: Optional[List[float]] = None,
        scaler_scale: Optional[List[float]] = None,
        preloaded_data: Optional[Tuple[pd.DataFrame, np.ndarray, np.ndarray]] = None,
    ) -> Tuple[Dict[str, DataLoader], np.ndarray, int]:
        """
        Loads CSV, extracts only BCOA features in exact specified order,
        performs scaling and splits into train/val/test loaders.
        """
        if preloaded_data is not None:
            df, X_raw, y = preloaded_data
        else:
            df, X_raw, y = LocalDatasetManager.load_sanitized_features_and_labels(
                csv_path=csv_path,
                bcoa_feature_names=bcoa_feature_names,
                label_col=label_col,
                max_samples=max_samples,
            )

        # Feature scaling (prefer shared global scaler stats aggregated federatedly by FL server)
        scaler = StandardScaler()
        if scaler_mean is not None and scaler_scale is not None and len(scaler_mean) == len(bcoa_feature_names):
            scaler.mean_ = np.array(scaler_mean, dtype=np.float64)
            scaler.scale_ = np.array(scaler_scale, dtype=np.float64)
            scaler.var_ = scaler.scale_ ** 2
            scaler.n_features_in_ = len(bcoa_feature_names)
            X = scaler.transform(X_raw).astype(np.float32)
            logger.info("Applied shared global StandardScaler stats from FL server.")
        else:
            X = scaler.fit_transform(X_raw).astype(np.float32)
        LocalDatasetManager.last_scaler = scaler

        # Train/val/test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=seed
        )
        X_val, X_test, y_val, y_test = train_test_split(
            X_test, y_test, test_size=0.5, random_state=seed
        )

        # Compute smoothed client class priors (floor >= 5 prevents -22 log-prior bias on 0-count classes)
        class_counts = np.bincount(y_train, minlength=num_classes)
        smoothed_counts = np.maximum(class_counts.astype(np.float64), 5.0)
        class_priors = smoothed_counts / np.sum(smoothed_counts)

        # Save small local baseline & distribution metadata for client-side XAI & dashboard
        rng = np.random.default_rng(seed)
        bg_count = min(64, len(X_train))
        bg_indices = rng.choice(len(X_train), size=bg_count, replace=False) if bg_count > 0 else []
        LocalDatasetManager.last_background = X_train[bg_indices].copy() if bg_count > 0 else None

        if "Label" in df.columns:
            lbl_counts = df["Label"].value_counts().to_dict()
            LocalDatasetManager.last_class_distribution = {str(k): int(v) for k, v in lbl_counts.items()}
        else:
            LocalDatasetManager.last_class_distribution = {
                f"Class_{idx}": int(cnt) for idx, cnt in enumerate(class_counts) if cnt > 0
            }
        LocalDatasetManager.last_dataset_summary = {
            "csv_path": csv_path,
            "total_rows": int(len(df)),
            "train_samples": int(len(y_train)),
            "val_samples": int(len(y_val)),
            "test_samples": int(len(y_test)),
        }

        dataloaders = {
            "train": DataLoader(
                TensorDataset(torch.tensor(X_train), torch.tensor(y_train)),
                batch_size=batch_size,
                shuffle=True,
            ),
            "val": DataLoader(
                TensorDataset(torch.tensor(X_val), torch.tensor(y_val)),
                batch_size=batch_size,
                shuffle=False,
            ),
            "test": DataLoader(
                TensorDataset(torch.tensor(X_test), torch.tensor(y_test)),
                batch_size=batch_size,
                shuffle=False,
            ),
        }

        total_samples = len(y_train)
        logger.info(
            f"Local Data Partition: Train={len(y_train):,} | Val={len(y_val):,} | Test={len(y_test):,} | Features={len(bcoa_feature_names)}"
        )
        return dataloaders, class_priors, total_samples


class LocalTrainer:
    """
    Executes local model training and testing on the edge node.
    """

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        class_priors: np.ndarray,
        model_arch: str = "IDS_1DCNN",
        device: Optional[torch.device] = None,
    ):
        self.device = device or get_device()
        self.input_dim = input_dim
        self.num_classes = num_classes

        # Instantiate requested architecture
        if model_arch == "IDS_IoT_CNN":
            self.model = IDS_IoT_CNN(input_dim=input_dim, num_classes=num_classes).to(self.device)
        elif model_arch == "IDS_ResNet1D":
            self.model = IDS_ResNet1D(input_dim=input_dim, num_classes=num_classes).to(self.device)
        else:
            self.model = IDS_1DCNN(input_dim=input_dim, num_classes=num_classes).to(self.device)

        self.criterion = LogitAdjustedLoss(cls_priors=class_priors, tau=LOGIT_ADJ_TAU).to(self.device)
        self.optimizer = optim.Adam(
            self.model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
        )

    def train_round(
        self,
        train_loader: DataLoader,
        global_weights: Optional[List[np.ndarray]] = None,
        epochs: int = LOCAL_EPOCHS,
    ) -> Tuple[List[np.ndarray], int, Dict[str, float]]:
        """
        Sets global weights, trains for local epochs, returns updated weights and metrics.
        """
        if global_weights is not None:
            set_model_parameters(self.model, global_weights, self.device)

        self.model.train()
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=epochs, eta_min=1e-5
        )

        running_loss = 0.0
        correct = 0
        total_samples = 0

        for epoch in range(epochs):
            for batch_x, batch_y in train_loader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)

                self.optimizer.zero_grad()
                logits = self.model(batch_x)
                loss = self.criterion(logits, batch_y)
                loss.backward()
                self.optimizer.step()

                batch_size = batch_x.size(0)
                running_loss += loss.item() * batch_size
                preds = torch.argmax(logits, dim=1)
                correct += (preds == batch_y).sum().item()
                total_samples += batch_size

            scheduler.step()

        epoch_loss = running_loss / max(total_samples, 1)
        epoch_acc = correct / max(total_samples, 1)

        metrics = {
            "train_loss": float(epoch_loss),
            "train_acc": float(epoch_acc),
        }
        updated_weights = get_model_parameters(self.model)
        return updated_weights, len(train_loader.dataset), metrics

    def evaluate(self, test_loader: DataLoader) -> Dict[str, float]:
        """
        Runs evaluation on local test dataset.
        """
        self.model.eval()
        running_loss = 0.0
        all_preds = []
        all_targets = []

        with torch.no_grad():
            for batch_x, batch_y in test_loader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)

                logits = self.model(batch_x)
                loss = self.criterion(logits, batch_y)

                running_loss += loss.item() * batch_x.size(0)
                preds = torch.argmax(logits, dim=1)

                all_preds.extend(preds.cpu().numpy())
                all_targets.extend(batch_y.cpu().numpy())

        num_samples = len(all_targets)
        if num_samples == 0:
            return {"loss": 0.0, "accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}

        eval_loss = running_loss / num_samples
        acc = accuracy_score(all_targets, all_preds)
        prec, rec, f1, _ = precision_recall_fscore_support(
            all_targets, all_preds, average="weighted", zero_division=0
        )

        return {
            "loss": float(eval_loss),
            "accuracy": float(acc),
            "precision": float(prec),
            "recall": float(rec),
            "f1": float(f1),
        }
