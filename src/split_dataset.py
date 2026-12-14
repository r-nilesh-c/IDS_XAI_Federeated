"""
FedXAI-IDS  —  CICIDS2018 Client Dataset Partitioner
======================================================
Splits the central CICIDS2018 dataset into separate CSV files for each edge client.

Supports:
  • Non-IID Dirichlet partition (Dir(alpha=0.5)) for realistic label skew
  • IID Uniform Stratified partition
  • Configurable sample quotas (ideal for edge devices like Raspberry Pi / laptops)
  • Automatic header sanitization and class mapping
  • Generates partition metadata and launcher commands
"""

import argparse
import json
import logging
import os
from typing import List, Optional

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from src.config import get_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [PARTITIONER]: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("split_dataset")


def sanitize_dataframe(df: pd.DataFrame, label_col_name: str = "Label") -> pd.DataFrame:
    """
    Cleans duplicated header rows, null values, and inf values.
    """
    initial_len = len(df)

    # Remove duplicated CSV header rows from concatenation (e.g. where Label == 'Label')
    if label_col_name in df.columns:
        df = df[df[label_col_name].astype(str).str.strip() != label_col_name].copy()

    # Drop nulls and infinities
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=[label_col_name] if label_col_name in df.columns else None)

    cleaned_len = len(df)
    if initial_len != cleaned_len:
        logger.info(f"Sanitized dataset: removed {initial_len - cleaned_len:,} invalid/header rows. Remaining: {cleaned_len:,}")

    return df


def partition_dataset(
    input_csv: str,
    output_dir: str = "data/clients",
    num_clients: int = 3,
    partition_type: str = "non_iid",
    alpha: float = 0.5,
    samples_per_client: Optional[int] = 50000,
    seed: int = 42,
) -> List[str]:
    """
    Partitions the input CSV across num_clients edge datasets.
    """
    np.random.seed(seed)
    os.makedirs(output_dir, exist_ok=True)

    cfg = get_config()
    label_col = cfg.get("parent_col", "Label")
    encoded_col = cfg.get("label_col", "label_encoded")

    logger.info(f"Reading input dataset from: {input_csv} ...")
    # Read CSV (using low_memory=False for safety)
    df = pd.read_csv(input_csv, low_memory=False)

    # If label column not found, try fallback candidates
    if label_col not in df.columns:
        candidates = ["Label", "label", "parent_label"]
        for c in candidates:
            if c in df.columns:
                label_col = c
                break

    df = sanitize_dataframe(df, label_col_name=label_col)

    # Ensure label encoding exists
    if encoded_col not in df.columns or df[encoded_col].dtype == object:
        le = LabelEncoder()
        df[encoded_col] = le.fit_transform(df[label_col].astype(str))
        class_names = list(le.classes_)
    else:
        # Match class names if present
        class_names = sorted(df[label_col].unique().tolist()) if label_col in df.columns else [f"Class_{i}" for i in range(df[encoded_col].nunique())]

    y = df[encoded_col].values.astype(np.int64)
    unique_classes, counts = np.unique(y, return_counts=True)
    num_classes = len(unique_classes)

    logger.info(f"Dataset Loaded: {len(df):,} rows | {df.shape[1]} columns | {num_classes} unique classes.")

    # ── PARTITIONING LOGIC ────────────────────────────────────────────────────
    client_indices: List[List[int]] = [[] for _ in range(num_clients)]

    if partition_type == "non_iid":
        logger.info(f"Performing Non-IID Dirichlet Partition (Dir(alpha={alpha})) across {num_clients} clients...")
        class_indices = [np.where(y == c)[0] for c in unique_classes]

        for c_idx, indices in enumerate(class_indices):
            np.random.shuffle(indices)

            # Sample client proportions from Dirichlet distribution
            proportions = np.random.dirichlet([alpha] * num_clients)
            split_points = (np.cumsum(proportions) * len(indices)).astype(int)[:-1]
            splits = np.split(indices, split_points)

            for client_id, split in enumerate(splits):
                client_indices[client_id].extend(split)

    else:
        logger.info(f"Performing IID Uniform Partition across {num_clients} clients...")
        # Uniform stratified split
        class_indices = [np.where(y == c)[0] for c in unique_classes]
        for indices in class_indices:
            np.random.shuffle(indices)
            split_size = len(indices) // num_clients
            for client_id in range(num_clients):
                start = client_id * split_size
                end = (client_id + 1) * split_size if client_id != num_clients - 1 else len(indices)
                client_indices[client_id].extend(indices[start:end])

    # ── CLIENT CSV EXPORT & SAMPLING ──────────────────────────────────────────
    output_files = []
    summary_data = []

    print("\n" + "=" * 80)
    print(f"       FedXAI-IDS Partition Summary ({partition_type.upper()} | {num_clients} Clients)")
    print("=" * 80)

    for client_id in range(num_clients):
        c_idx = np.array(client_indices[client_id])
        np.random.shuffle(c_idx)

        # Apply per-client sample limit if specified
        if samples_per_client is not None and len(c_idx) > samples_per_client:
            c_idx = c_idx[:samples_per_client]

        client_df = df.iloc[c_idx].copy()
        out_filename = f"client_{client_id + 1}_cicids2018.csv"
        out_path = os.path.join(output_dir, out_filename)

        client_df.to_csv(out_path, index=False)
        output_files.append(out_path)

        # Compute label distribution breakdown
        c_y = client_df[encoded_col].values
        c_counts = np.bincount(c_y, minlength=num_classes)
        active_classes_count = np.sum(c_counts > 0)
        dominant_class_idx = int(np.argmax(c_counts))
        dominant_class_name = class_names[dominant_class_idx] if dominant_class_idx < len(class_names) else f"Class_{dominant_class_idx}"

        summary_data.append({
            "client_id": client_id + 1,
            "filename": out_filename,
            "path": out_path,
            "total_samples": len(client_df),
            "active_classes": int(active_classes_count),
            "dominant_class": dominant_class_name,
            "dominant_percentage": round(float(np.max(c_counts)) / len(client_df) * 100, 2),
            "class_distribution": {
                (class_names[c] if c < len(class_names) else f"Class_{c}"): int(c_counts[c])
                for c in range(num_classes) if c_counts[c] > 0
            }
        })

        print(f"Client {client_id + 1:>2}: {len(client_df):>7,} rows  -->  {out_path}")
        print(f"           Active Classes: {active_classes_count:>2}/{num_classes} | Dominant: {dominant_class_name} ({summary_data[-1]['dominant_percentage']}%)")

    print("=" * 80)

    # Save metadata summary
    summary_json_path = os.path.join(output_dir, "partition_summary.json")
    with open(summary_json_path, "w") as f:
        json.dump({
            "dataset": "cicids2018",
            "source_csv": input_csv,
            "partition_type": partition_type,
            "alpha": alpha if partition_type == "non_iid" else None,
            "num_clients": num_clients,
            "samples_per_client_cap": samples_per_client,
            "total_features": df.shape[1],
            "num_classes": num_classes,
            "clients": summary_data,
        }, f, indent=4)

    logger.info(f"Saved partition summary report to: {summary_json_path}")
    return output_files


def main():
    cfg = get_config()
    default_input = cfg["bcoa_csv"] if os.path.exists(cfg["bcoa_csv"]) else cfg["raw_csv"]

    parser = argparse.ArgumentParser(description="FedXAI-IDS CICIDS2018 Dataset Partitioner")
    parser.add_argument(
        "--input-csv",
        type=str,
        default=default_input,
        help="Path to source CSV (defaults to BCOA selected or raw dataset)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/clients",
        help="Directory where partitioned client CSVs will be saved",
    )
    parser.add_argument(
        "--num-clients",
        type=int,
        default=3,
        help="Number of client datasets to produce (e.g. 2, 3, 5)",
    )
    parser.add_argument(
        "--type",
        type=str,
        choices=["non_iid", "iid"],
        default="non_iid",
        help="Partitioning distribution: 'non_iid' (Dirichlet label skew) or 'iid'",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.5,
        help="Dirichlet concentration parameter alpha (smaller = more severe skew)",
    )
    parser.add_argument(
        "--samples-per-client",
        type=int,
        default=50000,
        help="Max samples per client CSV (set to 0 for unlimited / full dataset)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility",
    )

    args = parser.parse_args()
    samples_cap = None if args.samples_per_client <= 0 else args.samples_per_client

    files = partition_dataset(
        input_csv=args.input_csv,
        output_dir=args.output_dir,
        num_clients=args.num_clients,
        partition_type=args.type,
        alpha=args.alpha,
        samples_per_client=samples_cap,
        seed=args.seed,
    )

    print("\n[READY TO LAUNCH CLIENTS]")
    print("Run these commands on your edge devices (or separate terminal tabs):\n")
    for i, path in enumerate(files, 1):
        print(f"  Client {i}:")
        print(f"    python run_client.py --client-name edge-device-{i} --csv-path {path}\n")


if __name__ == "__main__":
    main()
