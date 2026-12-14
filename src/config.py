"""
FedXAI-IDS  —  Central Dataset Configuration
=============================================
To switch datasets, change ACTIVE_DATASET to one of the keys in DATASET_REGISTRY.
Every other module reads from this file, so nothing else needs to be touched.

Supported values:
    "ciciot2023"   — CICIoT2023 curated 7-class subset  (default, smaller)
    "cicids2018"   — CICIDS2018 full merged CSV          (larger, richer)
"""

# ── CHANGE THIS LINE ONLY ─────────────────────────────────────────────────────
ACTIVE_DATASET = "cicids2018"
# ──────────────────────────────────────────────────────────────────────────────


# ---------------------------------------------------------------------------
# Dataset registry — each entry fully describes one dataset
# ---------------------------------------------------------------------------
DATASET_REGISTRY = {

    "ciciot2023": {
        # Raw / curated source (produced by src/dataset.py)
        "raw_csv":      "data/ciciot2023_curated_subset.csv",
        # BCOA-filtered output (produced by src/feature_selection.py)
        "bcoa_csv":     "data/ciciot2023_bcoa_selected.csv",
        # JSON listing the features BCOA selected
        "bcoa_json":    "data/ciciot2023_bcoa_selected_features.json",
        # Column that holds the target class integer
        "label_col":    "label_encoded",
        # Column that holds the human-readable label (may be absent in some CSVs)
        "parent_col":   "parent_label",
        # Number of FL rounds recommended for this dataset
        "num_rounds":   10,
        # Number of FL clients
        "num_clients":  3,
        # Dirichlet alpha for Non-IID partitioning
        "alpha":        0.5,
    },

    "cicids2018": {
        "raw_csv":      "data/cicids2018.csv",
        "bcoa_csv":     "data/cicids2018_bcoa_selected.csv",
        "bcoa_json":    "data/cicids2018_bcoa_selected_features.json",
        "label_col":    "label_encoded",
        "parent_col":   "Label",           # CICIDS2018 uses 'Label' column
        "num_rounds":   10,
        "num_clients":  3,
        "alpha":        0.5,
    },
}


def get_config() -> dict:
    """
    Returns the configuration dict for the currently active dataset.
    Raises a clear KeyError if ACTIVE_DATASET is not in the registry.
    """
    if ACTIVE_DATASET not in DATASET_REGISTRY:
        raise KeyError(
            f"Unknown dataset '{ACTIVE_DATASET}'. "
            f"Valid options: {list(DATASET_REGISTRY.keys())}"
        )
    cfg = DATASET_REGISTRY[ACTIVE_DATASET].copy()
    cfg["name"] = ACTIVE_DATASET
    return cfg
