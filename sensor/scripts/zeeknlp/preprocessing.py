"""
Data preprocessing for Zeek-engineered flow features.

Mirrors ntc.preprocessing but works with Zeek feature vectors.
Handles: loading, cleaning, label encoding, scaling, train/val/test split.

Usage:
    from zeeknlp.preprocessing import preprocess_pipeline

    paths = preprocess_pipeline(
        features_csv="data/processed/zeek_features.csv",
        output_dir="data/processed/",
    )
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from zeeknlp.utils import log, save_json, save_npy, save_pickle

# ---------------------------------------------------------------------------
# Label column detection
# ---------------------------------------------------------------------------

LABEL_CANDIDATES = ["label", "Label", "class", "Class", "category",
                     "attack", "traffic_type", "target"]


def detect_label_column(df: pd.DataFrame) -> str:
    """Auto-detect the label column in a DataFrame."""
    for col in df.columns:
        if col.lower() in [c.lower() for c in LABEL_CANDIDATES]:
            return col
    return df.columns[-1]


# ---------------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------------


def clean_features(df: pd.DataFrame, label_col: str) -> pd.DataFrame:
    """
    Replace infs with NaN and drop rows with NaN in numeric columns.
    """
    df = df.replace([np.inf, -np.inf], np.nan)
    numeric_cols = [c for c in df.columns
                    if c != label_col and pd.api.types.is_numeric_dtype(df[c])]
    before = len(df)
    df = df.dropna(subset=numeric_cols)
    after = len(df)
    if before != after:
        log.info("Dropped %d rows with NaN/inf", before - after)
    return df


# ---------------------------------------------------------------------------
# Encode labels
# ---------------------------------------------------------------------------


def encode_labels(
    df: pd.DataFrame, label_col: str
) -> tuple[pd.DataFrame, LabelEncoder]:
    """Encode string labels → integer class IDs."""
    le = LabelEncoder()
    df["label_encoded"] = le.fit_transform(df[label_col].astype(str))
    log.info("Encoded %d classes: %s", len(le.classes_), list(le.classes_))
    return df, le


# ---------------------------------------------------------------------------
# Extract feature matrix
# ---------------------------------------------------------------------------


def extract_feature_matrix(
    df: pd.DataFrame,
    label_col: str = "label_encoded",
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Extract X and y from DataFrame."""
    numeric_cols = [
        c for c in df.columns
        if c != label_col and pd.api.types.is_numeric_dtype(df[c])
    ]
    X = df[numeric_cols].values.astype(np.float32)
    y = df[label_col].values.astype(np.int64)
    log.info("Feature matrix: %s, labels: %s", X.shape, y.shape)
    return X, y, numeric_cols


# ---------------------------------------------------------------------------
# Split & Scale
# ---------------------------------------------------------------------------


def split_and_scale(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.15,
    val_size: float = 0.15,
    random_state: int = 42,
) -> dict[str, np.ndarray]:
    """
    Stratified train / val / test split with z-score scaling.
    Fits scaler on train, applies to all splits.
    """
    # Split off test
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state,
    )
    # Split remaining into train & val
    val_frac = val_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_frac, stratify=y_temp,
        random_state=random_state,
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train).astype(np.float32)
    X_val = scaler.transform(X_val).astype(np.float32)
    X_test = scaler.transform(X_test).astype(np.float32)

    log.info("Train: %d  Val: %d  Test: %d  Features: %d  Classes: %d",
             len(X_train), len(X_val), len(X_test),
             X_train.shape[1], len(np.unique(y)))

    return {
        "X_train": X_train, "y_train": y_train,
        "X_val": X_val, "y_val": y_val,
        "X_test": X_test, "y_test": y_test,
        "scaler": scaler,
    }


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------


def preprocess_pipeline(
    features_csv: Path | str,
    output_dir: Path | str,
    test_size: float = 0.15,
    val_size: float = 0.15,
    random_state: int = 42,
) -> dict:
    """
    Full preprocessing pipeline for Zeek features CSV.

    Parameters
    ----------
    features_csv : Path
        CSV with engineered Zeek features + a label column.
    output_dir : Path
        Where to save .npy files and metadata.
    test_size : float
        Fraction for test set.
    val_size : float
        Fraction for validation set (from remainder).

    Returns
    -------
    dict with paths to all outputs.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Load
    df = pd.read_csv(features_csv)
    log.info("Loaded %d flows, %d columns", len(df), len(df.columns))

    # Detect label
    label_col = detect_label_column(df)

    # Clean
    df = clean_features(df, label_col)

    # Encode
    df, label_encoder = encode_labels(df, label_col)

    # Extract X, y
    X, y, feature_names = extract_feature_matrix(df)

    # Split & scale
    data = split_and_scale(X, y, test_size, val_size, random_state)

    # Save
    for key in ["X_train", "y_train", "X_val", "y_val", "X_test", "y_test"]:
        save_npy(data[key], out / f"{key}.npy")

    save_pickle(data["scaler"], out / "scaler.pkl")
    save_pickle(label_encoder, out / "label_encoder.pkl")

    save_json({
        "feature_names": feature_names,
        "num_features": len(feature_names),
        "num_classes": len(label_encoder.classes_),
        "class_names": list(label_encoder.classes_),
        "train_size": len(data["X_train"]),
        "val_size": len(data["X_val"]),
        "test_size": len(data["X_test"]),
    }, out / "dataset_metadata.json")

    log.info("Preprocessing complete → %s", out)
    return {
        "output_dir": str(out),
        "X_train": str(out / "X_train.npy"),
        "y_train": str(out / "y_train.npy"),
        "X_val": str(out / "X_val.npy"),
        "y_val": str(out / "y_val.npy"),
        "X_test": str(out / "X_test.npy"),
        "y_test": str(out / "y_test.npy"),
        "scaler": str(out / "scaler.pkl"),
        "label_encoder": str(out / "label_encoder.pkl"),
        "metadata": str(out / "dataset_metadata.json"),
    }
