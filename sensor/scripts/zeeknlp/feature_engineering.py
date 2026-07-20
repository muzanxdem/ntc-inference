"""
Feature engineering from Zeek connection logs.

Converts parsed Zeek conn.log records into a fixed-size numerical feature
vector suitable for ML training.  This module is the Zeek equivalent of
what CICFlowMeter does — it turns raw network connection data into
statistical flow features.

Feature categories:
  1. Flow metrics (duration, bytes, packets)
  2. Rate features (bytes/sec, packets/sec)
  3. Byte/packet ratios (orig vs resp, per-packet averages)
  4. TCP flag & history encoding
  5. Categorical one-hot encoding (proto, service, conn_state)

Usage:
    from zeeknlp.log_parser import parse_conn_log
    from zeeknlp.feature_engineering import engineer_features, FEATURE_NAMES

    conns = parse_conn_log("conn.log")
    X, feature_names = engineer_features(conns)
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Any

import numpy as np

# ======================================================================
# Feature name registry (for documentation & downstream use)
# ======================================================================

# Numeric features (continuous, directly computable from conn.log)
NUMERIC_FEATURES: list[str] = [
    "duration",
    "orig_bytes",
    "resp_bytes",
    "total_bytes",
    "orig_pkts",
    "resp_pkts",
    "total_pkts",
    "orig_ip_bytes",
    "resp_ip_bytes",
    "bytes_per_second",
    "pkts_per_second",
    "bytes_per_pkt",
    "orig_bytes_ratio",
    "orig_pkts_ratio",
    "orig_ip_bytes_ratio",
    "missed_bytes",
]

# Categorical features (will be one-hot encoded)
CATEGORICAL_FEATURES: dict[str, int] = {
    "proto": 4,         # tcp, udp, icmp, other
    "service": 5,       # http, dns, ssl, ssh, other/empty
    "conn_state": 8,    # SF, S0, S1, REJ, S2, S3, RSTO, other
}

# TCP history flags from the 'history' field
HISTORY_FLAGS: list[str] = [
    "hist_S",   # SYN
    "hist_A",   # ACK
    "hist_F",   # FIN
    "hist_R",   # RST
    "hist_P",   # PSH
    "hist_U",   # URG
    "hist_D",   # data (no ack)
    "hist_d",   # data (with ack)
    "hist_H",   # SYN+ACK (handshake)
    "hist_I",   # ICMP
    "hist_C",   # checksum error
    "hist_T",   # retransmit
    "hist_W",   # window update
]


def _all_feature_names() -> list[str]:
    """Return the full ordered list of engineered feature names."""
    names = list(NUMERIC_FEATURES)
    for cat, count in CATEGORICAL_FEATURES.items():
        for i in range(count):
            names.append(f"{cat}_{i}")
    names.extend(HISTORY_FLAGS)
    return names


FEATURE_NAMES: list[str] = _all_feature_names()


# ======================================================================
# Value extraction helpers
# ======================================================================


def _f(val: Any, default: float = 0.0) -> float:
    """Safely convert to float, returning *default* for NaN/inf values."""
    if val is None:
        return default
    try:
        v = float(val)
    except (ValueError, TypeError):
        return default
    if math.isnan(v) or math.isinf(v):
        return default
    return v


# ======================================================================
# Main feature engineering
# ======================================================================


def engineer_features(connections: list[dict[str, Any]]) -> tuple[np.ndarray, list[str]]:
    """
    Convert a list of parsed Zeek connections into a feature matrix.

    Parameters
    ----------
    connections : list[dict]
        Output of ``parse_conn_log()``.

    Returns
    -------
    X : np.ndarray, shape (N, D), dtype float32
    feature_names : list[str]
    """
    N = len(connections)
    total_feature_dim = len(FEATURE_NAMES)
    X = np.zeros((N, total_feature_dim), dtype=np.float32)

    for i, conn in enumerate(connections):
        # --- Numeric flow metrics ---
        duration = _f(conn.get("duration"))
        orig_bytes = _f(conn.get("orig_bytes"))
        resp_bytes = _f(conn.get("resp_bytes"))
        orig_pkts = _f(conn.get("orig_pkts"))
        resp_pkts = _f(conn.get("resp_pkts"))
        orig_ip_bytes = _f(conn.get("orig_ip_bytes"))
        resp_ip_bytes = _f(conn.get("resp_ip_bytes"))
        missed_bytes = _f(conn.get("missed_bytes"), 0)

        total_bytes = orig_bytes + resp_bytes
        total_pkts = orig_pkts + resp_pkts
        total_ip_bytes = orig_ip_bytes + resp_ip_bytes

        # Rate features (per second)
        dur_safe = duration if duration > 0 else 1.0
        bytes_per_sec = total_bytes / dur_safe
        pkts_per_sec = total_pkts / dur_safe

        # Per-packet averages
        pkts_safe = total_pkts if total_pkts > 0 else 1
        bytes_per_pkt = total_bytes / pkts_safe

        # Ratios (with safe division)
        orig_bytes_ratio = orig_bytes / total_bytes if total_bytes > 0 else 0.5
        orig_pkts_ratio = orig_pkts / total_pkts if total_pkts > 0 else 0.5
        orig_ip_bytes_ratio = orig_ip_bytes / total_ip_bytes if total_ip_bytes > 0 else 0.5

        # Write numeric features in order
        numeric_values = [
            duration,
            orig_bytes,
            resp_bytes,
            total_bytes,
            orig_pkts,
            resp_pkts,
            total_pkts,
            orig_ip_bytes,
            resp_ip_bytes,
            bytes_per_sec,
            pkts_per_sec,
            bytes_per_pkt,
            orig_bytes_ratio,
            orig_pkts_ratio,
            orig_ip_bytes_ratio,
            missed_bytes,
        ]
        col = 0
        for val in numeric_values:
            if col < len(NUMERIC_FEATURES):
                X[i, col] = val
                col += 1

        # --- Categorical one-hot encoding ---
        # Protocol
        proto_map = {"tcp": 0, "udp": 1, "icmp": 2}
        proto_idx = proto_map.get(str(conn.get("proto", "")).lower(), 3)
        X[i, col + proto_idx] = 1.0
        col += CATEGORICAL_FEATURES["proto"]

        # Service
        service_map = {"http": 0, "dns": 1, "ssl": 2, "ssh": 3}
        svc = str(conn.get("service", "")).lower()
        svc_idx = service_map.get(svc, 4)
        X[i, col + svc_idx] = 1.0
        col += CATEGORICAL_FEATURES["service"]

        # Connection state
        state_map = {"SF": 0, "S0": 1, "S1": 2, "REJ": 3, "S2": 4, "S3": 5, "RSTO": 6}
        state = str(conn.get("conn_state", "")).upper()
        state_idx = state_map.get(state, 7)
        X[i, col + state_idx] = 1.0
        col += CATEGORICAL_FEATURES["conn_state"]

        # --- TCP history flag encoding ---
        history = str(conn.get("history", ""))
        for j, flag in enumerate(HISTORY_FLAGS):
            flag_char = flag.split("_")[1]  # e.g. "hist_S" → "S"
            if flag_char in history:
                X[i, col + j] = 1.0

    return X.astype(np.float32), FEATURE_NAMES


# ======================================================================
# Label extraction from conn.log
# ======================================================================


def extract_labels_from_conn(
    connections: list[dict[str, Any]],
    label_field: str = "label",
) -> np.ndarray:
    """
    Extract string labels from connections that have a 'label' field.

    This is for datasets where the label has been joined into the Zeek
    conn.log (e.g. from ground-truth CSV).

    Parameters
    ----------
    connections : list[dict]
    label_field : str
        Name of the field containing the label.

    Returns
    -------
    labels : np.ndarray of str, shape (N,)
    """
    labels = []
    for conn in connections:
        lbl = conn.get(label_field, "unknown")
        labels.append(str(lbl))
    return np.array(labels, dtype=str)
