"""
Preprocessing for Zeek conn.log JSON rows -> model input vectors.
"""
from __future__ import annotations
import json
from typing import Optional, Dict, Any, List

from zeeknlp.feature_engineering import engineer_features

def parse_zeek_json_line(line: str) -> Optional[Dict[str, Any]]:
    line = line.strip()
    if not line:
        return None
    try:
        row = json.loads(line)
    except json.JSONDecodeError:
        return None

    for k in list(row.keys()):
        if row[k] in ("-", "(empty)"):
            row[k] = None

    return row

def extract_features(row: Dict[str, Any], cfg: Dict[str, Any]) -> Optional[List[float]]:
    if row.get("duration") is None and row.get("orig_bytes") is None:
        return None

    # Engineer features using the shared module
    X, feature_names = engineer_features([row])
    
    # Optional scaling
    norm = cfg.get("normalisation", {})
    vec: List[float] = []
    
    # We enforce the order specified in cfg["feature_order"]
    for i, name in enumerate(cfg["feature_order"]):
        # Find index of this feature in the engineered output
        try:
            feat_idx = feature_names.index(name)
            val = X[0, feat_idx]
        except ValueError:
            val = 0.0
            
        if name in norm:
            m = norm[name].get("mean", 0.0)
            s = norm[name].get("std", 1.0) or 1.0
            val = (val - m) / s
        vec.append(float(val))
        
    return vec
