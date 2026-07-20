"""
Offline sanity check: feed a fake Zeek JSON line through preprocessing + ONNX
without needing Docker or Zeek. Confirms the model + config + preprocessing
are all wired together.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "sensor" / "scripts"))

import numpy as np
import onnxruntime as ort

from preprocessing import parse_zeek_json_line, extract_features

MODEL = Path(__file__).parent / "sensor" / "model" / "model.onnx"
CFG = Path(__file__).parent / "sensor" / "model" / "feature_config.json"

fake_line = json.dumps({
    "ts": 1737012345.678,
    "uid": "CtestUID001",
    "id.orig_h": "10.0.0.5",
    "id.orig_p": 49221,
    "id.resp_h": "185.220.101.45",
    "id.resp_p": 443,
    "proto": "tcp",
    "service": "ssl",
    "duration": 0.847,
    "orig_bytes": 1520,
    "resp_bytes": 8342,
    "conn_state": "SF",
    "orig_pkts": 12,
    "orig_ip_bytes": 2000,
    "resp_pkts": 15,
    "resp_ip_bytes": 8800,
    "missed_bytes": 0,
})

cfg = json.loads(CFG.read_text())
row = parse_zeek_json_line(fake_line)
assert row is not None, "parse failed"

vec = extract_features(row, cfg)
assert vec is not None, "extract failed"
print(f"[smoke] feature vector length={len(vec)}: {vec}")

sess = ort.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"])
X = np.asarray([vec], dtype=np.float32)
out = sess.run(None, {sess.get_inputs()[0].name: X})[0]
print(f"[smoke] model output shape={out.shape}, values={out}")
pred_idx = int(np.argmax(out[0]))
print(f"[smoke] pred label = {cfg['labels'][pred_idx]}")
print("[smoke] OK")
