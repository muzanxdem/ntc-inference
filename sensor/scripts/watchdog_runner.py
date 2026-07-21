#!/usr/bin/env python3
"""
NTC PoC watchdog + inference runner.

Flow:
  1. Zeek writes JSON lines to /logs/conn.log
  2. This process tails conn.log
  3. Each new line is parsed + featurised (preprocessing.py)
  4. Feature vectors are batched
  5. Batch is fed to ONNX Runtime
  6. Predictions are logged to alerts.jsonl and cross-checked with ground truth
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import onnxruntime as ort

from preprocessing import parse_zeek_json_line, extract_features


# ---------- file tailing ----------

def tail_file(path: Path, poll_interval: float = 0.2):
    """Yield new lines as they are appended. Handles rotation."""
    # Wait for the file to exist (Zeek creates it on first flow).
    while not path.exists():
        time.sleep(poll_interval)

    inode = path.stat().st_ino
    fh = path.open("r")
    fh.seek(0, os.SEEK_END)   # start from end; only NEW flows

    while True:
        line = fh.readline()
        if line:
            yield line
            continue

        # No new data. Detect rotation (inode change) or truncation.
        try:
            st = path.stat()
            current_inode = st.st_ino
            current_size = st.st_size
        except FileNotFoundError:
            current_inode = None
            current_size = 0

        if current_inode != inode:
            fh.close()
            while not path.exists():
                time.sleep(poll_interval)
            inode = path.stat().st_ino
            fh = path.open("r")
            continue

        if current_size < fh.tell():
            # File got truncated; reset.
            fh.seek(0)
            continue

        time.sleep(poll_interval)


# ---------- ground truth ----------

def load_ground_truth(path: Path) -> str:
    if not path.exists():
        return "unknown"
    try:
        return path.read_text().strip() or "unknown"
    except OSError:
        return "unknown"


# ---------- inference loop ----------

def run(args):
    cfg_path = Path(args.config)
    model_path = Path(args.model)
    log_path = Path(args.log_dir) / args.log_file
    alert_path = Path(args.alert_file)
    gt_path = Path(args.ground_truth_file)

    if not cfg_path.exists():
        print(f"[fatal] feature config not found: {cfg_path}", file=sys.stderr)
        sys.exit(2)
    if not model_path.exists():
        print(f"[fatal] model not found: {model_path}", file=sys.stderr)
        sys.exit(2)

    with cfg_path.open() as fh:
        feat_cfg = json.load(fh)

    labels = feat_cfg.get("labels", ["benign", "malicious"])

    print(f"[watchdog] loading ONNX model: {model_path}")
    sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    input_shape = sess.get_inputs()[0].shape
    print(f"[watchdog] model input: name={input_name} shape={input_shape}")
    print(f"[watchdog] label set: {labels}")

    # Warm up so the first real batch isn't slow.
    n_features = len(feat_cfg["feature_order"])
    _ = sess.run(None, {input_name: np.zeros((1, n_features), dtype=np.float32)})

    alert_fh = alert_path.open("a", buffering=1)  # line-buffered
    print(f"[watchdog] alerts -> {alert_path}")
    print(f"[watchdog] tailing {log_path}")

    batch, batch_meta = [], []
    last_flush = time.time()

    stats = {"total_flows": 0, "correct": 0, "wrong": 0, "unknown_gt": 0}

    for line in tail_file(log_path):
        parsed = parse_zeek_json_line(line)
        if parsed is None:
            continue

        vec = extract_features(parsed, feat_cfg)
        if vec is None:
            continue

        batch.append(vec)
        batch_meta.append(parsed)

        should_flush = (
            len(batch) >= args.batch_size
            or (time.time() - last_flush) > args.max_wait
        )
        if not should_flush:
            continue

        gt_label = load_ground_truth(gt_path)
        X = np.asarray(batch, dtype=np.float32)
        t0 = time.time()
        outputs = sess.run(None, {input_name: X})
        infer_ms = (time.time() - t0) * 1000.0
        preds = outputs[0]

        for meta, pred in zip(batch_meta, preds):
            pred_arr = np.asarray(pred)
            if pred_arr.ndim == 0:
                pred_idx = int(pred_arr)
                confidence = None
            else:
                pred_idx = int(np.argmax(pred_arr))
                # Treat as logits if it doesn't sum to ~1.
                s = float(pred_arr.sum())
                if 0.9 < s < 1.1:
                    confidence = float(pred_arr[pred_idx])
                else:
                    exp = np.exp(pred_arr - pred_arr.max())
                    confidence = float(exp[pred_idx] / exp.sum())

            pred_label = labels[pred_idx] if pred_idx < len(labels) else str(pred_idx)

            verdict = "OK" if pred_label.upper() == "BENIGN" else "ALERT"

            if gt_label == "unknown":
                match_str = "gt=unknown"
                stats["unknown_gt"] += 1
            elif gt_label == pred_label:
                match_str = "MATCH"
                stats["correct"] += 1
            else:
                match_str = "MISS"
                stats["wrong"] += 1

            stats["total_flows"] += 1

            print(
                f"[{verdict}] uid={meta.get('uid','-')} "
                f"src={meta.get('id.orig_h','-')}:{meta.get('id.orig_p','-')} "
                f"dst={meta.get('id.resp_h','-')}:{meta.get('id.resp_p','-')} "
                f"proto={meta.get('proto','-')} "
                f"pred={pred_label} "
                + (f"conf={confidence:.3f} " if confidence is not None else "")
                + f"gt={gt_label} {match_str} "
                f"infer={infer_ms:.1f}ms"
            )

            alert_record = {
                "ts": datetime.now(timezone.utc).isoformat(),
                "uid": meta.get("uid"),
                "src_ip": meta.get("id.orig_h"),
                "src_port": meta.get("id.orig_p"),
                "dst_ip": meta.get("id.resp_h"),
                "dst_port": meta.get("id.resp_p"),
                "proto": meta.get("proto"),
                "service": meta.get("service"),
                "duration": meta.get("duration"),
                "prediction": pred_label,
                "confidence": confidence,
                "ground_truth": gt_label,
                "verdict": verdict,
                "batch_infer_ms": round(infer_ms, 2),
            }
            alert_fh.write(json.dumps(alert_record) + "\n")

        batch, batch_meta = [], []
        last_flush = time.time()

        if stats["total_flows"] % 50 == 0:
            print(
                f"[stats] flows={stats['total_flows']} "
                f"correct={stats['correct']} wrong={stats['wrong']} "
                f"unknown_gt={stats['unknown_gt']}"
            )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--log-dir", required=True)
    p.add_argument("--log-file", default="conn.log")
    p.add_argument("--model", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-wait", type=float, default=1.0)
    p.add_argument("--alert-file", default="/logs/alerts.jsonl")
    p.add_argument("--ground-truth-file", default="/logs/ground_truth.txt")
    run(p.parse_args())


if __name__ == "__main__":
    main()
