"""
Read alerts.jsonl and print accuracy / per-class breakdown.

Usage:
    python score_alerts.py logs/alerts.jsonl
"""
import json
import sys
from collections import defaultdict, Counter


def main(path: str):
    total = 0
    correct = 0
    unknown_gt = 0
    per_class_pred = Counter()
    per_class_gt = Counter()
    confusion = defaultdict(Counter)   # gt -> pred -> count
    latencies = []

    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            total += 1
            gt = rec.get("ground_truth", "unknown")
            pred = rec.get("prediction", "unknown")
            per_class_pred[pred] += 1
            per_class_gt[gt] += 1
            if gt == "unknown":
                unknown_gt += 1
            else:
                confusion[gt][pred] += 1
                # Handle generic binary ground truth matching multiclass predictions
                if gt == pred:
                    correct += 1
                elif gt.lower() == "malicious" and pred.upper() != "BENIGN":
                    correct += 1
                elif gt.lower() == "benign" and pred.upper() == "BENIGN":
                    correct += 1
            if rec.get("batch_infer_ms") is not None:
                latencies.append(rec["batch_infer_ms"])

    print(f"Total flows scored : {total}")
    print(f"Unknown ground truth: {unknown_gt}")
    scored = total - unknown_gt
    if scored > 0:
        print(f"Accuracy (of scored): {correct}/{scored} = {correct/scored:.3f}")
    print("Predictions by class:")
    for k, v in per_class_pred.most_common():
        print(f"  {k:20s} {v}")
    print("Ground truth by class:")
    for k, v in per_class_gt.most_common():
        print(f"  {k:20s} {v}")
    if confusion:
        print("Confusion (rows=ground truth, cols=prediction):")
        preds = sorted({p for row in confusion.values() for p in row})
        header = "  {:15s} ".format("gt \\ pred") + " ".join(f"{p:>10s}" for p in preds)
        print(header)
        for gt in sorted(confusion):
            row = confusion[gt]
            print("  {:15s} ".format(gt) + " ".join(f"{row.get(p, 0):>10d}" for p in preds))
    if latencies:
        avg = sum(latencies) / len(latencies)
        print(f"Avg batch inference latency: {avg:.2f} ms over {len(latencies)} batches")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "logs/alerts.jsonl")
