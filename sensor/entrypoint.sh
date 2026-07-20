#!/usr/bin/env bash
set -euo pipefail

IFACE="${SENSOR_IFACE:-eth0}"
LOG_DIR="/logs"
BATCH_SIZE="${BATCH_SIZE:-32}"
MAX_WAIT="${MAX_WAIT:-1.0}"

mkdir -p "${LOG_DIR}"
# Zeek writes into its cwd; keep everything under /logs so watchdog + host see it.
cd "${LOG_DIR}"

echo "[sensor] interfaces:"
ip -brief link show || true

echo "[sensor] starting Zeek on ${IFACE}, logs -> ${LOG_DIR}"
zeek -C -i "${IFACE}" /app/zeek/local.zeek &
ZEEK_PID=$!
echo "[sensor] zeek pid=${ZEEK_PID}"

# Clean shutdown of Zeek when this container stops.
term() {
    echo "[sensor] shutting down..."
    kill "${ZEEK_PID}" 2>/dev/null || true
    wait "${ZEEK_PID}" 2>/dev/null || true
    exit 0
}
trap term TERM INT

# Give Zeek a couple of seconds to create conn.log before tailing.
sleep 3

cd /app
exec python3 scripts/watchdog_runner.py \
    --log-dir "${LOG_DIR}" \
    --log-file conn.log \
    --model /app/model/model.onnx \
    --config /app/model/feature_config.json \
    --batch-size "${BATCH_SIZE}" \
    --max-wait "${MAX_WAIT}" \
    --alert-file "${LOG_DIR}/alerts.jsonl" \
    --ground-truth-file "${LOG_DIR}/ground_truth.txt"
