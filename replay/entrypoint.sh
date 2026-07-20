#!/usr/bin/env bash
set -euo pipefail

PCAP="${PCAP_FILE:-/pcaps/sample.pcap}"
IFACE="${REPLAY_IFACE:-eth0}"
SPEED="${REPLAY_SPEED:-1}"
LOOP="${REPLAY_LOOP:-0}"
GT="${GROUND_TRUTH:-unknown}"

echo "[replay] waiting 8s for sensor to bring up Zeek..."
sleep 8

if [[ ! -f "${PCAP}" ]]; then
    echo "[replay] ERROR: pcap not found at ${PCAP}"
    echo "[replay] available files in /pcaps:"
    ls -la /pcaps || true
    exit 1
fi

# Write ground truth label so the inference side can score accuracy.
mkdir -p /logs
echo "${GT}" > /logs/ground_truth.txt
echo "[replay] ground truth label set to: ${GT}"

echo "[replay] interface list:"
ip -brief link show || true

echo "[replay] replaying ${PCAP} on ${IFACE} at x${SPEED} (loop=${LOOP})"

if [[ "${LOOP}" == "0" ]]; then
    exec tcpreplay --intf1="${IFACE}" --multiplier="${SPEED}" --loop=0 "${PCAP}"
else
    exec tcpreplay --intf1="${IFACE}" --multiplier="${SPEED}" "${PCAP}"
fi
