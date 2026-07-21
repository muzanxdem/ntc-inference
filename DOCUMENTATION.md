# NTC PoC — Full Documentation

Zeek + ONNX inline network-threat-classification proof-of-concept.

This document is the complete reference for the PoC: what it is, how the
pieces fit together, how to run it, the exact feature/model contract, the
configuration surface, and the known limitations. For the short "just get
it running" version, see [`README.md`](README.md).

---

## 1. What this is

A two-container Docker rig that turns **captured network traffic (PCAP)**
into **per-flow threat classifications**. It exists to validate an
end-to-end detection pipeline —

```
PCAP → live packet replay → Zeek flow summarisation → feature engineering → ONNX inference → JSON alerts
```

— on a laptop, before promoting the same design to a VM and then to a real
tap/SPAN deployment. It is the **Docker tier** of a Docker → VM → real-setup
plan.

It is **detection only (IDS), not blocking (IPS)**. It observes and labels
traffic; it never drops or modifies packets.

### Key properties

| Property | Value |
|---|---|
| Traffic source | PCAP files replayed as live packets (`tcpreplay`) |
| Flow engine | Zeek LTS, JSON `conn.log` |
| Feature vector | 46 features derived from `conn.log` (see §6) |
| Model | ONNX, input `[batch, 46]` → output `[batch, 9]` (9 classes) |
| Inference | ONNX Runtime, CPU, micro-batched |
| Output | `logs/alerts.jsonl` (one JSON record per flow) |
| Label taxonomy | CIC-IDS2017-style (BENIGN + 8 attack classes) |

---

## 2. Architecture

Both containers share **one network namespace** via
`network_mode: "service:sensor"`. The `replay` container has no network
stack of its own — its `eth0` *is* the sensor's `eth0`. So whatever
`tcpreplay` injects onto `eth0`, Zeek sniffs on the same `eth0`. No macvlan,
no bridge mirroring, no promiscuous trickery.

```
+---------------------------+       shared netns        +--------------------------+
|      ntc-replay           |  ---------------------->  |    ntc-sensor            |
|  tcpreplay -> eth0        |   (same eth0 interface)   |  zeek -C -i eth0         |
|  replays PCAPs from       |                           |    |                     |
|  /pcaps                   |                           |    v                     |
+---------------------------+                           |  /logs/conn.log (JSON)   |
                                                        |    |  tail (~200ms)      |
      ./pcaps  (bind mount, ro)                         |    v                     |
      ./logs   (bind mount, rw, shared) <-------------- |  watchdog_runner.py      |
                                                        |    |  parse + featurise  |
                                                        |    v                     |
                                                        |  zeeknlp feature vector  |
                                                        |    |  batch (size/time)  |
                                                        |    v                     |
                                                        |  ONNX Runtime            |
                                                        |    |  predictions        |
                                                        |    v                     |
                                                        |  /logs/alerts.jsonl      |
                                                        +--------------------------+
```

### Why replay instead of `zeek -r file.pcap`?

Reading a PCAP offline (`zeek -r`) would be simpler, but replaying as live
packets exercises the **live-capture code path** — the same timeouts, flow
state machine, and history-string logic Zeek uses against a real tap. That
makes the PoC a faithful rehearsal of production behaviour, not just an
offline batch job. (Trade-off: flow timers run on wall-clock, not packet
time — see §11.)

---

## 3. Repository layout

```
ntc-poc/
├── docker-compose.yml            # Orchestration: sensor + replay, shared netns
├── Makefile                      # build / up / down / replay-* / score / smoke / clean
├── README.md                     # Quickstart
├── DOCUMENTATION.md              # This file
│
├── replay/                       # Traffic-source container
│   ├── Dockerfile                #   debian-slim + tcpreplay + iproute2 + tcpdump
│   └── entrypoint.sh             #   waits 8s, writes ground_truth.txt, runs tcpreplay
│
├── sensor/                       # Zeek + inference container
│   ├── Dockerfile                #   zeek/zeek:lts + python venv (onnxruntime, numpy, pandas)
│   ├── entrypoint.sh             #   starts Zeek, then the watchdog runner
│   ├── zeek/
│   │   └── local.zeek            #   Zeek policy: JSON logs, 1s flush, 1h rotation
│   ├── scripts/
│   │   ├── watchdog_runner.py    #   tail + batch + ONNX inference loop (main process)
│   │   ├── preprocessing.py      #   parse conn.log JSON row -> feature vector
│   │   └── zeeknlp/              #   shared feature-engineering package
│   │       ├── feature_engineering.py  # conn.log row -> 46-dim vector (the real logic)
│   │       ├── log_parser.py            # conn.log file parser (offline use)
│   │       ├── preprocessing.py         # offline preprocessing helpers
│   │       ├── cnn_torch.py             # PyTorch CNN model definition (training side)
│   │       └── utils.py
│   └── model/
│       ├── model.onnx            #   the classifier (weights in model.onnx.data)
│       ├── model.onnx.data       #   external tensor data for model.onnx
│       ├── feature_config.json   #   feature_order + labels + normalisation
│       └── build_placeholder_model.py  # regenerate a random stub model
│
├── pcaps/                        # Drop PCAPs here (bind-mounted ro into replay)
├── logs/                         # Shared volume: conn.log, alerts.jsonl, ground_truth.txt, ...
│
├── score_alerts.py               # Post-hoc accuracy / confusion matrix from alerts.jsonl
├── smoke_test.py                 # Offline pipeline sanity check (no Docker)
└── tail_test.py                  # Rotation-aware tailer test
```

---

## 4. End-to-end data flow

1. **Replay** (`replay/entrypoint.sh`) waits 8s for Zeek to come up, writes
   the `GROUND_TRUTH` label to `/logs/ground_truth.txt`, then runs
   `tcpreplay --intf1=eth0 --multiplier=$REPLAY_SPEED` on the chosen PCAP.
   Packets are injected onto `eth0` at Layer 2.

2. **Zeek** (`sensor/entrypoint.sh` → `zeek -C -i eth0 /app/zeek/local.zeek`)
   sniffs `eth0`, reconstructs flows, and writes a JSON row to
   `/logs/conn.log` **when each flow closes** (FIN/RST or inactivity
   timeout). `local.zeek` forces JSON output and a 1-second flush so rows
   hit disk near-real-time. `-C` disables checksum validation (needed
   because replayed/offloaded packets often have bad checksums).

3. **Watchdog** (`watchdog_runner.py`) tails `/logs/conn.log` (seeking to
   end at startup, so only *new* flows are processed; rotation- and
   truncation-aware). For each new line:
   - `preprocessing.parse_zeek_json_line()` parses JSON and normalises
     Zeek's `-` / `(empty)` sentinels to `None`.
   - `preprocessing.extract_features()` calls
     `zeeknlp.feature_engineering.engineer_features()` to build the 46-dim
     vector, reorders it to match `feature_config.json["feature_order"]`,
     and applies optional per-feature standardisation.

4. **Batching**: vectors accumulate until `BATCH_SIZE` flows *or* `MAX_WAIT`
   seconds elapse, whichever comes first, then the batch is fed to ONNX
   Runtime in one `session.run()`.

5. **Prediction**: for each flow the argmax class becomes the label;
   confidence is either the softmax probability (if outputs already sum to
   ~1) or a softmax computed on logits. Each result is printed to the
   console and appended to `/logs/alerts.jsonl`.

6. **Scoring** (optional, `score_alerts.py`) reads `alerts.jsonl` and prints
   per-class counts, a confusion matrix, and average inference latency —
   only meaningful when you replayed a PCAP with a known `GROUND_TRUTH`.

---

## 5. Components in detail

### 5.1 `docker-compose.yml`
- **sensor**: builds `./sensor`, `NET_ADMIN`/`NET_RAW` caps, mounts
  `model/`, `zeek/`, `scripts/` read-only and `./logs` read-write.
  `restart: unless-stopped`.
- **replay**: builds `./replay`, `network_mode: "service:sensor"` (shared
  netns), `depends_on: sensor`. Mounts `./pcaps` ro and `./logs` rw.
- Env vars (`PCAP_FILE`, `GROUND_TRUTH`, `REPLAY_SPEED`, `REPLAY_LOOP`) are
  overridable from the shell — see §7.

### 5.2 `sensor/zeek/local.zeek`
- `LogAscii::use_json = T` — every log stream emits one JSON object per
  line (stable parsing, no TSV header drift).
- `Log::flush_interval = 1 sec` — push writes to disk fast for near-real-time
  tailing.
- `Log::default_rotation_interval = 1 hr` — hourly rotation (the watchdog
  handles it).
- `Conn::inactivity_timeout` override is present but **commented out**, so
  the Zeek default (5 min) applies. See §11 for why this matters.

> Note: Zeek also emits `dns.log`, `http.log`, `ssl.log`, `weird.log`, etc.
> as a side effect of its default scripts. **This PoC reads only
> `conn.log`.** The other logs are not inputs to the model.

### 5.3 `watchdog_runner.py` (the main process)
- `tail_file()` — generator that yields appended lines, handling inode
  change (rotation) and truncation.
- Loads the ONNX model, warms it up with a zero batch, then runs the
  tail → featurise → batch → infer → log loop.
- Tracks running stats (`total_flows`, correct/wrong vs ground truth).
- CLI flags: `--log-dir`, `--log-file` (default `conn.log`), `--model`,
  `--config`, `--batch-size`, `--max-wait`, `--alert-file`,
  `--ground-truth-file`.

### 5.4 `preprocessing.py` + `zeeknlp/feature_engineering.py`
- `preprocessing.py` is a thin adapter: parse JSON, delegate to
  `engineer_features()`, then reorder + standardise per config.
- `feature_engineering.py` holds the real logic — the "CICFlowMeter
  equivalent" for Zeek conn.log. It is deterministic and dependency-light
  (numpy only). See §6 for the exact feature set.
- A row is **skipped** (returns `None`) if both `duration` and `orig_bytes`
  are missing — i.e. a flow with no usable metrics.

### 5.5 Model (`sensor/model/`)
- `model.onnx` + `model.onnx.data`: the trained classifier. Weights are
  stored externally (`.data`) — **both files must ship together**.
- Contract (verified): input `input` shape `[batch_size, 46]` float32,
  output `output` shape `[batch_size, 9]` float32.
- `feature_config.json`: the source of truth for feature order, labels, and
  normalisation (see §7.2).
- `build_placeholder_model.py`: regenerates a *random* linear stub matching
  the config schema — for bringing the pipeline up before a real model
  exists. Not a detector.
- `zeeknlp/cnn_torch.py`: the PyTorch model definition used to train and
  export the real ONNX (training happens offline, outside this repo's
  runtime path).

### 5.6 `replay/entrypoint.sh`
- Validates the PCAP exists, writes ground truth, prints interfaces, then
  `exec`s `tcpreplay`. `REPLAY_LOOP=0` loops forever (`--loop=0`);
  `REPLAY_LOOP=1` is a single pass.

---

## 6. Feature schema (46 features)

Produced by `zeeknlp.feature_engineering.engineer_features()`, in this exact
order. `feature_config.json["feature_order"]` must match this list (and the
model's input dimension) exactly.

### Numeric (16) — indices 0–15
| # | Name | Meaning |
|---|---|---|
| 0 | `duration` | Flow duration (s) |
| 1 | `orig_bytes` | Application bytes sent by originator |
| 2 | `resp_bytes` | Application bytes sent by responder |
| 3 | `total_bytes` | `orig_bytes + resp_bytes` |
| 4 | `orig_pkts` | Packets from originator |
| 5 | `resp_pkts` | Packets from responder |
| 6 | `total_pkts` | `orig_pkts + resp_pkts` |
| 7 | `orig_ip_bytes` | IP-layer bytes from originator |
| 8 | `resp_ip_bytes` | IP-layer bytes from responder |
| 9 | `bytes_per_second` | `total_bytes / duration` (duration floored at 1s) |
| 10 | `pkts_per_second` | `total_pkts / duration` |
| 11 | `bytes_per_pkt` | `total_bytes / total_pkts` |
| 12 | `orig_bytes_ratio` | `orig_bytes / total_bytes` (0.5 if none) |
| 13 | `orig_pkts_ratio` | `orig_pkts / total_pkts` (0.5 if none) |
| 14 | `orig_ip_bytes_ratio` | `orig_ip_bytes / total_ip_bytes` (0.5 if none) |
| 15 | `missed_bytes` | Bytes Zeek knows it missed (gaps) |

### Categorical one-hot (17) — indices 16–32
- `proto_0..3` (4): tcp=0, udp=1, icmp=2, other=3
- `service_0..4` (5): http=0, dns=1, ssl=2, ssh=3, other/empty=4
- `conn_state_0..7` (8): SF=0, S0=1, S1=2, REJ=3, S2=4, S3=5, RSTO=6, other=7

### TCP history flags (13) — indices 33–45
One-hot presence of each character in Zeek's `history` string:
`hist_S` (SYN), `hist_A` (ACK), `hist_F` (FIN), `hist_R` (RST),
`hist_P` (PSH), `hist_U` (URG), `hist_D` (data no-ack), `hist_d` (data
w/ack), `hist_H` (SYN+ACK), `hist_I` (ICMP), `hist_C` (checksum error),
`hist_T` (retransmit), `hist_W` (window update).

**Total: 16 + 4 + 5 + 8 + 13 = 46.**

### Label taxonomy (9 classes)
From `feature_config.json["labels"]` (CIC-IDS2017 style):
`BENIGN`, `DoS GoldenEye`, `DoS Hulk`, `DoS Slowhttptest`, `DoS slowloris`,
`PortScan`, `SSH-Patator`, `Web Attack – Brute Force`, `Web Attack – XSS`.

---

## 7. Configuration reference

### 7.1 Environment variables (`docker-compose.yml`, shell-overridable)

| Var | Container | Default | Purpose |
|---|---|---|---|
| `SENSOR_IFACE` | sensor | `eth0` | Interface Zeek sniffs |
| `BATCH_SIZE` | sensor | `32` | Flows per inference batch |
| `MAX_WAIT` | sensor | `1.0` | Seconds before flushing a partial batch |
| `PCAP_FILE` | replay | `/pcaps/sample.pcap` | Which PCAP to replay |
| `REPLAY_IFACE` | replay | `eth0` | Interface tcpreplay writes to |
| `REPLAY_SPEED` | replay | `1` | tcpreplay multiplier (1=real time, 500=500×) |
| `REPLAY_LOOP` | replay | `0` | 0=loop forever, 1=single pass |
| `GROUND_TRUTH` | replay | `unknown` | Label written to `ground_truth.txt` for scoring |

`REPLAY_SPEED`, `REPLAY_LOOP`, `PCAP_FILE`, and `GROUND_TRUTH` interpolate
from the shell, e.g.:

```bash
REPLAY_SPEED=500 PCAP_FILE=/pcaps/my.pcap GROUND_TRUTH=benign \
  docker compose run --rm replay
```

### 7.2 `feature_config.json`

| Key | Meaning |
|---|---|
| `feature_order` | Exact names + order used at training. Length **must** equal the model's input dim (46). |
| `labels` | Class names in the same integer order the model outputs. |
| `normalisation` | Optional per-feature `{mean, std}` for standardisation. Applied as `(x - mean) / std` at inference. |

To swap in your own model, update all three so they line up with how the
model was trained. If `feature_order` length ≠ model input dim, ONNX Runtime
errors with "Invalid rank for input" / a shape mismatch.

---

## 8. Running it

### Prerequisites
- Docker + Docker Compose v2+.
- One or more PCAPs in `./pcaps/`.
- `sensor/model/model.onnx` (+ `.onnx.data`) present. If missing, generate a
  stub: `make placeholder-model`.

### Standard run

```bash
# 1. Build images
make build

# 2. Start the sensor (Zeek + watchdog). `make up` also tails sensor logs.
make up
#    Wait for the watchdog to be tailing conn.log before replaying.

# 3. In another terminal, replay a PCAP with a label.
#    NOTE: the built-in `make replay-*` targets reference benign.pcap /
#    malicious.pcap, which may not exist in your ./pcaps. Run replay
#    directly with the file you actually have:
REPLAY_SPEED=500 REPLAY_LOOP=1 \
  PCAP_FILE=/pcaps/<your.pcap> GROUND_TRUTH=<benign|malicious|unknown> \
  docker compose run --rm replay

# 4. Watch classifications
docker compose logs -f sensor    # [OK] / [ALERT] lines

# 5. Score (only meaningful if GROUND_TRUTH was a real label)
make score

# 6. Tear down
make down
```

### Speed & timing notes
- The default `REPLAY_SPEED=1` replays at **original timing** — a 57-minute
  capture takes 57 real minutes. Set `REPLAY_SPEED` high (e.g. `500`) for a
  fast smoke test.
- Zeek emits a `conn.log` row only when a flow **closes**. Cleanly-closed
  TCP flows (FIN/RST) appear quickly; flows without a clean close wait for
  the inactivity timeout (Zeek default 5 min, wall-clock) — so not all flows
  appear immediately after a fast replay. See §11.
- `make clean` wipes `logs/*.log`, `alerts.jsonl`, and `ground_truth.txt`.
  Run it before a fresh test so old state doesn't pollute scoring — the log
  volume is shared and appended to across runs.

### Makefile targets
| Target | Action |
|---|---|
| `make build` | `docker compose build` |
| `make up` | start containers detached + tail sensor logs |
| `make down` | stop and remove containers |
| `make logs` | tail sensor logs |
| `make replay-benign` | replay `/pcaps/benign.pcap` as `benign` (⚠ file may not exist) |
| `make replay-malicious` | replay `/pcaps/malicious.pcap` as `malicious` (⚠ file may not exist) |
| `make score` | run `score_alerts.py logs/alerts.jsonl` |
| `make smoke` | offline pipeline sanity check |
| `make placeholder-model` | regenerate the random stub model |
| `make clean` | delete logs + alerts + ground_truth |

---

## 9. Output format

### Console (per flow)
```
[OK]    uid=CCMhk0... src=192.168.100.172:5353 dst=224.0.0.251:5353 proto=udp pred=BENIGN conf=1.000 gt=benign MATCH infer=0.2ms
[ALERT] uid=...        src=...                   dst=...              proto=tcp pred=DoS Hulk conf=0.981 gt=malicious MATCH infer=0.3ms
```
`verdict` is `OK` when the predicted label is `BENIGN` (case-insensitive),
`ALERT` otherwise.

### `logs/alerts.jsonl` (one JSON object per flow)
```json
{
  "ts": "2026-07-20T08:39:52.211548+00:00",
  "uid": "CCMhk0339G1NdvRMc4",
  "src_ip": "192.168.100.172", "src_port": 5353,
  "dst_ip": "224.0.0.251",    "dst_port": 5353,
  "proto": "udp", "service": "dns", "duration": 5.41,
  "prediction": "BENIGN", "confidence": 1.0,
  "ground_truth": "benign", "verdict": "OK",
  "batch_infer_ms": 0.24
}
```

### `score_alerts.py` output
Total flows, unknown-ground-truth count, accuracy of scored flows, per-class
prediction and ground-truth counts, a confusion matrix (rows=ground truth,
cols=prediction), and average batch inference latency. It treats a generic
`malicious` ground truth as correct against *any* non-BENIGN prediction, so
you can score binary-labelled PCAPs against the multiclass model.

---

## 10. Troubleshooting

| Symptom | Likely cause / fix |
|---|---|
| Zeek starts but `conn.log` never appears | No packets seen. `docker compose exec sensor tcpdump -i eth0 -c 5`. If tcpdump also sees nothing, the shared netns isn't wired — confirm `network_mode: "service:sensor"` and Compose v2+. |
| `conn.log` has rows but watchdog prints nothing | The `[watchdog]` prints may just be buffered (non-TTY). Confirm the process is alive: `docker compose exec sensor ps aux \| grep watchdog`. Check `alerts.jsonl` is growing. |
| First line of `conn.log` is `#separator ...` (TSV) | `local.zeek` (JSON mode) isn't loaded — verify the `./sensor/zeek` volume mount. |
| Long delay before first alert | Flows only log on close/inactivity-timeout (Zeek default 5 min). Uncomment `Conn::inactivity_timeout` in `local.zeek` to shorten. |
| `Invalid rank for input` / shape error | `feature_order` length ≠ model input dim (must be 46). |
| `tcpreplay ... snaplen of 96 bytes` warning | The PCAP was captured with truncated packets (headers only). Flows still form, but payload-derived byte counts under-count. Recapture with full snaplen for accurate features. |
| `Unable to process unsupported DLT type` warning | tcpreplay note about non-flow packets; harmless for this PoC. |
| Packet loss under load | Check `/logs/capture_loss.log` and `/logs/stats.log`. Non-zero loss → CPU starved or buffer too small; consider PF_RING / AF_PACKET fanout / Zeek workers. |

---

## 11. Known limitations

- **conn.log only.** Rich protocol context (`http.log` URLs, `dns.log`
  queries, `weird.log` anomalies) is written by Zeek but not used. Folding
  it in (join by shared `uid`) would help web-attack / C2 detection.
- **Wall-clock flow timers vs replay speed.** In live mode Zeek's inactivity
  timeout runs on wall-clock, not packet timestamps. Under a fast replay
  (`REPLAY_SPEED=500`), a capture spanning an hour of packet time is injected
  in seconds, but flows without a clean close still wait the real 5-minute
  wall-clock timeout before logging. Result: after a fast replay you see
  cleanly-closed flows immediately and the rest trickle out (or only on Zeek
  shutdown).
- **Snaplen-truncated captures.** Payload byte counts are inaccurate for
  captures taken with a small snaplen (e.g. 96). Header-derived features
  (`*_ip_bytes`, packet counts) remain valid.
- **Domain shift.** The model was trained on CIC-IDS2017-style data.
  Predictions on arbitrary real-world traffic are indicative at best — treat
  them as a pipeline smoke test, not a verdict.
- **Shared, append-only log volume.** `alerts.jsonl` accumulates across runs
  until `make clean`. Scoring without cleaning mixes runs together.
- **Not an IPS.** No blocking, no inline enforcement.

---

## 12. Recent fixes

Two defects were found and fixed while validating the pipeline:

1. **`REPLAY_SPEED` / `REPLAY_LOOP` were hardcoded** in `docker-compose.yml`
   (`REPLAY_SPEED: "1"`), so shell overrides were ignored and every replay
   ran at real time. Changed to `${REPLAY_SPEED:-1}` / `${REPLAY_LOOP:-0}`
   so the documented env overrides actually take effect.

2. **Verdict case-sensitivity bug** in `watchdog_runner.py`. The check was
   `verdict = "ALERT" if pred_label != "benign" else "OK"`, but the config
   label is uppercase `BENIGN` — so every benign flow was wrongly tagged
   `ALERT`. Changed to `verdict = "OK" if pred_label.upper() == "BENIGN"
   else "ALERT"`.

---

## 13. Swapping in a real model

1. **Export to ONNX** (with a dynamic batch axis):
   ```python
   # PyTorch
   torch.onnx.export(model, dummy_input, "model.onnx",
                     input_names=["input"], output_names=["probs"],
                     dynamic_axes={"input": {0: "batch"}, "probs": {0: "batch"}})

   # sklearn
   from skl2onnx import to_onnx
   onx = to_onnx(clf, X_train[:1].astype(np.float32))
   open("model.onnx", "wb").write(onx.SerializeToString())
   ```
2. Drop `model.onnx` (+ any `.onnx.data`) into `sensor/model/`.
3. Update `feature_config.json`: `feature_order` (names + order used at
   training), `labels` (class order the model outputs), and optional
   `normalisation`.
4. If your model needs features beyond the current 46, extend
   `zeeknlp/feature_engineering.py` (and, for protocol context, join in
   `http.log` / `dns.log` fields by `uid`).
5. Restart the sensor (`docker compose up -d --force-recreate sensor`).
   Scripts are bind-mounted, so code edits take effect on restart without a
   rebuild; a Dockerfile/dependency change needs `--build`.

---

## 14. Testing

- `make smoke` (`smoke_test.py`) — offline sanity check of the
  parse → featurise → infer path without Docker.
- `tail_test.py` — verifies the rotation-aware tailer handles file rotation
  and truncation.
- Live end-to-end check: `make clean && make up`, replay a known PCAP at high
  speed, then confirm `alerts.jsonl` grows and verdicts are sane.
