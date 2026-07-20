# NTC PoC — Zeek + ONNX inline detection

Two-container Docker PoC that replays PCAPs into a Zeek sensor, tails
`conn.log`, batches feature vectors through an ONNX model, and writes
JSON alerts. This is the Docker tier of the whiteboard plan
(Docker → VM → real setup).

## Architecture

```
+---------------------------+       shared netns
|      ntc-replay           |  ------------------->  +--------------------------+
|  tcpreplay -> eth0        |                        |    ntc-sensor            |
|  loops PCAPs from /pcaps  |                        |  Zeek -i eth0            |
+---------------------------+                        |    |                     |
                                                     |    v                     |
                                                     |  /logs/conn.log (JSON)   |
                                                     |    |                     |
                                                     |    v                     |
                                                     |  watchdog_runner.py      |
                                                     |    | tail + parse        |
                                                     |    v                     |
                                                     |  preprocessing.py        |
                                                     |    | feature vectors     |
                                                     |    v                     |
                                                     |  ONNX Runtime            |
                                                     |    | predictions         |
                                                     |    v                     |
                                                     |  /logs/alerts.jsonl      |
                                                     +--------------------------+
```

Both containers share one network namespace via `network_mode:
"service:sensor"`. Whatever tcpreplay pushes out of `eth0`, Zeek sees on
the same `eth0`. No macvlan, no promiscuous bridge trickery.

## Quickstart

### 1. Prep your PCAPs

Drop labelled PCAPs into `./pcaps/`, for example:

```
pcaps/
  benign.pcap
  malicious.pcap
  c2_beacon.pcap
```

### 2. Confirm the placeholder model is in place

```bash
ls -la sensor/model/model.onnx
```

If missing:

```bash
make placeholder-model
```

The placeholder is a random linear model. It exists only so the pipeline
runs before you plug in your real trained model.

### 3. Bring up the sensor

```bash
make build
make up
```

`make up` starts both containers and tails the sensor logs. You should
see Zeek startup output, then the watchdog print `[watchdog] tailing
/logs/conn.log`.

### 4. Replay a PCAP with a label

In a second terminal:

```bash
make replay-malicious
```

You'll see `[ALERT]` or `[OK]` lines from the sensor as flows close and
get classified.

### 5. Score results

```bash
make score
```

Prints per-class counts, confusion matrix, and average inference latency
from `logs/alerts.jsonl`.

## Swapping in your real model

Two things need to line up:

1. **Model file**: replace `sensor/model/model.onnx` with your exported
   ONNX file. If your model is a `.pt` (PyTorch) or `.pkl` (sklearn), export it:

   ```python
   # PyTorch
   torch.onnx.export(model, dummy_input, "model.onnx",
                     input_names=["input"], output_names=["probs"],
                     dynamic_axes={"input": {0: "batch"}, "probs": {0: "batch"}})

   # sklearn
   from skl2onnx import to_onnx
   onx = to_onnx(clf, X_train[:1].astype(np.float32))
   with open("model.onnx", "wb") as f:
       f.write(onx.SerializeToString())
   ```

2. **Feature config**: edit `sensor/model/feature_config.json`:
   - `feature_order`: exact names, exact order used at training.
   - `labels`: class names, in the same integer order the model outputs.
   - `normalisation` (optional): per-feature `{mean, std}` if you standardised at training.

Then extend `sensor/scripts/preprocessing.py::derive_features()` to compute
any custom features your model expects. The current version covers ~16 basic
conn.log features. For the 79- or 50-feature NTC schema, plug in the same
feature functions you use offline (e.g. `zeek-flowmeter` output columns,
or your custom Zeek script's log fields).

## Configuration knobs

Set via env vars in `docker-compose.yml` or on the command line:

| Var | Container | Default | Purpose |
|---|---|---|---|
| `SENSOR_IFACE` | sensor | `eth0` | Interface Zeek sniffs |
| `BATCH_SIZE` | sensor | `32` | Flows per inference batch |
| `MAX_WAIT` | sensor | `1.0` | Seconds before flushing a partial batch |
| `PCAP_FILE` | replay | `/pcaps/sample.pcap` | Which PCAP to replay |
| `REPLAY_IFACE` | replay | `eth0` | Interface tcpreplay writes to |
| `REPLAY_SPEED` | replay | `1` | Multiplier over original packet timing |
| `REPLAY_LOOP` | replay | `0` | 0=loop forever, 1=single pass |
| `GROUND_TRUTH` | replay | `unknown` | Label written to `/logs/ground_truth.txt` |

## Troubleshooting

**Zeek starts but `conn.log` never appears.** Usually means no packets are
being seen. Check inside the sensor container:

```bash
docker compose exec sensor tcpdump -i eth0 -c 5
```

If tcpdump also sees nothing, the shared netns isn't wired correctly.
Confirm `network_mode: "service:sensor"` on the replay service and that
you're using `docker compose` v2+.

**`conn.log` has rows but watchdog prints nothing.** Zeek's `use_json = T`
must be set (it is by default in `local.zeek`). Check:

```bash
docker compose exec sensor head -1 /logs/conn.log
```

If the first line is TSV (`#separator ...`) instead of a JSON object,
`local.zeek` isn't being loaded. Verify the volume mount.

**Long delay before first alert.** Zeek only emits a `conn.log` row when
a flow ends or hits `Conn::inactivity_timeout`. `local.zeek` sets that to
30 seconds for the PoC. For long-lived flows (C2 tunnels, video calls)
consider a per-interval logging approach with a custom Zeek script.

**Model input shape mismatch.** ONNX Runtime will error with something
like `Invalid rank for input`. Confirm `feature_order` length matches the
model's first input dim.

**Packet loss under high load.** Check `/logs/capture_loss.log` and
`/logs/stats.log`. Non-zero loss means either the sensor CPU is starved
or the interface buffer is too small. Options: PF_RING, AF_PACKET fanout,
or split Zeek into workers.

## Files

- `docker-compose.yml` — orchestration
- `replay/` — tcpreplay container
- `sensor/` — Zeek + Python inference container
  - `zeek/local.zeek` — Zeek policy (JSON logs, 30s inactivity)
  - `scripts/watchdog_runner.py` — tail + batch + inference loop
  - `scripts/preprocessing.py` — Zeek row -> feature vector
  - `model/feature_config.json` — feature order, labels, normalisation
  - `model/model.onnx` — the model (placeholder or real)
- `logs/` — shared volume; conn.log, alerts.jsonl, ground_truth.txt land here
- `pcaps/` — drop your PCAPs here
- `smoke_test.py` — offline pipeline sanity check
- `tail_test.py` — verify rotation-aware tailer
- `score_alerts.py` — post-hoc accuracy scorer

## What "attack happens" looks like end-to-end

1. Replay pushes malicious PCAP onto shared `eth0`.
2. Zeek observes packets, writes conn.log row on flow close (usually within 30s).
3. Watchdog tails the new JSON line within ~200ms.
4. Preprocessing turns the row into a fixed-length numeric vector.
5. Batcher waits for `BATCH_SIZE` flows or `MAX_WAIT` seconds, then runs inference.
6. Prediction printed to console AND appended to `logs/alerts.jsonl`.

Detection only, not blocking. This is an IDS, not an IPS.
