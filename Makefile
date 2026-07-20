.PHONY: build up down logs replay-benign replay-malicious score smoke clean

build:
	docker compose build

up:
	docker compose up -d
	docker compose logs -f sensor

down:
	docker compose down

logs:
	docker compose logs -f sensor

# Replay a specific PCAP with a specific ground truth label.
replay-benign:
	PCAP_FILE=/pcaps/benign.pcap GROUND_TRUTH=benign docker compose up -d replay
	docker compose logs -f replay

replay-malicious:
	PCAP_FILE=/pcaps/malicious.pcap GROUND_TRUTH=malicious docker compose up -d replay
	docker compose logs -f replay

# Score the alerts collected so far.
score:
	python3 score_alerts.py logs/alerts.jsonl

# Local sanity check without Docker.
smoke:
	python3 smoke_test.py

# Rebuild the placeholder ONNX (only needed once, or when config changes).
placeholder-model:
	python3 sensor/model/build_placeholder_model.py

clean:
	rm -f logs/*.log logs/alerts.jsonl logs/ground_truth.txt
