"""
Verify tail_file yields new lines and survives file rotation.
"""
import os
import sys
import time
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "sensor" / "scripts"))
from watchdog_runner import tail_file

tmp = Path("/tmp/tail_test.log")
if tmp.exists():
    tmp.unlink()
tmp.touch()

def writer():
    time.sleep(0.5)
    with tmp.open("a") as f:
        for i in range(5):
            f.write(f"line-{i}\n")
            f.flush()
            time.sleep(0.1)
    # simulate rotation
    rotated = Path("/tmp/tail_test.log.1")
    if rotated.exists():
        rotated.unlink()
    os.rename(tmp, rotated)
    tmp.touch()
    time.sleep(0.3)
    with tmp.open("a") as f:
        for i in range(3):
            f.write(f"post-rotate-{i}\n")
            f.flush()
            time.sleep(0.1)

t = threading.Thread(target=writer, daemon=True)
t.start()

got = []
gen = tail_file(tmp, poll_interval=0.05)
start = time.time()
for line in gen:
    got.append(line.strip())
    print(f"[tail] {line.strip()}")
    if len(got) >= 8 or time.time() - start > 5:
        break

assert len(got) == 8, f"expected 8 lines, got {len(got)}: {got}"
print("[tail_test] OK")
