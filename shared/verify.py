"""Verify the shared archive with Python 3, without installing any packages."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

root = Path(__file__).resolve().parent
for name, expected in json.loads((root / "checksums.json").read_text()).items():
    actual = hashlib.sha256((root / name).read_bytes()).hexdigest()
    if expected != actual:
        raise SystemExit(f"Checksum mismatch: {name}")
with (root / "papers.csv").open(encoding="utf-8", newline="") as f:
    rows = list(csv.DictReader(f))
ids = [r["paper_id"] for r in rows]
if ids != json.loads((root / "embedding_ids.json").read_text()) or len(set(ids)) != 100:
    raise SystemExit("Paper IDs do not match embedding row order.")
if sorted(Counter(r["topic"] for r in rows).values()) != [20] * 5:
    raise SystemExit("Expected 20 papers in each of five topics.")
demo = json.loads((root / "example_return.json").read_text())["paper_ids"]
if len(set(demo)) != 5 or not set(demo).issubset(ids):
    raise SystemExit("Invalid sample handoff.")
print("PASS: shared files match their hashes, 100 unique papers, 5 balanced topics, 5 valid demo IDs.")
