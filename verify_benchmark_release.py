"""Verify the versioned source/table snapshot without fitting any model."""
from pathlib import Path
import csv
import hashlib
ROOT=Path(__file__).resolve().parent
with (ROOT/"BENCHMARK_SOURCE_SHA256.csv").open(encoding="utf-8",newline="") as handle:
    rows=list(csv.DictReader(handle))
for row in rows:
    path=ROOT/row["path"]
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=row["sha256"]:
        raise SystemExit("Missing or changed release artifact: "+row["path"])
    if path.suffix==".py":
        compile(path.read_text(encoding="utf-8-sig"),str(path),"exec")
print(f"PASS: {len(rows)} source/document/table artifacts match the release manifest.")
print("No model was fitted and no clinical validation was performed by this integrity check.")
