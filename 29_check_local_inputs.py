"""Check whether this Windows/project folder matches the analysed input copies.

This checks file bytes only. It does not overwrite inputs or fabricate results.
"""
from pathlib import Path
import hashlib
import json
import sys

root = Path(__file__).resolve().parent
audit = json.loads((root / "29_input_audit.json").read_text(encoding="utf-8"))
status = []
for entry in audit["input_hashes"]:
    file = root / entry["file"]
    if not file.is_file():
        result = "MISSING"
    else:
        h = hashlib.sha256()
        with file.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                h.update(block)
        result = "MATCH" if h.hexdigest() == entry["sha256"] else "DIFFERENT"
    status.append({"file": entry["file"], "status": result})
    print(f"{result:9} {entry['file']}")
(root / "29_local_input_check.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
good = all(r["status"] == "MATCH" for r in status)
print("All local input files match the analysed copies." if good else "Resolve missing/different files before using these results for this folder.")
sys.exit(0 if good else 1)
