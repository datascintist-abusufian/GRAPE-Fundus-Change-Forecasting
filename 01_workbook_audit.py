from hashlib import md5
import json
from pathlib import Path
from urllib.request import urlopen

from openpyxl import load_workbook

project = Path(__file__).resolve().parent
report = []
official_hashes = set()

url = "https://api.figshare.com/v2/articles/23674350/versions/1"
try:
    with urlopen(url, timeout=20) as response:
        record = json.load(response)
    for file in record["files"]:
        checksum = file.get("computed_md5") or file.get("supplied_md5")
        report.append(f"FIGSHARE: {file['name']!r} | {file['size']:,} bytes | MD5: {checksum}")
        if checksum:
            official_hashes.add(checksum.lower())
except (OSError, ValueError, KeyError) as error:
    report.append(f"Figshare metadata unavailable: {error}")

paths = sorted(project.glob("VF and clinical information*.xlsx"))
if not paths:
    report.append("No GRAPE workbook found.")

for path in paths:
    checksum = md5(path.read_bytes()).hexdigest()
    match = "Unavailable"
    if official_hashes:
        match = "YES" if checksum in official_hashes else "NO"

    report.extend([
        "",
        f"LOCAL FILE: {path.name!r}",
        f"Size: {path.stat().st_size:,} bytes",
        f"MD5: {checksum}",
        f"Exact match to Figshare v1: {match}",
    ])

    try:
        workbook = load_workbook(path, read_only=True, data_only=True)
        try:
            for sheet in workbook.worksheets:
                report.append(f"\nSHEET: {sheet.title!r}")
                report.append(
                    f"Worksheet dimensions: {sheet.max_row} rows x {sheet.max_column} columns"
                )
                rows = sheet.iter_rows(values_only=True)
                header = next(rows, ())
                columns = [
                    f"{index}={str(value).strip()!r}"
                    for index, value in enumerate(header, start=1)
                    if value is not None and str(value).strip()
                ]
                report.append("Row 1 labels: " + " | ".join(columns))
                records = sum(
                    1 for row in rows
                    if row and row[0] is not None and str(row[0]).strip().isdigit()
                )
                report.append(f"Rows with an integer ID in column A: {records}")
        finally:
            workbook.close()
    except Exception as error:
        report.append(f"Workbook could not be read: {type(error).__name__}: {error}")

output = project / "01_workbook_audit.txt"
output.write_text("\n".join(report) + "\n", encoding="utf-8")
print(f"Audit saved to {output}")
