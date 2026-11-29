from collections import Counter, defaultdict
from hashlib import md5
from io import BytesIO
import json
from math import isfinite
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

from openpyxl import load_workbook

project = Path(__file__).resolve().parent
destination = project / "GRAPE_official_v1.xlsx"
report_path = project / "02_verify_grape_visits.txt"
expected_md5 = "8ae16188a7a5fe5b16582a6bb667d797"
expected_size = 444929
report = []


def read_url(url):
    with urlopen(url, timeout=30) as response:
        return response.read()


def verify(data):
    if len(data) != expected_size or md5(data).hexdigest() != expected_md5:
        raise ValueError("Workbook size or MD5 does not match official Figshare v1.")
    with ZipFile(BytesIO(data)) as archive:
        bad_file = archive.testzip()
        if bad_file:
            raise ValueError(f"Unreadable workbook member: {bad_file}")


def integer(value):
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return int(number) if isfinite(number) and number.is_integer() else None


def eye_rows(sheet, rejected):
    # Recover identifiers only from explicit vertical Excel merges.
    merged_ids = {}
    for region in sheet.merged_cells.ranges:
        if region.min_col == region.max_col and region.min_col in (1, 2):
            value = sheet.cell(region.min_row, region.min_col).value
            for row_number in range(region.min_row + 1, region.max_row + 1):
                merged_ids[row_number, region.min_col] = value

    for row_number, row in enumerate(sheet.values, start=1):
        if not any(value is not None for value in row[2:]):
            continue
        subject = integer(row[0] if row[0] is not None else merged_ids.get((row_number, 1)))
        side_value = row[1] if row[1] is not None else merged_ids.get((row_number, 2))
        side = str(side_value).strip().upper()
        if subject is None or subject <= 0 or side not in {"OD", "OS"}:
            rejected[sheet.title] += 1
            continue
        yield (subject, side), row


def audit():
    if destination.exists():
        verify(destination.read_bytes())
    else:
        url = "https://api.figshare.com/v2/articles/23674350/versions/1"
        record = json.loads(read_url(url))
        entry = next(
            file for file in record["files"]
            if file["name"] == "VF and clinical information.xlsx"
        )
        data = read_url(entry["download_url"])
        verify(data)
        destination.write_bytes(data)

    report.append(f"Verified official workbook: {destination.name}")
    report.append(f"Size: {expected_size:,} bytes | MD5: {expected_md5}")

    workbook = load_workbook(destination, data_only=True)
    try:
        baseline = workbook["Baseline"]
        followup = workbook["Follow-up"]
        report.append(f"Follow-up columns A–D: {[followup.cell(1, c).value for c in range(1, 5)]}")

        rejected = Counter()
        baseline_counts = Counter(eye for eye, _ in eye_rows(baseline, rejected))
        visits = defaultdict(list)
        visit_numbers = Counter()
        invalid_visits = 0

        for eye, row in eye_rows(followup, rejected):
            visit = integer(row[2])
            try:
                interval = float(row[3])
            except (TypeError, ValueError):
                interval = float("nan")
            if visit is None or not isfinite(interval) or interval < 0:
                invalid_visits += 1
                continue
            visits[eye].append((visit, interval))
            visit_numbers[visit] += 1

        matched = set(baseline_counts) & set(visits)
        by_followups = Counter()
        duplicate_visit_eyes = 0
        nonincreasing_interval_eyes = 0
        candidate_eyes = set()

        for eye in matched:
            ordered = sorted(visits[eye])
            numbers = [number for number, _ in ordered]
            intervals = [interval for _, interval in ordered]
            if len(numbers) != len(set(numbers)):
                duplicate_visit_eyes += 1
                continue
            by_followups[len(ordered)] += 1
            if any(later <= earlier for earlier, later in zip(intervals, intervals[1:])):
                nonincreasing_interval_eyes += 1
            if baseline_counts[eye] == 1 and len(ordered) >= 3:
                candidate_eyes.add(eye)

        report.extend([
            f"Baseline eyes: {len(baseline_counts)}",
            f"Baseline patients: {len({patient for patient, _ in baseline_counts})}",
            f"Duplicate baseline eye keys: {sum(n > 1 for n in baseline_counts.values())}",
            f"Follow-up rows with valid eye key, visit and interval: {sum(visit_numbers.values())}",
            f"Follow-up rows with unreadable visit or interval: {invalid_visits}",
            f"Rows without recognised eye key, including headers: {dict(rejected)}",
            f"Follow-up visit number counts: {dict(sorted(visit_numbers.items()))}",
            f"Eyes with follow-up but no baseline match: {len(set(visits) - set(baseline_counts))}",
            f"Matched eyes with duplicate follow-up visit numbers: {duplicate_visit_eyes}",
            f"Matched eyes with non-increasing raw intervals: {nonincreasing_interval_eyes}",
            f"Matched eyes by valid follow-up count: {dict(sorted(by_followups.items()))}",
            f"Candidate eyes with baseline plus at least 3 follow-ups: {len(candidate_eyes)}",
            f"Candidate patients: {len({patient for patient, _ in candidate_eyes})}",
        ])
    finally:
        workbook.close()


try:
    audit()
except Exception as error:
    report.append(f"ERROR: {type(error).__name__}: {error}")
    raise
finally:
    report_path.write_text("\n".join(report) + "\n", encoding="utf-8")

