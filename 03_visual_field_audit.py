from collections import Counter, defaultdict
from hashlib import md5
from math import isfinite
from pathlib import Path
from statistics import median

from openpyxl import load_workbook

project = Path(__file__).resolve().parent
source = project / "GRAPE_official_v1.xlsx"
output = project / "03_visual_field_audit.txt"
report = []


def number(value):
    if isinstance(value, bool):
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if isfinite(value) else None


def read_records(sheet, field_start):
    merged_ids = {}
    for region in sheet.merged_cells.ranges:
        if region.min_col == region.max_col and region.min_col in (1, 2):
            value = sheet.cell(region.min_row, region.min_col).value
            for row in range(region.min_row + 1, region.max_row + 1):
                merged_ids[row, region.min_col] = value

    for row_index, row in enumerate(sheet.values, start=1):
        subject = number(row[0] if row[0] is not None else merged_ids.get((row_index, 1)))
        side = str(row[1] if row[1] is not None else merged_ids.get((row_index, 2)))
        side = side.strip().upper()
        if subject is None or subject <= 0 or not subject.is_integer() or side not in {"OD", "OS"}:
            continue
        yield (int(subject), side), row, tuple(row[field_start - 1:field_start + 60])


def summary(values):
    return f"min={min(values):g}, median={median(values):g}, max={max(values):g}" if values else "none"


def audit():
    if md5(source.read_bytes()).hexdigest() != "8ae16188a7a5fe5b16582a6bb667d797":
        raise ValueError("The workbook does not match the verified GRAPE v1 checksum.")

    workbook = load_workbook(source, data_only=True)
    try:
        baseline_sheet = workbook["Baseline"]
        followup_sheet = workbook["Follow-up"]

        for sheet, first_column in [(baseline_sheet, 20), (followup_sheet, 9)]:
            labels = [
                f"{column}={sheet.cell(2, column).value!r}"
                for column in range(first_column, first_column + 61)
            ]
            report.append(f"{sheet.title} visual field headers, row 2:")
            report.append(" | ".join(labels))

        baseline = {eye: field for eye, _, field in read_records(baseline_sheet, 20)}
        visits = defaultdict(dict)
        for eye, row, field in read_records(followup_sheet, 9):
            visit = number(row[2])
            interval = number(row[3])
            if visit is None or not visit.is_integer() or interval is None:
                raise ValueError("An unreadable visit number or interval was found.")
            if int(visit) in visits[eye]:
                raise ValueError("A duplicate eye and visit key was found.")
            visits[eye][int(visit)] = (interval, field)

        baseline_labels = [baseline_sheet.cell(2, c).value for c in range(20, 81)]
        followup_labels = [followup_sheet.cell(2, c).value for c in range(9, 70)]
        report.append(f"\nVisual field headers match position by position: {baseline_labels == followup_labels}")

        paired = set(baseline) & {eye for eye, records in visits.items() if 1 in records}
        exact = sum(baseline[eye] == visits[eye][1][1] for eye in paired)
        report.append(f"Identical Baseline and visit 1 visual field blocks: {exact}/{len(paired)}")

        first_times = [records[1][0] for records in visits.values() if 1 in records]
        report.append(f"Visit 1 raw intervals: {summary(first_times)} years")
        report.append(f"Visit 1 raw intervals equal to zero: {sum(t == 0 for t in first_times)}")

        cohort = {eye: records for eye, records in visits.items() if {1, 2, 3, 4} <= records.keys()}
        report.append(f"\nEyes with visits 1 through 4: {len(cohort)}")
        report.append(f"Patients with an eligible eye: {len({eye[0] for eye in cohort})}")
        report.append(
            f"Eyes with strictly increasing intervals across visits 1–4: "
            f"{sum(all(r[v][0] < r[v + 1][0] for v in range(1, 4)) for r in cohort.values())}"
        )
        report.append(
            "Raw interval difference, visit 4 minus visit 3: "
            + summary([r[4][0] - r[3][0] for r in cohort.values()])
            + " years"
        )
        report.append("\nVisual field column audit for visits 1–4 in the candidate cohort:")
        for index, label in enumerate(followup_labels):
            raw = [records[visit][1][index] for records in cohort.values() for visit in range(1, 5)]
            numeric = [value for cell in raw if (value := number(cell)) is not None]
            markers = Counter(str(cell) for cell in raw if cell is not None and number(cell) is None)
            report.append(
                f"{index + 9:02d} {label!r} | numeric={len(numeric)}/{len(raw)} "
                f"| blank={sum(cell is None for cell in raw)} | {summary(numeric)} "
                f"| zeros={numeric.count(0)} | negatives={sum(value < 0 for value in numeric)} "
                f"| other tokens={dict(markers.most_common(5))}"
            )
    finally:
        workbook.close()


try:
    audit()
except Exception as error:
    report.append(f"ERROR: {type(error).__name__}: {error}")
    raise
finally:
    output.write_text("\n".join(report) + "\n", encoding="utf-8")
