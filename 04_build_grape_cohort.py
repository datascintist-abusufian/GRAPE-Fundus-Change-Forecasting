import csv
from collections import defaultdict
from hashlib import md5
from math import isfinite
from pathlib import Path
from statistics import median

from openpyxl import load_workbook

project = Path(__file__).resolve().parent
source = project / "GRAPE_official_v1.xlsx"
expected_md5 = "8ae16188a7a5fe5b16582a6bb667d797"
blind_spots = {21, 32}
locations = [index for index in range(61) if index not in blind_spots]


def build_cohort():
    if md5(source.read_bytes()).hexdigest() != expected_md5:
        raise ValueError("Workbook checksum does not match official GRAPE v1.")

    workbook = load_workbook(source, data_only=True)
    try:
        sheet = workbook["Follow-up"]
        if [sheet.cell(2, col).value for col in range(9, 70)] != list(range(61)):
            raise ValueError("Unexpected visual field column order.")

        merged_ids = {}
        for area in sheet.merged_cells.ranges:
            if area.min_col == area.max_col and area.min_col in (1, 2):
                value = sheet.cell(area.min_row, area.min_col).value
                for row_number in range(area.min_row + 1, area.max_row + 1):
                    merged_ids[row_number, area.min_col] = value

        visits = defaultdict(dict)
        for row_number, row in enumerate(sheet.values, start=1):
            if row_number <= 2 or all(value is None for value in row):
                continue
            patient = row[0] if row[0] is not None else merged_ids.get((row_number, 1))
            side = row[1] if row[1] is not None else merged_ids.get((row_number, 2))
            patient_number, visit_number = float(patient), float(row[2])
            side = str(side).strip().upper()
            time = float(row[3])
            if (
                not patient_number.is_integer() or patient_number <= 0
                or side not in {"OD", "OS"}
                or not visit_number.is_integer() or visit_number < 1
                or not isfinite(time) or time < 0
            ):
                raise ValueError(f"Invalid key or visit time at worksheet row {row_number}.")
            eye = (int(patient_number), side)
            visit = int(visit_number)
            if visit in visits[eye]:
                raise ValueError(f"Duplicate eye and visit key at worksheet row {row_number}.")
            if visit <= 4:
                field = tuple(float(value) for value in row[8:69])
                if len(field) != 61 or any(not isfinite(value) or value < -1 for value in field):
                    raise ValueError(f"Invalid visual field at worksheet row {row_number}.")
                if any(field[index] != -1 for index in blind_spots):
                    raise ValueError(f"Unexpected blind-spot value at worksheet row {row_number}.")
                visits[eye][visit] = (time, field)
    finally:
        workbook.close()

    cohort = {eye: records for eye, records in visits.items() if len(records) == 4}
    patients = {patient for patient, _ in cohort}
    if (len(cohort), len(patients)) != (163, 91):
        raise ValueError(f"Unexpected cohort size: {len(cohort)} eyes, {len(patients)} patients.")

    columns = ["patient_id", "eye", "visit", "years_since_baseline"]
    columns += [f"vf_{index:02d}" for index in locations]
    history_rows, target_rows = [], []
    gaps, history_floor_counts, target_floor_counts = [], [], []

    for eye, records in sorted(cohort.items()):
        times = [records[visit][0] for visit in range(1, 5)]
        if not (times[0] == 0 and times[0] < times[1] < times[2] < times[3]):
            raise ValueError("Unexpected visit sequence in the candidate cohort.")
        gaps.append(times[3] - times[2])

        for visit in range(1, 5):
            time, field = records[visit]
            values = [field[index] for index in locations]
            row = [*eye, visit, time, *values]
            if visit <= 3:
                history_rows.append(row)
                history_floor_counts.append(values.count(-1))
            else:
                target_rows.append(row)
                target_floor_counts.append(values.count(-1))

    for filename, rows in [
        ("04_grape_history_v1_v3.csv", history_rows),
        ("04_grape_target_v4.csv", target_rows),
    ]:
        with (project / filename).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(columns)
            writer.writerows(rows)

    lines = [
        f"Cohort: {len(cohort)} eyes from {len(patients)} patients",
        f"History rows: {len(history_rows)}",
        f"Target rows: {len(target_rows)}",
        f"Visual field locations retained: {len(locations)}",
        f"Below-range history cells: {sum(history_floor_counts)}/{len(history_rows) * len(locations)}",
        f"Below-range target cells: {sum(target_floor_counts)}/{len(target_rows) * len(locations)}",
        f"Eyes with at least one below-range target: {sum(count > 0 for count in target_floor_counts)}",
        f"Visit 3-to-4 gap in years: min={min(gaps):.3f}, median={median(gaps):.3f}, max={max(gaps):.3f}",
    ]
    report = "\n".join(lines) + "\n"
    (project / "04_grape_cohort_audit.txt").write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    build_cohort()
