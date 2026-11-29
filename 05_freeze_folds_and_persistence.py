import csv
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

project = Path(__file__).resolve().parent
field_columns = [f"vf_{i:02d}" for i in range(61) if i not in {21, 32}]


def read_rows(filename):
    with (project / filename).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_rows(filename, columns, rows):
    with (project / filename).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        writer.writerows(rows)


def eye_key(row):
    return int(row["patient_id"]), row["eye"]


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def display(value):
    return "undefined" if value is None else f"{value:.4f}"


def main():
    history = read_rows("04_grape_history_v1_v3.csv")
    target = read_rows("04_grape_target_v4.csv")
    visits = defaultdict(dict)
    for row in history:
        key, visit = eye_key(row), int(row["visit"])
        if visit in visits[key]:
            raise ValueError(f"Duplicate history visit for {key}.")
        visits[key][visit] = row

    targets = {eye_key(row): row for row in target}
    if len(targets) != len(target) or set(visits) != set(targets):
        raise ValueError("History and target eye keys do not match one-to-one.")
    if any(set(records) != {1, 2, 3} for records in visits.values()):
        raise ValueError("Every eye must have exactly visits 1–3 in history.")
    if any(int(row["visit"]) != 4 for row in target):
        raise ValueError("Target file must contain visit 4 only.")

    eyes_per_patient = Counter(patient for patient, _ in visits)
    if (len(visits), len(eyes_per_patient)) != (163, 91):
        raise ValueError("Unexpected eye or patient count.")

    patients = sorted(eyes_per_patient)
    random.Random(2026).shuffle(patients)
    patients.sort(key=eyes_per_patient.get, reverse=True)
    fold_eyes = [0] * 5
    fold_patients = [0] * 5
    assignments = {}

    for patient in patients:
        index = min(range(5), key=lambda i: (fold_eyes[i], fold_patients[i], i))
        assignments[patient] = index + 1
        fold_eyes[index] += eyes_per_patient[patient]
        fold_patients[index] += 1

    errors = defaultdict(list)
    counts = defaultdict(Counter)
    for key, observed in sorted(targets.items()):
        patient, _ = key
        previous = visits[key][3]
        if float(observed["years_since_baseline"]) <= float(previous["years_since_baseline"]):
            raise ValueError(f"Target time must follow visit 3 for {key}.")

        for column in field_columns:
            actual = float(observed[column])
            forecast = float(previous[column])
            actual_floor = actual == -1
            forecast_floor = forecast == -1
            counts[patient][actual_floor, forecast_floor] += 1
            if not actual_floor:
                errors[patient].append(abs(actual - max(0.0, forecast)))

    score_rows = []
    totals = Counter()
    for patient in sorted(patients):
        c = counts[patient]
        totals.update(c)
        patient_mae = mean(errors[patient]) if errors[patient] else None
        score_rows.append([
            patient, assignments[patient], eyes_per_patient[patient],
            len(errors[patient]), patient_mae,
            c[True, True], c[False, True], c[True, False], c[False, False],
        ])

    tp, fp = totals[True, True], totals[False, True]
    fn, tn = totals[True, False], totals[False, False]
    if tp + fn != 479 or tp + fp + fn + tn != 9617:
        raise ValueError("Target counts disagree with Step 4.")

    write_rows(
        "05_patient_folds.csv", ["patient_id", "fold", "eye_count"],
        [(patient, assignments[patient], eyes_per_patient[patient])
         for patient in sorted(patients)],
    )
    write_rows(
        "05_persistence_patient_scores.csv",
        ["patient_id", "fold", "eye_count", "measurable_target_count",
         "mae_db", "floor_tp", "floor_fp", "floor_fn", "floor_tn"],
        score_rows,
    )

    patient_maes = [row[4] for row in score_rows if row[4] is not None]
    lines = ["Visit 3 persistence forecast evaluated at visit 4"]
    lines += [
        f"Fold {i + 1}: {fold_patients[i]} patients, {fold_eyes[i]} eyes"
        for i in range(5)
    ]
    lines += [
        f"Patient-weighted measurable-target MAE: {mean(patient_maes):.4f} dB",
        f"Patients contributing to MAE: {len(patient_maes)}/{len(patients)}",
        f"Measurable target cells: {tn + fp}",
        f"Below-range detection counts: TP={tp}, FP={fp}, FN={fn}, TN={tn}",
        f"Below-range sensitivity: {display(ratio(tp, tp + fn))}",
        f"Below-range specificity: {display(ratio(tn, tn + fp))}",
        f"Below-range precision: {display(ratio(tp, tp + fp))}",
    ]
    report = "\n".join(lines) + "\n"
    (project / "05_persistence_report.txt").write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
