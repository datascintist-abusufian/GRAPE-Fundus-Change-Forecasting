import csv
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

project = Path(__file__).resolve().parent
locations = [f"vf_{i:02d}" for i in range(61) if i not in {21, 32}]


def read_csv(filename):
    with (project / filename).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(filename, columns, rows):
    with (project / filename).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        writer.writerows(rows)


def eye_key(row):
    return int(row["patient_id"]), row["eye"]


def main():
    history = defaultdict(dict)
    for row in read_csv("04_grape_history_v1_v3.csv"):
        eye, visit = eye_key(row), int(row["visit"])
        if visit in history[eye]:
            raise ValueError(f"Duplicate history visit for {eye}.")
        history[eye][visit] = row

    targets = read_csv("04_grape_target_v4.csv")
    target_keys = {eye_key(row) for row in targets}
    if len(target_keys) != len(targets) or target_keys != set(history):
        raise ValueError("History and target eye keys must match one-to-one.")

    folds = {
        int(row["patient_id"]): int(row["fold"])
        for row in read_csv("05_patient_folds.csv")
    }
    persistence = {
        int(row["patient_id"]): float(row["mae_db"])
        for row in read_csv("05_persistence_patient_scores.csv")
    }
    patients = {patient for patient, _ in history}
    if set(folds) != patients or set(persistence) != patients:
        raise ValueError("The frozen folds and persistence scores must match the cohort.")

    prediction_rows = []
    errors = defaultdict(list)
    detection = Counter()

    for target in sorted(targets, key=eye_key):
        patient, side = eye_key(target)
        visits = history[patient, side]
        if set(visits) != {1, 2, 3} or int(target["visit"]) != 4:
            raise ValueError("Expected history visits 1–3 and target visit 4.")

        times = [float(visits[v]["years_since_baseline"]) for v in (1, 2, 3)]
        target_time = float(target["years_since_baseline"])
        if not times[0] < times[1] < times[2] < target_time:
            raise ValueError("Visit times must be strictly increasing.")

        time_mean = mean(times)
        centered = [time - time_mean for time in times]
        time_variation = sum(value ** 2 for value in centered)

        for location in locations:
            values = [float(visits[v][location]) for v in (1, 2, 3)]
            level = mean(values)
            slope = sum(t * (y - level) for t, y in zip(centered, values)) / time_variation
            forecast = level + slope * (target_time - time_mean)
            actual = float(target[location])
            actual_floor = actual == -1
            forecast_floor = forecast < 0

            detection[actual_floor, forecast_floor] += 1
            if not actual_floor:
                errors[patient].append(abs(actual - max(0.0, forecast)))

            prediction_rows.append([
                patient, side, folds[patient], location, target_time - times[2],
                slope, forecast, actual, int(forecast_floor), int(actual_floor),
            ])

    if len(prediction_rows) != 9617 or sum(map(len, errors.values())) != 9138:
        raise ValueError("Evaluation counts disagree with Steps 4 and 5.")

    comparison = []
    for patient in sorted(patients):
        trend_mae = mean(errors[patient])
        reference_mae = persistence[patient]
        comparison.append([
            patient, folds[patient], len(errors[patient]), trend_mae,
            reference_mae, trend_mae - reference_mae,
        ])

    tp, fn = detection[True, True], detection[True, False]
    fp, tn = detection[False, True], detection[False, False]
    lines = [
        "Three-visit independent pointwise linear trend",
        f"Patients: {len(patients)} | Eyes: {len(targets)} | Locations: {len(locations)}",
        f"Patient-weighted measurable-target MAE: {mean(row[3] for row in comparison):.4f} dB",
        f"Paired MAE difference (trend minus persistence): {mean(row[5] for row in comparison):+.4f} dB",
        f"Patients with lower trend MAE: {sum(row[5] < -1e-10 for row in comparison)}/{len(patients)}",
        f"Below-range detection counts: TP={tp}, FP={fp}, FN={fn}, TN={tn}",
        f"Below-range sensitivity: {tp / (tp + fn):.4f}",
        f"Below-range specificity: {tn / (tn + fp):.4f}",
        f"Below-range precision: {tp / (tp + fp):.4f}" if tp + fp
        else "Below-range precision: undefined",
    ]

    write_csv(
        "06_pointwise_predictions.csv",
        ["patient_id", "eye", "fold", "location", "forecast_gap_years",
         "slope_db_per_year", "raw_forecast", "observed_code",
         "forecast_below_range", "observed_below_range"],
        prediction_rows,
    )
    write_csv(
        "06_pointwise_patient_comparison.csv",
        ["patient_id", "fold", "measurable_target_count", "pointwise_mae_db",
         "persistence_mae_db", "pointwise_minus_persistence_db"],
        comparison,
    )
    report = "\n".join(lines) + "\n"
    (project / "06_pointwise_report.txt").write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
