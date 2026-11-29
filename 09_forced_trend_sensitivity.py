import csv
from collections import defaultdict
from importlib import import_module
from pathlib import Path

import numpy as np

graph_code = import_module("07_build_training_graphs")
project = Path(__file__).resolve().parent
locations = graph_code.locations
methods = ("persistence", "uniform", "fixed_graph", "adaptive_graph")
strengths = (0.0, 0.125, 0.25, 0.5, 0.75, 1.0)
mixes = (0.0, 0.25, 0.5, 0.75, 1.0)


def write_csv(filename, header, rows):
    with (project / filename).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def load_data():
    histories = defaultdict(dict)
    for row in graph_code.read_csv("04_grape_history_v1_v3.csv"):
        key = int(row["patient_id"]), row["eye"]
        visit = int(row["visit"])
        if visit in histories[key]:
            raise ValueError("Duplicate history visit.")
        histories[key][visit] = row

    target_rows = graph_code.read_csv("04_grape_target_v4.csv")
    targets = {(int(row["patient_id"]), row["eye"]): row for row in target_rows}
    fold_rows = graph_code.read_csv("05_patient_folds.csv")
    folds = {int(row["patient_id"]): int(row["fold"]) for row in fold_rows}
    keys = sorted(histories)
    if len(keys) != 163 or len(target_rows) != len(targets) or set(keys) != set(targets):
        raise ValueError("History and target cohorts disagree.")
    if len(fold_rows) != 91 or len(folds) != 91 or set(folds) != {p for p, _ in keys}:
        raise ValueError("The frozen patient assignments disagree with the cohort.")

    patients = np.array([p for p, _ in keys])
    eye_folds = np.array([folds[p] for p in patients])
    profiles = defaultdict(list)
    last, slopes, gaps, outcomes = [], [], [], []

    for key in keys:
        visits = histories[key]
        target = targets[key]
        if set(visits) != {1, 2, 3} or int(target["visit"]) != 4:
            raise ValueError("Unexpected visit labels.")

        times = np.array([float(visits[v]["years_since_baseline"]) for v in (1, 2, 3)])
        target_time = float(target["years_since_baseline"])
        if not times[0] < times[1] < times[2] < target_time:
            raise ValueError("Visit timing is invalid.")
        values = np.array([[float(visits[v][c]) for c in locations] for v in (1, 2, 3)])
        centered = times - times.mean()

        # Keep the same numeric floor code as the Step 6 trend reference.
        slopes.append((centered @ values) / (centered @ centered))
        last.append(values[-1])
        gaps.append(target_time - times[-1])
        outcomes.append([float(target[c]) for c in locations])
        profiles[key[0]].append(graph_code.change_profile(visits))

    patient_profiles = {p: np.mean(rows, axis=0).tolist() for p, rows in profiles.items()}
    return (
        patients, eye_folds, patient_profiles, np.array(last),
        np.array(slopes), np.array(gaps), np.array(outcomes),
    )


def graph_adjustments(slopes, profiles):
    n_locations = len(locations)
    weights = np.zeros((n_locations, n_locations))
    for (i, j), weight in graph_code.build_graph(profiles).items():
        weights[i, j] = weights[j, i] = weight

    fixed_totals = weights.sum(axis=1)
    fixed = np.divide(
        slopes @ weights.T, fixed_totals,
        out=slopes.copy(), where=fixed_totals > 0,
    )

    # Use a per-eye robust scale, with a 1 dB/year lower bound.
    median_slope = np.median(slopes, axis=1, keepdims=True)
    scale = np.maximum(1.0, 1.4826 * np.median(
        np.abs(slopes - median_slope), axis=1, keepdims=True
    ))
    differences = slopes[:, :, None] - slopes[:, None, :]
    adaptive_weights = weights[None, :, :] * np.exp(
        -np.abs(differences) / scale[:, :, None]
    )
    # Dampen the correction when none of the neighbours corroborate the slope.
    correction = np.divide(
        np.sum(adaptive_weights * -differences, axis=2), fixed_totals,
        out=np.zeros_like(slopes), where=fixed_totals > 0,
    )
    return {"fixed_graph": fixed, "adaptive_graph": slopes + correction}


def forecast(method, strength, mix, last, slopes, gaps, adjustments):
    used_slopes = slopes
    if method in adjustments:
        used_slopes = slopes + mix * (adjustments[method] - slopes)
    return last + strength * gaps[:, None] * used_slopes


def patient_scores(prediction, actual, patients):
    scores = []
    for patient in sorted(set(patients)):
        rows = patients == patient
        observed = actual[rows]
        raw_forecast = prediction[rows]
        floor = observed == -1
        predicted_floor = raw_forecast < 0
        absolute_error = np.abs(observed[~floor] - np.maximum(0, raw_forecast[~floor]))
        if not len(absolute_error):
            raise ValueError(f"No measurable targets for patient {patient}.")
        scores.append((
            int(patient), float(absolute_error.mean()), int((~floor).sum()),
            int((floor & predicted_floor).sum()), int((~floor & predicted_floor).sum()),
            int((floor & ~predicted_floor).sum()), int((~floor & ~predicted_floor).sum()),
        ))
    return scores


def main():
    patients, folds, profiles, last, slopes, gaps, actual = load_data()
    if actual.size != 9617 or int((actual == -1).sum()) != 479:
        raise ValueError("Outcome counts disagree with Step 4.")

    settings = {
        "persistence": [(0.0, 0.0)],
        "uniform": [(strength, 0.0) for strength in strengths if strength > 0],
        "fixed_graph": [(s, m) for s in strengths for m in mixes if s > 0 and m > 0],
        "adaptive_graph": [(s, m) for s in strengths for m in mixes if s > 0 and m > 0],
    }
    score_rows, setting_rows = [], []
    fold_numbers = range(1, 6)

    for outer in fold_numbers:
        validation_losses = defaultdict(list)
        for inner in fold_numbers:
            if inner == outer:
                continue
            train = (folds != outer) & (folds != inner)
            validation = folds == inner
            training_profiles = [profiles[p] for p in sorted(set(patients[train]))]
            adjustments = graph_adjustments(slopes[validation], training_profiles)

            for method in methods:
                for strength, mix in settings[method]:
                    predicted = forecast(
                        method, strength, mix, last[validation], slopes[validation],
                        gaps[validation], adjustments,
                    )
                    scores = patient_scores(predicted, actual[validation], patients[validation])
                    validation_losses[method, strength, mix].extend(row[1] for row in scores)

        test = folds == outer
        training_profiles = [profiles[p] for p in sorted(set(patients[~test]))]
        adjustments = graph_adjustments(slopes[test], training_profiles)

        for method in methods:
            def rank(setting):
                strength, mix = setting
                loss = np.mean(validation_losses[method, strength, mix])
                return round(float(loss), 12), strength, mix

            strength, mix = min(settings[method], key=rank)
            setting_rows.append([outer, method, strength, mix, rank((strength, mix))[0]])
            predicted = forecast(method, strength, mix, last[test], slopes[test], gaps[test], adjustments)
            for patient, *scores in patient_scores(predicted, actual[test], patients[test]):
                score_rows.append([patient, outer, method, *scores])

    reference = {row[0]: row[3] for row in score_rows if row[2] == "persistence"}
    previous = {
        int(row["patient_id"]): float(row["mae_db"])
        for row in graph_code.read_csv("05_persistence_patient_scores.csv")
    }
    if set(reference) != set(previous) or any(
        abs(reference[p] - previous[p]) > 1e-10 for p in reference
    ):
        raise ValueError("Persistence scores disagree with Step 5.")

    lines = ["Sensitivity analysis: nested evaluation with mandatory trend adjustment", "Lower MAE is better."]
    method_scores = {}
    for method in methods:
        rows = [row for row in score_rows if row[2] == method]
        method_scores[method] = {row[0]: row[3] for row in rows}
        mae = np.mean([row[3] for row in rows])
        tp, fp, fn, tn = (sum(row[i] for row in rows) for i in range(5, 9))
        precision = f"{tp / (tp + fp):.4f}" if tp + fp else "undefined"
        lines.append(
            f"{method}: MAE={mae:.4f} dB | below-range sensitivity={tp / (tp + fn):.4f} "
            f"| specificity={tn / (tn + fp):.4f} | precision={precision}"
        )

    adaptive = method_scores["adaptive_graph"]
    for comparator in ("persistence", "uniform", "fixed_graph"):
        paired = [adaptive[p] - method_scores[comparator][p] for p in sorted(adaptive)]
        wins = sum(value < -1e-10 for value in paired)
        lines.append(
            f"Adaptive minus {comparator}: {np.mean(paired):+.4f} dB "
            f"| lower MAE for {wins}/{len(paired)} patients"
        )

    lines.append("\nSelected (trend strength, graph mix) by outer fold:")
    for outer, method, strength, mix, _ in setting_rows:
        if method != "persistence":
            lines.append(f"Fold {outer} | {method}: ({strength:g}, {mix:g})")

    write_csv(
        "09_forced_trend_settings.csv",
        ["outer_fold", "method", "trend_strength", "graph_mix", "inner_mae_db"],
        setting_rows,
    )
    write_csv(
        "09_forced_trend_patient_scores.csv",
        ["patient_id", "outer_fold", "method", "mae_db", "measurable_target_count",
         "floor_tp", "floor_fp", "floor_fn", "floor_tn"],
        score_rows,
    )
    report = "\n".join(lines) + "\n"
    (project / "09_forced_trend_report.txt").write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
