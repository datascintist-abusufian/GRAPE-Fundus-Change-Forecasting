import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Font

project = Path(__file__).resolve().parent
model_names = {
    "persistence": "Visit 3 persistence",
    "uniform": "Uniform trend shrinkage",
    "fixed_graph": "Fixed graph smoothing",
    "adaptive_graph": "Adaptive graph smoothing",
}
count_columns = ("floor_tp", "floor_fp", "floor_fn", "floor_tn")


def read_rows(filename):
    with (project / filename).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_rows(filename, header, rows):
    with (project / filename).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def unique_by_patient(rows):
    indexed = {int(row["patient_id"]): row for row in rows}
    if len(indexed) != len(rows) or len(indexed) != 91:
        raise ValueError("Expected exactly one score for each of 91 patients.")
    return indexed


def load_models(filename):
    rows = read_rows(filename)
    return {
        method: unique_by_patient([row for row in rows if row["method"] == method])
        for method in model_names
    }


def fraction(numerator, denominator):
    return numerator / denominator if denominator else None


def model_summary(analysis, label, indexed):
    rows = list(indexed.values())
    tp, fp, fn, tn = (sum(int(row[column]) for row in rows) for column in count_columns)
    if tp + fn != 479 or tn + fp != 9138:
        raise ValueError(f"Unexpected outcome totals for {label}.")
    return [
        analysis, label, len(rows), float(np.mean([float(row["mae_db"]) for row in rows])),
        tp, fp, fn, tn, fraction(tp, tp + fn), fraction(tn, tn + fp),
        fraction(tp, tp + fp),
    ]


def add_sheet(workbook, title, header, rows):
    sheet = workbook.create_sheet(title)
    sheet.append(header)
    for row in rows:
        sheet.append(row)
    for cell in sheet[1]:
        cell.font = Font(bold=True)
    sheet.freeze_panes = "A2"
    sheet.auto_filter.ref = sheet.dimensions
    for column in sheet.columns:
        width = max(len(str(cell.value)) if cell.value is not None else 0 for cell in column)
        sheet.column_dimensions[column[0].column_letter].width = min(45, width + 2)


def main():
    primary = load_models("08_nested_patient_scores.csv")
    forced = load_models("09_forced_trend_patient_scores.csv")
    pointwise = unique_by_patient(read_rows("06_pointwise_patient_comparison.csv"))
    patients = sorted(primary["persistence"])

    for indexed in [*primary.values(), *forced.values(), pointwise]:
        if sorted(indexed) != patients:
            raise ValueError("Patient IDs differ across results.")

    def maes(indexed, field="mae_db"):
        return np.array([float(indexed[patient][field]) for patient in patients])

    persistence_mae = maes(primary["persistence"])
    for method in model_names:
        if not np.array_equal(maes(primary[method]), persistence_mae):
            raise ValueError(f"The saved primary result for {method} differs from persistence.")
    if not np.array_equal(maes(forced["persistence"]), persistence_mae):
        raise ValueError("The persistence results differ between analyses.")

    model_header = [
        "analysis", "model", "patients", "patient_weighted_mae_db",
        "below_range_tp", "below_range_fp", "below_range_fn", "below_range_tn",
        "below_range_sensitivity", "below_range_specificity", "below_range_precision",
    ]
    model_rows = [
        model_summary("Primary: trend optional", model_names[method], primary[method])
        for method in model_names
    ]
    model_rows.extend(
        model_summary("Sensitivity: trend mandatory", model_names[method], forced[method])
        for method in model_names if method != "persistence"
    )

    # Recover the Step 6 classification counts from its saved predictions.
    predictions = read_rows("06_pointwise_predictions.csv")
    if len(predictions) != 9617:
        raise ValueError("Unexpected number of pointwise predictions.")
    flags = np.array([
        (int(row["observed_below_range"]), int(row["forecast_below_range"]))
        for row in predictions
    ], dtype=bool)
    observed_floor, forecast_floor = flags.T
    tp = int((observed_floor & forecast_floor).sum())
    fp = int((~observed_floor & forecast_floor).sum())
    fn = int((observed_floor & ~forecast_floor).sum())
    tn = int((~observed_floor & ~forecast_floor).sum())
    if tp + fn != 479 or tn + fp != 9138:
        raise ValueError("Unexpected pointwise outcome totals.")
    pointwise_mae = maes(pointwise, "pointwise_mae_db")
    model_rows.append([
        "Reference benchmark", "Independent pointwise trend", len(patients),
        float(pointwise_mae.mean()), tp, fp, fn, tn,
        fraction(tp, tp + fn), fraction(tn, tn + fp), fraction(tp, tp + fp),
    ])

    rng = np.random.default_rng(2026)
    resamples = rng.integers(0, len(patients), size=(20000, len(patients)))
    contrast_header = [
        "analysis", "model", "comparator", "mean_paired_difference_db",
        "bootstrap_95_low_db", "bootstrap_95_high_db", "patients_lower_mae",
        "patients_tied", "patients_higher_mae",
    ]
    contrast_rows = []

    def contrast(analysis, model, comparator, difference):
        low, high = np.quantile(difference[resamples].mean(axis=1), [0.025, 0.975])
        tied = np.isclose(difference, 0, rtol=0, atol=1e-10)
        contrast_rows.append([
            analysis, model, comparator, float(difference.mean()), float(low), float(high),
            int(((difference < 0) & ~tied).sum()), int(tied.sum()),
            int(((difference > 0) & ~tied).sum()),
        ])

    contrast(
        "Reference benchmark", "Independent pointwise trend", model_names["persistence"],
        pointwise_mae - persistence_mae,
    )
    for method in ("uniform", "fixed_graph", "adaptive_graph"):
        contrast(
            "Sensitivity: trend mandatory", model_names[method], model_names["persistence"],
            maes(forced[method]) - persistence_mae,
        )
    for comparator in ("uniform", "fixed_graph"):
        contrast(
            "Sensitivity: trend mandatory", model_names["adaptive_graph"], model_names[comparator],
            maes(forced["adaptive_graph"]) - maes(forced[comparator]),
        )

    settings_header = [
        "analysis", "outer_fold", "method", "trend_strength", "graph_mix", "inner_mae_db",
    ]
    settings_rows = []
    for analysis, filename in [
        ("Primary: trend optional", "08_nested_model_settings.csv"),
        ("Sensitivity: trend mandatory", "09_forced_trend_settings.csv"),
    ]:
        rows = read_rows(filename)
        if len(rows) != 20:
            raise ValueError(f"Expected 20 saved settings in {filename}.")
        settings_rows.extend([
            analysis, int(row["outer_fold"]), row["method"], float(row["trend_strength"]),
            float(row["graph_mix"]), float(row["inner_mae_db"]),
        ] for row in rows)

    write_rows("10_grape_model_results.csv", model_header, model_rows)
    write_rows("10_grape_paired_contrasts.csv", contrast_header, contrast_rows)

    workbook = Workbook()
    workbook.remove(workbook.active)
    add_sheet(workbook, "Model results", model_header, model_rows)
    add_sheet(workbook, "Paired contrasts", contrast_header, contrast_rows)
    add_sheet(workbook, "Selected settings", settings_header, settings_rows)
    workbook.save(project / "10_grape_final_results.xlsx")

    figure, axes = plt.subplots(1, 2, figsize=(10.5, 3.8), constrained_layout=True)
    panels = [
        (axes[0], contrast_rows[:1], "A  Independent trend", "#425a70"),
        (axes[1], contrast_rows[1:4], "B  Mandatory trend sensitivity", "#8b4a37"),
    ]
    for axis, rows, title, color in panels:
        positions = np.arange(len(rows))
        centers = np.array([row[3] for row in rows])
        lows = np.array([row[4] for row in rows])
        highs = np.array([row[5] for row in rows])
        axis.axvline(0, color="#666666", linestyle="--", linewidth=1)
        axis.hlines(positions, lows, highs, color=color, linewidth=2)
        axis.scatter(centers, positions, color=color, zorder=3)
        axis.set_yticks(positions, labels=[row[1] for row in rows])
        axis.invert_yaxis()
        axis.set_title(title, loc="left")
        axis.set_xlabel("Paired MAE difference vs persistence (dB)")
        axis.spines[["top", "right"]].set_visible(False)

    figure.suptitle("Visit 4 visual field forecasting in GRAPE", fontsize=13)
    figure.savefig(project / "10_grape_forecast_comparison.pdf", bbox_inches="tight")
    figure.savefig(project / "10_grape_forecast_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(figure)

    lines = [
        "Final GRAPE forecast results",
        "Cohort: 91 patients, 163 eyes, 59 locations.",
        f"Primary result: all four methods matched persistence at {persistence_mae.mean():.4f} dB.",
        "Contrasts are model minus comparator. Positive values favour the comparator.",
        "Intervals: 20,000 paired patient bootstrap resamples of saved out-of-fold scores.",
        "Forced-trend comparisons are exploratory.",
        "",
    ]
    for analysis, model, comparator, delta, low, high, wins, ties, losses in contrast_rows:
        lines.append(
            f"{analysis} | {model} vs {comparator}: {delta:+.4f} dB "
            f"[{low:+.4f}, {high:+.4f}] | lower/tied/higher={wins}/{ties}/{losses}"
        )
    report = "\n".join(lines) + "\n"
    (project / "10_grape_final_report.txt").write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
