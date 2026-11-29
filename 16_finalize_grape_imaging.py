from importlib import import_module

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from openpyxl import Workbook

final = import_module("10_finalize_grape_results")
project = final.project

labels = {
    "persistence": "Visit 3 persistence",
    "field_gate": "Perimetry-only gate",
    "full_gate": "Full fundus photograph gate",
    "roi_gate": "Optic nerve head crop gate",
}

files = {
    "Optional adjustment": "14_imaging_patient_scores.csv",
    "Mandatory adjustment": "15_active_imaging_patient_scores.csv",
}


def load_scores(filename):
    rows = final.read_rows(filename)
    if len(rows) != 364 or {row["method"] for row in rows} != set(labels):
        raise ValueError(f"Unexpected model records in {filename}.")
    return {
        method: final.unique_by_patient([r for r in rows if r["method"] == method])
        for method in labels
    }


def main():
    analyses = {name: load_scores(file) for name, file in files.items()}
    optional = analyses["Optional adjustment"]
    mandatory = analyses["Mandatory adjustment"]
    patients = sorted(optional["persistence"])
    reference = optional["persistence"]

    for analysis, models in analyses.items():
        for method, scores in models.items():
            if sorted(scores) != patients:
                raise ValueError(f"Patient IDs differ for {analysis}, {method}.")
            for patient in patients:
                for field in ("outer_fold", "measurable_target_count"):
                    if scores[patient][field] != reference[patient][field]:
                        raise ValueError(f"{field} differs for {analysis}, {method}.")

    for method in labels:
        for patient in patients:
            if any(
                optional[method][patient][field] != reference[patient][field]
                for field in ("mae_db", *final.count_columns)
            ):
                raise ValueError("Optional-adjustment scores differ from persistence.")

    model_header = [
        "analysis", "model", "patients", "patient_weighted_mae_db",
        "below_range_tp", "below_range_fp", "below_range_fn", "below_range_tn",
        "below_range_sensitivity", "below_range_specificity", "below_range_precision",
    ]
    model_rows = [
        final.model_summary(analysis, labels[method], scores[method])
        for analysis, scores in analyses.items()
        for method in labels
    ]

    rng = np.random.default_rng(2026)
    resamples = rng.integers(0, len(patients), size=(20000, len(patients)))
    comparisons = [
        ("full_gate", "field_gate", "Full photo vs perimetry"),
        ("roi_gate", "field_gate", "Crop vs perimetry"),
        ("roi_gate", "full_gate", "Crop vs full photo"),
        ("field_gate", "persistence", "Perimetry vs persistence"),
        ("full_gate", "persistence", "Full photo vs persistence"),
        ("roi_gate", "persistence", "Crop vs persistence"),
    ]
    contrast_header = [
        "model", "comparator", "difference_db", "bootstrap_95_low_db",
        "bootstrap_95_high_db", "patients_lower_mae", "patients_tied",
        "patients_higher_mae",
    ]
    contrasts = []
    report = [
        "GRAPE imaging contrasts with mandatory adjustment",
        "Positive differences indicate higher error for the first model.",
        "Intervals use 20,000 paired patient resamples of out-of-fold scores.",
    ]

    for method, comparator, name in comparisons:
        delta = np.array([
            float(mandatory[method][p]["mae_db"])
            - float(mandatory[comparator][p]["mae_db"])
            for p in patients
        ])
        low, high = np.quantile(delta[resamples].mean(axis=1), [0.025, 0.975])
        lower = int((delta < -1e-10).sum())
        higher = int((delta > 1e-10).sum())
        tied = len(patients) - lower - higher
        contrasts.append([
            labels[method], labels[comparator], float(delta.mean()),
            float(low), float(high), lower, tied, higher,
        ])
        report.append(
            f"{name}: {delta.mean():+.4f} dB [{low:+.4f}, {high:+.4f}] "
            f"| lower/tied/higher={lower}/{tied}/{higher}"
        )

    final.write_rows("16_grape_imaging_results.csv", model_header, model_rows)
    final.write_rows("16_grape_imaging_contrasts.csv", contrast_header, contrasts)

    workbook = Workbook()
    workbook.remove(workbook.active)
    final.add_sheet(workbook, "Model results", model_header, model_rows)
    final.add_sheet(workbook, "Paired contrasts", contrast_header, contrasts)
    workbook.save(project / "16_grape_imaging_results.xlsx")

    figure, axes = plt.subplots(1, 2, figsize=(9.5, 3.0), constrained_layout=True)
    panels = [
        (axes[0], slice(0, 3), "A  Contribution of image features"),
        (axes[1], slice(3, 6), "B  Comparison with persistence"),
    ]
    for axis, selection, title in panels:
        results = contrasts[selection]
        positions = np.arange(len(results))
        axis.axvline(0, color="#777777", linestyle="--", linewidth=1)
        axis.hlines(
            positions, [r[3] for r in results], [r[4] for r in results],
            color="#315974", linewidth=2,
        )
        axis.scatter([r[2] for r in results], positions, color="#315974", zorder=3)
        axis.set_yticks(positions, labels=[r[2] for r in comparisons[selection]])
        axis.invert_yaxis()
        axis.set_title(title, loc="left", fontsize=10)
        axis.set_xlabel("Paired MAE difference (dB)")
        axis.spines[["top", "right"]].set_visible(False)

    figure.savefig(project / "16_grape_imaging_contrasts.pdf", bbox_inches="tight")
    figure.savefig(project / "16_grape_imaging_contrasts.png", dpi=300, bbox_inches="tight")
    plt.close(figure)

    text = "\n".join(report) + "\n"
    (project / "16_grape_imaging_report.txt").write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
