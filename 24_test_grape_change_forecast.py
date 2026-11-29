from collections import defaultdict
from importlib import import_module

import numpy as np

base = import_module("08_compare_adaptive_graph")
project = base.project
read_rows = base.graph_code.read_csv
methods = ("perimetry", "latest_photo", "raw_map", "stable_map")
penalties = (0.1, 1.0, 10.0, 100.0)
sector_keys = [(label, sector) for label in ("OD", "OC") for sector in range(8)]


def eye_key(row):
    return int(row["patient_id"]), row["eye"]


def unique_index(rows, key):
    result = {key(row): row for row in rows}
    if len(result) != len(rows):
        raise ValueError("Duplicate input keys.")
    return result


def main():
    patients, folds, _, last, slopes, gaps, actual = base.load_data()
    history = read_rows("04_grape_history_v1_v3.csv")
    keys = sorted({eye_key(row) for row in history})
    passing = unique_index(
        [r for r in read_rows("19_fundus_registration_qc.csv") if r["status"] == "pass"],
        eye_key,
    )
    sectors = unique_index(
        read_rows("22_grape_stable_sectors.csv"),
        lambda r: (*eye_key(r), r["contour"], int(r["image_sector"])),
    )
    if len(passing) != 64 or len(sectors) != 1024:
        raise ValueError("Unexpected registered eye or sector count.")
    if not set(passing) <= set(keys):
        raise ValueError("A registered eye is absent from the forecast cohort.")

    selected = [i for i, key in enumerate(keys) if key in passing]
    keys = [keys[i] for i in selected]
    patients, folds, last, slopes, gaps, actual = [
        array[selected] for array in (patients, folds, last, slopes, gaps, actual)
    ]
    if len(set(patients)) != 39 or any(
        int(passing[key]["fold"]) != fold for key, fold in zip(keys, folds)
    ):
        raise ValueError("Registered cohort disagrees with the frozen folds.")

    manifest = unique_index(read_rows("11_grape_matched_images.csv"), eye_key)
    with np.load(project / "13_grape_retfound_embeddings.npz", allow_pickle=False) as data:
        embedding_keys = list(zip(data["patient_id"].tolist(), data["eye"].tolist()))
        embedding_index = {key: i for i, key in enumerate(embedding_keys)}
        if len(embedding_index) != len(embedding_keys):
            raise ValueError("Duplicate embedding keys.")
        order = [embedding_index[key] for key in keys]
        if not np.array_equal(data["fold"][order], folds):
            raise ValueError("Embedding folds do not match.")
        image = data["full"][order].astype(float)
        for key, index in zip(keys, order):
            if (
                int(data["image_visit"][index]) != int(passing[key]["late_visit"])
                or manifest[key]["original_archive_member"] != passing[key]["late_full"]
            ):
                raise ValueError("The embedding does not represent the later photograph.")

    raw, stable, metadata = [], [], []
    for key in keys:
        pair = passing[key]
        metadata.append([
            float(pair["image_interval_years"]),
            float(pair["late_image_lag_to_visit_3_years"]),
            float(pair["held_out_median_px"]),
        ])
        values, filtered = [], []
        for label, sector in sector_keys:
            row = sectors[(*key, label, sector)]
            if row["stable"] not in {"0", "1"} or row["signed_median_px"] == "":
                raise ValueError("An expected sector has no valid measurement.")
            value = float(row["signed_median_px"])
            values.append(value)
            filtered.append(value if row["stable"] == "1" else 0.0)
        raw.append(values)
        stable.append(filtered)

    raw, stable = np.array(raw), np.array(stable)
    # Use the same timing and registration metadata in every model.
    field = np.column_stack([last, slopes, gaps, np.asarray(metadata)])
    if not all(np.isfinite(x).all() for x in (field, image, raw, stable)):
        raise ValueError("Nonfinite model inputs.")

    def products(train, test):
        image_center = image[train].mean(axis=0)
        _, singular, axes = np.linalg.svd(image[train] - image_center, full_matrices=False)
        rank = min(8, int(np.count_nonzero(singular > singular[0] * 1e-7)))
        if not rank:
            raise ValueError("No nonconstant image components in training.")
        pcs = (image - image_center) @ axes[:rank].T
        photo = np.column_stack([field, pcs])
        designs = {
            "perimetry": field,
            "latest_photo": photo,
            "raw_map": np.column_stack([photo, raw]),
            "stable_map": np.column_stack([photo, stable]),
        }
        for method, design in designs.items():
            center = design[train].mean(axis=0)
            scale = design[train].std(axis=0)
            scale[scale < 1e-8] = 1.0
            yield method, (design[train] - center) / scale, (design[test] - center) / scale

    def predict(x_train, x_test, train, test, penalty):
        # One ridge residual model per target location. Fit measurable
        # targets only and give patients equal weight within each location.
        forecast = last[test].copy()
        train_patients = patients[train]
        for j in range(last.shape[1]):
            observed = actual[train, j] >= 0
            p = train_patients[observed]
            if not len(p):
                continue
            _, inverse, counts = np.unique(p, return_inverse=True, return_counts=True)
            weight = 1.0 / counts[inverse]
            design = np.column_stack([np.ones(len(p)), x_train[observed]])
            target = actual[train, j][observed] - last[train, j][observed]
            regularizer = np.eye(design.shape[1]) * penalty
            regularizer[0, 0] = 0
            coefficients = np.linalg.solve(
                design.T @ (weight[:, None] * design) + regularizer,
                design.T @ (weight * target),
            )
            forecast[:, j] += coefficients[0] + x_test @ coefficients[1:]
        return forecast

    settings, results = [], []
    fold_ids = sorted(set(folds))
    for outer in fold_ids:
        losses = defaultdict(list)
        for inner in fold_ids:
            if inner == outer:
                continue
            train, validation = (folds != outer) & (folds != inner), folds == inner
            for method, x_train, x_val in products(train, validation):
                for penalty in penalties:
                    forecast = predict(x_train, x_val, train, validation, penalty)
                    scores = base.patient_scores(forecast, actual[validation], patients[validation])
                    losses[method, penalty].extend(row[1] for row in scores)

        train, test = folds != outer, folds == outer
        reference = base.patient_scores(last[test], actual[test], patients[test])
        results.extend([p, outer, "persistence", score] for p, score, *_ in reference)
        for method, x_train, x_test in products(train, test):
            penalty = min(penalties, key=lambda a: (np.mean(losses[method, a]), -a))
            settings.append([outer, method, penalty, float(np.mean(losses[method, penalty]))])
            forecast = predict(x_train, x_test, train, test, penalty)
            scores = base.patient_scores(forecast, actual[test], patients[test])
            results.extend([p, outer, method, score] for p, score, *_ in scores)
        print(f"Outer fold {outer} complete.", flush=True)

    base.write_csv(
        "24_grape_change_forecast_settings.csv",
        ["outer_fold", "method", "ridge_penalty", "inner_mae_db"], settings,
    )
    base.write_csv(
        "24_grape_change_forecast_patient_scores.csv",
        ["patient_id", "outer_fold", "method", "mae_db"], results,
    )

    scores = {
        method: {p: score for p, _, name, score in results if name == method}
        for method in ("persistence", *methods)
    }
    patient_ids = sorted(set(patients))
    if any(sorted(values) != patient_ids for values in scores.values()):
        raise ValueError("Incomplete out-of-fold scores.")
    vectors = {
        method: np.array([values[p] for p in patient_ids])
        for method, values in scores.items()
    }
    rng = np.random.default_rng(2026)
    draws = rng.integers(0, len(patient_ids), size=(20000, len(patient_ids)))

    lines = [
        "Exploratory longitudinal imaging forecast",
        f"Eyes: {len(keys)} | Patients: {len(patient_ids)}",
        "Endpoint: patient-weighted MAE at measurable visit 4 locations.",
    ]
    lines.extend(f"{method}: {values.mean():.4f} dB" for method, values in vectors.items())
    comparisons = [
        ("stable_map", "latest_photo"),
        ("stable_map", "raw_map"),
        ("raw_map", "latest_photo"),
        ("latest_photo", "perimetry"),
        ("stable_map", "persistence"),
    ]
    lines.append("Paired differences (negative favours the first model):")
    for model, comparator in comparisons:
        delta = vectors[model] - vectors[comparator]
        low, high = np.quantile(delta[draws].mean(axis=1), [0.025, 0.975])
        wins = int((delta < -1e-10).sum())
        lines.append(
            f"{model} minus {comparator}: {delta.mean():+.4f} dB "
            f"[{low:+.4f}, {high:+.4f}] | lower MAE for {wins}/{len(patient_ids)}"
        )
    lines.append("Intervals condition on the fitted models and folds.")
    report = "\n".join(lines) + "\n"
    (project / "24_grape_change_forecast_report.txt").write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
