from collections import Counter
from importlib import import_module
from pathlib import Path

import numpy as np
from openpyxl import load_workbook
from scipy.optimize import minimize
from scipy.special import expit

base = import_module("08_compare_adaptive_graph")
project = Path(__file__).resolve().parent

methods = ("persistence", "field_gate", "full_gate", "roi_gate")
strengths = (0.125, 0.25, 0.5, 1.0)
penalties = (0.01, 0.1, 1.0)


def image_metadata(keys, image_visits, path):
    wanted = {
        (patient, side, visit)
        for (patient, side), visit in zip(keys, image_visits)
    }
    workbook = load_workbook(path, data_only=True)
    try:
        sheet = workbook["Follow-up"]
        if sheet.cell(1, 7).value != "Acquisition Device":
            raise ValueError("Unexpected acquisition device column.")
        merged = {}
        for region in sheet.merged_cells.ranges:
            if region.min_col == region.max_col and region.min_col in (1, 2, 7):
                value = sheet.cell(region.min_row, region.min_col).value
                for row in range(region.min_row + 1, region.max_row + 1):
                    merged[row, region.min_col] = value

        devices = {}
        for row_number, row in enumerate(sheet.values, start=1):
            if row_number <= 2 or row[2] is None:
                continue
            patient = row[0] if row[0] is not None else merged.get((row_number, 1))
            side = row[1] if row[1] is not None else merged.get((row_number, 2))
            key = int(float(patient)), str(side).strip().upper(), int(float(row[2]))
            if key in wanted:
                if key in devices:
                    raise ValueError("Duplicate image-visit key in workbook.")
                value = row[6] if row[6] is not None else merged.get((row_number, 7))
                devices[key] = "unknown" if value is None else str(value).strip()
        if set(devices) != wanted:
            raise ValueError("Selected image visits could not be matched to device metadata.")
    finally:
        workbook.close()

    return np.array([
        devices[patient, side, visit]
        for (patient, side), visit in zip(keys, image_visits)
    ])


def scaled_pair(train, test):
    center = train.mean(axis=0)
    scale = train.std(axis=0)
    scale[scale < 1e-8] = 1.0
    return (train - center) / scale, (test - center) / scale


def feature_pair(field, image, train, test):
    train_field = field[train]
    test_field = field[test]

    if image is not None:
        train_image = image[train]
        center = train_image.mean(axis=0)
        _, singular, components = np.linalg.svd(train_image - center, full_matrices=False)
        count = min(8, int(np.count_nonzero(singular > singular[0] * 1e-7)))
        if count == 0:
            raise ValueError("Image embeddings have zero training variance.")
        basis = components[:count].T
        train_pc = (train_image - center) @ basis
        test_pc = (image[test] - center) @ basis
        train_pc, test_pc = scaled_pair(train_pc, test_pc)

        def append_image(values, pc):
            per_location = np.broadcast_to(
                pc[:, None, :], (*values.shape[:2], pc.shape[1])
            )
            discrepancy = values[:, :, 2:3]
            return np.concatenate([values, per_location, per_location * discrepancy], axis=2)

        train_field = append_image(train_field, train_pc)
        test_field = append_image(test_field, test_pc)

    width = train_field.shape[-1]
    train_flat, test_flat = scaled_pair(
        train_field.reshape(-1, width), test_field.reshape(-1, width)
    )
    return train_flat.reshape(train_field.shape), test_flat.reshape(test_field.shape)


def fit_gate(features, anchor, trend, actual, patients, strength, penalty):
    measurable = actual >= 0
    counts = Counter(np.broadcast_to(patients[:, None], actual.shape)[measurable])
    if len(counts) != len(np.unique(patients)):
        raise ValueError("A training patient has no measurable targets.")

    cell_patients = np.broadcast_to(patients[:, None], actual.shape)[measurable]
    weights = np.array([1.0 / (len(counts) * counts[p]) for p in cell_patients])
    x = features[measurable]
    start = anchor[measurable]
    increment = strength * trend[measurable]
    observed = actual[measurable]

    def objective(params):
        gate = expit(params[0] + x @ params[1:])
        raw = start + gate * increment
        error = np.maximum(0.0, raw) - observed
        smooth_error = np.sqrt(error ** 2 + 0.05 ** 2)
        loss = weights @ smooth_error + 0.5 * penalty * (params @ params)
        derivative = (
            weights * error / smooth_error * (raw > 0)
            * increment * gate * (1.0 - gate)
        )
        gradient = np.r_[derivative.sum(), x.T @ derivative] + penalty * params
        return loss, gradient

    result = minimize(
        objective, np.zeros(x.shape[1] + 1), jac=True, method="L-BFGS-B",
        options={"maxiter": 200},
    )
    if not result.success or not np.isfinite(result.x).all():
        raise RuntimeError(f"Gate fitting failed: {result.message}")
    return result.x


def main():
    patients, folds, profiles, last, slopes, gaps, actual = base.load_data()
    history = base.graph_code.read_csv("04_grape_history_v1_v3.csv")
    keys = sorted({(int(row["patient_id"]), row["eye"]) for row in history})

    with np.load(project / "13_grape_retfound_embeddings.npz", allow_pickle=False) as data:
        embedding_keys = list(zip(data["patient_id"].tolist(), data["eye"].tolist()))
        index = {key: row for row, key in enumerate(embedding_keys)}
        if len(embedding_keys) != 163 or set(index) != set(keys):
            raise ValueError("Embedding keys do not match the forecast cohort.")
        order = [index[key] for key in keys]
        if not np.array_equal(data["fold"][order], folds):
            raise ValueError("Embedding folds disagree with the frozen folds.")
        image_visits = data["image_visit"][order]
        lag = data["image_lag_years"][order]
        images = {
            "field_gate": None,
            "full_gate": data["full"][order].astype(float),
            "roi_gate": data["roi"][order].astype(float),
        }

    for method in ("full_gate", "roi_gate"):
        if images[method].shape != (163, 1024) or not np.isfinite(images[method]).all():
            raise ValueError(f"Invalid embeddings for {method}.")

    devices = image_metadata(keys, image_visits, project / "GRAPE_official_v1.xlsx")
    options = [(s, p) for s in strengths for p in penalties]
    outer_folds = sorted(set(folds))

    def prepare(train, test):
        graph_profiles = [profiles[p] for p in sorted(set(patients[train]))]
        selected = train | test
        fixed = base.graph_adjustments(slopes[selected], graph_profiles)["fixed_graph"]
        fixed_slopes = np.zeros_like(slopes)
        fixed_slopes[selected] = fixed
        # Device categories and preprocessing are fitted on the training split.
        categories = sorted(set(devices[train]))
        eye_metadata = np.column_stack([lag, *[devices == c for c in categories]])
        metadata = np.broadcast_to(
            eye_metadata[:, None, :], (*last.shape, eye_metadata.shape[1])
        )
        field = np.concatenate([
            np.stack([last, slopes, np.abs(slopes - fixed_slopes)], axis=2),
            metadata,
        ], axis=2)
        trend = fixed_slopes * gaps[:, None]
        return field, trend

    def predictions(method, candidates, train, test, field, trend):
        yield from (
            ((strength, penalty), last[test].copy())
            for strength, penalty in candidates if strength == 0
        )
        positive = [(s, p) for s, p in candidates if s > 0]
        if not positive:
            return
        x_train, x_test = feature_pair(field, images[method], train, test)
        for strength, penalty in positive:
            params = fit_gate(
                x_train, last[train], trend[train], actual[train],
                patients[train], strength, penalty,
            )
            gate = expit(params[0] + x_test @ params[1:])
            prediction = last[test] + strength * gate * trend[test]
            yield (strength, penalty), prediction

    settings_rows, score_rows = [], []
    for outer in outer_folds:
        losses = {
            method: {option: [] for option in options} for method in methods[1:]
        }

        for inner in outer_folds:
            if inner == outer:
                continue
            train = (folds != outer) & (folds != inner)
            validation = folds == inner
            field, trend = prepare(train, validation)
            for method in methods[1:]:
                for option, forecast in predictions(
                    method, options, train, validation, field, trend
                ):
                    scores = base.patient_scores(forecast, actual[validation], patients[validation])
                    losses[method][option].extend(row[1] for row in scores)

        train, test = folds != outer, folds == outer
        field, trend = prepare(train, test)
        reference = base.patient_scores(last[test], actual[test], patients[test])
        score_rows.extend([patient, outer, "persistence", *row] for patient, *row in reference)

        for method in methods[1:]:
            option = min(
                options,
                key=lambda x: (round(float(np.mean(losses[method][x])), 12), x),
            )
            settings_rows.append([outer, method, *option, float(np.mean(losses[method][option]))])
            _, forecast = next(predictions(method, [option], train, test, field, trend))
            scores = base.patient_scores(forecast, actual[test], patients[test])
            score_rows.extend([patient, outer, method, *row] for patient, *row in scores)
        print(f"Outer fold {outer} complete.", flush=True)

    base.write_csv(
        "15_active_imaging_fold_settings.csv",
        ["outer_fold", "method", "trend_strength", "gate_penalty", "inner_mae_db"],
        settings_rows,
    )
    base.write_csv(
        "15_active_imaging_patient_scores.csv",
        ["patient_id", "outer_fold", "method", "mae_db", "measurable_target_count",
         "floor_tp", "floor_fp", "floor_fn", "floor_tn"],
        score_rows,
    )

    indexed = {
        method: {row[0]: row[3] for row in score_rows if row[2] == method}
        for method in methods
    }
    previous = {
        int(row["patient_id"]): float(row["mae_db"])
        for row in base.graph_code.read_csv("05_persistence_patient_scores.csv")
    }
    if len(previous) != 91 or set(indexed["persistence"]) != set(previous) or any(
        abs(indexed["persistence"][p] - previous[p]) > 1e-10 for p in previous
    ):
        raise ValueError("Persistence benchmark disagrees with Step 5.")

    lines = [
        "Exploratory imaging comparison with an active trend gate",
        f"Patients: {len(previous)} | Eyes: {len(keys)}",
        f"Acquisition device counts: {dict(Counter(devices))}",
    ]
    for method in methods:
        rows = [row for row in score_rows if row[2] == method]
        if len(rows) != 91 or set(indexed[method]) != set(previous):
            raise ValueError(f"Incomplete out-of-fold scores for {method}.")
        mae = np.mean([row[3] for row in rows])
        tp, fp, fn, tn = (sum(row[i] for row in rows) for i in range(5, 9))
        lines.append(
            f"{method}: MAE={mae:.4f} dB | below-range sensitivity={tp/(tp+fn):.4f} "
            f"| specificity={tn/(tn+fp):.4f}"
        )

    for model, comparison in [
        ("full_gate", "field_gate"),
        ("roi_gate", "field_gate"),
        ("roi_gate", "full_gate"),
        ("full_gate", "persistence"),
        ("roi_gate", "persistence"),
    ]:
        differences = np.array([
            indexed[model][p] - indexed[comparison][p] for p in sorted(previous)
        ])
        wins = int((differences < -1e-10).sum())
        lines.append(
            f"{model} minus {comparison}: {differences.mean():+.4f} dB "
            f"| lower MAE for {wins}/91 patients"
        )

    lines.append("Selected (trend strength, gate penalty) by outer fold:")
    for fold, method, strength, penalty, _ in settings_rows:
        lines.append(f"Fold {fold} | {method}: ({strength:g}, {penalty:g})")

    report = "\n".join(lines) + "\n"
    (project / "15_active_imaging_report.txt").write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
