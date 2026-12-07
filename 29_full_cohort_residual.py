"""Additional internal GRAPE analysis: unrestricted visual-field residuals.

Run beside the existing GRAPE files, or provide --input-dir and --output-dir.
This script neither edits Overleaf nor changes the existing patient folds.
Dependencies: numpy, pandas, openpyxl, matplotlib, threadpoolctl.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import subprocess
from urllib.request import urlopen

import numpy as np
import pandas as pd
from openpyxl import load_workbook
from threadpoolctl import threadpool_limits


METHODS = ("persistence", "perimetry_metadata", "full_photo", "onh_crop")
PENALTIES = np.power(10.0, np.arange(-4, 5, dtype=float))
VF = [f"vf_{i:02d}" for i in range(61) if i not in (21, 32)]
SEED = 20261130
BOOTSTRAPS = 20000
WORKBOOK_MD5 = "8ae16188a7a5fe5b16582a6bb667d797"
SOURCE_REPO = "https://github.com/datascintist-abusufian/GRAPE-Fundus-Change-Forecasting"
FILES = (
    "04_grape_history_v1_v3.csv", "04_grape_target_v4.csv",
    "05_patient_folds.csv", "05_persistence_patient_scores.csv",
    "11_grape_matched_images.csv", "12_grape_image_qc.csv",
    "13_grape_retfound_embeddings.npz", "13_grape_embedding_report.txt",
    "GRAPE_official_v1.xlsx",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path, algorithm="sha256"):
    h = hashlib.new(algorithm)
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def official_workbook(directory):
    path = directory / "GRAPE_official_v1.xlsx"
    if not path.exists():
        api = "https://api.figshare.com/v2/articles/23674350/versions/1"
        with urlopen(api, timeout=60) as response:
            record = json.load(response)
        entry = next(f for f in record["files"] if f["name"] == "VF and clinical information.xlsx")
        with urlopen(entry["download_url"], timeout=60) as response:
            data = response.read()
        require(len(data) == 444929 and hashlib.md5(data).hexdigest() == WORKBOOK_MD5,
                "Official workbook download failed its size or MD5 check.")
        path.write_bytes(data)
    require(path.stat().st_size == 444929 and digest(path, "md5") == WORKBOOK_MD5,
            "GRAPE_official_v1.xlsx differs from the verified Figshare v1 workbook.")
    return path


def workbook_records(path):
    """Read explicit merged identifiers; do not forward-fill unrelated blanks."""
    wb = load_workbook(path, data_only=True)
    try:
        sheet = wb["Follow-up"]
        require(sheet.cell(1, 7).value == "Acquisition Device", "Unexpected device column.")
        require([sheet.cell(2, c).value for c in range(9, 70)] == list(range(61)),
                "Unexpected visual-field columns in official workbook.")
        merged = {}
        for region in sheet.merged_cells.ranges:
            if region.min_col == region.max_col and region.min_col in (1, 2, 7):
                value = sheet.cell(region.min_row, region.min_col).value
                for row in range(region.min_row, region.max_row + 1):
                    merged[row, region.min_col] = value
        records = {}
        for n, values in enumerate(sheet.values, 1):
            if n <= 2 or values[2] is None:
                continue
            patient = values[0] if values[0] is not None else merged.get((n, 1))
            side = values[1] if values[1] is not None else merged.get((n, 2))
            key = int(float(patient)), str(side).strip().upper(), int(float(values[2]))
            require(key not in records, "Duplicate official workbook visit key.")
            device = values[6] if values[6] is not None else merged.get((n, 7))
            records[key] = {
                "time": float(values[3]),
                "vf": np.array([float(values[8 + i]) for i in range(61) if i not in (21, 32)]),
                "device": "unknown" if device is None else str(device).strip(),
            }
        return records
    finally:
        wb.close()


def load_inputs(directory, output, input_source):
    official = official_workbook(directory)
    for name in FILES:
        require((directory / name).is_file(), f"Missing input: {name}")
    history = pd.read_csv(directory / FILES[0])
    target = pd.read_csv(directory / FILES[1])
    fold_table = pd.read_csv(directory / FILES[2])
    previous = pd.read_csv(directory / FILES[3])
    manifest = pd.read_csv(directory / FILES[4]).set_index(["patient_id", "eye"])
    qc = pd.read_csv(directory / FILES[5], keep_default_na=False)
    require(len(history) == 489 and len(target) == 163, "Unexpected history/target row counts.")
    require(not history.duplicated(["patient_id", "eye", "visit"]).any(), "Duplicate history visit.")
    require(not target.duplicated(["patient_id", "eye"]).any(), "Duplicate target eye.")
    require(not fold_table.patient_id.duplicated().any() and len(fold_table) == 91,
            "Patient fold table is not one row per patient.")
    require(set(fold_table.fold) == set(range(1, 6)), "Expected the existing five folds.")
    require(not manifest.index.duplicated().any() and len(manifest) == 163,
            "Image manifest is not one row per eye.")
    hist = history.set_index(["patient_id", "eye", "visit"])
    targets = target.set_index(["patient_id", "eye"])
    keys = sorted(targets.index.tolist())
    patients = np.array([p for p, _ in keys], dtype=int)
    require(len(set(patients)) == 91 and set(patients) == set(fold_table.patient_id),
            "Patient sets differ between targets and folds.")
    require(set((p, e) for p, e, _ in hist.index) == set(keys) == set(manifest.index),
            "Eye sets differ between history, targets, and photographs.")
    require(set(hist.index) == {(p, e, v) for p, e in keys for v in (1, 2, 3)},
            "Every eye requires exactly visits 1, 2, and 3.")
    require((target.visit == 4).all(), "Targets must be visit 4 only.")
    folded = fold_table.set_index("patient_id")
    folds = np.array([int(folded.loc[p, "fold"]) for p in patients])
    counts = Counter(patients)
    require(all(int(folded.loc[p, "eye_count"]) == n for p, n in counts.items()),
            "Saved eye counts disagree with the cohort.")
    values = np.array([[hist.loc[(p, e, v), VF].to_numpy(float) for v in (1, 2, 3)] for p, e in keys])
    times = np.array([[hist.loc[(p, e, v), "years_since_baseline"] for v in (1, 2, 3)] for p, e in keys], float)
    actual = np.array([targets.loc[key, VF].to_numpy(float) for key in keys])
    target_times = np.array([targets.loc[key, "years_since_baseline"] for key in keys], float)
    require(all(np.isfinite(a).all() for a in (values, times, actual, target_times)), "Nonfinite field input.")
    require((np.diff(times, axis=1) > 0).all() and np.allclose(times[:, 0], 0), "Invalid history times.")
    require((target_times > times[:, 2]).all(), "Visit 4 must follow visit 3.")
    require(((values >= 0) | (values == -1)).all() and ((actual >= 0) | (actual == -1)).all(),
            "Unrecognised negative visual-field code.")
    require(np.count_nonzero(actual >= 0) == 9138 and np.count_nonzero(actual == -1) == 479,
            "Target measurable/below-range counts differ from the frozen cohort.")
    records = workbook_records(official)
    for row in pd.concat([history, target], ignore_index=True).itertuples(index=False):
        key = int(row.patient_id), row.eye, int(row.visit)
        r = records[key]
        require(np.isclose(row.years_since_baseline, r["time"], rtol=0, atol=1e-10)
                and np.array_equal(np.array([getattr(row, c) for c in VF]), r["vf"]),
                f"Saved fields or times disagree with the official workbook: {key}")
    with np.load(directory / FILES[6], allow_pickle=False) as data:
        embedding_keys = list(zip(data["patient_id"].tolist(), data["eye"].tolist()))
        require(len(embedding_keys) == len(set(embedding_keys)) == 163 and set(embedding_keys) == set(keys),
                "RETFound eye keys differ from the complete cohort.")
        index = {key: i for i, key in enumerate(embedding_keys)}
        order = [index[key] for key in keys]
        require(np.array_equal(data["fold"][order], folds), "RETFound fold assignments differ.")
        image_visits = data["image_visit"][order].astype(int)
        lag = data["image_lag_years"][order].astype(float)
        full = data["full"][order].astype(float)
        crop = data["roi"][order].astype(float)
    require(full.shape == crop.shape == (163, 1024), "Unexpected RETFound feature dimensions.")
    require(np.isfinite(full).all() and np.isfinite(crop).all(), "Nonfinite RETFound feature.")
    require((np.linalg.norm(full, axis=1) > 0).all() and (np.linalg.norm(crop, axis=1) > 0).all(),
            "Zero RETFound feature vector.")
    require(set(image_visits) <= {1, 2, 3}, "A photograph follows the history window.")
    require(np.allclose(lag, times[:, 2] - times[np.arange(163), image_visits - 1], rtol=0, atol=1e-10),
            "Image lags disagree with history times.")
    devices = []
    require(len(qc) == 326 and not qc.duplicated(["patient_id", "eye", "view"]).any(),
            "Expected one full and one crop QC row per eye.")
    require((qc.decode_error == "").all(), "Saved image QC includes decoding failures.")
    qc_index = qc.set_index(["patient_id", "eye", "view"])
    for i, key in enumerate(keys):
        row = manifest.loc[key]
        require(int(row.fold) == folds[i] and int(row.image_visit) == image_visits[i]
                and np.isclose(float(row.image_lag_years), lag[i], rtol=0, atol=1e-10),
                "Image manifest disagrees with embeddings or folds.")
        for view, column in (("full", "original_archive_member"), ("roi", "roi_archive_member")):
            q = qc_index.loc[(*key, view)]
            require(int(q.fold) == folds[i] and int(q.image_visit) == image_visits[i]
                    and f"{q.archive}::{q.member}" == row[column], "Image QC/manifest mismatch.")
        devices.append(records[(*key, int(image_visits[i]))]["device"])
    devices = np.array(devices)
    gap = target_times - times[:, 2]
    # Shared features contain every visit 1-3 VF value. No graph or slope gate.
    numeric = np.column_stack([values.reshape(163, -1), times[:, 1:3], gap, lag,
                               image_visits, [int(e == "OS") for _, e in keys]])
    names = [f"visit_{v}_{c}" for v in (1, 2, 3) for c in VF] + [
        "visit_2_years", "visit_3_years", "forecast_horizon_years",
        "image_lag_years", "image_visit", "left_eye_indicator"]
    hashes = [{"file": name, "bytes": (directory / name).stat().st_size,
               "sha256": digest(directory / name)} for name in FILES]
    try:
        commit = subprocess.check_output(["git", "-C", str(directory), "rev-parse", "HEAD"], text=True,
                                         stderr=subprocess.DEVNULL).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        commit = None
    audit = {
        "input_source": input_source, "source_repository": SOURCE_REPO, "repository_commit": commit,
        "windows_folder_directly_inspected": False if input_source == "published_repository_copy" else None,
        "eyes": 163, "patients": 91, "history_rows": 489, "target_rows": 163, "locations": 59,
        "measurable_target_cells": 9138, "below_range_target_cells": 479,
        "full_embedding_shape": list(full.shape), "crop_embedding_shape": list(crop.shape),
        "official_workbook_md5": WORKBOOK_MD5, "all_652_field_rows_match_official_workbook": True,
        "folds": [{"fold": int(f), "eyes": int(np.sum(folds == f)),
                   "patients": int(len(np.unique(patients[folds == f])))} for f in sorted(set(folds))],
        "image_visits": {str(v): int(np.sum(image_visits == v)) for v in (1, 2, 3)},
        "image_lag_years_min_median_max": [float(v) for v in (lag.min(), np.median(lag), lag.max())],
        "horizon_years_min_median_max": [float(v) for v in (gap.min(), np.median(gap), gap.max())],
        "devices": {str(k): int(v) for k, v in Counter(devices).items()},
        "input_hashes": hashes, "shared_numeric_features": names,
    }
    write_json(output / "29_input_audit.json", audit)
    eye_manifest = pd.DataFrame({"patient_id": patients, "eye": [e for _, e in keys], "fold": folds,
                                "image_visit": image_visits, "image_lag_years": lag,
                                "forecast_horizon_years": gap, "camera": devices})
    eye_manifest.to_csv(output / "29_verified_eye_manifest.csv", index=False)
    return dict(patients=patients, folds=folds, keys=keys, history=values, last=values[:, 2], actual=actual,
                times=times, target_times=target_times, gap=gap, numeric=numeric, devices=devices,
                images={"perimetry_metadata": None, "full_photo": full, "onh_crop": crop},
                previous=previous, audit=audit, manifest=eye_manifest)


def design_pair(data, method, train, test):
    """Fit all feature transforms on the current training patients only."""
    train_patients = set(data["patients"][train])
    require(not train_patients.intersection(data["patients"][test]), "Patient leakage in feature fitting.")
    categories = sorted(set(data["devices"][train]))
    shared = np.column_stack([data["numeric"], *[data["devices"] == c for c in categories]])
    image = data["images"][method]
    design = shared if image is None else np.column_stack([shared, image])
    center = design[train].mean(axis=0)
    scale = design[train].std(axis=0)
    scale[scale < 1e-8] = 1.0
    return (design[train] - center) / scale, (design[test] - center) / scale, categories


def residual_predictions(x_train, x_test, last_train, last_test, actual_train, patients, penalties):
    """Weighted ridge per location, with an unrestricted, unpenalized intercept.

    Minimise sum_i w_i (delta_i - intercept - x_i beta)^2 + lambda ||beta||^2.
    For each location, w_i = 1/(number of observed patients * observed eyes
    of patient i). The weighted squared-error loss therefore sums to a mean
    across patients. Below-range visit 4 values are excluded from fitting.
    """
    output = np.empty((len(penalties), len(x_test), last_train.shape[1]))
    groups = {}
    for j in range(actual_train.shape[1]):
        mask = actual_train[:, j] >= 0
        groups.setdefault(mask.tobytes(), (mask, []))[1].append(j)
    for observed, columns in groups.values():
        require(observed.any(), "A target location has no measurable training values.")
        p = patients[observed]
        unique, inverse, counts = np.unique(p, return_inverse=True, return_counts=True)
        weights = 1.0 / (len(unique) * counts[inverse])
        x = x_train[observed]
        y = (actual_train - last_train)[observed][:, columns]
        x_mean, y_mean = weights @ x, weights @ y
        root = np.sqrt(weights)
        z = (x - x_mean) * root[:, None]
        y_centered = (y - y_mean) * root[:, None]
        eigenvalues, axes = np.linalg.eigh(z @ z.T)
        eigenvalues = np.maximum(eigenvalues, 0)
        right = axes.T @ y_centered
        left = ((x_test - x_mean) @ z.T) @ axes
        for k, penalty in enumerate(penalties):
            change = y_mean + (left / (eigenvalues + penalty)) @ right
            output[k][:, columns] = last_test[:, columns] + change
    require(np.isfinite(output).all(), "Nonfinite model predictions.")
    return output


def patient_errors(prediction, actual, patients):
    measurable = actual >= 0
    ids = np.unique(patients)
    error = np.abs(np.maximum(0, prediction) - actual)
    scores = np.array([error[(patients == p)[:, None] & measurable].mean() for p in ids])
    require(np.isfinite(scores).all(), "Patient with no measurable target.")
    return ids, scores


def freeze_plan(output, data):
    plan = {
        "created_before_model_fitting_utc": datetime.now(timezone.utc).isoformat(),
        "analysis_type": "additional internal analysis after earlier cohort experiments; not preregistered",
        "model": "59 unrestricted patient-weighted ridge residual regressions with unpenalized intercepts",
        "target": "visit 4 minus raw visit 3 sensitivity, fitted only where visit 4 >= 0",
        "forecast": "raw visit 3 plus predicted residual; lower projection to 0 dB for measurable-target MAE",
        "methods": list(METHODS), "shared_inputs": data["audit"]["shared_numeric_features"] + ["camera_one_hot"],
        "image_inputs": "all 1024 frozen RETFound features for the specified view; no PCA or feature selection",
        "history_below_range_encoding": "-1 retained as the supplied input code; not treated as a measurable target",
        "preprocessing": "training-only column mean and SD; constant scales replaced by 1; camera categories from training only",
        "ridge_loss_weights": "within each target location, equal patient weights and equal weights for observed fellow eyes",
        "penalty_grid": PENALTIES.tolist(),
        "outer_folds": "unchanged five patient-grouped folds from Step 05",
        "inner_folds": "each of the four remaining original patient folds held out in turn",
        "tuning_metric": "mean of validation patient MAEs pooled over the four inner validation folds",
        "tuning_tie_break": "larger penalty when inner MAEs agree after rounding to 12 decimal places",
        "primary_metric": "pool absolute errors across measurable locations and eyes within each patient, then average patients",
        "bootstrap": {"resamples": BOOTSTRAPS, "seed": SEED, "unit": "patient", "interval": "percentile 95%",
                      "conditioning": "saved fitted models, selected hyperparameters and fixed folds; no model refitting"},
        "comparisons": [[m, c] for m in ("full_photo", "onh_crop") for c in ("perimetry_metadata", "persistence")]
                       + [["perimetry_metadata", "persistence"]],
        "multiplicity": "unadjusted descriptive intervals for an additional internal analysis",
        "horizon": "conditional forecast at the recorded visit 4 time; actual forecast horizon supplied to all fitted models",
        "limitations": ["No independent clinical or external cohort validation.",
                        "Photographs retain their original acquisition lag.",
                        "Frozen RETFound weights and embeddings are reused; pretraining patient overlap was not independently audited.",
                        "Cohort and earlier results were already observed; new nested fitting does not make this a prospective study.",
                        "Primary endpoint excludes below-range visit 4 cells and does not validate below-range detection."],
        "script_sha256": digest(Path(__file__)), "input_hashes": data["audit"]["input_hashes"],
    }
    write_json(output / "29_analysis_plan.json", plan)
    return plan


def run_nested(data, output):
    folds, patients = data["folds"], data["patients"]
    actual, last = data["actual"], data["last"]
    forecasts = {m: np.full_like(actual, np.nan) for m in METHODS}
    forecasts["persistence"][:] = last
    inner_rows, settings, split_rows = [], [], []
    for outer in range(1, 6):
        losses = {m: {float(a): [] for a in PENALTIES} for m in METHODS[1:]}
        for inner in range(1, 6):
            if inner == outer:
                continue
            train, test = (folds != outer) & (folds != inner), folds == inner
            split_rows.append({"outer_fold": outer, "inner_fold": inner,
                               "training_patients": len(np.unique(patients[train])),
                               "validation_patients": len(np.unique(patients[test])),
                               "test_patients_used_in_training": 0, "fellow_eye_patient_overlap": 0})
            for method in METHODS[1:]:
                x_train, x_test, _ = design_pair(data, method, train, test)
                products = residual_predictions(x_train, x_test, last[train], last[test], actual[train],
                                                patients[train], PENALTIES)
                for penalty, forecast in zip(PENALTIES, products):
                    _, scores = patient_errors(forecast, actual[test], patients[test])
                    losses[method][float(penalty)].extend(scores.tolist())
        train, test = folds != outer, folds == outer
        for method in METHODS[1:]:
            means = {a: float(np.mean(scores)) for a, scores in losses[method].items()}
            chosen = min(means, key=lambda a: (round(means[a], 12), -a))
            for a, score in means.items():
                inner_rows.append({"outer_fold": outer, "method": method, "ridge_lambda": a,
                                   "inner_patient_weighted_mae_db": score,
                                   "validation_patients": len(losses[method][a]), "selected": int(a == chosen)})
            x_train, x_test, categories = design_pair(data, method, train, test)
            forecasts[method][test] = residual_predictions(x_train, x_test, last[train], last[test], actual[train],
                                                         patients[train], [chosen])[0]
            settings.append({"outer_fold": outer, "method": method, "ridge_lambda": chosen,
                             "inner_patient_weighted_mae_db": means[chosen], "training_eyes": int(train.sum()),
                             "training_patients": len(np.unique(patients[train])), "test_eyes": int(test.sum()),
                             "test_patients": len(np.unique(patients[test])), "feature_count": x_train.shape[1],
                             "image_feature_count": 0 if method == "perimetry_metadata" else 1024,
                             "training_camera_categories": " | ".join(categories)})
        print(f"Outer fold {outer}/5 complete.", flush=True)
    require(all(np.isfinite(p).all() for p in forecasts.values()), "Incomplete out-of-fold predictions.")
    settings = pd.DataFrame(settings)
    inner = pd.DataFrame(inner_rows)
    splits = pd.DataFrame(split_rows)
    settings.to_csv(output / "29_fold_settings.csv", index=False)
    inner.to_csv(output / "29_inner_tuning_scores.csv", index=False)
    splits.to_csv(output / "29_split_audit.csv", index=False)
    return forecasts, settings, inner, splits


def export_results(data, forecasts, settings, inner, splits, plan, output):
    patients, actual, last, folds = (data[k] for k in ("patients", "actual", "last", "folds"))
    ids = np.unique(patients)
    patient_rows, prediction_tables, vectors = [], [], {}
    for method in METHODS:
        pids, scores = patient_errors(forecasts[method], actual, patients)
        require(np.array_equal(ids, pids), "Incomplete patient score vector.")
        vectors[method] = scores
        for p, score in zip(ids, scores):
            selected = patients == p
            patient_rows.append({"patient_id": int(p), "fold": int(folds[selected][0]), "method": method,
                                 "eyes": int(selected.sum()), "measurable_target_cells": int((actual[selected] >= 0).sum()),
                                 "mae_db": float(score)})
        prediction_tables.append(pd.DataFrame({
            "patient_id": np.repeat(patients, len(VF)), "eye": np.repeat([e for _, e in data["keys"]], len(VF)),
            "outer_fold": np.repeat(folds, len(VF)), "location": np.tile(VF, len(patients)), "method": method,
            "forecast_horizon_years": np.repeat(data["gap"], len(VF)), "visit3_db": last.ravel(),
            "visit4_db": actual.ravel(), "visit4_measurable": (actual.ravel() >= 0).astype(int),
            "observed_residual_db": np.where(actual.ravel() >= 0, (actual - last).ravel(), np.nan),
            "predicted_residual_db": (forecasts[method] - last).ravel(),
            "raw_forecast_db": forecasts[method].ravel(), "forecast_for_mae_db": np.maximum(0, forecasts[method]).ravel(),
        }))
    previous = data["previous"].set_index("patient_id")
    require(set(previous.index) == set(ids), "Saved persistence patient keys differ.")
    require(np.max(np.abs(previous.loc[ids, "mae_db"].to_numpy() - vectors["persistence"])) < 1e-10,
            "Persistence fails to reproduce the Step 05 patient scores.")
    require(all(int(previous.loc[p, "fold"]) == int(folds[patients == p][0]) for p in ids),
            "Saved persistence folds differ.")
    patient_table = pd.DataFrame(patient_rows)
    predictions = pd.concat(prediction_tables, ignore_index=True)
    predictions.to_csv(output / "29_oof_predictions.csv", index=False)
    patient_table.to_csv(output / "29_patient_scores.csv", index=False)
    draws = np.random.default_rng(SEED).integers(0, len(ids), size=(BOOTSTRAPS, len(ids)))
    np.savez_compressed(output / "29_oof_arrays.npz", patient_id=patients, eye=np.array([e for _, e in data["keys"]]),
                        fold=folds, vf_columns=np.array(VF), visit3=last, visit4=actual,
                        bootstrap_patient_ids=ids, bootstrap_draw_indices=draws,
                        **{f"forecast_{m}": p for m, p in forecasts.items()})
    summaries, contrasts = [], []
    for method in METHODS:
        low, high = np.quantile(vectors[method][draws].mean(axis=1), [0.025, 0.975])
        summaries.append({"method": method, "patients": len(ids), "eyes": len(patients),
                          "measurable_target_cells": int((actual >= 0).sum()), "patient_weighted_mae_db": vectors[method].mean(),
                          "mae_ci95_low_db": low, "mae_ci95_high_db": high})
    for model, comparator in plan["comparisons"]:
        delta = vectors[model] - vectors[comparator]
        low, high = np.quantile(delta[draws].mean(axis=1), [0.025, 0.975])
        contrasts.append({"model": model, "comparator": comparator, "paired_difference_db": delta.mean(),
                          "ci95_low_db": low, "ci95_high_db": high, "patients_lower_mae": int((delta < -1e-10).sum()),
                          "patients_tied_mae": int((np.abs(delta) <= 1e-10).sum()),
                          "patients_higher_mae": int((delta > 1e-10).sum()), "patients": len(ids)})
    summary, contrast = pd.DataFrame(summaries), pd.DataFrame(contrasts)
    # Keep each requested image comparison beside its primary MAE in one table.
    for comparator, suffix in (("perimetry_metadata", "perimetry"), ("persistence", "persistence")):
        c = contrast[contrast.comparator == comparator].set_index("model")
        for field, label in (("paired_difference_db", "difference"), ("ci95_low_db", "ci95_low"), ("ci95_high_db", "ci95_high")):
            summary[f"vs_{suffix}_{label}_db"] = summary.method.map(c[field])
    summary.to_csv(output / "29_summary.csv", index=False)
    contrast.to_csv(output / "29_paired_contrasts.csv", index=False)
    lines = ["Additional internal analysis: full-cohort unrestricted residual forecasting",
             f"Input source: {data['audit']['input_source']} | repository commit: {data['audit']['repository_commit']}",
             "Cohort verified: 163 eyes, 91 patients, visits 1-3 history, visit 4 targets, 59 locations.",
             "All 652 field rows and times match the verified official Figshare v1 workbook.",
             "Persistence reproduced every saved Step 05 patient score to <1e-10 dB.",
             "Four forecasts use identical held-out eyes and measurable target cells (9,138).",
             "The three fitted models use identical unrestricted ridge residual models and shared timing/camera metadata.",
             "Image models add all 1,024 frozen RETFound features, with no PCA.",
             "Standardisation, camera encoding and ridge tuning use training patients only.",
             "Patient-weighted MAE [95% patient-bootstrap interval], dB:"]
    for r in summary.itertuples(index=False):
        lines.append(f"{r.method}: {r.patient_weighted_mae_db:.4f} [{r.mae_ci95_low_db:.4f}, {r.mae_ci95_high_db:.4f}]")
    lines.append("Paired differences: first model minus comparator; negative favours the first model.")
    for r in contrast.itertuples(index=False):
        lines.append(f"{r.model} minus {r.comparator}: {r.paired_difference_db:+.4f} "
                     f"[{r.ci95_low_db:+.4f}, {r.ci95_high_db:+.4f}] dB | "
                     f"lower/tied/higher={r.patients_lower_mae}/{r.patients_tied_mae}/{r.patients_higher_mae}")
    lines.extend([f"Intervals: {BOOTSTRAPS:,} paired patient resamples, seed {SEED}; conditional on fitted models/folds.",
                  "Intervals are descriptive and unadjusted for multiple comparisons.",
                  "Photograph lag remains: median 0.992 years; 56/163 photographs are from visit 3.",
                  "These data do not supply independent clinical or external validation.",
                  "This analysis does not establish that photographs lack predictive information in other models or cohorts.",
                  "Overleaf was not edited by this experiment."])
    report = "\n".join(lines) + "\n"
    (output / "29_residual_report.txt").write_text(report, encoding="utf-8")
    with pd.ExcelWriter(output / "29_residual_results.xlsx", engine="openpyxl") as writer:
        for name, frame in (("Summary", summary), ("Paired contrasts", contrast), ("Patient scores", patient_table),
                            ("Fold settings", settings), ("Inner tuning", inner), ("Split audit", splits),
                            ("Verified eyes", data["manifest"]), ("Input hashes", pd.DataFrame(data["audit"]["input_hashes"]))):
            frame.to_excel(writer, sheet_name=name, index=False)
    make_figure(contrast, output)
    print(report, end="", flush=True)


def make_figure(contrasts, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = {"full_photo": "Full photograph", "onh_crop": "Optic nerve head crop",
              "perimetry_metadata": "Perimetry + metadata", "persistence": "Persistence"}
    plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, ax = plt.subplots(figsize=(9.0, 3.5))
    rows = list(contrasts.itertuples(index=False))
    for y, r in enumerate(rows):
        color = "#005f73" if r.comparator == "perimetry_metadata" else "#9b2226"
        ax.plot([r.ci95_low_db, r.ci95_high_db], [y, y], color=color, lw=2)
        ax.plot(r.paired_difference_db, y, "o", color=color, ms=6)
    ax.set_yticks(range(len(rows)), [f"{labels[r.model]} vs {labels[r.comparator]}" for r in rows])
    ax.invert_yaxis()
    ax.axvline(0, color="#666666", linestyle=":", lw=1)
    ax.set_xlabel("Paired patient-weighted MAE difference (dB)\nNegative values favour the first model")
    ax.set_title("Additional internal analysis: 163 eyes from 91 patients")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(output / "29_residual_contrasts.png", dpi=220)
    fig.savefig(output / "29_residual_contrasts.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--input-source", default="local_project_files",
                        choices=["local_project_files", "published_repository_copy"])
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir or args.input_dir
    output.mkdir(parents=True, exist_ok=True)
    data = load_inputs(args.input_dir, output, args.input_source)
    plan = freeze_plan(output, data)
    print("Verified 163 eyes / 91 patients; all history, outcome, fold and image keys agree.", flush=True)
    print("Analysis plan saved before fitting. Full image features retained; no PCA or slope gate.", flush=True)
    if args.audit_only:
        return
    with threadpool_limits(limits=1):
        forecasts, settings, inner, splits = run_nested(data, output)
    export_results(data, forecasts, settings, inner, splits, plan, output)
    versions = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__}
    write_json(output / "29_runtime_versions.json", versions)


if __name__ == "__main__":
    main()
