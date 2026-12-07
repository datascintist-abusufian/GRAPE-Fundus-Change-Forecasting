"""Repeat the complete nested nonlinear GRAPE pipeline in 1,000 patient resamples.

Requires completed Step 49 beside this script. Original Step 49 files are
read-only references. New checkpoints and exports use prefix 50_. Percentile
ranges are descriptive, conditional on the original patient-fold strata.
"""
from __future__ import annotations

import os
for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_variable] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import importlib
import io
import json
import multiprocessing
from pathlib import Path
import platform
import sqlite3
import time
import zipfile
import zlib

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
BOOTSTRAPS = 1000
MASTER_SEED = 20261212
SHA49 = "a963282c1376b1b5f65abb7409552d3f483a9637960aa427122e25cb4a464cbf"
METHODS = ("hgb_perimetry", "hgb_full_photo", "hgb_onh_crop")
ALL = ("persistence", *METHODS)
OPTIONS = ("persistence", "mean_residual", "median_residual", "squared_20", "squared_60", "absolute_20", "absolute_60")
VF = tuple(f"vf_{i:02d}" for i in range(61) if i not in (21, 32))
PAIRS = ((METHODS[1], METHODS[0]), (METHODS[2], METHODS[0]),
         (METHODS[1], "persistence"), (METHODS[2], "persistence"),
         (METHODS[0], "persistence"), (METHODS[2], METHODS[1]))
LINES = []
LAST_PROGRESS = 0.0


def require(condition, message):
    if not condition:
        raise ValueError(message)


def log(message):
    message = str(message)
    LINES.append(message)
    print(message, flush=True)
    with (ROOT / "50_run_log.txt").open("a", encoding="utf-8") as handle:
        handle.write(message + "\n")


def progress(message):
    global LAST_PROGRESS
    current = time.perf_counter()
    if current - LAST_PROGRESS >= 45 or "complete outer fold 5/5" in message:
        log(message)
        LAST_PROGRESS = current


def now():
    return datetime.now(timezone.utc).isoformat()


def canonical(value):
    return json.dumps(value, sort_keys=True, allow_nan=False)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    temporary = Path(str(path) + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def acquire_lock(path):
    handle = Path(path).open("a+b")
    handle.seek(0, 2)
    if handle.tell() == 0:
        handle.write(b"0")
        handle.flush()
    handle.seek(0)
    try:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        raise ValueError(f"Another process is using {Path(path).name}. Wait before resuming.")
    return handle


def resample_patients(data, replicate):
    """Same generator as Step49 for draw1; predetermined independent seeds thereafter."""
    rng = np.random.default_rng(np.random.SeedSequence([MASTER_SEED, int(replicate)]))
    indices, labels, draws = [], [], []
    for fold in range(1, 6):
        available = np.unique(data["original_patients"][data["folds"] == fold])
        require(len(available) > 0, "An original patient-fold stratum is empty.")
        for patient in rng.choice(available, size=len(available), replace=True):
            selected = np.flatnonzero(data["original_patients"] == patient)
            require(np.all(data["folds"][selected] == fold), "A biological patient spans folds.")
            copy = len(draws)
            indices.extend(selected.tolist())
            labels.extend([copy] * len(selected))
            draws.append(dict(copy_id=copy, original_patient_id=int(patient), fold=fold, eyes=len(selected)))
    index = np.asarray(indices, int)
    result = {name: value[index] for name, value in data.items() if isinstance(value, np.ndarray)}
    result["patients"] = np.asarray(labels, int)
    result["keys"] = [data["keys"][i] for i in index]
    result["images"] = {method: None if values is None else values[index]
                        for method, values in data["images"].items()}
    require(len(draws) == len(np.unique(data["patients"])), "The patient draw count changed.")
    for row in draws:
        copied = result["patients"] == row["copy_id"]
        source = data["original_patients"] == row["original_patient_id"]
        require([key for key, use in zip(result["keys"], copied) if use]
                == [key for key, use in zip(data["keys"], source) if use],
                "A drawn patient lost an eligible eye.")
    return result, pd.DataFrame(draws)


def split_audit(data, calibration):
    rows = []
    f = data["folds"]
    for outer in range(1, 6):
        for inner in (0, *[k for k in range(1, 6) if k != outer]):
            train = f != outer if inner == 0 else (f != outer) & (f != inner)
            test = f == outer if inner == 0 else f == inner
            calibration.check_split(data, train, test)
            require(not set(data["original_patients"][train]) & set(data["original_patients"][f == outer]),
                    "An outer-test biological patient entered model fitting.")
            rows.append(dict(outer_fold=outer, inner_fold=inner,
                training_patient_draws=len(np.unique(data["patients"][train])),
                validation_patient_draws=len(np.unique(data["patients"][test])),
                training_unique_patients=len(np.unique(data["original_patients"][train])),
                validation_unique_patients=len(np.unique(data["original_patients"][test])),
                training_eye_rows=int(train.sum()), validation_eye_rows=int(test.sum()),
                biological_patient_overlap=0))
    return rows


def validate_arrays(path, data, expected=None):
    with np.load(path, allow_pickle=False) as stored:
        for key, value in (("copy_id", data["patients"]), ("original_patient_id", data["original_patients"]),
                           ("fold", data["folds"]), ("visit3", data["last"]), ("visit4", data["actual"]),
                           ("eye", np.array([eye for _, eye in data["keys"]]))):
            require(np.array_equal(stored[key], value), f"Step49 array alignment differs: {path.name} / {key}.")
        result = {m: stored[f"forecast_{m}"].copy() for m in ALL}
    require(all(v.shape == data["actual"].shape and np.isfinite(v).all() for v in result.values()),
            "A Step49 forecast array is incomplete.")
    if expected is not None:
        require(all(np.max(np.abs(result[m] - expected[m])) <= 1e-9 for m in ALL),
                "Step49 original forecasts differ from the verified Step33 references.")
    return result


def preflight(calibration, data, reference, current_runtime, hashes):
    report_path = ROOT / "49_nonlinear_calibration_report.json"
    plan_path = ROOT / "49_analysis_plan.json"
    report = json.loads(report_path.read_text(encoding="utf-8-sig"))
    plan = json.loads(plan_path.read_text(encoding="utf-8-sig"))
    require(report["status"] == "complete" and report["bootstrap_replicates"] == 1,
            "Complete Step49 before Step50. Preserve its checkpoint and resume Step49 if needed.")
    require(report["saved_location_branch_tasks"] == 8850, "Step49 lacks its complete two-phase task count.")
    require(plan["script_sha256"] == SHA49 and plan["input_hashes"] == hashes,
            "The Step49 protocol or its input hashes changed.")
    require(plan["runtime"] == current_runtime,
            "Python/NumPy/pandas/scikit-learn versions differ from Step49. Share the error before changing packages.")
    checkpoint_path = ROOT / "49_nonlinear_refit_checkpoint.sqlite"
    require(checkpoint_path.is_file(), "The completed Step49 checkpoint is missing.")
    with sqlite3.connect(checkpoint_path.as_uri() + "?mode=ro", uri=True) as old:
        stored = json.loads(old.execute("SELECT value FROM metadata WHERE name='configuration'").fetchone()[0])
        expected = {k: v for k, v in plan.items() if k != "created_before_fitting_utc"}
        require(stored == expected, "Step49 plan and checkpoint configuration differ.")
        require(old.execute("SELECT COUNT(*) FROM tasks").fetchone()[0] == 8850,
                "Step49 checkpoint does not contain all 8,850 completed tasks.")
    original = validate_arrays(ROOT / "49_original_replay_oof_arrays.npz", data, reference)
    expanded, draws = resample_patients(data, 1)
    old_draws = pd.read_csv(ROOT / "49_patient_draws.csv")
    require(draws.equals(old_draws[draws.columns]), "Resample1 does not reproduce the saved Step49 patient draws.")
    first_reference = validate_arrays(ROOT / "49_patient_resample_oof_arrays.npz", expanded)
    # Compare the generalized sampler independently with the unchanged Step49 sampler.
    old_expanded, old_manifest = calibration.resample_patients(data)
    require(draws.equals(old_manifest) and np.array_equal(expanded["patients"], old_expanded["patients"])
            and np.array_equal(expanded["actual"], old_expanded["actual"]), "Sampler parity failed.")
    settings = pd.read_csv(ROOT / "49_fold_settings.csv")
    tuning = pd.read_csv(ROOT / "49_inner_tuning.csv")
    require(len(settings) == 30 and len(tuning) == 210, "Step49 choices or full tuning table is incomplete.")
    checks = pd.read_csv(ROOT / "49_replay_checks.csv")
    require(checks.maximum_difference.max() <= 1e-9, "A Step49 replay check failed.")
    names = ("49_analysis_plan.json", "49_nonlinear_calibration_report.json", "49_patient_draws.csv",
             "49_fold_settings.csv", "49_inner_tuning.csv", "49_replay_checks.csv",
             "49_original_replay_oof_arrays.npz", "49_patient_resample_oof_arrays.npz")
    source_hashes = [dict(file=name, sha256=digest(ROOT / name)) for name in names]
    return original, first_reference, settings, tuning, source_hashes


def summarize_scores(base, data, forecasts):
    ids = np.unique(data["patients"])
    vectors = {}
    for method in ALL:
        patients, values = base.patient_errors(forecasts[method], data["actual"], data["patients"])
        require(np.array_equal(patients, ids), "Patient score keys differ between methods.")
        direct = []
        for patient in ids:
            use = data["patients"] == patient
            target = data["actual"][use]
            error = np.abs(np.maximum(forecasts[method][use], 0) - target)
            direct.append(float(error[target >= 0].mean()))
        require(np.allclose(values, direct, rtol=0, atol=1e-9), "Saved patient errors fail direct MAE verification.")
        vectors[method] = values
    return vectors


def compare_first(result, first_reference, saved_settings, saved_tuning):
    predictions, _, settings, tuning = result
    error = max(float(np.max(np.abs(predictions[m] - first_reference[m]))) for m in ALL)
    require(error <= 1e-9, "The complete first refit differs from Step49 raw forecasts.")
    key = ["outer_fold", "method"]
    got = pd.DataFrame(settings).set_index(key).sort_index()
    old = saved_settings[saved_settings.phase == "patient_resample"].set_index(key).sort_index()
    require(got.index.equals(old.index) and got.selected_option.equals(old.selected_option),
            "The first refit's selected candidates differ from Step49.")
    require(np.allclose(got.inner_mae_db, old.inner_mae_db, rtol=0, atol=1e-9),
            "The first refit's selected inner losses differ from Step49.")
    key = ["outer_fold", "method", "option"]
    got = pd.DataFrame(tuning).set_index(key).sort_index()
    old = saved_tuning[saved_tuning.phase == "patient_resample"].set_index(key).sort_index()
    require(got.index.equals(old.index) and np.allclose(got.inner_mae_db, old.inner_mae_db, rtol=0, atol=1e-9),
            "The first complete inner tuning grid differs from Step49.")
    return error


def pack_result(base, original_ids, original_scores, expanded, draws, result, replicate,
                splits, connection, phase, first_parity=None, expected_tasks=4425):
    predictions, _, settings, tuning = result
    vectors = summarize_scores(base, expanded, predictions)
    index = np.searchsorted(original_ids, draws.original_patient_id.to_numpy(int))
    require(np.array_equal(original_ids[index], draws.original_patient_id.to_numpy(int)), "Unknown drawn patient.")
    fixed = {m: float(original_scores[m][index].mean()) for m in ALL}
    refit = {m: float(vectors[m].mean()) for m in ALL}
    require(abs(fixed["persistence"] - refit["persistence"]) <= 1e-9,
            "Fixed and refitted persistence scores disagree on the same patient draws.")
    require(len(settings) == 15 and len(tuning) == 105, "A refit lacks the complete selection and tuning grid.")
    timings, warning_rows = [], []
    for (encoded,) in connection.execute("SELECT payload FROM tasks WHERE key LIKE ?", (phase + "/%",)):
        row = json.loads(encoded)
        timings.append(dict(method=row["method"], stage="outer" if row["inner_fold"] == 0 else "inner",
                            seconds=row["fit_seconds"]))
        warning_rows.extend(dict(outer_fold=row["outer_fold"], inner_fold=row["inner_fold"],
            method=row["method"], location=row["location"], **w) for w in row["warnings"])
    require(len(timings) == expected_tasks, "A completed refit lacks its expected location/branch tasks.")
    timing_table = pd.DataFrame(timings).groupby(["method", "stage"]).seconds.agg(["sum", "max", "count"]).reset_index()
    active = connection.execute("SELECT SUM(seconds) FROM runtimes WHERE phase=?", (phase,)).fetchone()[0]
    patient_scores = [dict(copy_id=int(p), original_patient_id=int(draws.iloc[int(p)].original_patient_id),
        method=m, mae_db=float(v)) for m in ALL for p, v in zip(np.unique(expanded["patients"]), vectors[m])]
    return dict(replicate=int(replicate), active_seconds=float(active or 0),
        unique_patients=int(draws.original_patient_id.nunique()), eye_rows=len(expanded["keys"]),
        draws=draws.to_dict("records"), patient_scores=patient_scores, refit_mae=refit, fixed_mae=fixed,
        settings=settings, tuning=tuning, split_audit=splits, warnings=warning_rows,
        fit_timing=timing_table.to_dict("records"), first_refit_parity_error_db=first_parity,
        forecasts={m: values.tolist() for m, values in predictions.items()})


def open_checkpoint(calibration, configuration):
    connection = calibration.connect_checkpoint(ROOT / "50_nonlinear_refit_checkpoint.sqlite", configuration)
    connection.execute("CREATE TABLE IF NOT EXISTS replicates (replicate INTEGER PRIMARY KEY, payload BLOB NOT NULL, sha256 TEXT NOT NULL)")
    connection.commit()
    return connection


def commit_replicate(connection, result, phase):
    text = canonical(result).encode("utf-8")
    checksum = hashlib.sha256(text).hexdigest()
    compressed = zlib.compress(text, level=6)
    require(connection.execute("SELECT 1 FROM replicates WHERE replicate=?", (result["replicate"],)).fetchone() is None,
            "A completed resample was scheduled twice.")
    # Commit full OOF forecasts, patient scores, draws, all pooled tuning losses,
    # selections, splits and warnings before recycling temporary candidate fits.
    with connection:
        connection.execute("INSERT INTO replicates VALUES (?,?,?)", (result["replicate"], compressed, checksum))
        connection.execute("DELETE FROM tasks WHERE key LIKE ?", (phase + "/%",))
        for prefix in ("choice/", "tune/"):
            connection.execute("DELETE FROM products WHERE name LIKE ?", (prefix + phase + "/%",))


def iter_results(connection):
    for replicate, blob, checksum in connection.execute("SELECT replicate,payload,sha256 FROM replicates ORDER BY replicate"):
        raw = zlib.decompress(blob)
        require(hashlib.sha256(raw).hexdigest() == checksum, "A completed resample's checksum failed.")
        result = json.loads(raw)
        require(result["replicate"] == replicate, "A saved resample has the wrong index.")
        yield result


def final_statistics(records, original_means, planned=BOOTSTRAPS):
    require(len(records) == planned, "Do not calculate final percentile ranges from an unfinished batch.")
    refit = pd.DataFrame([r["refit_mae"] for r in records])
    fixed = pd.DataFrame([r["fixed_mae"] for r in records])
    summary, contrasts, endpoints = [], [], []
    for method in ALL:
        rlo, rhi = np.quantile(refit[method], [.025, .975])
        flo, fhi = np.quantile(fixed[method], [.025, .975])
        summary.append(dict(method=method, original_mae_db=original_means[method],
            refit_mean_mae_db=float(refit[method].mean()), refit_shift_db=float(refit[method].mean() - original_means[method]),
            refit_minus_fixed_mean_db=float((refit[method] - fixed[method]).mean()),
            refit_low_db=rlo, refit_high_db=rhi, fixed_low_db=flo, fixed_high_db=fhi,
            resamples=planned))
    for model, comparator in PAIRS:
        rd = (refit[model] - refit[comparator]).to_numpy()
        fd = (fixed[model] - fixed[comparator]).to_numpy()
        original = original_means[model] - original_means[comparator]
        rlo, rhi = np.quantile(rd, [.025, .975])
        flo, fhi = np.quantile(fd, [.025, .975])
        change_low, change_high = np.quantile(rd - fd, [.025, .975])
        contrasts.append(dict(model=model, comparator=comparator, original_difference_db=original,
            refit_mean_difference_db=float(rd.mean()), refit_shift_db=float(rd.mean() - original),
            refit_low_db=rlo, refit_high_db=rhi, fixed_low_db=flo, fixed_high_db=fhi,
            refit_minus_fixed_mean_db=float((rd - fd).mean()),
            refit_minus_fixed_low_db=change_low, refit_minus_fixed_high_db=change_high,
            resamples_lower=int(np.sum(rd < -1e-12)), resamples_tied=int(np.sum(np.abs(rd) <= 1e-12)),
            resamples_higher=int(np.sum(rd > 1e-12)), resamples=planned))
        half = planned // 2
        for label, values in (("first_half", rd[:half]), ("last_half", rd[half:]), ("all", rd)):
            lo, hi = np.quantile(values, [.025, .975])
            endpoints.append(dict(model=model, comparator=comparator, draws=label,
                                  count=len(values), low_db=lo, high_db=hi))
    return dict(summary=pd.DataFrame(summary), paired_contrasts=pd.DataFrame(contrasts),
                mc_endpoint_check=pd.DataFrame(endpoints))


def export_outputs(connection, original_means, original, complete):
    import csv
    records, score_rows, choices, tuning, splits, warning_rows, runtime_rows, timing = [], [], [], [], [], [], [], []
    draw_fields = ["replicate", "copy_id", "original_patient_id", "fold", "eyes"]
    patient_fields = ["replicate", "copy_id", "original_patient_id", "method", "mae_db"]
    with (ROOT / "50_patient_draws.csv").open("w", encoding="utf-8", newline="") as df, \
         (ROOT / "50_patient_scores.csv").open("w", encoding="utf-8", newline="") as pf:
        dw, pw = csv.DictWriter(df, fieldnames=draw_fields), csv.DictWriter(pf, fieldnames=patient_fields)
        dw.writeheader()
        pw.writeheader()
        for r in iter_results(connection):
            number = r["replicate"]
            records.append({k: r[k] for k in ("replicate", "refit_mae", "fixed_mae")})
            dw.writerows(dict(replicate=number, **x) for x in r["draws"])
            pw.writerows(dict(replicate=number, **x) for x in r["patient_scores"])
            for method in ALL:
                score_rows.append(dict(replicate=number, method=method,
                    refit_mae_db=r["refit_mae"][method], fixed_forecast_mae_db=r["fixed_mae"][method]))
            choices.extend(dict(replicate=number, **x) for x in r["settings"])
            tuning.extend(dict(replicate=number, **x) for x in r["tuning"])
            splits.extend(dict(replicate=number, **x) for x in r["split_audit"])
            warning_rows.extend(dict(replicate=number, **x) for x in r["warnings"])
            timing.extend(dict(replicate=number, **x) for x in r["fit_timing"])
            runtime_rows.append({"replicate": number, **{k: r[k] for k in ("active_seconds", "unique_patients", "eye_rows")}})
    tables = dict(replicate_scores=pd.DataFrame(score_rows), selected_candidates=pd.DataFrame(choices),
        inner_tuning=pd.DataFrame(tuning), split_audit=pd.DataFrame(splits), fit_timing=pd.DataFrame(timing),
        runtime=pd.DataFrame(runtime_rows), warnings=pd.DataFrame(warning_rows, columns=["replicate", "outer_fold", "inner_fold", "method", "location", "category", "message"]))
    progress_rows = []
    for (text,) in connection.execute("SELECT payload FROM tasks ORDER BY key"):
        row = json.loads(text)
        progress_rows.append({k: row[k] for k in ("phase", "outer_fold", "inner_fold", "method", "location", "fit_seconds")})
    tables["current_progress"] = pd.DataFrame(progress_rows)
    if complete:
        require([r["replicate"] for r in records] == list(range(1, BOOTSTRAPS + 1)), "Final replicate indices differ from the plan.")
        tables.update(final_statistics(records, original_means, planned=BOOTSTRAPS))
        selected = tables["selected_candidates"]
        grid = pd.MultiIndex.from_product([METHODS, range(1, 6), OPTIONS],
                                          names=["method", "outer_fold", "selected_option"])
        frequencies = selected.groupby(["method", "outer_fold", "selected_option"]).size().reindex(grid, fill_value=0).rename("count").reset_index()
        frequencies["resamples"] = BOOTSTRAPS
        frequencies["fraction"] = frequencies["count"] / BOOTSTRAPS
        tables["selection_frequencies"] = frequencies
        stability = []
        for method in METHODS:
            groups = selected[selected.method == method].groupby("replicate").selected_option
            persistence = groups.apply(lambda x: bool((x == "persistence").all()))
            active = groups.apply(lambda x: bool(x.str.startswith(("squared_", "absolute_")).any()))
            stability.append(dict(method=method, all_five_folds_persistence=int(persistence.sum()),
                                  any_fold_boosting=int(active.sum()), resamples=BOOTSTRAPS))
        tables["replicate_selection"] = pd.DataFrame(stability)
        # An archive preserves each full OOF prediction array without a multi-GB long CSV.
        archive_path = ROOT / "50_oof_forecasts.zip"
        temporary = ROOT / "50_oof_forecasts.tmp.zip"
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_STORED) as archive:
            for r in iter_results(connection):
                expanded, manifest = resample_patients(original, r["replicate"])
                require(manifest.to_dict("records") == r["draws"], "OOF archive draw reconstruction failed.")
                buffer = io.BytesIO()
                np.savez_compressed(buffer, copy_id=expanded["patients"],
                    original_patient_id=expanded["original_patients"], eye=np.array([e for _, e in expanded["keys"]]),
                    fold=expanded["folds"], visit3=expanded["last"], visit4=expanded["actual"],
                    locations=np.array(VF[:expanded["actual"].shape[1]]),
                    **{f"forecast_{m}": np.asarray(r["forecasts"][m]) for m in ALL})
                archive.writestr(f"resample_{r['replicate']:04d}.npz", buffer.getvalue())
        temporary.replace(archive_path)
    for name, table in tables.items():
        table.to_csv(ROOT / f"50_{name}.csv", index=False)
    # Excel contains compact review tables; full draws/scores/tuning remain in CSV/SQLite.
    temporary = ROOT / "50_nonlinear_refit_results.tmp.xlsx"
    with pd.ExcelWriter(temporary, engine="openpyxl") as writer:
        for name, table in tables.items():
            if name not in ("inner_tuning", "split_audit", "fit_timing"):
                table.to_excel(writer, sheet_name=name[:31], index=False)
    temporary.replace(ROOT / "50_nonlinear_refit_results.xlsx")
    if complete:
        make_figures(tables)
    return tables


def make_figures(tables):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    contrast = tables["paired_contrasts"]
    labels = ["Full photo minus perimetry", "Crop minus perimetry", "Full photo minus persistence",
              "Crop minus persistence", "Perimetry minus persistence", "Crop minus full photo"]
    fig, ax = plt.subplots(figsize=(8.6, 4.8), layout="constrained")
    for i, row in enumerate(contrast.itertuples(index=False)):
        ax.hlines(i - .12, row.fixed_low_db, row.fixed_high_db, color="#888888", lw=2)
        ax.hlines(i + .12, row.refit_low_db, row.refit_high_db, color="#245e85", lw=2)
        ax.scatter(row.original_difference_db, i, color="#b45721", marker="D", s=28, zorder=3)
    ax.axvline(0, color="black", lw=.8, ls="--")
    ax.set_yticks(range(len(labels)), labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Patient-weighted MAE difference (dB); negative favours first model")
    ax.set_title("Nonlinear refit sensitivity: fixed original patient-fold strata", fontsize=11)
    ax.legend(handles=[Line2D([0], [0], color="#888888", lw=2, label="Fixed-forecast 95% percentile range"),
        Line2D([0], [0], color="#245e85", lw=2, label="Refitted and retuned 95% percentile range"),
        Line2D([0], [0], marker="D", color="#b45721", ls="", label="Original nested-CV contrast")], fontsize=8)
    for ext in ("pdf", "png"):
        fig.savefig(ROOT / f"50_nonlinear_refit_contrasts.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    frequencies = tables["selection_frequencies"]
    options = ("persistence", "mean_residual", "median_residual", "squared_20", "squared_60", "absolute_20", "absolute_60")
    colors = ("#bdbdbd", "#a6cee3", "#1f78b4", "#b2df8a", "#33a02c", "#fdbf6f", "#ff7f00")
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.8), sharey=True, layout="constrained")
    for ax, method, title in zip(axes, METHODS, ("Perimetry", "Full photograph", "Optic nerve head crop")):
        bottom = np.zeros(5)
        for option, color in zip(options, colors):
            subset = frequencies[(frequencies.method == method) & (frequencies.selected_option == option)]
            value = subset.set_index("outer_fold").fraction.reindex(range(1, 6), fill_value=0).to_numpy()
            ax.bar(range(1, 6), value, bottom=bottom, color=color, label=option)
            bottom += value
        ax.set_title(title, fontsize=10)
        ax.set_xticks(range(1, 6))
        ax.set_xlabel("Original outer fold")
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("Fraction of completed patient resamples")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=4, fontsize=8)
    for ext in ("pdf", "png"):
        fig.savefig(ROOT / f"50_nonlinear_selection_stability.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--max-minutes", type=float, default=30)
    args = parser.parse_args()
    require(args.jobs >= 1 and np.isfinite(args.max_minutes) and args.max_minutes > 0,
            "--jobs and --max-minutes must be positive.")
    started = now()
    deadline = time.perf_counter() + args.max_minutes * 60
    state = dict(status="started", started_utc=started, planned_resamples=BOOTSTRAPS,
                 jobs=args.jobs, max_minutes=args.max_minutes)
    export_error = None
    lock = old_lock = connection = pool = None
    log("STEP 50: 1,000 complete nested nonlinear patient-resampled refits")
    try:
        lock = acquire_lock(ROOT / "50_run.lock")
        old_lock = acquire_lock(ROOT / "49_run.lock")
        require(digest(ROOT / "49_calibrate_nonlinear_refit.py") == SHA49, "Step49 source changed or is missing.")
        calibration = importlib.import_module("49_calibrate_nonlinear_refit")
        require(digest(ROOT / "34_verify_nonlinear_and_floor_audit.py") == calibration.SHA34, "Step34 source changed.")
        audit = calibration.import_file("audit50", ROOT / "34_verify_nonlinear_and_floor_audit.py")
        source, report33, hashes33 = audit.load_sources()
        import sklearn
        import openpyxl
        import matplotlib
        require(sklearn.__version__ == report33["runtime"]["sklearn"], "scikit-learn differs from Step33.")
        require(tuple(source.OPTIONS) == OPTIONS and tuple(source.VF) == VF and tuple(source.INPUTS) == METHODS,
                "The original nonlinear candidate, feature-location or branch definitions changed.")
        runtime = dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, sklearn=sklearn.__version__)
        pipeline = source.load_step32()
        base = pipeline.load_base()
        full, hashes = pipeline.load_inputs(base)
        data = calibration.keep_data(full)
        require(len(data["keys"]) == 163 and len(np.unique(data["patients"])) == 91
                and data["actual"].shape == (163, 59), "Original cohort changed.")
        reference = audit.load_reference(data, "full_cohort")
        original, first_reference, old_settings, old_tuning, hashes49 = preflight(calibration, data, reference, runtime, hashes)
        original_scores = summarize_scores(base, data, original)
        original_ids = np.unique(data["patients"])
        original_means = {m: float(original_scores[m].mean()) for m in ALL}
        configuration = dict(script_sha256=digest(Path(__file__)), step49_sha256=SHA49,
            input_hashes=hashes, step33_outputs=hashes33, step49_reference_hashes=hashes49, runtime=runtime,
            resamples=BOOTSTRAPS, master_seed=MASTER_SEED, cohort=dict(eyes=163, patients=91, locations=source.VF),
            candidates=list(source.OPTIONS), tree_parameters=source.TREE_PARAMS,
            sampler="SeedSequence([20261212, replicate]) for replicates1..1000; whole-patient draws within fixed original folds",
            fit_seeds="Original Step33 full-cohort split/location seeds, unchanged across resamples",
            design="Refit scaling, camera encoding, all 59 locations and all7 candidate choices inside original nested patient folds",
            images="Fixed ImageNet normalization and centre crop; all 1024 frozen CLS features per view; no encoder retraining",
            target="Original raw history coding/anchor; per-location measurable visit4 fits; no target imputation",
            comparisons=[list(p) for p in PAIRS], original_means=original_means,
            reporting="Fixed and refitted paired 2.5/97.5 percentiles, means and shifts; selection counts; first/last-half endpoint diagnostic",
            inference="Additional internal descriptive sensitivity; no nominal coverage claim, p values or multiplicity-adjusted inference",
            selection_interpretation="Choosing a boosting candidate does not by itself prove image use or nonconstant trees",
            conditioning="Original fold strata, cohort, recorded horizon, model/architecture/protocol choices and pretrained features",
            already_observed="Step33 results and Step49 first patient resample were observed before this batch plan; not preregistered")
        connection = open_checkpoint(calibration, configuration)
        created = connection.execute("SELECT value FROM metadata WHERE name='created_utc'").fetchone()[0]
        write_json(ROOT / "50_analysis_plan.json", dict(created_before_new_fitting_utc=created, **configuration))
        completed = [r[0] for r in connection.execute("SELECT replicate FROM replicates ORDER BY replicate")]
        require(completed == list(range(1, len(completed) + 1)), "Completed resamples are not a contiguous planned sequence.")
        require(len(completed) <= BOOTSTRAPS, "Checkpoint contains too many resamples.")
        pending_phases = {r[0].split('/')[0] for r in connection.execute("SELECT key FROM tasks")}
        require(not pending_phases or pending_phases == {f"b{len(completed)+1:04d}"},
                "Partial tasks do not match the next planned resample. Preserve the checkpoint and share this error.")
        log(f"Verified 163 eyes / 91 patients; all 59 locations, all 1024 features, original patient folds and unchanged candidates.")
        log("Completed Step49 original replay reused; its full original tuning is not rerun for every batch.")
        log(f"Completed refits: {len(completed)}/{BOOTSTRAPS}. Current partial tasks are preserved.")
        log(f"Workers={args.jobs}; native threads=1; scheduling budget={args.max_minutes:g} minutes.")
        log("One Step49 resample took 5.93 minutes. At that rate 1,000 fits would take about 100 hours; actual runtimes can vary.")
        log("No final percentile intervals are calculated until all 1,000 planned resamples finish.")
        calibration.log = progress
        calibration.initialize_worker()
        if args.jobs > 1 and len(completed) < BOOTSTRAPS:
            pool = ProcessPoolExecutor(max_workers=args.jobs, mp_context=multiprocessing.get_context("spawn"),
                                       initializer=calibration.initialize_worker)
        for number in range(len(completed) + 1, BOOTSTRAPS + 1):
            if time.perf_counter() >= deadline:
                raise calibration.Paused()
            phase = f"b{number:04d}"
            expanded, draws = resample_patients(data, number)
            splits = split_audit(expanded, calibration)
            log(f"Resample {number}/{BOOTSTRAPS}: {draws.original_patient_id.nunique()} distinct patients in 91 draws, {len(expanded['keys'])} eye rows.")
            phase_start = time.perf_counter()
            try:
                with threadpool_limits(limits=1):
                    result = calibration.nested_phase(base, source, expanded, phase, connection, pool, deadline, tuple(range(59)))
            finally:
                with connection:
                    connection.execute("INSERT INTO runtimes VALUES (?,?,?)", (started, phase, time.perf_counter() - phase_start))
            parity = compare_first(result, first_reference, old_settings, old_tuning) if number == 1 else None
            if number == 1:
                log(f"PASS: complete first refit reproduces Step49 forecasts/choices/all 105 inner losses; max forecast difference={parity:.3g} dB.")
                write_json(ROOT / "50_first_refit_check.json", dict(complete=True,
                    raw_forecast_maximum_difference_db=parity, all15_selections_match=True,
                    all105_inner_candidate_losses_match_within_1e_9_db=True,
                    reference="Completed Step49 patient_resample; same 91 draws and original folds"))
            record = pack_result(base, original_ids, original_scores, expanded, draws, result, number, splits,
                                 connection, phase, first_parity=parity)
            commit_replicate(connection, record, phase)
            completed.append(number)
            log(f"Saved complete refit {number}/{BOOTSTRAPS}; active time {record['active_seconds']/60:.2f} min; persistence weighting verified.")
        state.update(status="complete", completed_utc=now())
    except (KeyboardInterrupt, calibration.Paused if 'calibration' in locals() else KeyboardInterrupt):
        state.update(status="paused", stopped_utc=now())
        log("Paused with completed refits and partial-location fits saved. Repeat the same command to resume.")
    except Exception as error:
        state.update(status="error", stopped_utc=now(), error=f"{type(error).__name__}: {error}")
        log(f"ERROR: {type(error).__name__}: {error}")
        raise
    finally:
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)
        if connection is not None:
            count = connection.execute("SELECT COUNT(*) FROM replicates").fetchone()[0]
            state.update(completed_resamples=int(count), final_ranges_available=count == BOOTSTRAPS,
                saved_partial_location_tasks=int(connection.execute("SELECT COUNT(*) FROM tasks").fetchone()[0]))
            try:
                tables = export_outputs(connection, original_means, data, count == BOOTSTRAPS)
                if count == BOOTSTRAPS:
                    for row in tables["paired_contrasts"].itertuples(index=False):
                        log(f"{row.model} minus {row.comparator}: original {row.original_difference_db:+.4f}; refit range [{row.refit_low_db:+.4f}, {row.refit_high_db:+.4f}] dB; mean shift {row.refit_shift_db:+.4f} dB.")
                    log("All1,000 complete refits finished. Raw descriptive ranges do not establish nominal confidence coverage or clinical validity.")
                else:
                    log(f"Progress: {count}/{BOOTSTRAPS} complete resamples. No final interval was produced.")
            except Exception as error:
                export_error = error
                state.update(status="error", export_error=f"{type(error).__name__}: {error}",
                             final_ranges_available=False)
                log(f"Export failed: {type(error).__name__}: {error}. Completed checkpoint fits are preserved.")
            finally:
                connection.close()
        if old_lock is not None:
            old_lock.close()
        if lock is not None:
            lock.close()
        state["scope"] = "Fixed-fold nonlinear refit sensitivity; original architecture/encoder, censoring assumptions and independent clinical/external validation remain separate."
        (ROOT / "50_nonlinear_refit_report.txt").write_text("\n".join(LINES) + "\n", encoding="utf-8")
        outputs = sorted(p for p in ROOT.glob("50_*") if p.is_file() and
            p.suffix in (".csv", ".xlsx", ".pdf", ".png", ".zip") and ".tmp." not in p.name)
        state["output_hashes"] = [dict(file=p.name, bytes=p.stat().st_size, sha256=digest(p)) for p in outputs]
        write_json(ROOT / "50_nonlinear_refit_report.json", state)
        if export_error is not None:
            raise export_error
    log("Saved 50_ checkpoint, plan, CSV/Excel progress and report beside this script; earlier files and manuscript preserved.")


if __name__ == "__main__":
    main()
