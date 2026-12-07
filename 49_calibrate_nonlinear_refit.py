"""Resumable complete Step 33 replay and ONE whole-patient nonlinear refit.

Run beside the completed Step 29--34 inputs. All new files use prefix 49_.
No confidence interval is estimated from this single resample. The original
model family, raw history encoding, candidate order and five folds are fixed.
"""
from __future__ import annotations

import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import multiprocessing
from pathlib import Path
import platform
import sqlite3
import time
import warnings

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
SHA33 = "90e9f5a8cee858464b9c39656755e75a8bae0dc59b8664c0283486ec782164bc"
SHA34 = "f37de0f04e87d6fec7ffe0ce2d8e8bc19d9da40f7d95335c829a7625beb9f182"
METHODS = ("hgb_perimetry", "hgb_full_photo", "hgb_onh_crop")
ALL = ("persistence", *METHODS)
PHASES = ("original_replay", "patient_resample")
PAIRS = ((METHODS[1], METHODS[0]), (METHODS[2], METHODS[0]),
         (METHODS[1], "persistence"), (METHODS[2], "persistence"),
         (METHODS[0], "persistence"))
MASTER_SEED = 20261212
TOLERANCE = 1e-9
FITTER = None
LINES = []


class Paused(Exception):
    pass


def require(condition, message):
    if not condition:
        raise ValueError(message)


def log(message):
    LINES.append(str(message))
    print(message, flush=True)


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, allow_nan=False)


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def import_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def initialize_worker():
    global FITTER
    path = ROOT / "33_compare_nonlinear_forecasts.py"
    require(digest(path) == SHA33, "Step 33 source changed before worker startup.")
    FITTER = import_file("pointwise49", path)


def fit_task(j, x, z, train_last, test_last, actual, copy_ids, options, seed):
    if FITTER is None:
        initialize_worker()
    start = time.perf_counter()
    with threadpool_limits(limits=1), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        index, prediction = FITTER.fit_location(
            j, x, z, train_last, test_last, actual, copy_ids, options, seed)
    require(index == j, "A worker returned the wrong location.")
    require(set(prediction) == set(options), "A worker omitted a candidate.")
    require(all(np.isfinite(v).all() for v in prediction.values()), "Nonfinite worker forecasts.")
    return dict(location=j, options=list(options), seed=int(seed),
                prediction={k: v.tolist() for k, v in prediction.items()},
                fit_seconds=time.perf_counter() - start,
                warnings=[dict(category=w.category.__name__, message=str(w.message)) for w in caught])


def keep_data(data):
    names = ("patients", "folds", "last", "actual", "numeric", "devices")
    result = {name: data[name].copy() for name in names}
    result["original_patients"] = data["patients"].copy()
    result["keys"] = list(data["keys"])
    wanted = ("perimetry_metadata", "full_imagenet_center_crop", "roi_imagenet_center_crop")
    result["images"] = {m: None if data["images"][m] is None else data["images"][m].copy()
                        for m in wanted}
    return result


def resample_patients(data):
    """Draw whole patients within each original fold, with 91 copy labels.

    Copy labels are weights for repeated draws, not new biological patients.
    Every copy of an original patient remains in that patient's original fold.
    """
    rng = np.random.default_rng(np.random.SeedSequence([MASTER_SEED, 1]))
    indices, labels, manifest = [], [], []
    for fold in range(1, 6):
        available = np.unique(data["original_patients"][data["folds"] == fold])
        require(len(available) > 0, "An original patient-fold stratum is empty.")
        for original in rng.choice(available, size=len(available), replace=True):
            selected = np.flatnonzero(data["original_patients"] == original)
            require(np.all(data["folds"][selected] == fold), "A biological patient spans folds.")
            copy = len(manifest)
            indices.extend(selected.tolist())
            labels.extend([copy] * len(selected))
            manifest.append(dict(copy_id=copy, original_patient_id=int(original),
                                 fold=fold, eyes=len(selected)))
    index = np.asarray(indices, int)
    result = {name: value[index] for name, value in data.items() if isinstance(value, np.ndarray)}
    result["patients"] = np.asarray(labels, int)
    result["keys"] = [data["keys"][i] for i in index]
    result["images"] = {m: None if value is None else value[index]
                        for m, value in data["images"].items()}
    require(len(np.unique(result["patients"])) == len(np.unique(data["patients"])),
            "The number of patient draws changed.")
    for row in manifest:
        copied = result["patients"] == row["copy_id"]
        original = data["original_patients"] == row["original_patient_id"]
        require(result["keys"][int(np.flatnonzero(copied)[0])][0] == row["original_patient_id"],
                "An eye lost its original patient identifier.")
        require([k for k, use in zip(result["keys"], copied) if use]
                == [k for k, use in zip(data["keys"], original) if use],
                "A sampled patient lost an eligible eye.")
    return result, pd.DataFrame(manifest)


def check_split(data, train, test):
    require(train.any() and test.any(), "An expanded training or validation set is empty.")
    require(not (set(data["original_patients"][train]) & set(data["original_patients"][test])),
            "Biological patient leakage across a bootstrap split.")
    require(not (set(data["patients"][train]) & set(data["patients"][test])),
            "A patient copy leaked across a split.")


def connect_checkpoint(path, configuration):
    connection = sqlite3.connect(path)
    connection.execute("PRAGMA synchronous=FULL")
    connection.execute("CREATE TABLE IF NOT EXISTS metadata (name TEXT PRIMARY KEY, value TEXT NOT NULL)")
    connection.execute("CREATE TABLE IF NOT EXISTS tasks (key TEXT PRIMARY KEY, payload TEXT NOT NULL)")
    connection.execute("CREATE TABLE IF NOT EXISTS products (name TEXT PRIMARY KEY, payload TEXT NOT NULL)")
    connection.execute("CREATE TABLE IF NOT EXISTS runtimes (started TEXT, phase TEXT, seconds REAL)")
    encoded = canonical(configuration)
    previous = connection.execute("SELECT value FROM metadata WHERE name='configuration'").fetchone()
    if previous is not None:
        require(previous[0] == encoded,
                "Checkpoint code, inputs or package versions changed. Preserve the checkpoint and share this error.")
    else:
        with connection:
            connection.execute("INSERT INTO metadata VALUES (?,?)", ("configuration", encoded))
            connection.execute("INSERT INTO metadata VALUES (?,?)", ("created_utc", now()))
    return connection


def save_product(connection, name, value):
    encoded = canonical(value)
    old = connection.execute("SELECT payload FROM products WHERE name=?", (name,)).fetchone()
    if old is not None:
        require(old[0] == encoded, "A resumed derived result differs from its checkpoint.")
    else:
        with connection:
            connection.execute("INSERT INTO products VALUES (?,?)", (name, encoded))


def task_key(phase, outer, inner, method, j):
    return f"{phase}/{outer}/{inner}/{method}/{j}"


def read_task(connection, phase, outer, inner, method, j, options, seed, count):
    key = task_key(phase, outer, inner, method, j)
    row = connection.execute("SELECT payload FROM tasks WHERE key=?", (key,)).fetchone()
    if row is None:
        return None
    result = json.loads(row[0])
    require(result["location"] == j and result["options"] == list(options)
            and result["seed"] == seed, "A checkpoint task has different scientific settings.")
    vectors = {o: np.asarray(result["prediction"][o], float) for o in options}
    require(all(v.shape == (count,) and np.isfinite(v).all() for v in vectors.values()),
            "A checkpoint prediction has invalid shape or values.")
    return vectors


def forecast_context(base, source, data, train, test, phase, outer, inner,
                     method, options, connection, pool, deadline, locations):
    check_split(data, train, test)
    seed = source.SEED + outer * 1000 + inner * 100
    products = {o: np.full((int(test.sum()), len(locations)), np.nan) for o in options}
    missing = []
    for column, j in enumerate(locations):
        cached = read_task(connection, phase, outer, inner, method, j, options, seed, int(test.sum()))
        if cached is None:
            missing.append((column, j))
        else:
            for option in options:
                products[option][:, column] = cached[option]
    if not missing:
        return products
    if time.perf_counter() >= deadline:
        raise Paused()
    x, z, _ = base.design_pair(data, source.INPUTS[method], train, test)
    pending = {}
    todo = iter(missing)
    finished = 0
    last_update = time.perf_counter()

    def submit_one():
        if time.perf_counter() >= deadline:
            return False
        item = next(todo, None)
        if item is None:
            return False
        column, j = item
        args = (j, x, z, data["last"][train], data["last"][test], data["actual"][train],
                data["patients"][train], list(options), seed)
        if pool is None:
            result = fit_task(*args)
            accept(column, j, result)
        else:
            pending[pool.submit(fit_task, *args)] = (column, j)
        return True

    def accept(column, j, result):
        nonlocal finished, last_update
        vectors = {o: np.asarray(result["prediction"][o], float) for o in options}
        require(all(v.shape == (int(test.sum()),) and np.isfinite(v).all() for v in vectors.values()),
                "New task prediction has invalid shape or values.")
        with connection:
            connection.execute("INSERT INTO tasks VALUES (?,?)",
                (task_key(phase, outer, inner, method, j), canonical(dict(
                    phase=phase, outer_fold=outer, inner_fold=inner, method=method, **result))))
        for option in options:
            products[option][:, column] = vectors[option]
        finished += 1
        if finished % 15 == 0 or time.perf_counter() - last_update > 45:
            log(f"{phase}: outer {outer}, inner {inner or 'outer-refit'}, {method}: "
                f"{len(locations) - len(missing) + finished}/{len(locations)} locations saved.")
            last_update = time.perf_counter()

    if pool is None:
        while submit_one():
            pass
    else:
        for _ in range(pool._max_workers):
            if not submit_one():
                break
        while pending:
            done, _ = wait(pending, timeout=5, return_when=FIRST_COMPLETED)
            for future in done:
                column, j = pending.pop(future)
                accept(column, j, future.result())
            for _ in done:
                submit_one()
    if finished != len(missing):
        raise Paused()
    require(all(np.isfinite(v).all() for v in products.values()), "Incomplete candidate matrix.")
    return products


def nested_phase(base, source, data, phase, connection, pool, deadline, locations):
    f, p = data["folds"], data["patients"]
    forecasts = {"persistence": data["last"][:, locations].copy(),
                 **{m: np.full((len(p), len(locations)), np.nan) for m in METHODS}}
    settings, tuning = [], []
    for outer in range(1, 6):
        losses = {m: {o: [] for o in source.OPTIONS} for m in METHODS}
        for inner in range(1, 6):
            if inner == outer:
                continue
            train, test = (f != outer) & (f != inner), f == inner
            for method in METHODS:
                predictions = forecast_context(base, source, data, train, test, phase, outer, inner,
                    method, source.OPTIONS, connection, pool, deadline, locations)
                for option, prediction in predictions.items():
                    _, values = base.patient_errors(prediction, data["actual"][test][:, locations], p[test])
                    losses[method][option].extend(values.tolist())
        train, test = f != outer, f == outer
        for method in METHODS:
            means = {o: float(np.mean(v)) for o, v in losses[method].items()}
            selected = min(source.OPTIONS, key=lambda o: (round(means[o], 12), source.OPTIONS.index(o)))
            choice = dict(phase=phase, outer_fold=outer, method=method,
                          selected_option=selected, inner_mae_db=means[selected])
            save_product(connection, f"choice/{phase}/{outer}/{method}", choice)
            settings.append(choice)
            for option in source.OPTIONS:
                row = dict(phase=phase, outer_fold=outer, method=method, option=option,
                           inner_mae_db=means[option], selected=int(option == selected))
                save_product(connection, f"tune/{phase}/{outer}/{method}/{option}", row)
                tuning.append(row)
            predictions = forecast_context(base, source, data, train, test, phase, outer, 0,
                method, [selected], connection, pool, deadline, locations)
            forecasts[method][test] = predictions[selected]
        log(f"{phase}: complete outer fold {outer}/5, all {len(locations)} locations and all candidates.")
    require(all(np.isfinite(v).all() for v in forecasts.values()), "An OOF forecast is incomplete.")
    scores = {}
    for method in ALL:
        ids, values = base.patient_errors(forecasts[method], data["actual"][:, locations], p)
        require(np.array_equal(ids, np.unique(p)), "Patient score ordering changed.")
        scores[method] = values
    return forecasts, scores, settings, tuning


def verify_replay(data, result, reference, saved_settings, saved_tuning):
    forecasts, scores, settings, tuning = result
    checks = []
    for method in ALL:
        error = float(np.max(np.abs(forecasts[method] - reference[method])))
        require(error <= TOLERANCE, f"Complete nested replay differs for {method}: {error:.6g} dB.")
        checks.append(dict(check="oof_prediction", method=method, maximum_difference=error))
    actual = pd.DataFrame(settings).set_index(["outer_fold", "method"]).sort_index()
    expected = saved_settings[saved_settings.cohort == "full_cohort"].set_index(["outer_fold", "method"]).sort_index()
    expected = expected.loc[actual.index]
    require(actual.selected_option.equals(expected.selected_option), "Nested replay selected different candidates.")
    diff = float(np.max(np.abs(actual.inner_mae_db - expected.inner_mae_db)))
    require(diff <= TOLERANCE, "Selected inner-validation losses differ from Step 33.")
    got = pd.DataFrame(tuning).set_index(["outer_fold", "method", "option"]).sort_index()
    old = saved_tuning[saved_tuning.cohort == "full_cohort"].set_index(["outer_fold", "method", "option"]).sort_index()
    require(got.index.equals(old.index), "Candidate tuning keys differ from Step 33.")
    difference = float(np.max(np.abs(got.inner_mae_db - old.inner_mae_db)))
    require(difference <= TOLERANCE, "The complete inner candidate grid did not reproduce Step 33.")
    checks.append(dict(check="all_inner_candidate_losses", method="all", maximum_difference=difference))
    return pd.DataFrame(checks)


def export_phase(base, data, phase, result, locations):
    predictions, scores, settings, tuning = result
    ids = np.unique(data["patients"])
    lookup = {int(p): int(data["original_patients"][np.flatnonzero(data["patients"] == p)[0]]) for p in ids}
    score_rows = [dict(phase=phase, method=m, copy_id=int(p), original_patient_id=lookup[int(p)],
                       mae_db=float(value)) for m in ALL for p, value in zip(ids, scores[m])]
    pd.DataFrame(score_rows).to_csv(ROOT / f"49_{phase}_patient_scores.csv", index=False)
    arrays = dict(copy_id=data["patients"], original_patient_id=data["original_patients"],
                  eye=np.array([e for _, e in data["keys"]]), fold=data["folds"],
                  locations=np.array([FITTER.VF[j] for j in locations]),
                  visit3=data["last"][:, locations], visit4=data["actual"][:, locations],
                  **{f"forecast_{m}": v for m, v in predictions.items()})
    np.savez_compressed(ROOT / f"49_{phase}_oof_arrays.npz", **arrays)
    frames = []
    for method in ALL:
        for col, j in enumerate(locations):
            frames.append(pd.DataFrame(dict(phase=phase, method=method,
                copy_id=data["patients"], original_patient_id=data["original_patients"],
                eye=[e for _, e in data["keys"]], fold=data["folds"], location=FITTER.VF[j],
                visit4=data["actual"][:, j], forecast_db=predictions[method][:, col])))
    pd.concat(frames, ignore_index=True).to_csv(ROOT / f"49_{phase}_oof_predictions.csv", index=False)
    # Verify the same patient metric independently of the source helper.
    for method in ALL:
        direct = []
        for patient in ids:
            mask = data["patients"] == patient
            y = data["actual"][mask][:, locations]
            error = np.abs(np.maximum(predictions[method][mask], 0) - y)
            direct.append(error[y >= 0].mean())
        require(np.allclose(direct, scores[method], rtol=0, atol=TOLERANCE), "Exported scores failed direct MAE verification.")
    return pd.DataFrame(score_rows)


def export_progress(connection):
    progress, warnings_out = [], []
    for (encoded,) in connection.execute("SELECT payload FROM tasks ORDER BY key"):
        row = json.loads(encoded)
        context = {k: row[k] for k in ("phase", "outer_fold", "inner_fold", "method", "location")}
        progress.append(dict(**context, fit_seconds=row["fit_seconds"],
                             options=" | ".join(row["options"]), warning_count=len(row["warnings"])))
        warnings_out.extend(dict(**context, **w) for w in row["warnings"])
    tables = dict(progress=pd.DataFrame(progress),
                  warnings=pd.DataFrame(warnings_out, columns=["phase", "outer_fold", "inner_fold", "method", "location", "category", "message"]))
    for prefix, name in (("choice/", "fold_settings"), ("tune/", "inner_tuning")):
        rows = [json.loads(r[0]) for r in connection.execute("SELECT payload FROM products WHERE name LIKE ? ORDER BY name", (prefix + "%",))]
        tables[name] = pd.DataFrame(rows)
    tables["runtime"] = pd.read_sql_query("SELECT * FROM runtimes", connection)
    for name, table in tables.items():
        table.to_csv(ROOT / f"49_{name}.csv", index=False)
    return tables


def finish_outputs(base, original, boot, results, draws):
    means = {phase: {m: float(results[phase][1][m].mean()) for m in ALL} for phase in PHASES}
    ids = np.unique(original["patients"])
    index = np.searchsorted(ids, draws.original_patient_id.to_numpy(int))
    require(np.array_equal(ids[index], draws.original_patient_id.to_numpy(int)), "A bootstrap patient is absent from the source cohort.")
    fixed = {m: float(results[PHASES[0]][1][m][index].mean()) for m in ALL}
    require(abs(fixed["persistence"] - means[PHASES[1]]["persistence"]) <= TOLERANCE,
            "Persistence does not match the same draws in the fixed/refit controls.")
    summary = pd.DataFrame([dict(method=m, original_mae_db=means[PHASES[0]][m],
        one_resample_refit_mae_db=means[PHASES[1]][m], one_resample_fixed_forecast_mae_db=fixed[m],
        refit_minus_fixed_db=means[PHASES[1]][m] - fixed[m]) for m in ALL])
    contrasts = pd.DataFrame([dict(model=m, comparator=c,
        original_difference_db=means[PHASES[0]][m] - means[PHASES[0]][c],
        one_resample_refit_difference_db=means[PHASES[1]][m] - means[PHASES[1]][c],
        one_resample_fixed_difference_db=fixed[m] - fixed[c]) for m, c in PAIRS])
    return summary, contrasts


def acquire_lock():
    handle = (ROOT / "49_run.lock").open("a+b")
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
        raise ValueError("Another Step 49 invocation is running. Wait for that process before resuming.")
    return handle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--max-minutes", type=float, default=30)
    args = parser.parse_args()
    require(args.jobs >= 1 and np.isfinite(args.max_minutes) and args.max_minutes > 0,
            "--jobs and --max-minutes must be positive.")
    started = now()
    deadline = time.perf_counter() + args.max_minutes * 60
    log("STEP 49: complete nested nonlinear replay and ONE patient-resampled refit")
    log("All 59 locations, all seven original candidates; full cohort only. No interval from one resample.")
    lock = acquire_lock()
    connection = None
    tables, completed, results = {}, [], {}
    state = dict(status="started", started_utc=started, jobs=args.jobs, max_minutes=args.max_minutes)
    try:
        import sklearn
        require(digest(ROOT / "34_verify_nonlinear_and_floor_audit.py") == SHA34, "Step 34 source changed.")
        audit = import_file("audit49", ROOT / "34_verify_nonlinear_and_floor_audit.py")
        source, report33, hashes33 = audit.load_sources()
        require(sklearn.__version__ == report33["runtime"]["sklearn"],
                "Use the same scikit-learn version as Step 33. Share this error before changing versions.")
        require(tuple(source.INPUTS) == METHODS and len(source.OPTIONS) == 7, "Original candidate definitions differ.")
        module = source.load_step32()
        base = module.load_base()
        full, hashes = module.load_inputs(base)
        data = keep_data(full)
        require(len(data["keys"]) == 163 and len(np.unique(data["patients"])) == 91, "Cohort changed.")
        reference = audit.load_reference(data, "full_cohort")
        settings33 = pd.read_csv(ROOT / "33_fold_settings.csv")
        tuning33 = pd.read_csv(ROOT / "33_inner_tuning.csv")
        boot, draws = resample_patients(data)
        runtime = dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, sklearn=sklearn.__version__)
        configuration = dict(script_sha256=digest(Path(__file__)), source33_sha256=SHA33,
            source34_sha256=SHA34, input_hashes=hashes, saved33_hashes=hashes33,
            original_report_sha256=digest(ROOT / "33_nonlinear_report.json"), runtime=runtime,
            cohort=dict(eyes=163, patients=91, locations=source.VF), phases=PHASES,
            image_protocol="ImageNet normalization, centre crop, frozen CLS, all 1024 features",
            candidates=list(source.OPTIONS), tree_parameters=source.TREE_PARAMS,
            outer_inner_folds="Existing five patient folds, unchanged",
            preprocessing="Unchanged training-only Step29 design_pair, refitted at every split",
            bootstrap="ONE whole-patient resample within each original fold; all eligible fellow eyes retained",
            patient_copies="Separate draw IDs for fitting/scoring; original IDs enforce every train/test separation",
            resample_seed=MASTER_SEED, fit_seeds="Unchanged Step33 full-cohort split seeds in both phases",
            history="Original raw -1 history/anchor coding retained to replay Step33; Step35/44 are separate",
            target="Measurable visit4 targets only in each location fit; no target imputation",
            selection="Pooled inner patient MAE, round12, original candidate order",
            inference="Technical calibration only; no uncertainty interval, p value or clinical validation")
        connection = connect_checkpoint(ROOT / "49_nonlinear_refit_checkpoint.sqlite", configuration)
        created = connection.execute("SELECT value FROM metadata WHERE name='created_utc'").fetchone()[0]
        write_json(ROOT / "49_analysis_plan.json", dict(created_before_fitting_utc=created, **configuration))
        draws.to_csv(ROOT / "49_patient_draws.csv", index=False)
        initialize_worker()
        log(f"Verified 163 eyes / 91 patients; bootstrap 91 draws, {draws.original_patient_id.nunique()} unique patients, {len(boot['keys'])} eye rows.")
        log(f"Resume checkpoint: {connection.execute('SELECT COUNT(*) FROM tasks').fetchone()[0]} completed location/branch tasks.")
        log(f"Workers={args.jobs}; native threads=1. Stop scheduling after {args.max_minutes:g} minutes, then finish active fits.")
        log("The previous probe estimated about five hours PER full nested fit; this calibration contains two.")
        pool = None
        try:
            if args.jobs > 1:
                pool = ProcessPoolExecutor(max_workers=args.jobs, mp_context=multiprocessing.get_context("spawn"), initializer=initialize_worker)
            for phase, current in zip(PHASES, (data, boot)):
                phase_start = time.perf_counter()
                try:
                    with threadpool_limits(limits=1):
                        result = nested_phase(base, source, current, phase, connection, pool, deadline, tuple(range(59)))
                finally:
                    with connection:
                        connection.execute("INSERT INTO runtimes VALUES (?,?,?)", (started, phase, time.perf_counter() - phase_start))
                if phase == "original_replay":
                    checks = verify_replay(data, result, reference, settings33, tuning33)
                    checks.to_csv(ROOT / "49_replay_checks.csv", index=False)
                    log("PASS: all original OOF forecasts, all 105 candidate tuning losses and all 15 choices reproduced.")
                export_phase(base, current, phase, result, tuple(range(59)))
                results[phase] = result
                completed.append(phase)
        finally:
            if pool is not None:
                pool.shutdown(wait=True, cancel_futures=True)
        summary, contrasts = finish_outputs(base, data, boot, results, draws)
        summary.to_csv(ROOT / "49_summary.csv", index=False)
        contrasts.to_csv(ROOT / "49_paired_differences.csv", index=False)
        tables.update(summary=summary, paired_differences=contrasts)
        state.update(status="complete", completed_utc=now(), patient_draws=91,
                     unique_resampled_patients=int(draws.original_patient_id.nunique()), bootstrap_replicates=1)
        log("Completed the full original nested replay and one full patient-resampled nonlinear refit.")
        for row in summary.itertuples(index=False):
            log(f"{row.method}: original {row.original_mae_db:.4f}; one resample refit {row.one_resample_refit_mae_db:.4f}; same-draw fixed {row.one_resample_fixed_forecast_mae_db:.4f} dB.")
        log("PASS: the resampled persistence score agrees with the same patient draws in the fixed-forecast control.")
        log("One resample calibrates the complete procedure. It does not estimate a bootstrap interval or settle nonlinear refit uncertainty.")
    except (Paused, KeyboardInterrupt):
        state.update(status="paused", stopped_utc=now())
        log("Paused with completed fits saved. Run the identical command to resume; keep all 49_ files.")
        log("An unfinished phase has no OOF comparison or interval.")
    except Exception as error:
        state.update(status="error", stopped_utc=now(), error=f"{type(error).__name__}: {error}")
        log(f"ERROR: {type(error).__name__}: {error}")
        raise
    finally:
        if connection is not None:
            tables.update(export_progress(connection))
            state["saved_location_branch_tasks"] = int(connection.execute("SELECT COUNT(*) FROM tasks").fetchone()[0])
            state["active_phase_minutes"] = {phase: float(seconds or 0) / 60 for phase, seconds in
                connection.execute("SELECT phase,SUM(seconds) FROM runtimes GROUP BY phase")}
            connection.close()
            with pd.ExcelWriter(ROOT / "49_nonlinear_calibration.xlsx", engine="openpyxl") as writer:
                for name, table in tables.items():
                    table.to_excel(writer, sheet_name=name[:31], index=False)
        state["completed_phases_this_invocation"] = completed
        state["scope"] = "One nonlinear patient resample, fixed original folds and model family; no interval or clinical validation."
        write_json(ROOT / "49_nonlinear_calibration_report.json", state)
        (ROOT / "49_nonlinear_calibration_report.txt").write_text("\n".join(LINES) + "\n", encoding="utf-8")
        lock.close()
    log("Saved 49_ checkpoint, plan, draws, progress, warnings, CSV/Excel tables and report beside this script.")


if __name__ == "__main__":
    main()
