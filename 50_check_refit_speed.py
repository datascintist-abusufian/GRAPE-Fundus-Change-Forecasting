"""Read-only Step50 speed/parity probe; does not resume or change the bootstrap.

Run only while Step50 is paused. The checkpoint and earlier sources stay
unchanged. Nine fixed location/view cases run native, optimized, native.
This is a computational check, not a new glaucoma analysis or validation.
"""
from __future__ import annotations
import os
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import closing, nullcontext
from datetime import datetime, timezone
import hashlib
import importlib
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
SHA50 = "fe3457e40109bbb80926c79ed4498b544d39ea756113f9b4ab6eccd100e21c52"
LOCATIONS = ("vf_00", "vf_30", "vf_60")
FITTER = BACKEND = None
LINES = []


def require(value, message):
    if not value:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def log(value):
    LINES.append(str(value))
    print(value, flush=True)


def worker_start():
    global FITTER, BACKEND
    backend = importlib.import_module("50_quantile_backend")
    backend.check_sources()
    calibration = importlib.import_module("49_calibrate_nonlinear_refit")
    calibration.initialize_worker()
    FITTER, BACKEND = calibration.FITTER, backend
    from sklearn.ensemble import HistGradientBoostingRegressor


def worker_fit(mode, method, j, x, z, last_train, last_test, actual, patients, options, seed):
    if FITTER is None:
        worker_start()
    context = BACKEND.enabled() if mode == "optimized" else nullcontext(None)
    with threadpool_limits(limits=1), warnings.catch_warnings(record=True) as caught, context as cache:
        warnings.simplefilter("always")
        began = time.perf_counter()
        location, predictions = FITTER.fit_location(j, x, z, last_train, last_test, actual, patients, options, seed)
        elapsed = time.perf_counter() - began
        statistics = cache.statistics() if cache is not None else {}
    require(location == j, "Worker returned a different VF location.")
    require(all(np.isfinite(v).all() for v in predictions.values()), "Nonfinite probe forecasts.")
    return dict(mode=mode, method=method, location=FITTER.VF[j], seconds=elapsed,
        statistics=statistics, predictions=predictions,
        warnings=[dict(category=w.category.__name__, message=str(w.message)) for w in caught])


def run_wave(mode, source, base, data, train, test, outer, inner, locations, pool):
    tasks, results = {}, {}
    began = time.perf_counter()
    for method, input_method in source.INPUTS.items():
        x, z, _ = base.design_pair(data, input_method, train, test)
        for j in locations:
            args = (mode, method, j, x, z, data["last"][train], data["last"][test],
                    data["actual"][train], data["patients"][train], source.OPTIONS,
                    source.SEED + outer * 1000 + inner * 100)
            if pool is None:
                result = worker_fit(*args)
                results[method, j] = result
                log(f"{mode}: {len(results)}/9 location/view cases complete.")
            else:
                tasks[pool.submit(worker_fit, *args)] = (method, j)
    if pool is not None:
        for future in as_completed(tasks):
            key = tasks[future]
            results[key] = future.result()
            log(f"{mode}: {len(results)}/9 location/view cases complete.")
    return results, time.perf_counter() - began


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    require(1 <= args.jobs <= 4, "Use --jobs 1, 2, 3 or 4.")
    report = dict(status="started", started_utc=datetime.now(timezone.utc).isoformat(),
                  purpose="Computational parity and runtime only; no study result, interval or new completed bootstrap")
    lock = old_lock = pool = None
    log("STEP 50: read-only speed and exact-forecast check")
    try:
        require(digest(ROOT / "50_run_nonlinear_refit_bootstrap.py") == SHA50,
                "The frozen Step50 script differs. Preserve it and share this error.")
        production = importlib.import_module("50_run_nonlinear_refit_bootstrap")
        lock = production.acquire_lock(ROOT / "50_run.lock")
        old_lock = production.acquire_lock(ROOT / "49_run.lock")
        require(digest(ROOT / "49_calibrate_nonlinear_refit.py") == production.SHA49, "Step49 source differs.")
        calibration = importlib.import_module("49_calibrate_nonlinear_refit")
        backend = importlib.import_module("50_quantile_backend")
        _, source_fingerprints = backend.check_sources()
        with warnings.catch_warnings(record=True) as numerical_warnings:
            warnings.simplefilter("always")
            numerical = backend.numerical_checks()
        numerical["diagnostic_warning_records"] = [dict(category=w.category.__name__, message=str(w.message))
                                                    for w in numerical_warnings]
        log(f"PASS: pinned scikit-learn functions and {numerical['threshold_cases']} exact threshold checks.")
        require(digest(ROOT / "34_verify_nonlinear_and_floor_audit.py") == calibration.SHA34, "Step34 source differs.")
        audit = calibration.import_file("audit50_speed", ROOT / "34_verify_nonlinear_and_floor_audit.py")
        source, report33, _ = audit.load_sources()
        pipeline = source.load_step32()
        base = pipeline.load_base()
        full, hashes = pipeline.load_inputs(base)
        data = calibration.keep_data(full)
        import sklearn
        runtime = dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, sklearn=sklearn.__version__)
        checkpoint = ROOT / "50_nonlinear_refit_checkpoint.sqlite"
        require(checkpoint.is_file(), "The Step50 checkpoint is missing.")
        checkpoint_before = digest(checkpoint)
        with closing(sqlite3.connect(checkpoint.as_uri() + "?mode=ro", uri=True)) as connection:
            configuration = json.loads(connection.execute("SELECT value FROM metadata WHERE name='configuration'").fetchone()[0])
            require(configuration["script_sha256"] == SHA50 and configuration["runtime"] == runtime
                    and configuration["input_hashes"] == hashes,
                    "The checkpoint inputs, frozen script or runtime differ. No fit was started.")
            completed = [int(r[0]) for r in connection.execute("SELECT replicate FROM replicates ORDER BY replicate")]
            require(completed == list(range(1, len(completed) + 1)), "Completed resample indices are inconsistent.")
            require(len(completed) < 1000, "Step50 is already complete; no speed probe is needed.")
            partial = int(connection.execute("SELECT COUNT(*) FROM tasks").fetchone()[0])
        replicate = len(completed) + 1
        expanded, draws = production.resample_patients(data, replicate)
        # Choose workload using predictor duplication only, never model performance.
        candidates = []
        for outer in range(1, 6):
            for inner in range(1, 6):
                if outer == inner:
                    continue
                train = (expanded["folds"] != outer) & (expanded["folds"] != inner)
                unique = len(set(expanded["keys"][i] for i in np.flatnonzero(train)))
                candidates.append((unique, -outer, -inner))
        unique, negative_outer, negative_inner = max(candidates)
        outer, inner = -negative_outer, -negative_inner
        train = (expanded["folds"] != outer) & (expanded["folds"] != inner)
        test = expanded["folds"] == inner
        calibration.check_split(expanded, train, test)
        require(not set(expanded["original_patients"][train]) & set(expanded["original_patients"][expanded["folds"] == outer]),
                "An outer-test biological patient entered the probe fit.")
        locations = tuple(source.VF.index(label) for label in LOCATIONS)
        plan = dict(created_before_model_fitting_utc=datetime.now(timezone.utc).isoformat(),
            script_sha256=digest(Path(__file__)), backend_sha256=digest(ROOT / "50_quantile_backend.py"),
            frozen_step50_sha256=SHA50, source_fingerprints=source_fingerprints,
            checkpoint_sha256_before=checkpoint_before, completed_refits=len(completed),
            partial_tasks=partial, probe_resample=replicate, patient_draws=len(draws),
            unique_sampled_patients=int(draws.original_patient_id.nunique()), eye_rows=len(expanded["keys"]),
            outer_fold=outer, inner_fold=inner, unique_training_eyes=unique,
            locations=list(LOCATIONS), branches=list(source.INPUTS), candidates=list(source.OPTIONS),
            selection="Largest unique training-eye count; outer/inner identifier tie-break; no performance-based choice",
            phases=["native_before", "optimized", "native_after"], jobs=args.jobs, native_threads=1,
            runtime=runtime, input_hashes=hashes,
            limitations="Nine fixed location/view cases in one inner split. No full bootstrap or clinical claim; speedup cannot be extrapolated directly to total runtime.")
        production.write_json(ROOT / "50_speed_check_plan.json", plan)
        log(f"Checkpoint: {len(completed)}/1000 complete; {partial} saved partial fits. It is opened read-only.")
        log(f"Probe: resample {replicate}, outer {outer}, inner {inner}; {unique} unique training eyes; 3 locations x3 branches.")
        log("All seven candidates are compared. Original model parameters and patient groups are unchanged.")
        if args.jobs > 1:
            pool = ProcessPoolExecutor(max_workers=args.jobs, mp_context=multiprocessing.get_context("spawn"), initializer=worker_start)
        before, before_wall = run_wave("native_before", source, base, expanded, train, test, outer, inner, locations, pool)
        fast, fast_wall = run_wave("optimized", source, base, expanded, train, test, outer, inner, locations, pool)
        after, after_wall = run_wave("native_after", source, base, expanded, train, test, outer, inner, locations, pool)
        comparisons, timing_rows, warning_rows, arrays = [], [], [], {}
        for key in before:
            reference, optimized, repeated = before[key], fast[key], after[key]
            method, j = key
            for option in source.OPTIONS:
                a, b, c = reference["predictions"][option], optimized["predictions"][option], repeated["predictions"][option]
                require(np.array_equal(a, b) and np.array_equal(a, c),
                        f"Forecasts are not bit-exact: {method}, {source.VF[j]}, {option}. No acceleration is approved.")
                comparisons.append(dict(method=method, location=source.VF[j], option=option,
                    maximum_difference_db=float(np.max(np.abs(a-b))), native_replay_exact=True, optimized_exact=True))
                for label, vector in (("native_before", a), ("optimized", b), ("native_after", c)):
                    arrays[f"{label}__{method}__{source.VF[j]}__{option}"] = vector
            for value in (reference, optimized, repeated):
                timing_rows.append({k: value[k] for k in ("mode", "method", "location", "seconds")} | value["statistics"])
                warning_rows.extend(dict(mode=value["mode"], method=method, location=source.VF[j], **w) for w in value["warnings"])
        timing = pd.DataFrame(timing_rows)
        sums = timing.groupby("mode").seconds.sum()
        native_fit = .5 * (float(sums.native_before) + float(sums.native_after))
        optimized_fit = float(sums.optimized)
        speedup = native_fit / optimized_fit
        require(int(timing.optimized_columns.fillna(0).sum()) > 0, "Probe did not exercise the optimized weighted-quantile path.")
        require(digest(checkpoint) == checkpoint_before, "The checkpoint changed during this read-only probe.")
        pd.DataFrame(comparisons).to_csv(ROOT / "50_speed_check_parity.csv", index=False)
        timing.to_csv(ROOT / "50_speed_check_timings.csv", index=False)
        pd.DataFrame(warning_rows, columns=["mode", "method", "location", "category", "message"]).to_csv(ROOT / "50_speed_check_warnings.csv", index=False)
        np.savez_compressed(ROOT / "50_speed_check_predictions.npz", **arrays)
        report.update(status="complete", completed_utc=datetime.now(timezone.utc).isoformat(),
            plan_sha256=digest(ROOT / "50_speed_check_plan.json"), backend_sha256=plan["backend_sha256"],
            source_fingerprints=source_fingerprints, numerical_checks=numerical,
            compared_candidate_vectors=len(comparisons), forecasts_bit_exact=True,
            maximum_prediction_difference_db=0.0, checkpoint_unchanged=True,
            checkpoint_sha256=checkpoint_before, completed_bootstraps_before=len(completed), completed_bootstraps_after=len(completed),
            native_mean_total_fit_seconds=native_fit, optimized_total_fit_seconds=optimized_fit,
            probe_fit_speedup=speedup, wave_wall_seconds=dict(native_before=before_wall, optimized=fast_wall, native_after=after_wall),
            warning_records=len(warning_rows), new_scientific_result=False,
            next_action="Review probe results before preparing an accelerated resume with explicit backend provenance.")
        log(f"PASS: all {len(comparisons)} candidate forecast vectors matched bit-for-bit; maximum difference=0 dB.")
        log(f"Average native fit work: {native_fit:.2f} s; optimized fit work: {optimized_fit:.2f} s; probe ratio {speedup:.2f}x.")
        log(f"PASS: original checkpoint unchanged; still {len(completed)}/1000 completed refits.")
        log("This is a limited speed probe, not a whole-run speed guarantee. Share this report before resuming Step50.")
    except KeyboardInterrupt:
        report.update(status="interrupted")
        log("Speed check interrupted. Existing study fits were not changed; no accelerated resume is approved.")
    except Exception as error:
        report.update(status="error", error=f"{type(error).__name__}: {error}")
        log(f"ERROR: {type(error).__name__}: {error}")
        raise
    finally:
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)
        if old_lock is not None:
            old_lock.close()
        if lock is not None:
            lock.close()
        (ROOT / "50_speed_check_report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        (ROOT / "50_speed_check_report.txt").write_text("\n".join(LINES) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
