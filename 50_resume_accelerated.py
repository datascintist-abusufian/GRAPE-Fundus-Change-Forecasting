"""Resume the frozen Step50 run with its checked, exact quantile backend.

The original Step50/49 scripts and scientific configuration are unchanged.
Requires a successful 50_check_refit_speed.py record for this checkpoint.
First use backs up the checkpoint. Backend/session provenance is appended.
"""
from __future__ import annotations
import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import argparse
import atexit
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
import functools
import hashlib
import importlib
import inspect
import json
from pathlib import Path
import platform
import sqlite3
import sys
import uuid

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SHA50 = "fe3457e40109bbb80926c79ed4498b544d39ea756113f9b4ab6eccd100e21c52"
SHA49 = "a963282c1376b1b5f65abb7409552d3f483a9637960aa427122e25cb4a464cbf"
SHA_HELPER = "cf7335fe97717c6a1751b240a4ae928a059e92551315f73480702191d0f3995b"
SHA_CHECKER = "f6630c78488b9d7c9d786f0967c2018eb3051563b0caa8f402c0fed51b54b6e5"

PRODUCTION = importlib.import_module("50_run_nonlinear_refit_bootstrap")
CALIBRATION = importlib.import_module("49_calibrate_nonlinear_refit")
BACKEND = importlib.import_module("50_quantile_backend")
NATIVE_INITIALIZER = CALIBRATION.initialize_worker
NATIVE_FIT = CALIBRATION.fit_task
NATIVE_CALIBRATION_LOG = CALIBRATION.log
NATIVE_OPEN = PRODUCTION.open_checkpoint
NATIVE_PACK = PRODUCTION.pack_result
NATIVE_EXPORT = PRODUCTION.export_outputs
NATIVE_LOG = PRODUCTION.log
PACK_SIGNATURE = inspect.signature(NATIVE_PACK)

RUN = None
ACTIVE_CACHE = ACTIVE_CONTEXT = WORKER_RUN = None
SESSION_ROW_START = 0
SESSION_REGISTERED = False
LINES = []


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, allow_nan=False)


def now():
    return datetime.now(timezone.utc).isoformat()


def log(message):
    message = str(message)
    LINES.append(message)
    NATIVE_LOG(message)


def production_log(message):
    if str(message).startswith("One Step49 resample took 5.93 minutes."):
        log("The earlier single-resample runtime projection is superseded. Measure fresh full refits under this backend.")
    else:
        log(message)


def verify_files():
    for name, expected in (("50_run_nonlinear_refit_bootstrap.py", SHA50),
        ("49_calibrate_nonlinear_refit.py", SHA49), ("50_quantile_backend.py", SHA_HELPER),
        ("50_check_refit_speed.py", SHA_CHECKER)):
        require((ROOT / name).is_file() and digest(ROOT / name) == expected,
                f"Frozen source is missing or changed: {name}. Preserve the checkpoint and share this error.")


def checked_context(jobs, minutes):
    verify_files()
    _, sources = BACKEND.check_sources()
    report_path, plan_path = ROOT / "50_speed_check_report.json", ROOT / "50_speed_check_plan.json"
    require(report_path.is_file() and plan_path.is_file(), "Run the speed/parity check and share a passing report first.")
    report = json.loads(report_path.read_text(encoding="utf-8-sig"))
    plan = json.loads(plan_path.read_text(encoding="utf-8-sig"))
    require(report.get("status") == "complete" and report.get("forecasts_bit_exact") is True
        and report.get("checkpoint_unchanged") is True and report.get("maximum_prediction_difference_db") == 0
        and report.get("compared_candidate_vectors") == 63,
        "The saved speed check did not pass every required exact-forecast/checkpoint check.")
    require(report["source_fingerprints"] == sources and report["backend_sha256"] == SHA_HELPER,
            "The speed check used different backend/library sources.")
    require(report["plan_sha256"] == digest(plan_path) and plan["backend_sha256"] == SHA_HELPER
        and plan["script_sha256"] == SHA_CHECKER and plan["frozen_step50_sha256"] == SHA50,
        "The speed-check plan, code or report differs from the checked version.")
    require(report["checkpoint_sha256"] == plan["checkpoint_sha256_before"]
        and report["completed_bootstraps_before"] == report["completed_bootstraps_after"] == plan["completed_refits"],
        "Speed-check checkpoint provenance is inconsistent.")
    import sklearn
    runtime = dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, sklearn=sklearn.__version__)
    require(runtime == plan["runtime"], "Runtime versions changed since the speed check. Share the error before changing packages.")
    descriptor = dict(backend=BACKEND.BACKEND, launcher_sha256=digest(Path(__file__)),
        helper_sha256=SHA_HELPER, frozen_step50_sha256=SHA50, frozen_step49_sha256=SHA49,
        checker_sha256=SHA_CHECKER, source_fingerprints=sources,
        validation_report_sha256=digest(report_path), validation_plan_sha256=digest(plan_path),
        validation_checkpoint_sha256=report["checkpoint_sha256"],
        validation_compared_vectors=63, validation_maximum_prediction_difference_db=0.0,
        runtime=runtime, definition="Numerical specialization only; scientific inputs, estimator parameters, candidates, seeds and folds unchanged")
    identifier = hashlib.sha256(canonical(descriptor).encode()).hexdigest()
    return dict(descriptor=descriptor, backend_id=identifier, session_id=uuid.uuid4().hex,
        started_utc=now(), jobs=jobs, max_minutes=minutes, input_hashes=plan["input_hashes"])


def _restore_worker_backend():
    global ACTIVE_CACHE, ACTIVE_CONTEXT, WORKER_RUN
    if ACTIVE_CONTEXT is not None:
        context = ACTIVE_CONTEXT
        ACTIVE_CONTEXT = ACTIVE_CACHE = WORKER_RUN = None
        context.__exit__(None, None, None)


def _initialize_worker(context):
    global ACTIVE_CACHE, ACTIVE_CONTEXT, WORKER_RUN
    require(digest(ROOT / "50_quantile_backend.py") == SHA_HELPER
            and digest(Path(__file__)) == context["descriptor"]["launcher_sha256"],
            "Backend/launcher changed before worker initialization.")
    require(digest(ROOT / "49_calibrate_nonlinear_refit.py") == SHA49
            and digest(ROOT / "50_run_nonlinear_refit_bootstrap.py") == SHA50,
            "Frozen source changed before worker initialization.")
    if ACTIVE_CACHE is not None:
        require(WORKER_RUN["session_id"] == context["session_id"]
                and WORKER_RUN["backend_id"] == context["backend_id"], "A worker has a different active execution context.")
        return
    NATIVE_INITIALIZER()
    BACKEND.check_sources()
    manager = BACKEND.enabled()
    cache = manager.__enter__()
    ACTIVE_CONTEXT, ACTIVE_CACHE, WORKER_RUN = manager, cache, context
    atexit.register(_restore_worker_backend)


def _accelerated_fit_task(*args):
    require(ACTIVE_CACHE is not None and WORKER_RUN is not None,
            "Checked execution worker was not initialized; no fit was started.")
    before = ACTIVE_CACHE.statistics()
    result = NATIVE_FIT(*args)
    after = ACTIVE_CACHE.statistics()
    result["execution_backend"] = dict(backend_id=WORKER_RUN["backend_id"],
        session_id=WORKER_RUN["session_id"],
        **{key: int(after[key] - before[key]) for key in
           ("optimized_columns", "scalar_cache_hits", "native_fallback_calls")})
    return result


def guarded_open(calibration, configuration):
    """Called by the unchanged controller only after its existing locks/preflight."""
    global SESSION_ROW_START, SESSION_REGISTERED
    require(RUN is not None, "Execution context is missing.")
    path = ROOT / "50_nonlinear_refit_checkpoint.sqlite"
    require(path.is_file(), "The existing Step50 checkpoint is missing. This launcher does not start a replacement study.")
    require(configuration["input_hashes"] == RUN["input_hashes"]
            and configuration["runtime"] == RUN["descriptor"]["runtime"],
            "Scientific inputs/runtime differ from the checked speed record.")
    configuration_text = canonical(configuration)
    configuration_sha = hashlib.sha256(configuration_text.encode()).hexdigest()
    snapshot = None
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as old:
        existing = old.execute("SELECT value FROM metadata WHERE name='configuration'").fetchone()
        require(existing is not None and existing[0] == configuration_text,
                "The frozen scientific checkpoint configuration changed. No migration is allowed.")
        has_table = old.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='execution_backends'").fetchone()
        known = old.execute("SELECT descriptor,configuration_sha256 FROM execution_backends WHERE backend_id=?", (RUN["backend_id"],)).fetchone() if has_table else None
        count = int(old.execute("SELECT COUNT(*) FROM replicates").fetchone()[0])
        partial = int(old.execute("SELECT COUNT(*) FROM tasks").fetchone()[0])
        if known is None:
            current_sha = digest(path)
            require(current_sha == RUN["descriptor"]["validation_checkpoint_sha256"],
                    "Checkpoint changed after the speed check. Preserve all work and rerun the read-only speed check before first accelerated use.")
            snapshot = ROOT / f"50_checkpoint_before_acceleration_{current_sha[:12]}.sqlite"
            if not snapshot.exists():
                with closing(sqlite3.connect(snapshot)) as backup:
                    old.backup(backup)
            with closing(sqlite3.connect(snapshot.as_uri() + "?mode=ro", uri=True)) as backup:
                require(backup.execute("SELECT value FROM metadata WHERE name='configuration'").fetchone()[0] == existing[0]
                    and backup.execute("SELECT COUNT(*) FROM replicates").fetchone()[0] == count
                    and backup.execute("SELECT COUNT(*) FROM tasks").fetchone()[0] == partial,
                    "Pre-acceleration backup verification failed.")
        else:
            require(known == (canonical(RUN["descriptor"]), configuration_sha),
                    "Registered backend or scientific configuration differs. No new fits were started.")
    connection = NATIVE_OPEN(calibration, configuration)
    with connection:
        connection.execute("CREATE TABLE IF NOT EXISTS execution_backends (backend_id TEXT PRIMARY KEY,descriptor TEXT NOT NULL,configuration_sha256 TEXT NOT NULL,created_utc TEXT NOT NULL,backup_file TEXT)")
        connection.execute("CREATE TABLE IF NOT EXISTS execution_sessions (session_id TEXT PRIMARY KEY,backend_id TEXT NOT NULL,started_utc TEXT NOT NULL,jobs INTEGER NOT NULL,max_minutes REAL NOT NULL,start_completed INTEGER NOT NULL,start_partial INTEGER NOT NULL,exported_utc TEXT,end_completed INTEGER,end_partial INTEGER)")
        if known is None:
            connection.execute("INSERT INTO execution_backends VALUES (?,?,?,?,?)",
                (RUN["backend_id"], canonical(RUN["descriptor"]), configuration_sha, now(), snapshot.name))
        connection.execute("INSERT INTO execution_sessions (session_id,backend_id,started_utc,jobs,max_minutes,start_completed,start_partial) VALUES (?,?,?,?,?,?,?)",
            (RUN["session_id"], RUN["backend_id"], RUN["started_utc"], RUN["jobs"], RUN["max_minutes"], count, partial))
    SESSION_ROW_START = int(connection.execute("SELECT COALESCE(MAX(rowid),0) FROM runtimes").fetchone()[0])
    SESSION_REGISTERED = True
    require(connection.execute("SELECT value FROM metadata WHERE name='configuration'").fetchone()[0] == configuration_text,
            "Scientific metadata changed while recording execution provenance.")
    plan = dict(scientific_configuration_sha256=configuration_sha, descriptor=RUN["descriptor"], backend_id=RUN["backend_id"],
        original_analysis_plan="50_analysis_plan.json", provenance_tables=["execution_backends", "execution_sessions"],
        checkpoint_before_first_use=RUN["descriptor"]["validation_checkpoint_sha256"],
        scope="Checked computation only. Previous native tasks and completed forecast records are reused unchanged.")
    PRODUCTION.write_json(ROOT / "50_acceleration_plan.json", plan)
    log(f"Checked backend enabled. Preserved {count}/1000 completed refits and {partial} partial location fits.")
    if snapshot is not None:
        log(f"Pre-acceleration backup saved: {snapshot.name}")
    return connection


def execution_pack(*args, **kwargs):
    result = NATIVE_PACK(*args, **kwargs)
    bound = PACK_SIGNATURE.bind(*args, **kwargs).arguments
    connection, phase = bound["connection"], bound["phase"]
    native = accelerated = columns = hits = fallbacks = 0
    sessions = Counter()
    for (encoded,) in connection.execute("SELECT payload FROM tasks WHERE key LIKE ?", (phase + "/%",)):
        row = json.loads(encoded)
        execution = row.get("execution_backend")
        if execution is None:
            native += 1
        else:
            require(execution["backend_id"] == RUN["backend_id"], "A partial task used an unregistered backend.")
            accelerated += 1
            sessions[execution["session_id"]] += 1
            for key in ("optimized_columns", "scalar_cache_hits", "native_fallback_calls"):
                require(isinstance(execution[key], int) and execution[key] >= 0, "Invalid backend counters.")
            columns += execution["optimized_columns"]
            hits += execution["scalar_cache_hits"]
            fallbacks += execution["native_fallback_calls"]
    require(native + accelerated == bound.get("expected_tasks", 4425), "Execution counts do not match the complete refit.")
    seconds = connection.execute("SELECT COALESCE(SUM(seconds),0) FROM runtimes WHERE phase=? AND rowid>?", (phase, SESSION_ROW_START)).fetchone()[0]
    fresh = native == 0 and set(sessions) == {RUN["session_id"]}
    result["execution_backend"] = dict(backend_id=RUN["backend_id"], native_cached_tasks=native,
        checked_backend_tasks=accelerated, tasks_by_session=dict(sessions),
        optimized_columns=columns, scalar_cache_hits=hits, native_fallback_calls=fallbacks,
        current_session_id=RUN["session_id"], current_session_phase_seconds=float(seconds), fresh_full_refit_this_session=fresh)
    label = "Fresh full accelerated refit" if fresh else "Refit assembled from saved and current tasks"
    log(f"{label} {result['replicate']}: this session {seconds/60:.2f} min; native cached tasks={native}; checked-backend tasks={accelerated}.")
    return result


def execution_export(connection, original_means, original, complete):
    tables = NATIVE_EXPORT(connection, original_means, original, complete)
    rows = []
    for result in PRODUCTION.iter_results(connection):
        execution = result.get("execution_backend")
        if execution is None:
            rows.append(dict(replicate=result["replicate"], backend="original_native", native_tasks=4425,
                checked_backend_tasks=0, cumulative_active_seconds=result["active_seconds"], fresh_full_refit_this_session=False))
        else:
            rows.append(dict(replicate=result["replicate"], backend=execution["backend_id"],
                native_tasks=execution["native_cached_tasks"], checked_backend_tasks=execution["checked_backend_tasks"],
                cumulative_active_seconds=result["active_seconds"],
                session_phase_seconds=execution["current_session_phase_seconds"],
                session_id=execution["current_session_id"], fresh_full_refit_this_session=execution["fresh_full_refit_this_session"],
                optimized_columns=execution["optimized_columns"], scalar_cache_hits=execution["scalar_cache_hits"]))
    pd.DataFrame(rows).to_csv(ROOT / "50_backend_refit_runtime.csv", index=False)
    count = int(connection.execute("SELECT COUNT(*) FROM replicates").fetchone()[0])
    partial = int(connection.execute("SELECT COUNT(*) FROM tasks").fetchone()[0])
    with connection:
        connection.execute("UPDATE execution_sessions SET exported_utc=?,end_completed=?,end_partial=? WHERE session_id=?",
            (now(), count, partial, RUN["session_id"]))
    pd.read_sql_query("SELECT * FROM execution_sessions ORDER BY started_utc", connection).to_csv(ROOT / "50_backend_sessions.csv", index=False)
    descriptors = pd.read_sql_query("SELECT * FROM execution_backends ORDER BY created_utc", connection)
    descriptors.to_csv(ROOT / "50_backend_versions.csv", index=False)
    return tables


def install_hooks(context):
    global RUN, SESSION_REGISTERED, SESSION_ROW_START
    RUN = context
    SESSION_REGISTERED = False
    SESSION_ROW_START = 0
    CALIBRATION.initialize_worker = functools.partial(_initialize_worker, context=context)
    CALIBRATION.fit_task = _accelerated_fit_task
    PRODUCTION.open_checkpoint = guarded_open
    PRODUCTION.pack_result = execution_pack
    PRODUCTION.export_outputs = execution_export
    PRODUCTION.log = production_log


def restore_hooks():
    _restore_worker_backend()
    CALIBRATION.initialize_worker = NATIVE_INITIALIZER
    CALIBRATION.fit_task = NATIVE_FIT
    CALIBRATION.log = NATIVE_CALIBRATION_LOG
    PRODUCTION.open_checkpoint = NATIVE_OPEN
    PRODUCTION.pack_result = NATIVE_PACK
    PRODUCTION.export_outputs = NATIVE_EXPORT
    PRODUCTION.log = NATIVE_LOG


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--max-minutes", type=float, default=30)
    args = parser.parse_args()
    require(args.jobs >= 1 and np.isfinite(args.max_minutes) and args.max_minutes > 0,
            "--jobs and --max-minutes must be positive.")
    original_argv = sys.argv
    state = dict(status="started", started_utc=now(), jobs=args.jobs, max_minutes=args.max_minutes,
        scope="Same frozen Step50 scientific pipeline with a source-checked numerical execution backend")
    try:
        context = checked_context(args.jobs, args.max_minutes)
        state.update(backend_id=context["backend_id"], session_id=context["session_id"], descriptor=context["descriptor"])
        install_hooks(context)
        sys.argv = ["50_run_nonlinear_refit_bootstrap.py", "--jobs", str(args.jobs), "--max-minutes", str(args.max_minutes)]
        PRODUCTION.main()
        primary = json.loads((ROOT / "50_nonlinear_refit_report.json").read_text(encoding="utf-8-sig"))
        state.update(status=primary["status"], completed_resamples=primary.get("completed_resamples"),
                     saved_partial_location_tasks=primary.get("saved_partial_location_tasks"),
                     original_controller_report="50_nonlinear_refit_report.json")
    except BaseException as error:
        state.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "error",
                     error=f"{type(error).__name__}: {error}")
        raise
    finally:
        restore_hooks()
        sys.argv = original_argv
        state.update(finished_utc=now(), execution_session_registered=SESSION_REGISTERED)
        PRODUCTION.write_json(ROOT / "50_accelerated_report.json", state)
        (ROOT / "50_accelerated_report.txt").write_text("\n".join(LINES) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
