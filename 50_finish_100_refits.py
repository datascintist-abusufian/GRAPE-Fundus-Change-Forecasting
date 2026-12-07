"""Finish the first 100 frozen nonlinear refits under an explicit amendment.

The original 1,000-refit configuration and existing forecast records are kept.
The checked accelerated fitter is reused. New results use the 50_100_ prefix.
No original model, patient draw, seed, fold, candidate or metric is changed.
"""
from __future__ import annotations
import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import argparse
from contextlib import closing
import hashlib
import importlib
import json
from pathlib import Path
import re
import sqlite3
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parent
TARGET = 100
PREFIX = "50_100_"
ANALYSIS_ID = "nonlinear_first100_compute_amendment_v1"
SHA_ACCELERATOR = "edf545b48481e0e14a58dd19375e86d433d762085f9dd049c66609957725a284"
ACCEL = importlib.import_module("50_resume_accelerated")
PRODUCTION, CALIBRATION = ACCEL.PRODUCTION, ACCEL.CALIBRATION
NATIVE_COMMIT = PRODUCTION.commit_replicate
NATIVE_NESTED = CALIBRATION.nested_phase
NATIVE_ITER = PRODUCTION.iter_results
REACHED = False
AMENDMENT = None
FINAL_EXPORT = None


class TargetReached(CALIBRATION.Paused):
    """A clean stop recognized by the unchanged original controller."""


def require(condition, message):
    ACCEL.require(condition, message)


def log(message):
    ACCEL.log(message)


def amended_log(message):
    message = str(message)
    if message == "STEP 50: 1,000 complete nested nonlinear patient-resampled refits":
        message = f"STEP 50: amended first-{TARGET} complete nonlinear patient refits"
    elif message.startswith("No final percentile intervals are calculated until all 1,000"):
        message = f"Amended descriptive ranges are exported only after the first {TARGET} refits finish. The original checkpoint still records its 1,000-refit plan."
    elif message.startswith("Resample ") and "/1000:" in message:
        message = message.replace("/1000:", f"/{TARGET} (amended target):", 1)
    elif REACHED and message.startswith("Paused with completed refits"):
        message = f"Reached the amended target of {TARGET}; no further resample is fitted."
    elif REACHED and message.startswith("Progress: "):
        message = f"The original 1,000-refit plan remains incomplete. Separate first-{TARGET} outputs were exported under the documented amendment."
    ACCEL.production_log(message)


def policy(configuration):
    return dict(analysis_id=ANALYSIS_ID, amended_target=TARGET, original_target=1000,
        launcher_sha256=ACCEL.digest(Path(__file__)), accelerator_sha256=SHA_ACCELERATOR,
        backend_id=ACCEL.RUN["backend_id"],
        original_configuration_sha256=hashlib.sha256(ACCEL.canonical(configuration).encode()).hexdigest(),
        selection="First consecutive resamples in the original predetermined seed order; no outcome-based resample selection",
        reason="User-authorized reduction for computing time and local-machine availability on 2026-12-05",
        reporting="Additional internal refit stability analysis; descriptive central 95% percentile ranges with limited tail precision",
        unchanged="Whole-patient sampler, cohort, folds, seeds, candidate grid, fitting, tuning, image features, original forecasts and metric",
        interpretation="No validated nominal coverage, p values, multiplicity correction, clinical validation or external forecasting validation is supplied by this amendment",
        history="The original study results and previously completed bootstrap refits were already available; this amendment is not preregistered")


def amended_open(calibration, configuration):
    """Run under the original controller's locks, after its full preflight."""
    global AMENDMENT
    require(configuration.get("resamples") == 1000, "The original 1,000-refit configuration must remain intact.")
    require(PRODUCTION.BOOTSTRAPS == 1000, "The fitting controller's original target was altered.")
    path = ROOT / "50_nonlinear_refit_checkpoint.sqlite"
    expected = policy(configuration)
    with closing(sqlite3.connect(path.as_uri()+"?mode=ro", uri=True)) as old:
        previous = old.execute("SELECT value FROM metadata WHERE name='configuration'").fetchone()
        require(previous is not None and previous[0] == ACCEL.canonical(configuration),
                "Scientific configuration differs; no amendment or new fit was applied.")
        ids = [row[0] for row in old.execute("SELECT replicate FROM replicates ORDER BY replicate")]
        require(ids == list(range(1, len(ids)+1)), "Completed refits are not consecutive.")
        partial = int(old.execute("SELECT COUNT(*) FROM tasks").fetchone()[0])
        has_table = old.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='analysis_amendments'").fetchone()
        stored = old.execute("SELECT plan,sha256 FROM analysis_amendments WHERE analysis_id=?", (ANALYSIS_ID,)).fetchone() if has_table else None
        if stored is not None:
            require(hashlib.sha256(stored[0].encode()).hexdigest() == stored[1], "The saved amendment checksum failed.")
            plan = json.loads(stored[0])
            require(plan["policy"] == expected, "The saved amendment/source differs. Preserve all files and share this error.")
        else:
            source_sha = ACCEL.digest(path)
            backup_path = ROOT / f"50_checkpoint_before_100_amendment_{source_sha[:12]}.sqlite"
            if not backup_path.exists():
                with closing(sqlite3.connect(backup_path)) as backup:
                    old.backup(backup)
            with closing(sqlite3.connect(backup_path.as_uri()+"?mode=ro", uri=True)) as backup:
                require(backup.execute("SELECT value FROM metadata WHERE name='configuration'").fetchone() == previous,
                        "The pre-amendment backup configuration differs.")
                require([row[0] for row in backup.execute("SELECT replicate FROM replicates ORDER BY replicate")] == ids
                        and backup.execute("SELECT COUNT(*) FROM tasks").fetchone()[0] == partial,
                        "The pre-amendment backup progress differs.")
            plan = dict(policy=expected, adopted_utc=ACCEL.now(),
                completed_before_amendment=len(ids), partial_location_tasks_before_amendment=partial,
                checkpoint_sha256_before_amendment=source_sha, backup_file=backup_path.name,
                output_prefix=PREFIX,
                precision_note="With 100 refits, each 2.5% tail is supported by only about 2-3 resamples. Percentile limits and selection frequencies have appreciable Monte Carlo uncertainty.")
    connection = ACCEL.guarded_open(calibration, configuration)
    try:
        with connection:
            connection.execute("CREATE TABLE IF NOT EXISTS analysis_amendments (analysis_id TEXT PRIMARY KEY,plan TEXT NOT NULL,sha256 TEXT NOT NULL)")
            if stored is None:
                encoded = ACCEL.canonical(plan)
                connection.execute("INSERT INTO analysis_amendments VALUES (?,?,?)",
                    (ANALYSIS_ID, encoded, hashlib.sha256(encoded.encode()).hexdigest()))
        require(connection.execute("SELECT value FROM metadata WHERE name='configuration'").fetchone() == previous,
                "The original scientific configuration changed while recording the amendment.")
        PRODUCTION.write_json(ROOT / f"{PREFIX}analysis_plan.json", plan)
        AMENDMENT = plan
        log(f"Amendment recorded: first {TARGET} resamples; {min(len(ids),TARGET)} complete, {max(TARGET-len(ids),0)} remaining.")
        log(f"Existing forecast records and the original 1,000-refit configuration are retained. Backup: {plan['backup_file']}")
        return connection
    except BaseException:
        connection.close()
        raise


def capped_commit(connection, result, phase):
    global REACHED
    number = int(result["replicate"])
    require(number <= TARGET, "A refit beyond the amended target was rejected before committing.")
    NATIVE_COMMIT(connection, result, phase)
    log(f"Saved complete refit {number}/{TARGET} under the amendment; persistence weighting verified.")
    if number == TARGET:
        REACHED = True
        raise TargetReached()


def capped_nested(*args, **kwargs):
    global REACHED
    phase = kwargs.get("phase", args[3] if len(args)>3 else "")
    match = re.fullmatch(r"b(\d+)", phase)
    require(match is not None, "Unexpected phase in the capped nonlinear run.")
    if int(match.group(1)) > TARGET:
        REACHED = True
        raise TargetReached()
    return NATIVE_NESTED(*args, **kwargs)


def prefix_records(connection):
    for result in NATIVE_ITER(connection):
        if result["replicate"] > TARGET:
            break
        yield result


def export_first100(connection, original_means, original):
    """Reuse the frozen exporter only on the first TARGET immutable records.

    ROOT/BOOTSTRAPS are changed locally during export, never during fitting or
    checkpoint validation. Exports are staged then published with a new prefix.
    """
    global FINAL_EXPORT
    ids = [row[0] for row in connection.execute("SELECT replicate FROM replicates WHERE replicate<=? ORDER BY replicate", (TARGET,))]
    require(ids == list(range(1,TARGET+1)), "The amended analysis is incomplete; no final ranges were produced.")
    before = connection.execute("SELECT value FROM metadata WHERE name='configuration'").fetchone()[0]
    old_root, old_total, old_iter = PRODUCTION.ROOT, PRODUCTION.BOOTSTRAPS, PRODUCTION.iter_results
    files = []
    with tempfile.TemporaryDirectory(prefix="50_100_export_", dir=ROOT) as temporary:
        directory = Path(temporary)
        try:
            PRODUCTION.ROOT, PRODUCTION.BOOTSTRAPS, PRODUCTION.iter_results = directory, TARGET, prefix_records
            tables = ACCEL.NATIVE_EXPORT(connection, original_means, original, True)
            require(int(tables["summary"].resamples.min()) == TARGET
                    and int(tables["paired_contrasts"].resamples.max()) == TARGET,
                    "An exported denominator differs from the amended target.")
            require(np.allclose(tables["selection_frequencies"].groupby(["method","outer_fold"]).fraction.sum(), 1),
                    "Exported model-selection fractions do not sum to one.")
        finally:
            PRODUCTION.ROOT, PRODUCTION.BOOTSTRAPS, PRODUCTION.iter_results = old_root, old_total, old_iter
        for path in sorted(directory.iterdir()):
            require(path.is_file() and path.name.startswith("50_"), "Unexpected staged output.")
            destination = ROOT / (PREFIX + path.name[3:])
            path.replace(destination)
            files.append(dict(file=destination.name, bytes=destination.stat().st_size, sha256=ACCEL.digest(destination)))
    require(connection.execute("SELECT value FROM metadata WHERE name='configuration'").fetchone()[0] == before,
            "The original scientific configuration changed during export.")
    FINAL_EXPORT = dict(completed_refits=TARGET, first_refit=1, last_refit=TARGET,
        completed_checkpoint_refits=int(connection.execute("SELECT COUNT(*) FROM replicates").fetchone()[0]),
        original_target=1000, amended_target=TARGET, original_plan_complete=False,
        summary=tables["summary"].to_dict("records"), contrasts=tables["paired_contrasts"].to_dict("records"),
        output_hashes=files,
        interpretation="Limited internal refit stability analysis. Central 95% percentile ranges are descriptive; nominal coverage and clinical validity are not established.")
    log(f"Completed amended analysis: {TARGET}/{TARGET} full patient-resampled nested refits.")
    log("Central 95% ranges are descriptive and have limited tail precision with this resample count.")
    for row in tables["paired_contrasts"].itertuples(index=False):
        log(f"{row.model} minus {row.comparator}: original {row.original_difference_db:+.4f} dB; refit range [{row.refit_low_db:+.4f}, {row.refit_high_db:+.4f}] dB; refit mean shift {row.refit_shift_db:+.4f} dB.")
    log(f"Saved {PREFIX} CSV tables, Excel workbook, PDF/PNG figures and full OOF forecast archive.")
    return tables


def amended_export(connection, original_means, original, complete):
    # The original 1,000-plan progress exports remain progress exports.
    tables = ACCEL.execution_export(connection, original_means, original, complete)
    count = int(connection.execute("SELECT COUNT(*) FROM replicates").fetchone()[0])
    if count >= TARGET:
        export_first100(connection, original_means, original)
    else:
        log(f"Amended progress: {count}/{TARGET}; partial tasks saved. Repeat this launcher to resume. No final amended range was produced.")
    return tables


def install(context):
    global REACHED, AMENDMENT, FINAL_EXPORT
    REACHED, AMENDMENT, FINAL_EXPORT = False, None, None
    ACCEL.install_hooks(context)
    PRODUCTION.open_checkpoint = amended_open
    PRODUCTION.commit_replicate = capped_commit
    PRODUCTION.export_outputs = amended_export
    PRODUCTION.log = amended_log
    CALIBRATION.nested_phase = capped_nested


def restore():
    PRODUCTION.commit_replicate = NATIVE_COMMIT
    CALIBRATION.nested_phase = NATIVE_NESTED
    ACCEL.restore_hooks()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--max-minutes", type=float, default=210)
    args = parser.parse_args()
    require(args.jobs>=1 and np.isfinite(args.max_minutes) and args.max_minutes>0,
            "--jobs and --max-minutes must be positive.")
    original_argv = sys.argv
    state = dict(status="started", started_utc=ACCEL.now(), amended_target=TARGET,
        original_target=1000, jobs=args.jobs, max_minutes=args.max_minutes)
    try:
        require(ACCEL.digest(ROOT/"50_resume_accelerated.py") == SHA_ACCELERATOR,
                "The checked accelerator source changed. Preserve the checkpoint and share this error.")
        context = ACCEL.checked_context(args.jobs, args.max_minutes)
        state.update(backend_id=context["backend_id"], session_id=context["session_id"])
        install(context)
        sys.argv = ["50_run_nonlinear_refit_bootstrap.py","--jobs",str(args.jobs),"--max-minutes",str(args.max_minutes)]
        PRODUCTION.main()
        primary = json.loads((ROOT/"50_nonlinear_refit_report.json").read_text(encoding="utf-8-sig"))
        state.update(status="complete" if FINAL_EXPORT is not None else "paused",
            completed_refits=min(int(primary.get("completed_resamples",0)),TARGET),
            saved_partial_location_tasks=primary.get("saved_partial_location_tasks"),
            original_controller_report="50_nonlinear_refit_report.json", original_plan_complete=False,
            amendment=AMENDMENT, export=FINAL_EXPORT)
    except BaseException as error:
        state.update(status="interrupted" if isinstance(error,KeyboardInterrupt) else "error",
            error=f"{type(error).__name__}: {error}")
        raise
    finally:
        restore()
        sys.argv = original_argv
        state["finished_utc"] = ACCEL.now()
        PRODUCTION.write_json(ROOT/f"{PREFIX}report.json",state)
        (ROOT/f"{PREFIX}report.txt").write_text("\n".join(ACCEL.LINES)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()
