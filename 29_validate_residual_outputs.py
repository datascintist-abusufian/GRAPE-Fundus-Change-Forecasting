"""Independently recompute the exported GRAPE residual results."""
from pathlib import Path
import hashlib
import importlib.util
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits


def main():
    root = Path(__file__).resolve().parent
    predictions = pd.read_csv(root / "29_oof_predictions.csv")
    scores = pd.read_csv(root / "29_patient_scores.csv")
    summary = pd.read_csv(root / "29_summary.csv").set_index("method")
    contrasts = pd.read_csv(root / "29_paired_contrasts.csv")
    settings = pd.read_csv(root / "29_fold_settings.csv")
    plan = json.loads((root / "29_analysis_plan.json").read_text())
    checks = {}
    script = root / "29_full_cohort_residual.py"
    assert hashlib.sha256(script.read_bytes()).hexdigest() == plan["script_sha256"]
    checks["analysis_script_matches_plan_sha256"] = True
    assert len(predictions) == 4 * 163 * 59
    assert not predictions.duplicated(["patient_id", "eye", "location", "method"]).any()
    assert not predictions.raw_forecast_db.isna().any()
    checks["all_38468_oof_prediction_rows_unique_and_complete"] = True
    baseline = None
    for method, frame in predictions.groupby("method"):
        eye_keys = frame[["patient_id", "eye", "location"]].sort_values(["patient_id", "eye", "location"]).to_numpy()
        if baseline is None:
            baseline = eye_keys
        assert np.array_equal(eye_keys, baseline)
        assert frame.visit4_measurable.sum() == 9138
        assert frame.groupby("patient_id").outer_fold.nunique().eq(1).all()
    checks["same_eyes_cells_and_patient_folds_across_all_models"] = True
    observed = predictions[predictions.visit4_measurable == 1].copy()
    observed["absolute_error"] = np.abs(np.maximum(0, observed.raw_forecast_db) - observed.visit4_db)
    recalculated = observed.groupby(["patient_id", "method"]).absolute_error.mean()
    saved = scores.set_index(["patient_id", "method"]).mae_db.reindex(recalculated.index)
    assert np.max(np.abs(saved - recalculated)) < 1e-12
    checks["patient_maes_recalculated_from_oof_predictions"] = True
    table = recalculated.unstack("method").sort_index()
    with np.load(root / "29_oof_arrays.npz", allow_pickle=False) as arrays:
        assert np.array_equal(table.index, arrays["bootstrap_patient_ids"])
        draws = arrays["bootstrap_draw_indices"]
        for method in table.columns:
            a = table[method].to_numpy()
            ci = np.quantile(a[draws].mean(axis=1), [.025, .975])
            assert abs(a.mean() - summary.loc[method, "patient_weighted_mae_db"]) < 1e-12
            assert np.allclose(ci, summary.loc[method, ["mae_ci95_low_db", "mae_ci95_high_db"]].to_numpy(float), atol=1e-12)
        for r in contrasts.itertuples(index=False):
            delta = (table[r.model] - table[r.comparator]).to_numpy()
            assert abs(delta.mean() - r.paired_difference_db) < 1e-12
            assert np.allclose(np.quantile(delta[draws].mean(axis=1), [.025, .975]),
                               [r.ci95_low_db, r.ci95_high_db], atol=1e-12)
    checks["all_model_and_paired_bootstrap_intervals_recalculated"] = True
    spec = importlib.util.spec_from_file_location("residual_analysis", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    audited_source = json.loads((root / "29_input_audit.json").read_text())["input_source"]
    data = module.load_inputs(root, root, audited_source)
    train, test = data["folds"] != 1, data["folds"] == 1
    x, z, _ = module.design_pair(data, "perimetry_metadata", train, test)
    measured = data["actual"][train, 0] >= 0
    p = data["patients"][train][measured]
    ids, inverse, counts = np.unique(p, return_inverse=True, return_counts=True)
    w = 1.0 / (len(ids) * counts[inverse])
    reference = Ridge(alpha=1, solver="lsqr", tol=1e-12).fit(
        x[measured], (data["actual"][train] - data["last"][train])[measured, 0], sample_weight=w)
    with threadpool_limits(limits=1):
        prediction = module.residual_predictions(x, z, data["last"][train], data["last"][test],
                                                 data["actual"][train], data["patients"][train], [1])[0][:, 0]
    solver_error = float(np.max(np.abs(prediction - (data["last"][test, 0] + reference.predict(z)))))
    assert solver_error < 1e-7
    checks["weighted_ridge_agrees_with_independent_sklearn_solver_max_error_db"] = solver_error
    before, _, _ = module.design_pair(data, "full_photo", train, test)
    data["images"]["full_photo"][test] += 100000
    after, _, _ = module.design_pair(data, "full_photo", train, test)
    assert np.array_equal(before, after)
    checks["held_out_image_changes_do_not_change_training_transforms"] = True
    checks["upper_penalty_boundary_selected_image_models"] = int(
        ((settings.method != "perimetry_metadata") & (settings.ridge_lambda == max(plan["penalty_grid"]))).sum())
    checks["interpretation_of_boundary"] = (
        "Both image models selected lambda=10000, the largest tested penalty, in all five folds. "
        "They are heavily regularized. The optimum beyond the grid was not established. "
        "The prespecified results were retained without tuning against outer-fold outcomes.")
    checks["validation_status"] = "PASS"
    (root / "29_verification.json").write_text(json.dumps(checks, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
