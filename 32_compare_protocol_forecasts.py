"""Additional internal GRAPE forecasts across fixed image protocols and cohorts.

Requires the unchanged Step 29 script and completed Step 31 outputs beside it.
All outputs use prefix 32_. This script does not edit the manuscript.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
BASE_SHA = "4e8ba4725f5cba7200c4aee4c6e3f4655e4096ccea968ece0266dc947cfef03f"
REVISION = "0f81b6df4222edacc026f9fab2aa81bc71ebb1cf"
CHECKPOINT_SHA = "12ee276633be42dd87dd8c2536feaa57981e6d5384eb942d87e22b7ccc867b68"
PROTOCOLS = ("reproduction", "imagenet_norm", "imagenet_center_crop")
METHODS = ("persistence", "perimetry_metadata", *[f"{v}_{p}" for p in PROTOCOLS for v in ("full", "roi")])
LAMBDA = np.r_[np.power(10.0, np.arange(-4, 9, dtype=float)), np.inf]
LEGACY_GRID = np.power(10.0, np.arange(-4, 5, dtype=float))
LEGACY = {"perimetry_metadata": "perimetry_metadata", "full_reproduction": "full_photo",
          "roi_reproduction": "onh_crop"}
VF = [f"vf_{i:02d}" for i in range(61) if i not in (21, 32)]
BOOTSTRAPS, SEED = 20000, 20261201
lines = []
state = {"started_utc": datetime.now(timezone.utc).isoformat(), "status": "started"}


def log(value):
    lines.append(str(value))
    print(value, flush=True)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4*1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(name, value):
    (ROOT / name).write_text(json.dumps(value, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def penalty_name(value):
    return "intercept_only" if np.isinf(value) else f"{float(value):g}"


def load_base():
    path = ROOT / "29_full_cohort_residual.py"
    require(path.is_file() and sha256(path) == BASE_SHA,
            "The Step 29 implementation differs from the frozen version. Show this error before proceeding.")
    spec = importlib.util.spec_from_file_location("grape_step29", path)
    base = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(base)
    return base


def load_inputs(base):
    audit = json.loads((ROOT / "29_input_audit.json").read_text(encoding="utf-8-sig"))
    verified_hashes = []
    for entry in audit["input_hashes"]:
        path = ROOT / entry["file"]
        require(path.is_file() and sha256(path) == entry["sha256"], f"Original input differs: {entry['file']}")
        verified_hashes.append(entry)
    require(len(verified_hashes) == 9, "Expected the nine verified Step 29 inputs.")
    report_path = ROOT / "31_retfound_protocol_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8-sig"))
    require(report["status"] == "complete", "Step 31 did not finish successfully.")
    require(report["checkpoint_revision"] == REVISION and report["checkpoint_sha256"] == CHECKPOINT_SHA,
            "Step 31 checkpoint differs from the audited checkpoint.")
    require(len(report["baseline_checks"]) == 2 and all(r["matches_original"] for r in report["baseline_checks"]),
            "Step 31 did not reproduce both original feature sets.")
    h = pd.read_csv(ROOT / "04_grape_history_v1_v3.csv")
    t = pd.read_csv(ROOT / "04_grape_target_v4.csv")
    f = pd.read_csv(ROOT / "05_patient_folds.csv").set_index("patient_id")
    require(len(h) == 489 and len(t) == 163 and len(f) == 91, "Unexpected original cohort counts.")
    require(not h.duplicated(["patient_id", "eye", "visit"]).any() and not t.duplicated(["patient_id", "eye"]).any(),
            "Duplicate history or target key.")
    h = h.set_index(["patient_id", "eye", "visit"])
    t = t.set_index(["patient_id", "eye"])
    keys = sorted(t.index.tolist())
    require(set(h.index) == {(p,e,v) for p,e in keys for v in (1,2,3)}, "History visit keys differ.")
    patients = np.array([p for p,_ in keys], int)
    folds = np.array([int(f.loc[p,"fold"]) for p in patients])
    require(len(set(patients)) == 91 and set(folds) == set(range(1,6)), "Patient/fold mismatch.")
    history = np.array([[h.loc[(p,e,v),VF].to_numpy(float) for v in (1,2,3)] for p,e in keys])
    times = np.array([[h.loc[(p,e,v),"years_since_baseline"] for v in (1,2,3)] for p,e in keys], float)
    actual = np.array([t.loc[k,VF].to_numpy(float) for k in keys])
    target_time = np.array([t.loc[k,"years_since_baseline"] for k in keys], float)
    gap = target_time-times[:,2]
    require((np.diff(times,axis=1)>0).all() and (gap>0).all(), "Invalid visit chronology.")
    require(int((actual>=0).sum()) == 9138, "Measurable-target count differs.")
    images = {"perimetry_metadata": None}
    metadata = None
    for protocol in PROTOCOLS:
        entry = report["outputs"][protocol]
        path = ROOT / entry["file"]
        require(path.name == f"31_retfound_{protocol}.npz" and sha256(path) == entry["sha256"],
                f"Step 31 feature file differs: {protocol}")
        verified_hashes.append(entry)
        with np.load(path, allow_pickle=False) as a:
            k = list(zip(a["patient_id"].tolist(), a["eye"].tolist()))
            require(len(k) == len(set(k)) == 163 and set(k) == set(keys), "Feature eye keys differ.")
            index = {key:i for i,key in enumerate(k)}
            order = [index[key] for key in keys]
            require(np.array_equal(a["fold"][order], folds), "Feature patient folds differ.")
            require(str(a["checkpoint_revision"].item()) == REVISION and
                    str(a["checkpoint_sha256"].item()) == CHECKPOINT_SHA, "Feature checkpoint metadata differs.")
            current = {name:a[name][order].copy() for name in ("image_visit","image_lag_years")}
            if metadata is None:
                metadata = current
            else:
                require(all(np.array_equal(metadata[n],current[n]) for n in current), "Protocol image timing differs.")
            for view in ("full","roi"):
                matrix = a[view][order].astype(float)
                require(matrix.shape == (163,1024) and np.isfinite(matrix).all(), "Invalid image features.")
                images[f"{view}_{protocol}"] = matrix
    image_visit, lag = metadata["image_visit"], metadata["image_lag_years"]
    require(np.allclose(lag,times[:,2]-times[np.arange(163),image_visit-1],rtol=0,atol=1e-10), "Image lag mismatch.")
    records = base.workbook_records(ROOT / "GRAPE_official_v1.xlsx")
    devices = np.array([records[(*key,int(v))]["device"] for key,v in zip(keys,image_visit)])
    numeric = np.column_stack([history.reshape(163,-1),times[:,1:3],gap,lag,image_visit,
                               [int(e=="OS") for _,e in keys]])
    require(np.isfinite(numeric).all() and np.isfinite(actual).all(), "Nonfinite perimetry inputs.")
    data = dict(patients=patients,folds=folds,keys=keys,last=history[:,2],actual=actual,
                numeric=numeric,devices=devices,images=images,gap=gap,image_visit=image_visit,lag=lag)
    verified_hashes.append({"file":report_path.name,"bytes":report_path.stat().st_size,"sha256":sha256(report_path)})
    return data, verified_hashes


def subset(data, mask):
    result = {name:value[mask] for name,value in data.items() if isinstance(value,np.ndarray)}
    result["keys"] = [k for k,m in zip(data["keys"],mask) if m]
    result["images"] = {name:None if value is None else value[mask] for name,value in data["images"].items()}
    return result


def freeze_plan(data, hashes):
    plan = {"created_before_fitting_utc":datetime.now(timezone.utc).isoformat(),
            "analysis_type":"additional internal analysis after prior experiments; not preregistered",
            "script_sha256":sha256(Path(__file__)),"step29_implementation_sha256":BASE_SHA,
            "cohorts":{"full_cohort":{"eyes":163,"patients":91},"concurrent":{"eyes":56,"patients":34}},
            "methods":list(METHODS),"penalties":[penalty_name(a) for a in LAMBDA],
            "intercept_only_definition":"infinite ridge penalty: location-specific weighted mean residual, no feature coefficients",
            "features":"same Step 29 shared perimetry/timing/camera predictors; add all 1024 image features; no PCA",
            "protocol_reporting":"all three fixed preprocessing protocols reported separately; no choice of protocol based on outer-fold scores",
            "fit":"same weighted unrestricted ridge residual functions as frozen Step 29; target visit4 minus raw visit3",
            "folds":"original five patient groups retained, with both eyes together",
            "concurrent_analysis":"restrict to eyes whose selected photograph was from visit3; fit and tune within this subgroup",
            "cohort_comparison_limit":"concurrent subgroup differs in case mix and training sample size; cross-cohort differences do not identify a causal effect of image lag",
            "preprocessing":"camera categories, means and standard deviations from each training split only",
            "tuning":"pool validation patient MAEs across the four remaining original patient groups",
            "tie_break":"round inner MAE to 12 decimals, then favour the larger penalty including intercept-only",
            "primary_endpoint":"patient-weighted MAE pooling measurable visit4 locations and eligible eyes within patient",
            "negative_forecasts":"project to zero for measurable-target MAE",
            "horizon_assumption":"conditional forecast at the recorded visit4 horizon, supplied to every fitted model; visit scheduling is not predicted",
            "below_range":"retain -1 in histories; exclude below-range visit4 cells from fitting and MAE",
            "bootstrap":{"resamples":BOOTSTRAPS,"seed":SEED,"unit":"patient","interval":"percentile 95%",
                         "conditioning":"fitted models, selected parameters and frozen folds; no pipeline refitting"},
            "interpretation":"descriptive intervals, unadjusted for multiple comparisons; independent validation absent",
            "legacy_check":"recover Step29 full-cohort patient scores using its original nine penalties to within 1e-7 dB",
            "input_hashes":hashes}
    write_json("32_analysis_plan.json",plan)
    return plan


def fit_case(base, data, cohort, legacy_check):
    patients, folds, actual, last = (data[n] for n in ("patients","folds","actual","last"))
    forecasts = {m:np.full_like(actual,np.nan) for m in METHODS}
    forecasts["persistence"][:] = last
    legacy = {m:np.full_like(actual,np.nan) for m in ("persistence",*LEGACY.values())}
    legacy["persistence"][:] = last
    settings, tuning, splits = [], [], []
    for outer in range(1,6):
        losses = {m:[[] for _ in LAMBDA] for m in METHODS[1:]}
        for inner in range(1,6):
            if inner==outer:
                continue
            train,test = (folds!=outer)&(folds!=inner),folds==inner
            overlap = set(patients[train]) & set(patients[test])
            require(not overlap and len(set(patients[test]))>0, "Patient leakage or empty validation fold.")
            splits.append(dict(cohort=cohort,outer_fold=outer,inner_fold=inner,
                               training_patients=len(set(patients[train])),validation_patients=len(set(patients[test])),
                               training_eyes=int(train.sum()),validation_eyes=int(test.sum()),patient_overlap=0))
            for method in METHODS[1:]:
                x,z,_ = base.design_pair(data,method,train,test)
                products = base.residual_predictions(x,z,last[train],last[test],actual[train],patients[train],LAMBDA)
                for k,prediction in enumerate(products):
                    _,scores = base.patient_errors(prediction,actual[test],patients[test])
                    losses[method][k].extend(scores.tolist())
        train,test = folds!=outer,folds==outer
        for method in METHODS[1:]:
            means = np.array([np.mean(s) for s in losses[method]])
            chosen = min(range(len(LAMBDA)),key=lambda k:(round(float(means[k]),12),-LAMBDA[k]))
            x,z,categories = base.design_pair(data,method,train,test)
            products = base.residual_predictions(x,z,last[train],last[test],actual[train],patients[train],LAMBDA)
            forecasts[method][test] = products[chosen]
            settings.append(dict(cohort=cohort,outer_fold=outer,method=method,ridge_lambda=penalty_name(LAMBDA[chosen]),
                                 inner_mae_db=float(means[chosen]),intercept_only=int(np.isinf(LAMBDA[chosen])),
                                 largest_finite_penalty=int(LAMBDA[chosen]==LAMBDA[-2]),
                                 training_patients=len(set(patients[train])),test_patients=len(set(patients[test])),
                                 feature_count=x.shape[1],camera_categories=" | ".join(categories)))
            for k,penalty in enumerate(LAMBDA):
                tuning.append(dict(cohort=cohort,outer_fold=outer,method=method,ridge_lambda=penalty_name(penalty),
                                   inner_mae_db=float(means[k]),selected=int(k==chosen)))
            if legacy_check and method in LEGACY:
                original = [k for k,a in enumerate(LAMBDA) if a in LEGACY_GRID]
                k = min(original,key=lambda k:(round(float(means[k]),12),-LAMBDA[k]))
                legacy[LEGACY[method]][test] = products[k]
        print(f"{cohort}: outer fold {outer}/5 complete.",flush=True)
    require(all(np.isfinite(a).all() for a in forecasts.values()), "Incomplete out-of-fold forecasts.")
    checks = []
    if legacy_check:
        previous = pd.read_csv(ROOT/"29_patient_scores.csv").set_index(["patient_id","method"])
        for method,prediction in legacy.items():
            ids,scores = base.patient_errors(prediction,actual,patients)
            for p,s in zip(ids,scores):
                old = float(previous.loc[(p,method),"mae_db"])
                checks.append(dict(patient_id=int(p),method=method,recomputed_mae_db=float(s),step29_mae_db=old,
                                   absolute_difference_db=abs(float(s)-old)))
        require(max(r["absolute_difference_db"] for r in checks)<1e-7,
                "The Step29 compatibility check failed. Show the report before using the new comparisons.")
        log(f"Step 29 compatibility: all 364 patient scores recovered; max difference={max(r['absolute_difference_db'] for r in checks):.3g} dB.")
    return forecasts,settings,tuning,splits,checks


def export_case(base,data,cohort,forecasts,seed):
    patients,folds,actual,last = (data[n] for n in ("patients","folds","actual","last"))
    ids = np.unique(patients)
    vectors,patient_rows,prediction_frames = {},[],[]
    for method,prediction in forecasts.items():
        p,scores = base.patient_errors(prediction,actual,patients)
        require(np.array_equal(p,ids),"Patient score sets differ.")
        vectors[method] = scores
        for p,s in zip(ids,scores):
            chosen = patients==p
            patient_rows.append(dict(cohort=cohort,patient_id=int(p),fold=int(folds[chosen][0]),method=method,
                                     eyes=int(chosen.sum()),measurable_targets=int((actual[chosen]>=0).sum()),mae_db=float(s)))
        prediction_frames.append(pd.DataFrame(dict(cohort=cohort,patient_id=np.repeat(patients,59),
            eye=np.repeat([e for _,e in data["keys"]],59),outer_fold=np.repeat(folds,59),location=np.tile(VF,len(patients)),
            method=method,image_visit=np.repeat(data["image_visit"],59),image_lag_years=np.repeat(data["lag"],59),
            forecast_horizon_years=np.repeat(data["gap"],59),visit3_db=last.ravel(),visit4_db=actual.ravel(),
            visit4_measurable=(actual.ravel()>=0).astype(int),predicted_residual_db=(prediction-last).ravel(),
            raw_forecast_db=prediction.ravel(),forecast_for_mae_db=np.maximum(0,prediction).ravel())))
    predictions = pd.concat(prediction_frames,ignore_index=True)
    predictions.to_csv(ROOT/f"32_{cohort}_oof_predictions.csv",index=False)
    draws = np.random.default_rng(seed).integers(0,len(ids),size=(BOOTSTRAPS,len(ids)))
    np.savez_compressed(ROOT/f"32_{cohort}_oof_arrays.npz",patient_id=patients,eye=np.array([e for _,e in data["keys"]]),
                        fold=folds,locations=np.array(VF),visit3=last,visit4=actual,bootstrap_patient_ids=ids,
                        bootstrap_draw_indices=draws,**{f"forecast_{m}":a for m,a in forecasts.items()})
    summaries,contrasts = [],[]
    for method in METHODS:
        values = vectors[method]
        low,high = np.quantile(values[draws].mean(axis=1),[.025,.975])
        summaries.append(dict(cohort=cohort,method=method,patients=len(ids),eyes=len(patients),
                              measurable_targets=int((actual>=0).sum()),patient_weighted_mae_db=float(values.mean()),
                              mae_ci95_low_db=float(low),mae_ci95_high_db=float(high)))
    primary = [(m,c) for m in METHODS[2:] for c in ("perimetry_metadata","persistence")]
    primary.append(("perimetry_metadata","persistence"))
    protocol = [(f"{v}_{a}",f"{v}_{b}") for v in ("full","roi") for a,b in (
        ("imagenet_norm","reproduction"),("imagenet_center_crop","imagenet_norm"),
        ("imagenet_center_crop","reproduction"))]
    for model,comparator in [*primary,*protocol]:
        delta = vectors[model]-vectors[comparator]
        low,high = np.quantile(delta[draws].mean(axis=1),[.025,.975])
        contrasts.append(dict(cohort=cohort,comparison_family="image_increment" if (model,comparator) in primary else "preprocessing",
                              model=model,comparator=comparator,paired_difference_db=float(delta.mean()),ci95_low_db=float(low),
                              ci95_high_db=float(high),patients_lower=int((delta < -1e-10).sum()),
                              patients_tied=int((np.abs(delta)<=1e-10).sum()),patients_higher=int((delta>1e-10).sum()),patients=len(ids)))
    summaries,contrasts,patient_table = pd.DataFrame(summaries),pd.DataFrame(contrasts),pd.DataFrame(patient_rows)
    for comparator,suffix in (("perimetry_metadata","perimetry"),("persistence","persistence")):
        rows = contrasts[contrasts.comparator==comparator].set_index("model")
        for key,new in (("paired_difference_db","difference_db"),("ci95_low_db","ci95_low_db"),("ci95_high_db","ci95_high_db")):
            summaries[f"vs_{suffix}_{new}"] = summaries.method.map(rows[key])
    # Independently re-aggregate the long prediction export before accepting it.
    observed = predictions[predictions.visit4_measurable==1].copy()
    observed["error"] = np.abs(observed.forecast_for_mae_db-observed.visit4_db)
    recomputed = observed.groupby(["patient_id","method"]).error.mean()
    saved = patient_table.set_index(["patient_id","method"]).mae_db.reindex(recomputed.index)
    require(float(np.max(np.abs(saved-recomputed)))<1e-10,"Exported predictions do not reproduce patient MAEs.")
    return summaries,contrasts,patient_table


def make_figure(contrasts):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = {"full_reproduction":"Full: original", "roi_reproduction":"Crop: original",
              "full_imagenet_norm":"Full: ImageNet", "roi_imagenet_norm":"Crop: ImageNet",
              "full_imagenet_center_crop":"Full: ImageNet + crop", "roi_imagenet_center_crop":"Crop: ImageNet + crop"}
    fig,axes = plt.subplots(1,2,figsize=(12,5.5),sharey=True,sharex=True)
    for ax,cohort in zip(axes,("full_cohort","concurrent")):
        rows = contrasts[(contrasts.cohort==cohort)&contrasts.model.isin(METHODS[2:])&
                         contrasts.comparator.isin(["perimetry_metadata","persistence"])]
        for y,method in enumerate(METHODS[2:]):
            for comparator,offset,color in (("perimetry_metadata",-.12,"#005f73"),("persistence",.12,"#9b2226")):
                r = rows[(rows.model==method)&(rows.comparator==comparator)].iloc[0]
                ax.plot([r.ci95_low_db,r.ci95_high_db],[y+offset]*2,color=color,lw=1.7)
                ax.plot(r.paired_difference_db,y+offset,"o",color=color,ms=5)
        ax.axvline(0,color=".5",linestyle=":")
        ax.set_title("Full cohort: 163 eyes, 91 patients" if cohort=="full_cohort" else "Concurrent: 56 eyes, 34 patients")
        ax.set_xlabel("Paired MAE difference (dB)")
        ax.spines[["top","right"]].set_visible(False)
    axes[0].set_yticks(range(6),[labels[m] for m in METHODS[2:]])
    axes[0].invert_yaxis()
    fig.suptitle("Additional internal analysis: preprocessing and photograph timing")
    fig.text(.5,.02,"Teal: versus matched perimetry | Red: versus persistence | Negative favours image model",ha="center",fontsize=9)
    fig.tight_layout(rect=[0,.05,1,.94])
    fig.savefig(ROOT/"32_protocol_forecast_contrasts.png",dpi=220)
    fig.savefig(ROOT/"32_protocol_forecast_contrasts.pdf")
    plt.close(fig)


def main():
    log("STEP 32: internal residual forecasts across preprocessing protocols")
    base = load_base()
    full,hashes = load_inputs(base)
    mask = full["image_visit"]==3
    concurrent = subset(full,mask)
    require(int(mask.sum())==56 and len(set(concurrent["patients"]))==34,"Concurrent-image cohort differs.")
    require(int((concurrent["actual"]>=0).sum())==3193,"Concurrent measurable-target count differs.")
    freeze_plan(full,hashes)
    log("Verified: full cohort 163 eyes/91 patients; concurrent cohort 56 eyes/34 patients.")
    log("Plan saved before fitting: identical ridge family, all 1024 image features, original patient folds.")
    log("Grid: 10^-4 through 10^8 plus an intercept-only limiting model.")
    log("Intervals remain conditional on fitted models and folds.")
    outputs,settings,tuning,splits,legacy = [],[],[],[],[]
    with threadpool_limits(limits=1):
        for i,(cohort,data) in enumerate((("full_cohort",full),("concurrent",concurrent))):
            forecasts,a,b,c,d = fit_case(base,data,cohort,cohort=="full_cohort")
            outputs.append(export_case(base,data,cohort,forecasts,SEED+i))
            settings.extend(a);tuning.extend(b);splits.extend(c);legacy.extend(d)
    summary = pd.concat([r[0] for r in outputs],ignore_index=True)
    contrasts = pd.concat([r[1] for r in outputs],ignore_index=True)
    patients = pd.concat([r[2] for r in outputs],ignore_index=True)
    tables = {"summary":summary,"paired_contrasts":contrasts,"patient_scores":patients,
              "fold_settings":pd.DataFrame(settings),"inner_tuning":pd.DataFrame(tuning),
              "split_audit":pd.DataFrame(splits),"step29_compatibility":pd.DataFrame(legacy)}
    for name,table in tables.items():
        table.to_csv(ROOT/f"32_{name}.csv",index=False)
    with pd.ExcelWriter(ROOT/"32_protocol_forecast_results.xlsx",engine="openpyxl") as writer:
        for name,table in tables.items():
            table.to_excel(writer,sheet_name=name[:31],index=False)
        pd.DataFrame(hashes).to_excel(writer,sheet_name="input_hashes",index=False)
    make_figure(contrasts)
    for cohort in ("full_cohort","concurrent"):
        log("\n"+cohort+": patient-weighted MAE [95% patient-bootstrap interval], dB")
        for r in summary[summary.cohort==cohort].itertuples(index=False):
            log(f"{r.method}: {r.patient_weighted_mae_db:.4f} [{r.mae_ci95_low_db:.4f}, {r.mae_ci95_high_db:.4f}]")
        log("Paired differences: model minus comparator; negative favours model.")
        for r in contrasts[contrasts.cohort==cohort].itertuples(index=False):
            log(f"{r.model} minus {r.comparator}: {r.paired_difference_db:+.4f} "
                f"[{r.ci95_low_db:+.4f}, {r.ci95_high_db:+.4f}] | lower/tied/higher={r.patients_lower}/{r.patients_tied}/{r.patients_higher}")
    selection = pd.DataFrame(settings)
    for cohort in ("full_cohort","concurrent"):
        for method in METHODS[1:]:
            rows = selection[(selection.cohort==cohort)&(selection.method==method)]
            log(f"{cohort} | {method} selected penalties: "+", ".join(rows.ridge_lambda))
    log("All prediction exports reproduced their patient MAEs.")
    log("Bootstrap: 20,000 paired patient resamples per cohort; descriptive, unadjusted intervals.")
    log("The concurrent subgroup has only 34 patients; its original fold 2 contains three patients.")
    log("Cohort differences also reflect case mix and training sample size; they do not isolate a causal effect of image lag.")
    log("This step evaluates preprocessing and timing with a linear residual family; nonlinear baselines and pipeline-refit uncertainty are separate analyses.")
    log("Independent clinical and external forecasting validation remain absent.")
    log("Saved CSV predictions, NPZ arrays, summary/contrast tables, Excel workbook, and PDF/PNG figures with prefix 32_.")
    state["status"] = "complete"
    state["completed_utc"] = datetime.now(timezone.utc).isoformat()
    state["runtime"] = {"python":platform.python_version(),"numpy":np.__version__,"pandas":pd.__version__}
    state["output_hashes"] = [{"file":p.name,"bytes":p.stat().st_size,"sha256":sha256(p)}
                               for p in sorted(ROOT.glob("32_*")) if p.is_file() and p.suffix in (".csv",".npz",".xlsx",".pdf",".png")]


if __name__=="__main__":
    try:
        main()
    except Exception as error:
        state["status"] = "failed"
        state["error"] = f"{type(error).__name__}: {error}"
        log("ERROR: "+state["error"])
        raise
    finally:
        (ROOT/"32_protocol_forecast_report.txt").write_text("\n".join(lines)+"\n",encoding="utf-8")
        write_json("32_protocol_forecast_report.json",state)
