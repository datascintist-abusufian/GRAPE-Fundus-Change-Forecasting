"""Nested patient-grouped gradient-boosted residual benchmarks for GRAPE.

Uses the fixed ImageNet + central-crop representations from Step 31.
Reuses Step 32's cohorts, folds, saved ridge forecasts and bootstrap draws.
All outputs use prefix 33_. Earlier-step result files are preserved.
"""
from __future__ import annotations

import os
# Limit each fit to one native thread; parallelism is across VF locations.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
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
STEP32_SHA = "cfe2b52bcbab2f31063b4fa35da177f7e34921d0f1cce9fe1f00e668bcc22308"
INPUTS = {"hgb_perimetry": "perimetry_metadata", "hgb_full_photo": "full_imagenet_center_crop",
          "hgb_onh_crop": "roi_imagenet_center_crop"}
RIDGE = {"ridge_perimetry": "perimetry_metadata", "ridge_full_photo": "full_imagenet_center_crop",
         "ridge_onh_crop": "roi_imagenet_center_crop"}
OPTIONS = ("persistence", "mean_residual", "median_residual", "squared_20", "squared_60", "absolute_20", "absolute_60")
LOSSES = {"squared": "squared_error", "absolute": "absolute_error"}
VF = [f"vf_{i:02d}" for i in range(61) if i not in (21,32)]
TREE_PARAMS = dict(learning_rate=.05, max_leaf_nodes=3, min_samples_leaf=8,
                   max_bins=63, l2_regularization=1.0, early_stopping=False,
                   validation_fraction=None, categorical_features=None)
SEED = 20261202
lines = []
status = {"started_utc": datetime.now(timezone.utc).isoformat(), "status": "started"}


def log(value):
    lines.append(str(value))
    print(value, flush=True)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4*1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(name, value):
    (ROOT/name).write_text(json.dumps(value, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def load_step32():
    path = ROOT/"32_compare_protocol_forecasts.py"
    require(path.is_file() and sha256(path)==STEP32_SHA,
            "The Step 32 script differs from the supplied frozen version. Show this error before continuing.")
    spec = importlib.util.spec_from_file_location("grape_step32",path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    report = json.loads((ROOT/"32_protocol_forecast_report.json").read_text(encoding="utf-8-sig"))
    require(report["status"]=="complete", "Step 32 did not complete successfully.")
    output_hashes = {r["file"]:r["sha256"] for r in report["output_hashes"]}
    for name in ("32_patient_scores.csv","32_fold_settings.csv","32_summary.csv",
                 "32_full_cohort_oof_arrays.npz","32_concurrent_oof_arrays.npz"):
        require((ROOT/name).is_file() and sha256(ROOT/name)==output_hashes.get(name),
                f"Step 32 output differs or is missing: {name}")
    return module


def weighted_centres(values, weights):
    mean = float(np.average(values,weights=weights))
    order = np.argsort(values,kind="stable")
    y,w = values[order],weights[order]
    cumulative = np.cumsum(w)
    half = .5*float(w.sum())
    k = min(int(np.searchsorted(cumulative,half,side="left")),len(y)-1)
    low,high = float(y[k]),float(y[k])
    if k+1<len(y) and np.isclose(cumulative[k],half,rtol=0,atol=1e-10):
        high = float(y[k+1])
    # If the weighted median is an interval, choose the member closest to zero.
    median = float(np.clip(0.0,low,high))
    return mean,median


def fit_location(j,x,z,train_last,test_last,train_actual,patients,options,seed):
    from sklearn.ensemble import HistGradientBoostingRegressor
    measured = train_actual[:,j]>=0
    require(measured.any(), f"Location {j} has no measurable training targets.")
    p = patients[measured]
    _,inverse,counts = np.unique(p,return_inverse=True,return_counts=True)
    weights = 1.0/counts[inverse]
    residual = (train_actual[:,j]-train_last[:,j])[measured]
    mean,median = weighted_centres(residual,weights)
    prediction = {}
    if "persistence" in options:
        prediction["persistence"] = test_last[:,j].copy()
    if "mean_residual" in options:
        prediction["mean_residual"] = test_last[:,j]+mean
    if "median_residual" in options:
        prediction["median_residual"] = test_last[:,j]+median
    for loss_name,loss in LOSSES.items():
        requested = [int(option.split("_")[1]) for option in options if option.startswith(loss_name+"_")]
        if not requested:
            continue
        centre = mean if loss_name=="squared" else median
        model = HistGradientBoostingRegressor(loss=loss,max_iter=max(requested),
                  random_state=seed+j,**TREE_PARAMS)
        model.fit(x[measured],residual-centre,sample_weight=weights)
        for iteration,values in enumerate(model.staged_predict(z),1):
            if iteration in requested:
                prediction[f"{loss_name}_{iteration}"] = test_last[:,j]+centre+values
    require(set(prediction)==set(options), "A requested boosting candidate was not predicted.")
    return j,prediction


def forecast_options(data,train,test,x,z,options,jobs,seed):
    predictions = {o:np.full_like(data["last"][test],np.nan) for o in options}
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        tasks = [pool.submit(fit_location,j,x,z,data["last"][train],data["last"][test],
                  data["actual"][train],data["patients"][train],options,seed) for j in range(59)]
        for task in as_completed(tasks):
            j,values = task.result()
            for option,vector in values.items():
                predictions[option][:,j] = vector
    require(all(np.isfinite(a).all() for a in predictions.values()), "Nonfinite boosted forecasts.")
    return predictions


def load_ridge_arrays(data,cohort):
    with np.load(ROOT/f"32_{cohort}_oof_arrays.npz",allow_pickle=False) as a:
        keys = list(zip(a["patient_id"].tolist(),a["eye"].tolist()))
        require(keys==data["keys"] and np.array_equal(a["fold"],data["folds"]), "Step 32 cohort keys differ.")
        require(np.array_equal(a["visit3"],data["last"]) and np.array_equal(a["visit4"],data["actual"]),
                "Step 32 target or anchor arrays differ.")
        forecasts = {"persistence":a["forecast_persistence"].copy(),
                     **{m:a[f"forecast_{old}"].copy() for m,old in RIDGE.items()}}
        ids,draws = a["bootstrap_patient_ids"].copy(),a["bootstrap_draw_indices"].copy()
    require(np.array_equal(ids,np.unique(data["patients"])) and draws.shape==(20000,len(ids)),
            "Step 32 patient-bootstrap arrays differ.")
    return forecasts,ids,draws


def freeze_plan(module,hashes,jobs):
    plan = {"created_before_fitting_utc":datetime.now(timezone.utc).isoformat(),
            "analysis":"additional internal benchmark after earlier analyses; not preregistered",
            "script_sha256":sha256(Path(__file__)),"step32_script_sha256":STEP32_SHA,
            "image_protocol":"fixed ImageNet normalization, shorter-side resize256/centre crop224, CLS pooling",
            "protocol_choice":"upstream transform convention; all Step32 protocol results were already observed",
            "features":"same shared predictors as Step32, adding all1024 full-photo or crop features; no PCA",
            "candidate_options":list(OPTIONS),"tree_parameters":TREE_PARAMS,
            "model":"one standard HistGradientBoostingRegressor per VF location",
            "losses":LOSSES,"weights":"equal observed-patient weight within each location, split among that patient's measurable eyes",
            "residual":"visit4 minus raw visit3; exclude below-range visit4 labels from fitting",
            "tree_offsets":"training weighted mean for squared error; weighted median for absolute error",
            "median_ties":"choose zero if it is in the weighted median interval; otherwise its nearest endpoint",
            "tuning":"same candidates for all three fitted models, selected by pooled inner-validation patient MAE",
            "tie_break":"round inner MAE to12 decimals then choose earliest option in declared order",
            "grouping":"unchanged five patient folds; fellow eyes stay together; all transforms fitted on training patients only",
            "internal_early_stopping":False,"jobs":jobs,"seed":SEED,
            "cohorts":{"full_cohort":{"eyes":163,"patients":91},"concurrent":{"eyes":56,"patients":34}},
            "bootstrap":"reuse20,000 paired patient draws per cohort from Step32; conditional on fitted models/folds",
            "reporting":"descriptive unadjusted intervals; report image models against matched boosting, persistence, and same-view ridge",
            "limitations":["independent clinical and external validation absent","34-patient concurrent subgroup",
                           "history -1 codes retained; censoring sensitivity separate","pipeline-refit uncertainty not included",
                           "conditional on the recorded visit4 horizon"],"input_hashes":hashes}
    write_json("33_analysis_plan.json",plan)
    return plan


def fit_cohort(base,data,cohort,jobs,cohort_seed):
    forecasts,ids,draws = load_ridge_arrays(data,cohort)
    forecasts.update({m:np.full_like(data["actual"],np.nan) for m in INPUTS})
    settings,tuning,splits,checks = [],[],[],[]
    patient,fold = data["patients"],data["folds"]
    old_settings = pd.read_csv(ROOT/"32_fold_settings.csv")
    for outer in range(1,6):
        loss = {m:{o:[] for o in OPTIONS} for m in INPUTS}
        for inner in range(1,6):
            if inner==outer:
                continue
            train,test = (fold!=outer)&(fold!=inner),fold==inner
            require(not(set(patient[train])&set(patient[test])), "Patient leakage in nested folds.")
            splits.append(dict(cohort=cohort,outer_fold=outer,inner_fold=inner,
                               training_patients=len(set(patient[train])),validation_patients=len(set(patient[test])),patient_overlap=0))
            for method,input_method in INPUTS.items():
                x,z,_ = base.design_pair(data,input_method,train,test)
                products = forecast_options(data,train,test,x,z,OPTIONS,jobs,cohort_seed+outer*1000+inner*100)
                for option,prediction in products.items():
                    _,scores = base.patient_errors(prediction,data["actual"][test],patient[test])
                    loss[method][option].extend(scores.tolist())
                print(f"{cohort}: outer{outer} inner{inner} {method} complete (59 locations).",flush=True)
        train,test = fold!=outer,fold==outer
        for method,input_method in INPUTS.items():
            means = {o:float(np.mean(s)) for o,s in loss[method].items()}
            chosen = min(OPTIONS,key=lambda o:(round(means[o],12),OPTIONS.index(o)))
            x,z,categories = base.design_pair(data,input_method,train,test)
            # The constant prediction also checks agreement with the saved ridge limit.
            wanted = list(dict.fromkeys([chosen,"mean_residual"]))
            products = forecast_options(data,train,test,x,z,wanted,jobs,cohort_seed+outer*1000)
            forecasts[method][test] = products[chosen]
            constant = products["mean_residual"]
            for old,new in RIDGE.items():
                selected = old_settings[(old_settings.cohort==cohort)&(old_settings.outer_fold==outer)&
                                        (old_settings.method==new)]
                if len(selected)==1 and str(selected.iloc[0].ridge_lambda)=="intercept_only":
                    error = float(np.max(np.abs(constant-forecasts[old][test])))
                    require(error<1e-9,"Weighted intercept no longer agrees with Step32.")
                    checks.append(dict(cohort=cohort,outer_fold=outer,method=method,reference=old,max_absolute_difference_db=error))
            settings.append(dict(cohort=cohort,outer_fold=outer,method=method,selected_option=chosen,
                                 inner_mae_db=means[chosen],training_patients=len(set(patient[train])),test_patients=len(set(patient[test])),
                                 feature_count=x.shape[1],camera_categories=" | ".join(categories)))
            tuning.extend(dict(cohort=cohort,outer_fold=outer,method=method,option=o,
                               inner_mae_db=means[o],selected=int(o==chosen)) for o in OPTIONS)
        print(f"{cohort}: outer fold {outer}/5 complete.",flush=True)
    require(all(np.isfinite(a).all() for a in forecasts.values()), "Incomplete out-of-fold predictions.")
    return forecasts,ids,draws,settings,tuning,splits,checks


def export_cohort(base,data,cohort,forecasts,ids,draws):
    vectors,rows,long_frames = {},[],[]
    for method,prediction in forecasts.items():
        p,scores = base.patient_errors(prediction,data["actual"],data["patients"])
        require(np.array_equal(p,ids), "Patient score alignment failed.")
        vectors[method] = scores
        for patient,score in zip(ids,scores):
            selected = data["patients"]==patient
            rows.append(dict(cohort=cohort,patient_id=int(patient),fold=int(data["folds"][selected][0]),method=method,
                             eyes=int(selected.sum()),measurable_targets=int((data["actual"][selected]>=0).sum()),mae_db=float(score)))
        long_frames.append(pd.DataFrame(dict(cohort=cohort,patient_id=np.repeat(data["patients"],59),
            eye=np.repeat([e for _,e in data["keys"]],59),outer_fold=np.repeat(data["folds"],59),method=method,
            location=np.tile(VF,len(data["patients"])),visit3_db=data["last"].ravel(),visit4_db=data["actual"].ravel(),
            visit4_measurable=(data["actual"].ravel()>=0).astype(int),raw_forecast_db=prediction.ravel(),
            forecast_for_mae_db=np.maximum(0,prediction).ravel())))
    patient_table = pd.DataFrame(rows)
    predictions = pd.concat(long_frames,ignore_index=True)
    predictions.to_csv(ROOT/f"33_{cohort}_oof_predictions.csv",index=False)
    observed = predictions[predictions.visit4_measurable==1].copy()
    observed["error"] = np.abs(observed.forecast_for_mae_db-observed.visit4_db)
    again = observed.groupby(["patient_id","method"]).error.mean()
    saved = patient_table.set_index(["patient_id","method"]).mae_db.reindex(again.index)
    require(float(np.max(np.abs(again-saved)))<1e-10,"Prediction export does not reproduce patient errors.")
    previous = pd.read_csv(ROOT/"32_patient_scores.csv").set_index(["cohort","patient_id","method"])
    for new,old in {"persistence":"persistence",**RIDGE}.items():
        expected = np.array([float(previous.loc[(cohort,int(p),old),"mae_db"]) for p in ids])
        require(np.max(np.abs(expected-vectors[new]))<1e-10,"Saved Step32 reference patient scores changed.")
    np.savez_compressed(ROOT/f"33_{cohort}_oof_arrays.npz",patient_id=data["patients"],eye=np.array([e for _,e in data["keys"]]),
                        fold=data["folds"],locations=np.array(VF),visit3=data["last"],visit4=data["actual"],
                        bootstrap_patient_ids=ids,bootstrap_draw_indices=draws,**{f"forecast_{m}":a for m,a in forecasts.items()})
    summaries,contrasts = [],[]
    for method,values in vectors.items():
        low,high = np.quantile(values[draws].mean(axis=1),[.025,.975])
        summaries.append(dict(cohort=cohort,method=method,patients=len(ids),eyes=len(data["patients"]),
                              patient_weighted_mae_db=float(values.mean()),ci95_low_db=float(low),ci95_high_db=float(high)))
    pairs = [("hgb_full_photo","hgb_perimetry"),("hgb_onh_crop","hgb_perimetry"),
             ("hgb_full_photo","persistence"),("hgb_onh_crop","persistence"),("hgb_perimetry","persistence"),
             ("hgb_full_photo","ridge_full_photo"),("hgb_onh_crop","ridge_onh_crop"),("hgb_perimetry","ridge_perimetry")]
    for model,comparator in pairs:
        delta = vectors[model]-vectors[comparator]
        low,high = np.quantile(delta[draws].mean(axis=1),[.025,.975])
        contrasts.append(dict(cohort=cohort,model=model,comparator=comparator,paired_difference_db=float(delta.mean()),
                              ci95_low_db=float(low),ci95_high_db=float(high),patients_lower=int((delta < -1e-10).sum()),
                              patients_tied=int((np.abs(delta)<=1e-10).sum()),patients_higher=int((delta>1e-10).sum()),patients=len(ids)))
    return pd.DataFrame(summaries),pd.DataFrame(contrasts),patient_table


def make_figure(summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    order=("persistence","ridge_perimetry","ridge_full_photo","ridge_onh_crop","hgb_perimetry","hgb_full_photo","hgb_onh_crop")
    labels=("Persistence","Ridge: perimetry","Ridge: full photo","Ridge: crop","Boosting: perimetry","Boosting: full photo","Boosting: crop")
    fig,axes=plt.subplots(1,2,figsize=(10,5),sharex=True,sharey=True)
    for ax,cohort in zip(axes,("full_cohort","concurrent")):
        for y,method in enumerate(order):
            row=summary[(summary.cohort==cohort)&(summary.method==method)].iloc[0]
            colour="#005f73" if method.startswith("hgb") else "#666666"
            ax.plot([row.ci95_low_db,row.ci95_high_db],[y,y],color=colour,lw=1.8)
            ax.plot(row.patient_weighted_mae_db,y,"o",color=colour,ms=5)
        ax.set_title("163 eyes / 91 patients" if cohort=="full_cohort" else "Concurrent: 56 eyes / 34 patients")
        ax.set_xlabel("Patient-weighted MAE (dB)")
        ax.spines[["top","right"]].set_visible(False)
    axes[0].set_yticks(range(len(order)),labels);axes[0].invert_yaxis()
    fig.suptitle("Additional internal nonlinear forecast benchmark")
    fig.tight_layout()
    fig.savefig(ROOT/"33_nonlinear_forecast_comparison.png",dpi=220)
    fig.savefig(ROOT/"33_nonlinear_forecast_comparison.pdf")
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs",type=int,default=min(4,os.cpu_count() or 1))
    args=parser.parse_args()
    require(args.jobs>=1,"--jobs must be positive.")
    log("STEP 33: nested patient-grouped nonlinear residual benchmarks")
    try:
        import sklearn
        from sklearn.ensemble import HistGradientBoostingRegressor
    except ImportError as error:
        raise ImportError("Install scikit-learn with: python -m pip install scikit-learn") from error
    require(tuple(int(v) for v in sklearn.__version__.split('.')[:2]) >= (1,1), "scikit-learn>=1.1 is required.")
    module=load_step32();base=module.load_base()
    full,hashes=module.load_inputs(base)
    concurrent=module.subset(full,full["image_visit"]==3)
    freeze_plan(module,hashes,args.jobs)
    log(f"scikit-learn={sklearn.__version__}; parallel locations={args.jobs}; native threads per fit=1.")
    log("Fixed image protocol: ImageNet normalization + centre crop; all1024 features; CLS pooling.")
    log("All three boosted forecasts share the same candidates and patient-grouped tuning.")
    log("Candidates: persistence, mean residual, median residual, squared/absolute boosting at20 or60 trees.")
    log("Below-range visit4 targets are excluded from each location's fit; no target values are imputed.")
    outputs=[];settings=[];tuning=[];splits=[];checks=[]
    with threadpool_limits(limits=1):
        for i,(cohort,data) in enumerate((("full_cohort",full),("concurrent",concurrent))):
            forecasts,ids,draws,a,b,c,d=fit_cohort(base,data,cohort,args.jobs,SEED+i*100000)
            outputs.append(export_cohort(base,data,cohort,forecasts,ids,draws))
            settings.extend(a);tuning.extend(b);splits.extend(c);checks.extend(d)
    tables={"summary":pd.concat([r[0] for r in outputs],ignore_index=True),
            "paired_contrasts":pd.concat([r[1] for r in outputs],ignore_index=True),
            "patient_scores":pd.concat([r[2] for r in outputs],ignore_index=True),
            "fold_settings":pd.DataFrame(settings),"inner_tuning":pd.DataFrame(tuning),
            "split_audit":pd.DataFrame(splits),"intercept_checks":pd.DataFrame(checks)}
    for name,table in tables.items():
        table.to_csv(ROOT/f"33_{name}.csv",index=False)
    with pd.ExcelWriter(ROOT/"33_nonlinear_results.xlsx",engine="openpyxl") as writer:
        for name,table in tables.items():
            table.to_excel(writer,sheet_name=name[:31],index=False)
    make_figure(tables["summary"])
    for cohort in ("full_cohort","concurrent"):
        log("\n"+cohort+": patient-weighted MAE [95% conditional patient-bootstrap interval], dB")
        for row in tables["summary"][tables["summary"].cohort==cohort].itertuples(index=False):
            log(f"{row.method}: {row.patient_weighted_mae_db:.4f} [{row.ci95_low_db:.4f}, {row.ci95_high_db:.4f}]")
        log("Paired differences: model minus comparator; negative favours model.")
        for row in tables["paired_contrasts"][tables["paired_contrasts"].cohort==cohort].itertuples(index=False):
            log(f"{row.model} minus {row.comparator}: {row.paired_difference_db:+.4f} "
                f"[{row.ci95_low_db:+.4f}, {row.ci95_high_db:+.4f}] | lower/tied/higher={row.patients_lower}/{row.patients_tied}/{row.patients_higher}")
        for method in INPUTS:
            rows=tables["fold_settings"][(tables["fold_settings"].cohort==cohort)&(tables["fold_settings"].method==method)]
            log(f"{cohort} | {method} selected: "+", ".join(rows.selected_option))
    log("PASS: long prediction exports reproduced patient MAEs and the Step32 reference scores.")
    log("PASS: weighted-mean intercepts matched saved Step32 intercept-only forecasts where applicable.")
    log("Intervals reuse the20,000 Step32 paired patient draws and remain conditional on fitted models/folds.")
    log("This additional internal benchmark does not supply independent clinical/external validation or pipeline-refit uncertainty.")
    log("Saved predictions, CSV/Excel tables, NPZ arrays and PDF/PNG figure with prefix33_.")
    status.update(status="complete",completed_utc=datetime.now(timezone.utc).isoformat(),
                  runtime={"python":platform.python_version(),"numpy":np.__version__,"pandas":pd.__version__,"sklearn":sklearn.__version__})
    produced = [ROOT/f"33_{name}.csv" for name in tables]
    produced += [ROOT/f"33_{cohort}_oof_{kind}.{ext}" for cohort in ("full_cohort","concurrent")
                 for kind,ext in (("predictions","csv"),("arrays","npz"))]
    produced += [ROOT/"33_nonlinear_results.xlsx",ROOT/"33_nonlinear_forecast_comparison.png",
                 ROOT/"33_nonlinear_forecast_comparison.pdf"]
    status["output_hashes"]=[dict(file=p.name,bytes=p.stat().st_size,sha256=sha256(p)) for p in produced]


if __name__=="__main__":
    try:
        main()
    except Exception as error:
        status["status"]="failed";status["error"]=f"{type(error).__name__}: {error}"
        log("ERROR: "+status["error"])
        raise
    finally:
        (ROOT/"33_nonlinear_report.txt").write_text("\n".join(lines)+"\n",encoding="utf-8")
        write_json("33_nonlinear_report.json",status)
