"""Complete nested GRAPE censored-Gaussian ridge forecasts and scale sensitivity.

Run beside the successful Step43 and unchanged Step29/31/32 files:
python 44_run_censored_ridge.py --jobs 4 --max-minutes 30
An identical rerun resumes committed fits. Earlier files are preserved.
"""
from __future__ import annotations
import os
for _name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[_name] = "1"
import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from datetime import datetime, timezone
import csv
import hashlib
import importlib.util
import io
import json
import multiprocessing
from pathlib import Path
import platform
import sqlite3
import time

import numpy as np
import pandas as pd
from scipy.special import log_ndtr
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
SHA43 = "1ab54862bd845df2cc3d99ed1da6c1684b8694956ab701ebbd6d21d817b34025"
VF = [f"vf_{j:02d}" for j in range(61) if j not in (21,32)]
BRANCHES = {"censored_perimetry":"perimetry_metadata",
            "censored_full_photo":"full_imagenet_center_crop",
            "censored_onh_crop":"roi_imagenet_center_crop"}
METHODS = ("persistence","censored_intercept",*BRANCHES)
FLOORS = (.5,1.,2.)
PENALTIES = np.r_[np.inf,np.power(10.,np.arange(8,-5,-1,dtype=float))]
METRICS = ("joint_nll","brier_below","mae_measurable_db")
PAIRS = (("censored_full_photo","censored_perimetry"),("censored_onh_crop","censored_perimetry"),
         ("censored_full_photo","persistence"),("censored_onh_crop","persistence"),
         ("censored_perimetry","persistence"),("censored_intercept","persistence"),
         ("censored_full_photo","censored_intercept"),("censored_onh_crop","censored_intercept"),
         ("censored_perimetry","censored_intercept"))
MODEL = None
LINES = []


class Paused(Exception):
    pass


def log(value):
    LINES.append(str(value));print(value,flush=True)


def require(condition,message):
    if not condition:
        raise ValueError(message)


def digest(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(4*1024*1024),b""):
            h.update(b)
    return h.hexdigest()


def write_json(name,value):
    (ROOT/name).write_text(json.dumps(value,indent=2,allow_nan=False)+"\n",encoding="utf-8")


def load_model(path=None,expected=SHA43):
    path=ROOT/"43_calibrate_censored_ridge.py" if path is None else Path(path)
    require(path.is_file() and digest(path)==expected,"Step43 source is missing or differs from the calibrated script.")
    spec=importlib.util.spec_from_file_location("grape_censored43",path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def initialize_worker(path,expected):
    global MODEL
    MODEL=load_model(path,expected)


def fit_path(task):
    """Only this split's training outcomes are passed to a worker."""
    x,z,anchor_train,anchor_test,actual,patients,floor,penalties=task
    MODEL.SIGMA_BOUNDS=(float(floor),50.)
    records,products=[],[]
    warm=None
    with threadpool_limits(limits=1):
        for penalty in penalties:
            mean,sigma,p,warm,record=MODEL.fit_censored(x,z,anchor_train,anchor_test,actual,patients,penalty,warm)
            record["retried"]=False
            if not record["accepted"]:
                # The model and grid are unchanged. Retry numerically, using
                # training data only. Never discard a failed candidate silently.
                mean,sigma,p,warm,second=MODEL.fit_censored(x,z,anchor_train,anchor_test,actual,patients,
                                                         penalty,warm=None,maxiter=12000)
                second.update(retried=True,first_attempt_message=record["message"],
                              first_attempt_projected_gradient=record["projected_gradient"])
                record=second
            record.update(lower_scale_bound=bool(abs(sigma-floor)<1e-6),
                          upper_scale_bound=bool(abs(sigma-50.)<1e-6))
            records.append(record)
            products.append(np.column_stack([mean,np.full(len(mean),sigma),p]))
    return np.stack(products),records


def pack(array):
    buffer=io.BytesIO();np.savez_compressed(buffer,prediction=array)
    return buffer.getvalue()


def unpack(blob):
    with np.load(io.BytesIO(blob),allow_pickle=False) as a:
        return a["prediction"].copy()


def open_checkpoint(path,configuration):
    connection=sqlite3.connect(path)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    connection.execute("CREATE TABLE IF NOT EXISTS fits (key TEXT PRIMARY KEY, prediction BLOB NOT NULL, diagnostics TEXT NOT NULL)")
    encoded=json.dumps(configuration,sort_keys=True,separators=(",",":"),allow_nan=False)
    old=connection.execute("SELECT value FROM metadata WHERE key='configuration'").fetchone()
    if old is not None and old[0]!=encoded:
        connection.close()
        raise ValueError("The existing Step44 checkpoint belongs to a different script, inputs, grid or environment. Preserve it and share this error.")
    if old is None:
        connection.execute("INSERT INTO metadata VALUES ('configuration',?)",(encoded,));connection.commit()
    return connection


def key_for(cohort,floor,outer,inner,branch,j):
    return f"{cohort}|{floor:g}|{outer}|{inner}|{branch}|{j}"


def collect_stage(connection,pool,data,x,z,train,test,cohort,floor,outer,inner,branch,deadline,jobs):
    pending=[];results={}
    for j in range(len(VF)):
        key=key_for(cohort,floor,outer,inner,branch,j)
        old=connection.execute("SELECT prediction,diagnostics FROM fits WHERE key=?",(key,)).fetchone()
        if old:
            results[j]=(unpack(old[0]),json.loads(old[1]))
        else:
            pending.append((j,key))
    iterator=iter(pending);inflight={};exhausted=False
    while inflight or not exhausted:
        while len(inflight)<max(1,jobs) and not exhausted:
            if time.perf_counter()>=deadline:
                exhausted=True;break
            item=next(iterator,None)
            if item is None:
                exhausted=True;break
            j,key=item
            task=(x,z,data["last"][train,j],data["last"][test,j],data["actual"][train,j],
                  data["patients"][train],floor,PENALTIES)
            inflight[pool.submit(fit_path,task)]=(j,key)
        if not inflight:
            break
        done,_=wait(inflight,return_when=FIRST_COMPLETED)
        for future in done:
            j,key=inflight.pop(future)
            predictions,records=future.result()
            require(predictions.shape==(len(PENALTIES),int(test.sum()),3),"A fitted path has the wrong prediction shape.")
            require(np.isfinite(predictions).all(),"A fitted path contains nonfinite predictions.")
            connection.execute("INSERT OR REPLACE INTO fits VALUES (?,?,?)",(key,pack(predictions),json.dumps(records,allow_nan=False)))
            connection.commit()
            results[j]=(predictions,records)
    if len(results)!=len(VF):
        raise Paused("Time budget reached; completed location paths are saved. Run the same command to resume.")
    for j,(_,records) in results.items():
        require(all(r["accepted"] for r in records),
                f"Unaccepted optimizer fit: {cohort}, floor={floor:g}, outer={outer}, inner={inner}, {branch}, {VF[j]}. Diagnostics are checkpointed; share this error before continuing.")
    predictions=np.stack([results[j][0] for j in range(len(VF))],axis=2)
    # shape: penalty, test eye, location, [Gaussian location, sigma, probability]
    summary=[]
    for k,penalty in enumerate(PENALTIES):
        records=[results[j][1][k] for j in range(len(VF))]
        summary.append(dict(cohort=cohort,sigma_floor_db=floor,outer_fold=outer,inner_fold=inner,method=branch,
            penalty=MODEL.penalty_name(penalty),fits=len(records),accepted=sum(r["accepted"] for r in records),
            lower_scale_bound_hits=sum(r["lower_scale_bound"] for r in records),
            upper_scale_bound_hits=sum(r["upper_scale_bound"] for r in records),
            retries=sum(r["retried"] for r in records),max_projected_gradient=max(r["projected_gradient"] for r in records),
            max_iterations=max(r["iterations"] for r in records),warning_count=sum(r["warning_count"] for r in records)))
    return predictions,summary,results


def nll_array(actual,mean,sigma):
    observed=actual>=0
    # Safe values below the reporting floor are never scored as numeric -1.
    safe=np.where(observed,actual,0.)
    return np.where(observed,.5*((safe-mean)/sigma)**2+np.log(sigma)+.5*np.log(2*np.pi),
                    -log_ndtr(-mean/sigma))


def patient_mean(values,patients,mask=None):
    ids=np.unique(patients)
    result=[]
    for p in ids:
        selected=values[patients==p]
        if mask is not None:
            selected=selected[mask[patients==p]]
        require(selected.size>0,"A patient has no eligible target for a reported metric.")
        result.append(float(selected.mean()))
    return ids,np.array(result)


def score_forecast(data,prediction,method):
    truth=data["actual"]<0
    if method=="persistence":
        point=np.maximum(data["raw_last"],0.)
        probability=(data["raw_last"]<0).astype(float)
        nll=None
    else:
        mean,sigma,probability=(prediction[:,:,k] for k in range(3))
        require((sigma>0).all() and ((probability>=0)&(probability<=1)).all(),"Invalid forecast distribution.")
        point=np.maximum(mean,0.)
        nll=nll_array(data["actual"],mean,sigma)
    metrics={"brier_below":patient_mean((probability-truth)**2,data["patients"])[1],
             "mae_measurable_db":patient_mean(np.abs(point-data["actual"]),data["patients"],~truth)[1]}
    if nll is not None:
        metrics["joint_nll"]=patient_mean(nll,data["patients"])[1]
    return metrics,point,probability


def fit_case(connection,pool,source,base,data,cohort,floor,deadline,jobs,reference_probe=None):
    forecast={m:np.full((*data["actual"].shape,3),np.nan) for m in METHODS if m!="persistence"}
    settings,tuning,splits,diagnostics,selected_scales,probe_checks=[],[],[],[],[],[]
    p,fold=data["patients"],data["folds"]
    for outer in range(1,6):
        losses={m:[[] for _ in PENALTIES] for m in BRANCHES}
        for inner in (k for k in range(1,6) if k!=outer):
            train,test=(fold!=outer)&(fold!=inner),fold==inner
            require(not(set(p[train])&set(p[test])) and not(set(p[train])&set(p[fold==outer])),"Biological patient overlap in nested fitting.")
            splits.append(dict(cohort=cohort,sigma_floor_db=floor,outer_fold=outer,inner_fold=inner,
                training_patients=len(set(p[train])),validation_patients=len(set(p[test])),outer_test_patients=len(set(p[fold==outer])),patient_overlap=0))
            for method,input_method in BRANCHES.items():
                with threadpool_limits(limits=1):
                    x,z,_=base.design_pair(data,input_method,train,test)
                    x,z,_=MODEL.exact_rotation(x,z)
                products,summary,_=collect_stage(connection,pool,data,x,z,train,test,cohort,floor,outer,inner,method,deadline,jobs)
                diagnostics.extend(summary)
                if reference_probe is not None and cohort=="full_cohort" and floor==.5 and outer==1 and inner==2:
                    for location in MODEL.PROBES:
                        j=VF.index(location)
                        expected=reference_probe[f"{input_method}_{location}"]
                        error=float(np.max(np.abs(products[:,:,j,:]-expected)))
                        require(error<=1e-8,"Step44 no longer replays the successful Step43 calibration.")
                        probe_checks.append(dict(method=method,location=location,max_prediction_difference=error))
                for k in range(len(PENALTIES)):
                    values=nll_array(data["actual"][test],products[k,:,:,0],products[k,:,:,1])
                    losses[method][k].extend(patient_mean(values,p[test])[1].tolist())
            log(f"{cohort}, floor {floor:g}: outer {outer}/5 inner {inner} complete (3 branches, all locations).")
        train,test=fold!=outer,fold==outer
        require(not(set(p[train])&set(p[test])),"Biological patient overlap in outer fitting.")
        for method,input_method in BRANCHES.items():
            means=np.array([np.mean(v) for v in losses[method]])
            require(np.isfinite(means).all(),"Nonfinite inner-validation likelihood.")
            chosen=min(range(len(PENALTIES)),key=lambda k:(round(float(means[k]),12),k))
            with threadpool_limits(limits=1):
                x,z,categories=base.design_pair(data,input_method,train,test)
                feature_count=x.shape[1]
                x,z,_=MODEL.exact_rotation(x,z)
            products,summary,location_results=collect_stage(connection,pool,data,x,z,train,test,cohort,floor,outer,0,method,deadline,jobs)
            diagnostics.extend(summary)
            forecast[method][test]=products[chosen]
            if method=="censored_perimetry":
                forecast["censored_intercept"][test]=products[0]
            else:
                require(np.max(np.abs(products[0]-forecast["censored_intercept"][test]))<=1e-8,
                        "The feature-free intercept comparator differs between branches.")
            selected=[location_results[j][1][chosen] for j in range(len(VF))]
            settings.append(dict(cohort=cohort,sigma_floor_db=floor,outer_fold=outer,method=method,
                penalty=MODEL.penalty_name(PENALTIES[chosen]),inner_patient_nll=float(means[chosen]),
                intercept_only=bool(np.isinf(PENALTIES[chosen])),feature_count=feature_count,
                lower_scale_bound_hits=sum(r["lower_scale_bound"] for r in selected),
                upper_scale_bound_hits=sum(r["upper_scale_bound"] for r in selected),camera_categories=" | ".join(categories)))
            for j,row in enumerate(selected):
                selected_scales.append(dict(cohort=cohort,sigma_floor_db=floor,outer_fold=outer,method=method,location=VF[j],**row))
            for k,penalty in enumerate(PENALTIES):
                tuning.append(dict(cohort=cohort,sigma_floor_db=floor,outer_fold=outer,method=method,
                    penalty=MODEL.penalty_name(penalty),inner_patient_nll=float(means[k]),selected=int(k==chosen)))
        log(f"{cohort}, floor {floor:g}: outer fold {outer}/5 complete.")
    require(all(np.isfinite(v).all() for v in forecast.values()),"An out-of-fold forecast is incomplete.")
    return forecast,dict(fold_settings=settings,inner_tuning=tuning,split_audit=splits,
                         fit_diagnostic_summary=diagnostics,selected_location_fits=selected_scales,probe_replay=probe_checks)


def load_verified_inputs(model):
    plan43=json.loads((ROOT/"43_analysis_plan.json").read_text(encoding="utf-8-sig"))
    report43=json.loads((ROOT/"43_censored_calibration_report.json").read_text(encoding="utf-8-sig"))
    require(plan43["script_sha256"]==SHA43,"Step43 plan does not match the delivered implementation.")
    require(report43["status"]=="complete" and report43["unaccepted_probe_models"]==0 and
            report43["serial_parallel_passed"],"Step43 did not pass its calibration checks.")
    import scipy
    for package,version in (("numpy",np.__version__),("pandas",pd.__version__),("scipy",scipy.__version__)):
        require(report43["runtime"][package]==version,f"Use the same {package} version as Step43.")
    source,base,full,hashes=model.load_inputs()
    report32=json.loads((ROOT/"32_protocol_forecast_report.json").read_text(encoding="utf-8-sig"))
    expected={r["file"]:r["sha256"] for r in report32["output_hashes"]}
    cases={}
    for cohort,case in (("full_cohort",full),("concurrent",source.subset(full,full["image_visit"]==3))):
        path=ROOT/f"32_{cohort}_oof_arrays.npz"
        require(path.is_file() and digest(path)==expected.get(path.name),f"Changed Step32 arrays: {cohort}.")
        with np.load(path,allow_pickle=False) as a:
            require(list(zip(a["patient_id"].tolist(),a["eye"].tolist()))==case["keys"],"Reference eye ordering differs.")
            require(np.array_equal(a["visit4"],case["actual"]) and np.array_equal(a["fold"],case["folds"]),"Reference targets/folds differ.")
            case["raw_last"]=a["visit3"].copy()
            require(np.array_equal(np.maximum(case["raw_last"],0.),case["last"]),"The floor anchor differs.")
            case["bootstrap_ids"]=a["bootstrap_patient_ids"].copy()
            case["bootstrap_draws"]=a["bootstrap_draw_indices"].copy()
        require(np.array_equal(case["bootstrap_ids"],np.unique(case["patients"])) and
                case["bootstrap_draws"].shape==(20000,len(case["bootstrap_ids"])),"Patient bootstrap indices differ.")
        cases[cohort]=case
        hashes.append(dict(file=path.name,sha256=digest(path)))
    probe_path=ROOT/"43_probe_predictions.npz"
    with np.load(probe_path,allow_pickle=False) as a:
        probe={k:a[k].copy() for k in a.files}
    selected=full["folds"]==2
    require(np.array_equal(probe["patient_id"],full["patients"][selected]) and
            np.array_equal(probe["eye"],np.array([full["keys"][i][1] for i in np.flatnonzero(selected)])),
            "Step43 probe validation-eye keys differ.")
    require(probe["penalties"].tolist()==[model.penalty_name(p) for p in PENALTIES],"Step43 penalty order differs.")
    for name in ("43_analysis_plan.json","43_censored_calibration_report.json","43_probe_predictions.npz"):
        hashes.append(dict(file=name,sha256=digest(ROOT/name)))
    scores_path=ROOT/"32_patient_scores.csv"
    require(digest(scores_path)==expected.get(scores_path.name),"The original patient-score table changed.")
    previous=pd.read_csv(scores_path).set_index(["cohort","patient_id","method"])
    for cohort,case in cases.items():
        current=score_forecast(case,None,"persistence")[0]["mae_measurable_db"]
        saved=np.array([float(previous.loc[(cohort,int(p),"persistence"),"mae_db"]) for p in case["bootstrap_ids"]])
        require(np.max(np.abs(current-saved))<1e-10,"The persistence comparator does not reproduce its original patient scores.")
    hashes.append(dict(file=scores_path.name,sha256=digest(scores_path)))
    return source,base,cases,probe,hashes


def configuration(hashes):
    import scipy
    return dict(script_sha256=digest(Path(__file__)),step43_sha256=SHA43,input_hashes=hashes,
        branches=BRANCHES,sigma_floors_db=list(FLOORS),penalties=["intercept_only" if np.isinf(p) else f"{p:g}" for p in PENALTIES],
        cohorts=["full_cohort","concurrent"],locations=VF,
        family="left-censored Gaussian ridge; L2 on beta/sigma; zero-dB censoring threshold",
        preprocessing="floor plus flag history; max(visit3,0) anchor; shared timing/camera predictors; all1024 corrected CLS image features",
        nested_tuning="five original patient outer folds; four inner validation folds; equal-patient joint censored NLL",
        tie_break="inner NLL rounded to12 decimals then strongest penalty, including the intercept-only limit",
        primary_sigma_floor_db=.5,sensitivity="report 1 and2 dB floors separately; no selection using outer outcomes",
        scale_upper_bound_db=50.,scale_boundary_reporting="all candidates and all selected locations, including selected-bound counts",
        persistence="point carry-forward plus deterministic previous below-range status for Brier; no Gaussian likelihood assigned",
        censored_intercept="training-fitted Gaussian intercept/scale correction to floor anchor; no feature coefficients",
        metrics=list(METRICS),primary_metric="patient-weighted joint censored NLL on every location",
        likelihood_scope="pointwise marginal densities and below-range masses pooled across locations; no joint spatial covariance model",
        target_definition="measurement below-range event and measurable sensitivity, not confirmed glaucoma progression",
        uncertainty="20,000 reused Step32 patient draws; descriptive conditional percentiles, no pipeline refitting or coverage validation",
        limitations=["additional internal analysis after earlier experiments","Gaussian latent-response and zero-threshold assumptions",
                     "measurement rounding not separately modelled","small selected concurrent subgroup",
                     "conditional on recorded forecast horizon","no independent clinical/external forecasting validation"],
        versions=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__))


def export_results(cases,results,case_tables):
    summaries,contrasts,patients,detection,calibration=[],[],[],[],[]
    tables={name:[] for name in ("fold_settings","inner_tuning","split_audit","fit_diagnostic_summary","selected_location_fits","probe_replay")}
    for (cohort,floor),forecast in results.items():
        data=cases[cohort];ids=data["bootstrap_ids"];draws=data["bootstrap_draws"]
        prefix=f"44_{cohort}_floor_{floor:g}"
        vectors={};long=[]
        arrays=dict(patient_id=data["patients"],eye=np.array([e for _,e in data["keys"]]),fold=data["folds"],
                    locations=np.array(VF),visit3_code=data["raw_last"],visit4_code=data["actual"],
                    bootstrap_patient_ids=ids,bootstrap_draw_indices=draws)
        for method in METHODS:
            prediction=None if method=="persistence" else forecast[method]
            metrics,point,probability=score_forecast(data,prediction,method)
            vectors[method]=metrics
            for metric,values in metrics.items():
                low,high=np.quantile(values[draws].mean(axis=1),[.025,.975])
                summaries.append(dict(cohort=cohort,sigma_floor_db=floor,method=method,metric=metric,
                    patients=len(ids),eyes=len(data["patients"]),estimate=float(values.mean()),
                    conditional_low=float(low),conditional_high=float(high)))
                patients.extend(dict(cohort=cohort,sigma_floor_db=floor,patient_id=int(p),method=method,
                                     metric=metric,value=float(value)) for p,value in zip(ids,values))
            require(np.array_equal(ids,patient_mean(point,data["patients"])[0]),"Patient ordering changed.")
            observed=data["actual"]>=0
            # Recompute from exported point values, independently of the metric vector.
            reconstruction=np.array([np.abs(point[data["patients"]==p]-data["actual"][data["patients"]==p])[observed[data["patients"]==p]].mean() for p in ids])
            require(np.max(np.abs(reconstruction-metrics["mae_measurable_db"]))<1e-10,"OOF point export does not reproduce patient MAE.")
            actual_below=~observed;flag=probability>.5
            tp=int((flag&actual_below).sum());fp=int((flag&observed).sum())
            fn=int((~flag&actual_below).sum());tn=int((~flag&observed).sum())
            detection.append(dict(cohort=cohort,sigma_floor_db=floor,method=method,threshold=.5,
                tp=tp,fp=fp,fn=fn,tn=tn,sensitivity=tp/(tp+fn),specificity=tn/(tn+fp),
                precision=tp/(tp+fp) if tp+fp else None))
            weight=np.zeros_like(probability)
            for p in ids:
                selected=data["patients"]==p
                weight[selected]=1./(len(ids)*int(selected.sum())*len(VF))
            bin_id=np.minimum((probability*10).astype(int),9)
            for b in range(10):
                selected=bin_id==b
                if not selected.any():
                    continue
                w=weight[selected];denom=float(w.sum())
                calibration.append(dict(cohort=cohort,sigma_floor_db=floor,method=method,bin=b,
                    cells=int(selected.sum()),weight=denom,mean_probability=float(w@probability[selected]/denom),
                    observed_fraction=float(w@actual_below[selected]/denom)))
            arrays[f"point_{method}"]=point
            arrays[f"probability_{method}"]=probability
            if prediction is not None:
                arrays[f"distribution_{method}"]=prediction
            long.append(pd.DataFrame(dict(cohort=cohort,sigma_floor_db=floor,patient_id=np.repeat(data["patients"],len(VF)),
                eye=np.repeat([e for _,e in data["keys"]],len(VF)),outer_fold=np.repeat(data["folds"],len(VF)),
                method=method,location=np.tile(VF,len(data["patients"])),visit3_code=data["raw_last"].ravel(),
                visit4_code=data["actual"].ravel(),visit4_below_range=actual_below.astype(int).ravel(),
                point_forecast_db=point.ravel(),probability_below=probability.ravel(),
                gaussian_location_db=np.full(point.size,np.nan) if prediction is None else prediction[:,:,0].ravel(),
                gaussian_sigma_db=np.full(point.size,np.nan) if prediction is None else prediction[:,:,1].ravel())))
        for model,comparator in PAIRS:
            for metric in METRICS:
                if metric not in vectors[model] or metric not in vectors[comparator]:
                    continue
                delta=vectors[model][metric]-vectors[comparator][metric]
                low,high=np.quantile(delta[draws].mean(axis=1),[.025,.975])
                contrasts.append(dict(cohort=cohort,sigma_floor_db=floor,model=model,comparator=comparator,metric=metric,
                    difference=float(delta.mean()),conditional_low=float(low),conditional_high=float(high),
                    patients_lower=int((delta < -1e-10).sum()),patients_tied=int((np.abs(delta)<=1e-10).sum()),
                    patients_higher=int((delta > 1e-10).sum()),patients=len(ids)))
        np.savez_compressed(ROOT/f"{prefix}_oof_arrays.npz",**arrays)
        pd.concat(long,ignore_index=True).to_csv(ROOT/f"{prefix}_oof_predictions.csv",index=False)
        for name,rows in case_tables[(cohort,floor)].items():
            tables[name].extend(rows)
    tables={name:pd.DataFrame(rows) for name,rows in tables.items()}
    tables.update(summary=pd.DataFrame(summaries),paired_contrasts=pd.DataFrame(contrasts),
                  patient_scores=pd.DataFrame(patients),below_range_detection=pd.DataFrame(detection),
                  calibration_bins=pd.DataFrame(calibration))
    for name,table in tables.items():
        table.to_csv(ROOT/f"44_{name}.csv",index=False)
    with pd.ExcelWriter(ROOT/"44_censored_ridge_results.xlsx",engine="openpyxl") as writer:
        for name,table in tables.items():
            table.to_excel(writer,sheet_name=name[:31],index=False)
            sheet=writer.sheets[name[:31]];sheet.freeze_panes="A2";sheet.auto_filter.ref=sheet.dimensions
    return tables


def make_figures(tables):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels={"persistence":"Persistence","censored_intercept":"Censored intercept",
            "censored_perimetry":"Censored perimetry","censored_full_photo":"Full photograph","censored_onh_crop":"ONH crop"}
    titles={"joint_nll":"Censored NLL (nats)","brier_below":"Below-range Brier score","mae_measurable_db":"Measurable-target MAE (dB)"}
    fig,axes=plt.subplots(2,3,figsize=(12,7.5),layout="constrained")
    for row,cohort in enumerate(("full_cohort","concurrent")):
        for col,metric in enumerate(METRICS):
            ax=axes[row,col]
            table=tables["summary"]
            selected=table[(table.cohort==cohort)&(table.sigma_floor_db==.5)&(table.metric==metric)]
            for j,method in enumerate(METHODS):
                item=selected[selected.method==method]
                if item.empty:
                    continue
                item=item.iloc[0]
                ax.plot([item.conditional_low,item.conditional_high],[j,j],color="#337b86",lw=2)
                ax.plot(item.estimate,j,"o",color="#123d55",ms=5)
            ax.set_yticks(range(len(METHODS)),[labels[m] for m in METHODS],fontsize=8)
            ax.invert_yaxis();ax.set_xlabel(titles[metric]);ax.set_title("Full: 91 patients" if row==0 else "Concurrent: 34 patients")
            ax.spines[["top","right"]].set_visible(False)
    fig.suptitle("Censored-Gaussian ridge: 0.5-dB scale floor; conditional patient resampling")
    for ext in ("pdf","png"):
        fig.savefig(ROOT/f"44_censored_forecast_comparison.{ext}",dpi=220)
    plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(11,7),layout="constrained")
    for row,cohort in enumerate(("full_cohort","concurrent")):
        for col,metric in enumerate(METRICS):
            ax=axes[row,col]
            for method,color,marker in (("censored_full_photo","#005f73","o"),("censored_onh_crop","#b45b21","s")):
                table=tables["paired_contrasts"]
                selected=table[(table.cohort==cohort)&(table.model==method)&
                    (table.comparator=="censored_perimetry")&(table.metric==metric)].sort_values("sigma_floor_db")
                ax.plot(selected.sigma_floor_db,selected.difference,marker=marker,color=color,label=labels[method])
                ax.vlines(selected.sigma_floor_db,selected.conditional_low,selected.conditional_high,color=color,alpha=.7)
            ax.axhline(0,color="black",ls="--",lw=.7)
            ax.set_xticks(FLOORS);ax.set_xlabel("Scale floor (dB)")
            ax.set_ylabel("Image minus perimetry")
            ax.set_title(("Full" if row==0 else "Concurrent")+": "+titles[metric],fontsize=9)
            ax.spines[["top","right"]].set_visible(False)
    axes[0,0].legend(fontsize=8)
    fig.suptitle("Variance-floor sensitivity; negative differences favour image model")
    for ext in ("pdf","png"):
        fig.savefig(ROOT/f"44_variance_floor_sensitivity.{ext}",dpi=220)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs",type=int,default=4)
    parser.add_argument("--max-minutes",type=float,default=30.)
    args=parser.parse_args()
    require(args.jobs>=1 and args.max_minutes>0,"Use positive worker count and time budget.")
    global MODEL
    started=time.perf_counter();deadline=started+60*args.max_minutes
    report=dict(status="started",started_utc=datetime.now(timezone.utc).isoformat(),complete_case_count=0,
                planned_cases=6,intervals_produced=False)
    connection=None
    log("STEP 44: complete nested censored-Gaussian ridge forecasting")
    try:
        MODEL=load_model()
        with threadpool_limits(limits=1):
            numeric=MODEL.verification_checks()
        log("PASS: calibrated likelihood implementation and numerical checks.")
        source,base,cases,probe,hashes=load_verified_inputs(MODEL)
        config=configuration(hashes)
        plan_path=ROOT/"44_analysis_plan.json"
        if plan_path.is_file():
            existing=json.loads(plan_path.read_text(encoding="utf-8-sig"))
            require(existing["configuration"]==config,"Step44 plan differs; preserve previous files and share this error.")
        else:
            write_json(plan_path.name,dict(created_before_fitting_utc=datetime.now(timezone.utc).isoformat(),configuration=config))
        connection=open_checkpoint(ROOT/"44_censored_ridge_checkpoint.sqlite",config)
        prior=connection.execute("SELECT count(*) FROM fits").fetchone()[0]
        log(f"Verified full cohort 163 eyes/91 patients; concurrent 56 eyes/34 patients. Cached location paths: {prior}.")
        log("All target states enter the likelihood: full cohort 9138 measurable and 479 below-range cells.")
        log("Fixed scale floors: 0.5 (primary), 1 and2 dB (sensitivity); all14 penalties, all59 locations.")
        log("Inner tuning uses patient-weighted joint censored NLL. Both eyes remain in one patient fold.")
        results,case_tables={},{}
        context=multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=args.jobs,mp_context=context,
                initializer=initialize_worker,initargs=(str(ROOT/"43_calibrate_censored_ridge.py"),SHA43)) as pool:
            for cohort,data in cases.items():
                for floor in FLOORS:
                    forecasts,tables=fit_case(connection,pool,source,base,data,cohort,floor,deadline,args.jobs,probe)
                    results[(cohort,floor)]=forecasts;case_tables[(cohort,floor)]=tables
                    report["complete_case_count"]+=1
                    log(f"Completed case {report['complete_case_count']}/6: {cohort}, floor {floor:g} dB.")
        tables=export_results(cases,results,case_tables)
        make_figures(tables)
        require(len(tables["probe_replay"])==9 and tables["probe_replay"].max_prediction_difference.max()<=1e-8,
                "The nine calibrated Step43 paths were not recovered.")
        log("PASS: all9 Step43 calibration paths recovered; OOF exports reproduced patient scores.")
        for cohort in ("full_cohort","concurrent"):
            log("\n"+cohort+" | primary floor0.5 dB | lower scores are better")
            selected=tables["summary"]
            selected=selected[(selected.cohort==cohort)&(selected.sigma_floor_db==.5)]
            for method in METHODS:
                row=selected[selected.method==method].set_index("metric")
                nll="not defined for point persistence" if "joint_nll" not in row.index else f"{row.loc['joint_nll','estimate']:.4f}"
                log(f"{method}: joint NLL={nll}; Brier={row.loc['brier_below','estimate']:.5f}; measurable MAE={row.loc['mae_measurable_db','estimate']:.4f} dB")
            contrasts=tables["paired_contrasts"]
            selected=contrasts[(contrasts.cohort==cohort)&(contrasts.sigma_floor_db==.5)&
                (contrasts.model.isin(["censored_full_photo","censored_onh_crop"]))&
                (contrasts.comparator.isin(["censored_perimetry","persistence"]))]
            for item in selected.itertuples(index=False):
                log(f"{item.model} minus {item.comparator} | {item.metric}: {item.difference:+.5f} [{item.conditional_low:+.5f}, {item.conditional_high:+.5f}]")
        bounds=tables["selected_location_fits"].groupby(["cohort","sigma_floor_db"])[["lower_scale_bound","upper_scale_bound"]].sum()
        log("\nSelected-model scale-bound counts (three branches, all outer locations):")
        log(bounds.to_string())
        log("All three scale floors were reported separately; none was chosen using outer-fold outcomes.")
        log("Intervals reuse20,000 paired patient draws and condition on fitted models and folds; no pipeline refit was performed.")
        log("Gaussian densities and below-range masses supply pointwise scores; spatial covariance was not modelled and targets were not imputed.")
        log("Persistence supplies point/status predictions, so it has MAE/Brier comparisons but no assigned Gaussian NLL.")
        log("This additional internal analysis does not establish clinical benefit, causal imaging effects or external validity.")
        log("Saved 44_* OOF CSV/NPZ predictions, summary/contrast tables, calibration/fit diagnostics, Excel and PDF/PNG figures.")
        produced=[p for p in ROOT.glob("44_*") if p.is_file() and p.suffix in (".csv",".npz",".xlsx",".pdf",".png")]
        report.update(status="complete",intervals_produced=True,numerical_checks=numeric,
                      successful_probe_replays=9,selected_lower_scale_bound_hits=int(tables["selected_location_fits"].lower_scale_bound.sum()),
                      selected_upper_scale_bound_hits=int(tables["selected_location_fits"].upper_scale_bound.sum()),
                      output_hashes=[dict(file=p.name,bytes=p.stat().st_size,sha256=digest(p)) for p in sorted(produced)])
    except Paused as notice:
        report.update(status="paused",message=str(notice))
        log(str(notice));log("No final comparison tables or uncertainty intervals were produced for an incomplete run.")
    except KeyboardInterrupt:
        report.update(status="interrupted")
        log("Interrupted. Completed location fits are checkpointed; the same command resumes them.")
    except Exception as error:
        report.update(status="failed",error=f"{type(error).__name__}: {error}")
        log("ERROR: "+report["error"])
        raise
    finally:
        if connection is not None:
            report["committed_location_paths"]=int(connection.execute("SELECT count(*) FROM fits").fetchone()[0]);connection.close()
        report["elapsed_minutes"]=(time.perf_counter()-started)/60.
        write_json("44_censored_ridge_report.json",report)
        (ROOT/"44_censored_ridge_report.txt").write_text("\n".join(LINES)+"\n",encoding="utf-8")


if __name__=="__main__":
    multiprocessing.freeze_support()
    main()
