"""Nested longer-horizon GRAPE forecasts, using the fixed visit3 landmark.

python 46_compare_longer_horizon_forecasts.py --jobs 4 --max-minutes 30
All final files use prefix46_. Identical reruns resume committed fits.
"""
from __future__ import annotations
import os
for _name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[_name]="1"
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime,timezone
import hashlib
import importlib
import json
import multiprocessing
from pathlib import Path
import platform
import tempfile
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parent
SHA44="065427956c2a9d7af263d980a894a52577db95c457d12a1a5172b6bb0206c7de"
SHA45="e6a19f3f04750a9ddde34296218acc419ea87d325c391f3cddd6d83b23709e46"
CASE_RULES={"primary24m":"nearest24m","minimum24m":"first_after24m"}
EXPECTED={"primary24m":(58,34),"minimum24m":(39,22)}
FLOORS=(.5,1.,2.)
BOOTSTRAPS=20000
SEED=20261209
LINES=[]


def log(message):
    LINES.append(str(message));print(message,flush=True)


def require(condition,message):
    if not condition:raise ValueError(message)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(name,value):
    (ROOT/name).write_text(json.dumps(value,indent=2,allow_nan=False)+"\n",encoding="utf-8")


def load_sources():
    for name,expected in (("44_run_censored_ridge.py",SHA44),("45_audit_longer_horizons.py",SHA45)):
        path=ROOT/name
        require(path.is_file() and digest(path)==expected,f"Missing or changed frozen source: {name}")
    engine=importlib.import_module("44_run_censored_ridge")
    audit=importlib.import_module("45_audit_longer_horizons")
    engine.MODEL=engine.load_model()
    engine.log=log
    return engine,audit


def construct_cases(engine,full,target_table):
    """Replace targets and forecast horizons; retain history, images and folds."""
    require(full["numeric"].shape[1]==360,"Unexpected floor-plus-flag predictor layout.")
    require(np.allclose(full["numeric"][:,-4],full["gap"],rtol=0,atol=1e-10),"Original horizon column differs.")
    lookup={key:i for i,key in enumerate(full["keys"])}
    cases={};manifests=[];checks=[]
    for case_index,(name,rule) in enumerate(CASE_RULES.items()):
        rows=target_table[target_table.rule==rule].sort_values(["patient_id","eye"]).reset_index(drop=True)
        keys=list(zip(rows.patient_id.astype(int),rows.eye))
        require(len(keys)==len(set(keys)) and set(keys)<=set(lookup),"Invalid longer-horizon target keys.")
        order=np.array([lookup[key] for key in keys],int)
        fields=("patients","folds","last","actual","numeric","devices","gap","image_visit","lag","raw_last")
        data={field:full[field][order].copy() for field in fields}
        data["keys"]=keys
        data["images"]={k:None if matrix is None else matrix[order].copy() for k,matrix in full["images"].items()}
        original_numeric=data["numeric"].copy()
        original_gap=data["gap"].copy()
        data["actual"]=rows[engine.VF].to_numpy(float)
        data["gap"]=rows.horizon_years.to_numpy(float)
        data["numeric"][:,-4]=data["gap"]
        data["target_visit"]=rows.target_visit.to_numpy(int)
        data["target_time_years"]=rows.target_time_years.to_numpy(float)
        data["landmark_time_years"]=rows.visit3_time_years.to_numpy(float)
        data["bootstrap_ids"]=np.unique(data["patients"])
        data["bootstrap_draws"]=np.random.default_rng(SEED+case_index).integers(0,len(data["bootstrap_ids"]),
            size=(BOOTSTRAPS,len(data["bootstrap_ids"])))
        require(set(data["folds"])==set(range(1,6)),"A selected target cohort lacks an original fold.")
        require(np.array_equal(rows.fold.to_numpy(int),data["folds"]),"Longer-horizon patient fold differs.")
        require(np.allclose(data["target_time_years"]-data["landmark_time_years"],data["gap"],rtol=0,atol=1e-10),"Target horizon does not follow visit3.")
        require((data["target_visit"]>=4).all() and (data["gap"]>0).all(),"A target overlaps the history window.")
        keep=np.ones(data["numeric"].shape[1],bool);keep[-4]=False
        require(np.array_equal(data["numeric"][:,keep],original_numeric[:,keep]),"A predictor other than horizon changed.")
        require(np.allclose(data["numeric"][:,-5],data["landmark_time_years"],rtol=0,atol=1e-10),"The visit3 landmark changed.")
        require(np.array_equal(data["last"],np.maximum(data["raw_last"],0.)),"The visit3 anchor changed.")
        for patient in data["bootstrap_ids"]:
            require(len(set(data["folds"][data["patients"]==patient]))==1,"A patient crossed folds.")
            require((data["actual"][data["patients"]==patient]>=0).any(),"A patient has no measurable target for the secondary MAE.")
            require((data["raw_last"][data["patients"]==patient]>=0).any(),"A patient has no at-risk location for incident-state scoring.")
        for j,row in enumerate(rows.itertuples(index=False)):
            require(row.new_below_cells==int(((data["raw_last"][j]>=0)&(data["actual"][j]<0)).sum()),"Incident-state count differs from Step45.")
            checks.append(dict(cohort=name,patient_id=int(row.patient_id),eye=row.eye,fold=int(row.fold),target_visit=int(row.target_visit),
                old_visit4_horizon_years=float(original_gap[j]),new_horizon_years=float(data["gap"][j]),
                predictor_horizon_years=float(data["numeric"][j,-4]),history_and_images_unchanged=True,
                future_outcome_fields_used_as_predictors=False))
        manifests.append(rows.assign(cohort=name))
        cases[name]=data
    return cases,pd.concat(manifests,ignore_index=True),pd.DataFrame(checks)


def verify_and_load(engine,audit):
    report44=json.loads((ROOT/"44_censored_ridge_report.json").read_text(encoding="utf-8-sig"))
    require(report44["status"]=="complete" and report44["complete_case_count"]==6,"Step44 did not finish all six cases.")
    plan44=json.loads((ROOT/"44_analysis_plan.json").read_text(encoding="utf-8-sig"))
    require(plan44["configuration"]["script_sha256"]==SHA44,"Step44 plan does not match its source.")
    report45=json.loads((ROOT/"45_longer_horizon_report.json").read_text(encoding="utf-8-sig"))
    plan45=json.loads((ROOT/"45_analysis_plan.json").read_text(encoding="utf-8-sig"))
    require(report45["status"]=="complete" and report45["original_visit4_replay_passed"],"Step45 did not pass.")
    require(plan45["script_sha256"]==SHA45 and plan45["rules"]==list(audit.RULES),"Step45 target rules changed.")
    _,base,old_cases,_,hashes=engine.load_verified_inputs(engine.MODEL)
    original,visits,keys,folds,images,_=audit.verify_inputs()
    expected,_=audit.make_targets(visits,keys,folds,images)
    saved=pd.read_csv(ROOT/"45_target_fields.csv")
    index=["rule","patient_id","eye"]
    require(not saved.duplicated(index).any(),"Duplicate saved target row.")
    a=expected.set_index(index).sort_index();b=saved.set_index(index).sort_index()
    require(a.index.equals(b.index),"Saved target-rule eye membership differs from the timing-only construction.")
    for field in ("target_visit","target_time_years","visit3_time_years","horizon_years","fold","image_visit",*engine.VF):
        require(np.allclose(a[field].to_numpy(float),b[field].to_numpy(float),rtol=0,atol=1e-10),f"Changed target field: {field}")
    cases,manifest,retarget=construct_cases(engine,old_cases["full_cohort"],saved)
    previous=pd.read_csv(ROOT/"45_persistence_patient_scores.csv").set_index(["cohort","rule","patient_id"])
    for name,data in cases.items():
        require((len(data["keys"]),len(data["bootstrap_ids"]))==EXPECTED[name],"Longer-horizon cohort counts differ from Step45.")
        scores=engine.score_forecast(data,None,"persistence")[0]["mae_measurable_db"]
        reference=np.array([float(previous.loc[("full_cohort",CASE_RULES[name],int(p)),"persistence_mae_db"]) for p in data["bootstrap_ids"]])
        require(np.max(np.abs(scores-reference))<1e-10,"Longer-horizon persistence scores did not reproduce Step45.")
    exclusions=[]
    for name,rule in CASE_RULES.items():
        rows=saved[(saved.rule==rule)&(saved.concurrent_image==1)]
        exclusions.append(dict(rule=rule,eyes=len(rows),patients=rows.patient_id.nunique(),original_nonempty_folds=rows.fold.nunique(),
            fitted=False,reason="The concurrent-image subgroup lacks one original fold; five-fold protocol not forced or rebalanced"))
    for name in ("44_censored_ridge_report.json","44_analysis_plan.json","45_analysis_plan.json","45_longer_horizon_report.json",
                 "45_target_fields.csv","45_persistence_patient_scores.csv"):
        hashes.append(dict(file=name,sha256=digest(ROOT/name)))
    return base,cases,manifest,retarget,pd.DataFrame(exclusions),hashes


def planning_configuration(engine,cases,hashes):
    import scipy
    return dict(script_sha256=digest(Path(__file__)),step44_sha256=SHA44,step45_sha256=SHA45,input_hashes=hashes,
        analysis="Additional internal longer-horizon comparison after prior cohort experiments; not preregistered or independent validation",
        target_rules=CASE_RULES,cohorts={name:dict(eyes=len(data["keys"]),patients=len(data["bootstrap_ids"]),
            median_horizon_years=float(np.median(data["gap"])),minimum_horizon_years=float(data["gap"].min()),
            maximum_horizon_years=float(data["gap"].max())) for name,data in cases.items()},
        history="Visits1--3 only; original patient groups and selected pre-landmark images unchanged",
        predictors="Same Step44 floor-plus-flag fields, shared metadata and all1024 corrected CLS features; only forecast-horizon predictor retargeted",
        family="Unchanged calibrated censored-Gaussian ridge; all target states retained",
        branches=engine.BRANCHES,scale_floors_db=list(FLOORS),primary_scale_floor_db=.5,
        penalties=[engine.MODEL.penalty_name(p) for p in engine.PENALTIES],
        nested_tuning="Five original outer patient folds; four inner folds; patient-weighted censored NLL; stronger-penalty tie break",
        primary_metric="Pointwise marginal censored NLL pooled within patients",
        secondary_metrics=["below-range Brier","measurable-target MAE","incident below-range Brier among locations measurable at visit3"],
        incident_definition="Below-range target at a location measured at visit3; not clinician-confirmed or irreversible progression",
        uncertainty=dict(patient_draws=BOOTSTRAPS,seed=SEED,scope="Conditional on fitted models and folds; unadjusted descriptive percentiles; no pipeline refitting"),
        sigma_sensitivity="All three floors reported; none chosen using outer outcomes",
        comparison_scope="Within each target cohort only; rule-to-rule differences also reflect case mix and scheduling",
        concurrent_subgroups="Availability reported; not fitted after finding an empty original patient fold",
        limitations=["Same patients as earlier experiments; some original visit4 targets reused","Gaussian and zero-threshold assumptions",
                     "No MD/PSD or clinical-effect threshold invented","No independent clinical/external forecasting validation"],
        versions=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__))


def export_with_namespace(engine,cases,forecasts,details,manifest,retarget,exclusions):
    """Use the checked exporter in a temporary folder; never overwrite Step44."""
    protected={name:digest(ROOT/name) for name in ("44_summary.csv","44_paired_contrasts.csv","44_censored_ridge_results.xlsx") if (ROOT/name).is_file()}
    original_root,original_score,original_metrics=engine.ROOT,engine.score_forecast,engine.METRICS
    def extended_score(data,prediction,method):
        metrics,point,probability=original_score(data,prediction,method)
        at_risk=data["raw_last"]>=0
        _,values=engine.patient_mean((probability-(data["actual"]<0))**2,data["patients"],at_risk)
        metrics["brier_new_below"]=values
        return metrics,point,probability
    try:
        with tempfile.TemporaryDirectory(prefix="46_export_",dir=ROOT) as temporary:
            engine.ROOT=Path(temporary);engine.score_forecast=extended_score
            engine.METRICS=(*original_metrics,"brier_new_below")
            tables=engine.export_results(cases,forecasts,details)
            for path in Path(temporary).iterdir():
                if path.suffix==".xlsx":continue
                destination=ROOT/("46_"+path.name[3:])
                if path.name.endswith("_oof_predictions.csv"):
                    points=pd.read_csv(path).rename(columns={"visit4_code":"target_code","visit4_below_range":"target_below_range"})
                    meta=manifest[["cohort","patient_id","eye","target_visit","horizon_years","target_time_years"]]
                    points=points.merge(meta,on=["cohort","patient_id","eye"],how="left",validate="many_to_one")
                    require(points.target_visit.notna().all(),"An exported target lacks its true visit/time metadata.")
                    points.to_csv(destination,index=False)
                elif path.name.endswith("_oof_arrays.npz"):
                    cohort=path.name.split("_floor_")[0][3:]
                    data=cases[cohort]
                    with np.load(path,allow_pickle=False) as a:
                        values={k:a[k].copy() for k in a.files}
                    values["target_code"]=values.pop("visit4_code")
                    values.update(target_visit=data["target_visit"],horizon_years=data["gap"],target_time_years=data["target_time_years"])
                    np.savez_compressed(destination,**values)
                else:
                    destination.write_bytes(path.read_bytes())
    finally:
        engine.ROOT,engine.score_forecast,engine.METRICS=original_root,original_score,original_metrics
    require(all(digest(ROOT/name)==old for name,old in protected.items()),"An earlier Step44 result changed during export.")
    tables.update(target_manifest=manifest,retarget_audit=retarget,unfitted_concurrent=exclusions)
    denominators=[]
    for cohort,data in cases.items():
        at_risk=data["raw_last"]>=0
        incident=at_risk&(data["actual"]<0)
        denominators.append(dict(cohort=cohort,eyes=len(data["keys"]),patients=len(data["bootstrap_ids"]),
            visit3_measurable_cells=int(at_risk.sum()),new_below_cells=int(incident.sum()),
            eyes_with_new_below=int(incident.any(axis=1).sum()),
            patients_with_new_below=int(len(np.unique(data["patients"][incident.any(axis=1)]))),
            definition="Target below reporting range at a visit3-measurable location; no clinical progression confirmation"))
    tables["incident_state_denominators"]=pd.DataFrame(denominators)
    for name,table in tables.items():table.to_csv(ROOT/f"46_{name}.csv",index=False)
    with pd.ExcelWriter(ROOT/"46_longer_horizon_results.xlsx",engine="openpyxl") as writer:
        for name,table in tables.items():
            table.to_excel(writer,sheet_name=name[:31],index=False)
            sheet=writer.sheets[name[:31]];sheet.freeze_panes="A2";sheet.auto_filter.ref=sheet.dimensions
    return tables


def make_figures(engine,cases,tables):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    methods=engine.METHODS
    labels={"persistence":"Persistence","censored_intercept":"Censored intercept","censored_perimetry":"Perimetry",
            "censored_full_photo":"Full photograph","censored_onh_crop":"ONH crop"}
    metrics=("joint_nll","brier_below","mae_measurable_db","brier_new_below")
    titles=("Censored NLL (nats)","All-location Brier","Measurable MAE (dB)","Incident-state Brier")
    for prefix,selected_metrics,selected_titles in (("forecast_scores",metrics[:3],titles[:3]),("incident_below",metrics[3:],titles[3:])):
        fig,axes=plt.subplots(len(cases),len(selected_metrics),figsize=(11 if len(selected_metrics)>1 else 6,7),squeeze=False,layout="constrained")
        for row,(cohort,data) in enumerate(cases.items()):
            for col,(metric,title) in enumerate(zip(selected_metrics,selected_titles)):
                ax=axes[row,col];summary=tables["summary"]
                selected=summary[(summary.cohort==cohort)&(summary.sigma_floor_db==.5)&(summary.metric==metric)]
                for j,method in enumerate(methods):
                    value=selected[selected.method==method]
                    if value.empty:continue
                    value=value.iloc[0]
                    ax.plot([value.conditional_low,value.conditional_high],[j,j],lw=1.8,color="#337b86")
                    ax.plot(value.estimate,j,"o",color="#143e56",ms=5)
                ax.set_yticks(range(len(methods)),[labels[m] for m in methods],fontsize=8)
                ax.invert_yaxis();ax.set_xlabel(title)
                ax.set_title(("18--30mo window" if cohort=="primary24m" else "First visit >=2yr")+f": {len(data['bootstrap_ids'])} patients",fontsize=10)
                ax.spines[["top","right"]].set_visible(False)
        fig.suptitle("Longer-horizon internal evaluation; conditional patient intervals")
        for ext in ("pdf","png"):fig.savefig(ROOT/f"46_{prefix}.{ext}",dpi=220)
        plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs",type=int,default=4);parser.add_argument("--max-minutes",type=float,default=30.)
    args=parser.parse_args();require(args.jobs>=1 and args.max_minutes>0,"Use positive jobs and time budget.")
    started=time.perf_counter();deadline=started+60*args.max_minutes;connection=None
    report=dict(status="started",started_utc=datetime.now(timezone.utc).isoformat(),planned_cases=6,complete_cases=0,intervals_produced=False)
    log("STEP 46: longer-horizon nested censored-Gaussian forecasts")
    engine=None
    try:
        engine,audit=load_sources()
        with threadpool_limits(limits=1):engine.MODEL.verification_checks()
        base,cases,manifest,retarget,exclusions,hashes=verify_and_load(engine,audit)
        configuration=planning_configuration(engine,cases,hashes)
        path=ROOT/"46_analysis_plan.json"
        if path.is_file():
            require(json.loads(path.read_text(encoding="utf-8-sig"))["configuration"]==configuration,"Existing Step46 plan differs; preserve files and share this error.")
        else:write_json(path.name,dict(created_before_fitting_utc=datetime.now(timezone.utc).isoformat(),configuration=configuration))
        connection=engine.open_checkpoint(ROOT/"46_longer_horizon_checkpoint.sqlite",configuration)
        for name,data in cases.items():
            log(f"{name}: {len(data['keys'])} eyes/{len(data['bootstrap_ids'])} patients; horizon {data['gap'].min():.3f}--{data['gap'].max():.3f} yr, median {np.median(data['gap']):.3f}.")
        log("PASS: frozen histories, original folds, corrected image features and Step45 persistence scores verified.")
        log("Only the forecast-horizon predictor and target were retargeted. Future visit numbers and confirmation labels are not predictors.")
        log("All target states retained; three scale floors; all14 penalties. Secondary incident-state Brier uses visit3-measurable locations.")
        log("Concurrent two-year subgroups are not fitted after finding an empty original fold.")
        forecasts,details={},{}
        with ProcessPoolExecutor(max_workers=args.jobs,mp_context=multiprocessing.get_context("spawn"),
                initializer=engine.initialize_worker,initargs=(str(ROOT/"43_calibrate_censored_ridge.py"),engine.SHA43)) as pool:
            for name,data in cases.items():
                for floor in FLOORS:
                    products,notes=engine.fit_case(connection,pool,None,base,data,name,floor,deadline,args.jobs)
                    forecasts[(name,floor)],details[(name,floor)]=products,notes
                    report["complete_cases"]+=1
                    log(f"Completed {report['complete_cases']}/6: {name}, scale floor{floor:g}.")
        tables=export_with_namespace(engine,cases,forecasts,details,manifest,retarget,exclusions)
        make_figures(engine,cases,tables)
        for cohort,data in cases.items():
            log("\n"+cohort+" | primary0.5-dB scale floor; lower scores are better")
            selected=tables["summary"]
            selected=selected[(selected.cohort==cohort)&(selected.sigma_floor_db==.5)]
            for method in engine.METHODS:
                rows=selected[selected.method==method].set_index("metric")
                nll="not defined for point persistence" if "joint_nll" not in rows.index else f"{rows.loc['joint_nll','estimate']:.4f}"
                log(f"{method}: NLL={nll}; Brier={rows.loc['brier_below','estimate']:.5f}; MAE={rows.loc['mae_measurable_db','estimate']:.4f} dB; incident Brier={rows.loc['brier_new_below','estimate']:.5f}")
            comparisons=tables["paired_contrasts"]
            comparisons=comparisons[(comparisons.cohort==cohort)&(comparisons.sigma_floor_db==.5)&
                (comparisons.model.isin(["censored_full_photo","censored_onh_crop"]))&
                (comparisons.comparator.isin(["censored_perimetry","persistence"]))]
            for row in comparisons.itertuples(index=False):
                log(f"{row.model} minus {row.comparator} | {row.metric}: {row.difference:+.5f} [{row.conditional_low:+.5f}, {row.conditional_high:+.5f}]")
        scales=tables["selected_location_fits"].groupby(["cohort","sigma_floor_db"])[["lower_scale_bound","upper_scale_bound"]].sum()
        log("\nSelected scale-bound counts:");log(scales.to_string())
        log("\nSelected outer-fold penalties (folds 1--5):")
        for (cohort,floor,method),rows in tables["fold_settings"].groupby(["cohort","sigma_floor_db","method"],sort=False):
            penalties=rows.sort_values("outer_fold").penalty.astype(str).tolist()
            log(f"{cohort} | floor {floor:g} | {method}: "+", ".join(penalties))
        log("An intercept-only selection contains no learned image coefficient; its score must not be attributed to image information.")
        log("These are timing-selected subsets of the same patients; the two horizon definitions do not isolate a causal horizon effect.")
        log("Incident below-range observations are measurements, not clinician-confirmed or irreversible progression.")
        log("Intervals use20000 paired patient resamples conditional on fitted models/folds; no pipeline refit was performed.")
        log("All floors were retained; no setting was selected using outer-fold outcomes. Clinical/external validation remains absent.")
        log("Saved46_* OOF predictions with true target visits/horizons, CSV/Excel tables, diagnostics, figures, plan and report. Earlier files were preserved.")
        outputs=[p for p in ROOT.glob("46_*") if p.is_file() and p.suffix in (".csv",".npz",".xlsx",".pdf",".png")]
        report.update(status="complete",intervals_produced=True,retarget_checks_passed=True,step45_persistence_replay_passed=True,
            earlier_step44_outputs_preserved=True,
            selected_lower_scale_bound_hits=int(tables["selected_location_fits"].lower_scale_bound.sum()),
            selected_upper_scale_bound_hits=int(tables["selected_location_fits"].upper_scale_bound.sum()),
            output_hashes=[dict(file=p.name,bytes=p.stat().st_size,sha256=digest(p)) for p in sorted(outputs)])
    except KeyboardInterrupt:
        report.update(status="interrupted");log("Interrupted. Completed location paths are checkpointed; run the same command again.")
    except Exception as error:
        if engine is not None and isinstance(error,engine.Paused):
            report.update(status="paused",message=str(error));log(str(error));log("No final intervals produced for an incomplete run.")
        else:
            report.update(status="failed",error=f"{type(error).__name__}: {error}");log("ERROR: "+report["error"]);raise
    finally:
        if connection is not None:
            report["committed_location_paths"]=int(connection.execute("SELECT count(*) FROM fits").fetchone()[0]);connection.close()
        report["elapsed_minutes"]=(time.perf_counter()-started)/60.
        write_json("46_longer_horizon_report.json",report)
        (ROOT/"46_longer_horizon_report.txt").write_text("\n".join(LINES)+"\n",encoding="utf-8")


if __name__=="__main__":
    multiprocessing.freeze_support();main()
