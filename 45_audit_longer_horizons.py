"""Audit longer-horizon GRAPE targets without fitting or selecting models.

Run in E:\\Sadia Project: python 45_audit_longer_horizons.py
Inputs and patient folds are verified; all new outputs use prefix45_.
"""
from __future__ import annotations
from datetime import datetime,timezone
from functools import lru_cache
import hashlib
import importlib.util
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import nct,t

ROOT=Path(__file__).resolve().parent
SHA39="df991d248a9a811d633569735c1ab0e3c836eef1dae75bc3ce0276ec8266db76"
VF=[f"vf_{i:02d}" for i in range(61) if i not in (21,32)]
RULES=(
    dict(name="visit4",kind="visit",visit=4,label="Visit4 reference"),
    dict(name="visit5",kind="visit",visit=5,label="Visit5"),
    dict(name="visit6",kind="visit",visit=6,label="Visit6"),
    dict(name="last_available",kind="last",label="Last available visit after history"),
    dict(name="nearest12m",kind="window",center=1.,low=.75,high=1.25,label="12mo:9--15 month window"),
    dict(name="nearest24m",kind="window",center=2.,low=1.5,high=2.5,label="24mo:18--30 month window"),
    dict(name="nearest36m",kind="window",center=3.,low=2.5,high=3.5,label="36mo:30--42 month window"),
    dict(name="first_after12m",kind="minimum",low=1.,label="First examination at least1 year later"),
    dict(name="first_after24m",kind="minimum",low=2.,label="First examination at least2 years later"),
    dict(name="first_after36m",kind="minimum",low=3.,label="First examination at least3 years later"),
)
INPUTS=("GRAPE_official_v1.xlsx","04_grape_history_v1_v3.csv","04_grape_target_v4.csv",
        "05_patient_folds.csv","11_grape_matched_images.csv","12_grape_image_qc.csv")
LINES=[]


def require(condition,message):
    if not condition:raise ValueError(message)


def log(message):
    LINES.append(str(message));print(message,flush=True)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(name,value):
    (ROOT/name).write_text(json.dumps(value,indent=2,allow_nan=False)+"\n",encoding="utf-8")


def choose_target(timing,rule):
    """Receives visit numbers and elapsed times only, never target values."""
    candidates=[(int(v),float(h)) for v,h in timing if v>=4 and h>0]
    if rule["kind"]=="visit":
        selected=[x for x in candidates if x[0]==rule["visit"]]
        return selected[0] if selected else None
    if rule["kind"]=="last":
        return max(candidates,key=lambda x:x[0]) if candidates else None
    if rule["kind"]=="window":
        eligible=[x for x in candidates if rule["low"]<=x[1]<=rule["high"]]
        # An exact distance tie goes to the earlier examination.
        return min(eligible,key=lambda x:(abs(x[1]-rule["center"]),x[1],x[0])) if eligible else None
    if rule["kind"]=="minimum":
        eligible=[x for x in candidates if x[1]>=rule["low"]]
        return min(eligible,key=lambda x:(x[1],x[0])) if eligible else None
    raise ValueError("Unknown timing rule")


@lru_cache(None)
def standardized_mde(patients,power):
    """Planning reference for iid normal patient-paired differences, not CV power."""
    if patients<2:return np.nan
    df=patients-1;critical=float(t.ppf(.975,df))
    def probability(effect):
        nc=effect*np.sqrt(patients)
        # Symmetry evaluates both tails at a positive threshold. Some
        # SciPy/Boost versions return NaN for the equivalent far-left CDF.
        value=float(nct.sf(critical,df,nc)+nct.sf(critical,df,-nc))
        require(np.isfinite(value),"Noncentral-t planning probability is not finite.")
        return value
    high=1.
    while probability(high)<power:
        high*=2.
    result=float(brentq(lambda effect:probability(effect)-power,0.,high,xtol=1e-12))
    require(abs(probability(result)-power)<1e-8,"MDE root did not reproduce its planning power.")
    return result


def selection_checks():
    window=next(r for r in RULES if r["name"]=="nearest24m")
    example=[(3,0.),(4,.3),(5,1.75),(6,2.25)]
    require(choose_target(example,window)==(5,1.75),"The nearest-window tie did not choose the earlier examination.")
    require(choose_target(list(reversed(example)),window)==(5,1.75),"Selection depends on input row order.")
    require(choose_target([(1,-1.),(2,-.5),(3,0.)],window) is None,"A history examination was selected as a future target.")
    minimum=next(r for r in RULES if r["name"]=="first_after24m")
    require(choose_target(example,minimum)==(6,2.25),"The minimum-horizon rule differs from its threshold.")
    effects=[standardized_mde(n,.8) for n in (2,5,9,34,91)]
    require(np.isfinite(effects).all() and np.all(np.diff(effects)<0),"The planning reference failed its sample-size check.")


def verify_inputs():
    source_path=ROOT/"39_compare_cohort_selection.py"
    require(source_path.is_file() and digest(source_path)==SHA39,"Keep the original Step39 script beside this file.")
    spec=importlib.util.spec_from_file_location("grape_horizon_reader39",source_path)
    source=importlib.util.module_from_spec(spec);spec.loader.exec_module(source)
    require(all((ROOT/name).is_file() for name in INPUTS),"A required workbook/cohort/fold/image-manifest file is missing.")
    audit=json.loads((ROOT/"29_input_audit.json").read_text(encoding="utf-8-sig"))
    expected={row["file"]:row["sha256"] for row in audit["input_hashes"]}
    hashes=[]
    for name in INPUTS:
        require(name in expected and digest(ROOT/name)==expected[name],f"Original input changed: {name}")
        hashes.append(dict(file=name,bytes=(ROOT/name).stat().st_size,sha256=expected[name]))
    original,visits=source.workbook_tables(ROOT/"GRAPE_official_v1.xlsx")
    history=pd.read_csv(ROOT/"04_grape_history_v1_v3.csv")
    target=pd.read_csv(ROOT/"04_grape_target_v4.csv")
    folds=pd.read_csv(ROOT/"05_patient_folds.csv").set_index("patient_id")
    require(len(history)==489 and len(target)==163 and len(folds)==91,"Frozen cohort sizes differ.")
    require(not target.duplicated(["patient_id","eye"]).any(),"Duplicate frozen target eye.")
    keys=sorted(zip(target.patient_id.astype(int),target.eye))
    require(len(keys)==163 and len({p for p,e in keys})==91,"Unexpected frozen eye keys.")
    eligible={key for key,series in visits.items() if len(series)>=4}
    require(set(keys)==eligible,"The future-target set differs from the frozen163-eye cohort.")
    for row in pd.concat([history,target],ignore_index=True).itertuples(index=False):
        when,values=visits[int(row.patient_id),row.eye][int(row.visit)]
        require(abs(when-row.years_since_baseline)<1e-10 and np.array_equal(values,np.array([getattr(row,c) for c in VF])),
                "Saved visit/time/field differs from the official workbook.")
    images=pd.read_csv(ROOT/"11_grape_matched_images.csv")
    if "view" in images:
        raise ValueError("Unexpected image manifest schema.")
    require(not images.duplicated(["patient_id","eye"]).any(),"Duplicate selected-image eye.")
    image_index=images.set_index(["patient_id","eye"])
    require(set(image_index.index)==set(keys),"Image manifest differs from the163-eye cohort.")
    for key in keys:
        image=image_index.loc[key];v=int(image.image_visit)
        require(v in (1,2,3),"Selected photograph follows the history cut-off.")
        require(abs(float(image.image_lag_years)-(visits[key][3][0]-visits[key][v][0]))<1e-10,"Image lag differs.")
        require(int(image.fold)==int(folds.loc[key[0],"fold"]),"Image and patient folds differ.")
    require(int((images.image_visit==3).sum())==56,"Concurrent-photo cohort differs.")
    return original,visits,keys,folds,image_index,hashes


def make_targets(visits,keys,folds,images):
    selected=[];inventory=[]
    for patient,eye in keys:
        series=visits[patient,eye];cut=series[3][0]
        timing=[(v,when-cut) for v,(when,_) in series.items()]
        available=[(v,h) for v,h in timing if v>=4 and h>0]
        image=images.loc[(patient,eye)]
        inventory.append(dict(patient_id=patient,eye=eye,fold=int(folds.loc[patient,"fold"]),
            observed_visits=len(series),future_visits=len(available),visit3_time_years=cut,
            final_horizon_years=max(h for v,h in available),image_visit=int(image.image_visit),
            image_lag_at_visit3_years=float(image.image_lag_years)))
        for rule in RULES:
            choice=choose_target(timing,rule)
            if choice is None:continue
            visit,horizon=choice
            # Selection was completed using timing before any target field is accessed.
            target_time,target=series[visit]
            last=series[3][1]
            later=[v for v in series if v>visit]
            confirmation=min(later) if later else None
            possible=last>=0
            new=possible&(target<0)
            confirmed=None if confirmation is None else new&(series[confirmation][1]<0)
            record=dict(rule=rule["name"],patient_id=patient,eye=eye,fold=int(folds.loc[patient,"fold"]),
                target_visit=visit,visit3_time_years=cut,target_time_years=target_time,
                horizon_years=horizon,image_visit=int(image.image_visit),concurrent_image=int(image.image_visit==3),
                image_lag_at_visit3_years=float(image.image_lag_years),image_age_at_target_years=float(image.image_lag_years)+horizon,
                measurable_target_cells=int((target>=0).sum()),below_target_cells=int((target<0).sum()),
                visit3_measurable_cells=int(possible.sum()),new_below_cells=int(new.sum()),
                has_later_confirmation=bool(confirmation is not None),confirmation_visit=confirmation,
                confirmation_gap_years=None if confirmation is None else series[confirmation][0]-target_time,
                repeat_observed_new_below_cells=None if confirmed is None else int(confirmed.sum()))
            record.update({name:float(value) for name,value in zip(VF,target)})
            selected.append(record)
    return pd.DataFrame(selected),pd.DataFrame(inventory)


def summarise(targets,visits,folds):
    summaries,fold_rows,precision,patient_scores=[],[],[],[]
    for cohort in ("full_cohort","concurrent"):
        for rule in RULES:
            rows=targets[targets.rule==rule["name"]].copy()
            if cohort=="concurrent":rows=rows[rows.concurrent_image==1].copy()
            ids=sorted(rows.patient_id.unique())
            per_patient=[]
            for patient,group in rows.groupby("patient_id"):
                errors=[]
                for row in group.itertuples(index=False):
                    actual=np.array([getattr(row,c) for c in VF]);last=visits[int(patient),row.eye][3][1]
                    measured=actual>=0
                    errors.extend(np.abs(np.maximum(last[measured],0)-actual[measured]).tolist())
                if errors:
                    value=float(np.mean(errors));per_patient.append(value)
                    patient_scores.append(dict(cohort=cohort,rule=rule["name"],patient_id=int(patient),
                        fold=int(folds.loc[patient,"fold"]),measurable_cells=len(errors),persistence_mae_db=value))
            confirmed=rows[rows.has_later_confirmation.astype(bool)]
            counts=[]
            for fold in range(1,6):
                group=rows[rows.fold==fold]
                counts.append(group.patient_id.nunique())
                fold_rows.append(dict(cohort=cohort,rule=rule["name"],fold=fold,eyes=len(group),patients=group.patient_id.nunique(),
                    eyes_new_below=int((group.new_below_cells>=1).sum()),patients_with_new_below_eye=group.loc[group.new_below_cells>=1,"patient_id"].nunique(),
                    eyes_with_later_confirmation=int(group.has_later_confirmation.sum())))
            train_counts=[len(ids)-counts[a]-counts[b] for a in range(5) for b in range(5) if a!=b]
            summaries.append(dict(cohort=cohort,rule=rule["name"],label=rule["label"],eyes=len(rows),patients=len(ids),
                target_is_original_visit4_eyes=int((rows.target_visit==4).sum()),
                target_visit_counts="; ".join(f"{int(v)}:{int(n)}" for v,n in rows.target_visit.value_counts().sort_index().items()),
                patients_with_measurable_targets=len(per_patient),nonempty_original_folds=int(np.count_nonzero(counts)),
                smallest_outer_test_patients=min(counts),smallest_inner_training_patients=min(train_counts),
                horizon_min_years=rows.horizon_years.min(),horizon_median_years=rows.horizon_years.median(),horizon_max_years=rows.horizon_years.max(),
                image_age_at_target_median_years=rows.image_age_at_target_years.median(),
                measurable_target_cells=int(rows.measurable_target_cells.sum()),below_target_cells=int(rows.below_target_cells.sum()),
                new_below_cells=int(rows.new_below_cells.sum()),eyes_with_new_below=int((rows.new_below_cells>=1).sum()),
                patients_with_new_below_eye=rows.loc[rows.new_below_cells>=1,"patient_id"].nunique(),
                eyes_with_at_least3_new_below=int((rows.new_below_cells>=3).sum()),
                eyes_with_later_confirmation=len(confirmed),patients_with_later_confirmation=confirmed.patient_id.nunique(),
                eyes_with_repeat_observed_new_below=int((confirmed.repeat_observed_new_below_cells>=1).sum()),
                patients_with_repeat_observed_positive_eye=confirmed.loc[confirmed.repeat_observed_new_below_cells>=1,"patient_id"].nunique(),
                eyes_without_later_confirmation=len(rows)-len(confirmed),
                confirmation_gap_median_years=confirmed.confirmation_gap_years.median(),
                persistence_measurable_mae_db=float(np.mean(per_patient)) if per_patient else np.nan))
            n=len(per_patient)
            for power in (.8,.9):
                standard=standardized_mde(n,power)
                for sd in (.1,.25,.5,1.):
                    precision.append(dict(cohort=cohort,rule=rule["name"],patients=n,power=power,alpha=.05,
                        assumed_sd_of_patient_paired_difference_db=sd,standardized_mde=standard,
                        illustrative_mde_db=standard*sd,scope="iid-normal paired-test planning reference; not achieved CV power"))
    return {"horizon_summary":pd.DataFrame(summaries),"fold_availability":pd.DataFrame(fold_rows),
            "paired_test_planning_reference":pd.DataFrame(precision),"persistence_patient_scores":pd.DataFrame(patient_scores)}


def figures(summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    selected=["visit4","last_available","nearest12m","nearest24m","nearest36m","first_after24m"]
    labels=["Visit4","Final available","12mo window","24mo window","36mo window",">=2yr first visit"]
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout="constrained")
    for ax,cohort in zip(axes,("full_cohort","concurrent")):
        table=summary[summary.cohort==cohort].set_index("rule").loc[selected]
        y=np.arange(len(selected))
        ax.barh(y-.17,table.eyes,height=.32,color="#7eafb3",label="Eyes")
        ax.barh(y+.17,table.patients,height=.32,color="#17445b",label="Patients")
        for i,(eyes,patients) in enumerate(zip(table.eyes,table.patients)):
            ax.text(max(eyes,patients)+1,i,f"{eyes}/{patients}",va="center",fontsize=8)
        ax.set_yticks(y,labels);ax.invert_yaxis();ax.set_xlabel("Available observations; numbers are eyes/patients")
        ax.set_title("Full-cohort history" if cohort=="full_cohort" else "Visit3 photograph only")
        ax.spines[["top","right"]].set_visible(False)
        ax.set_xlim(0,max(table.eyes.max()*1.2,1))
    axes[0].legend(fontsize=8)
    fig.suptitle("Longer-horizon availability from the fixed visit3 landmark")
    for ext in ("pdf","png"):fig.savefig(ROOT/f"45_horizon_availability.{ext}",dpi=220)
    plt.close(fig)


def main():
    report=dict(status="started",started_utc=datetime.now(timezone.utc).isoformat())
    log("STEP 45: longer-horizon eligibility, target manifests and planning reference")
    try:
        selection_checks()
        original,visits,keys,folds,images,hashes=verify_inputs()
        plan=dict(created_before_target_tallies_utc=datetime.now(timezone.utc).isoformat(),script_sha256=digest(Path(__file__)),
            source39_sha256=SHA39,input_hashes=hashes,analysis="Additional internal feasibility audit, not preregistered",
            landmark="Visits1--3 history only; targets strictly after visit3 and visit number>=4",rules=list(RULES),
            selection="Uses target visit number/time only; closest-window ties choose earlier examination",
            folds="Original five patient groups; fellow eyes remain together; no splitting or rebalancing",
            outcomes="Pointwise sensitivity/below-range state; no MD or PSD invented from raw sensitivity",
            transition="Measurable at visit3, below range at target; one record is not confirmed glaucoma progression",
            repeated_transition="The same newly below-range location is below range at the next observed visit; missing next visit is unknown",
            repeated_limit="Descriptive repeat-observed event, not a validated progression definition; confirmation occurs after target and cannot be a predictor",
            precision_reference="Two-sided paired t test alpha0.05,80/90 percent power, independent normal patient differences",
            precision_limit="Assumed SD grid only; not achieved power, not clinical importance, not nested-CV uncertainty or an equivalence margin",
            target_selection_limit="Future visit availability can be informative; selected cohorts differ in case mix and observation schedules",
            target_overlap="Some longer-window targets are original visit4 observations; these are the same patients, not independent validation",
            no_new_model_fitted=True,no_inference_of_imaging_benefit=True)
        write_json("45_analysis_plan.json",plan)
        targets,inventory=make_targets(visits,keys,folds,images)
        require(not targets.duplicated(["rule","patient_id","eye"]).any(),"Duplicate rule/eye target.")
        require((targets.horizon_years>0).all() and (targets.target_visit>=4).all(),"A target overlaps the history.")
        reference=targets[targets.rule=="visit4"]
        require(len(reference)==163 and int(reference.measurable_target_cells.sum())==9138 and int(reference.below_target_cells.sum())==479,
                "Visit4 reference counts were not reproduced.")
        tables=summarise(targets,visits,folds)
        old=pd.read_csv(ROOT/"05_persistence_patient_scores.csv").set_index("patient_id")
        replay=tables["persistence_patient_scores"]
        replay=replay[(replay.cohort=="full_cohort")&(replay.rule=="visit4")]
        require(max(abs(row.persistence_mae_db-float(old.loc[row.patient_id,"mae_db"])) for row in replay.itertuples(index=False))<1e-10,
                "Visit4 persistence patient scores were not reproduced.")
        metadata=[c for c in targets if c not in VF]
        tables.update(target_manifest=targets[metadata],target_fields=targets,eye_followup_inventory=inventory)
        for name,table in tables.items():table.to_csv(ROOT/f"45_{name}.csv",index=False)
        with pd.ExcelWriter(ROOT/"45_longer_horizon_audit.xlsx",engine="openpyxl") as writer:
            for name,table in tables.items():
                table.to_excel(writer,sheet_name=name[:31],index=False)
                sheet=writer.sheets[name[:31]];sheet.freeze_panes="A2";sheet.auto_filter.ref=sheet.dimensions
        figures(tables["horizon_summary"])
        log("Verified original263 eyes/144 patients; frozen163 eyes/91 patients and all history/fold/image keys.")
        log("PASS: original visit4 fields, target-state counts and all91 persistence patient scores reproduced.")
        for cohort in ("full_cohort","concurrent"):
            log("\n"+cohort+": available targets from the visit3 landmark")
            for row in tables["horizon_summary"][tables["horizon_summary"].cohort==cohort].itertuples(index=False):
                log(f"{row.rule}: {row.eyes} eyes/{row.patients} patients; horizon median={row.horizon_median_years:.3f} yr; "
                    f"folds={row.nonempty_original_folds}/5; smallest test/train groups={row.smallest_outer_test_patients}/{row.smallest_inner_training_patients}; "
                    f"new-below eyes={row.eyes_with_new_below}; repeat-observable eyes={row.eyes_with_later_confirmation}")
        log("\nThe24mo window is18--30 months; it is not the same as requiring at least2 years.")
        log("Nearest-window targets are selected by timing, never by image effect or severity change.")
        log("Some selected targets reuse the original visit4; later visits in the same patients are not an independent validation set.")
        log("The MDE table is an assumed-SD, independent-patient planning reference, not achieved power of overlapping nested-CV fits.")
        log("New or repeat-observed below-range states are descriptive measurements, not clinician-confirmed progression.")
        log("No baseline/follow-up MD or PSD was generated; baseline progression-status labels were not reused as fixed-horizon outcomes.")
        log("No new forecasting model, imaging effect, clinical validation or model-refit interval was produced.")
        log("Saved45_* timing/target/fold/outcome tables, persistence replay, planning reference, Excel workbook and PDF/PNG availability figure.")
        log("Review the eligible patients, fold counts and outcome definitions before the longer-horizon model comparison.")
        report.update(status="complete",summary=tables["horizon_summary"].where(pd.notna(tables["horizon_summary"]),None).to_dict(orient="records"),
            original_visit4_replay_passed=True,input_hashes=hashes,
            runtime=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=__import__("scipy").__version__))
    except Exception as error:
        report.update(status="failed",error=f"{type(error).__name__}: {error}")
        log("ERROR: "+report["error"]);raise
    finally:
        # Convert missing descriptive values to null without changing data tables.
        cleaned=json.loads(json.dumps(report,default=lambda x:x.item() if hasattr(x,"item") else str(x)))
        def null_nan(value):
            if isinstance(value,float) and not np.isfinite(value):return None
            if isinstance(value,dict):return {k:null_nan(v) for k,v in value.items()}
            if isinstance(value,list):return [null_nan(v) for v in value]
            return value
        write_json("45_longer_horizon_report.json",null_nan(cleaned))
        (ROOT/"45_longer_horizon_report.txt").write_text("\n".join(LINES)+"\n",encoding="utf-8")


if __name__=="__main__":main()
