"""Describe GRAPE cohort selection using the verified workbook and saved keys.

Run this file in E:\\Sadia Project. No network, image archives, GPU, model
training, or modification of earlier results is required. Outputs use 39_.

Dependencies: numpy, pandas, openpyxl, matplotlib. All outputs default to the
input folder. This is a descriptive, additional internal analysis. It neither
creates baseline MD/PSD nor supplies independent clinical validation.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from openpyxl import load_workbook

MD5 = "8ae16188a7a5fe5b16582a6bb667d797"
POINTS = [i for i in range(61) if i not in (21, 32)]
VF = [f"vf_{i:02d}" for i in POINTS]
INPUTS = ["GRAPE_official_v1.xlsx", "04_grape_history_v1_v3.csv",
          "04_grape_target_v4.csv", "05_patient_folds.csv",
          "05_persistence_patient_scores.csv", "18_longitudinal_fundus_pairs.csv",
          "19_fundus_registration_qc.csv"]
BASELINE = [
    ("age_years", "Age", "years", "continuous"),
    ("male", "Male sex", "proportion", "binary"),
    ("open_angle", "Open-angle glaucoma", "proportion", "binary"),
    ("iop_mmhg", "Intraocular pressure", "mmHg", "continuous"),
    ("cct_um", "Central corneal thickness", "micrometres", "continuous"),
    ("rnfl_mean_um", "Mean RNFL thickness", "micrometres", "continuous"),
    ("vf_measurable_mean_db", "Mean measurable baseline VF sensitivity", "dB", "continuous"),
    ("vf_below_percent", "Baseline VF locations below range", "percent of 59 locations", "continuous"),
]
FOLLOWUP = [
    ("observed_visits", "Observed visits", "visits", "continuous"),
    ("observed_followup_years", "Observed follow-up duration", "years", "continuous"),
    ("visit4_gap_years", "Visit 3-to-4 forecast horizon", "years", "continuous"),
]
GROUPS = ["original", "forecast", "excluded", "longitudinal", "no_pair",
          "registered", "not_registered", "registration_failed"]
LABELS = {
    "original": "Original cohort", "forecast": "Forecast cohort",
    "excluded": "Excluded from forecasting", "longitudinal": "Longitudinal image pairs",
    "no_pair": "No longitudinal image pair", "registered": "Registered subset",
    "not_registered": "Other forecast eyes", "registration_failed": "Failed/review registration",
}
CONTRASTS = [
    ("forecast_vs_excluded", "forecast", "excluded"),
    ("registered_vs_other_forecast", "registered", "not_registered"),
    ("longitudinal_vs_no_pair", "longitudinal", "no_pair"),
    ("registration_pass_vs_failed", "registered", "registration_failed"),
]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def number(value):
    if value is None or str(value).strip() in ("", "/"):
        return np.nan
    result = float(value)
    require(np.isfinite(result), f"Invalid numeric value: {value!r}")
    return result


def integer(value, name):
    result = number(value)
    require(np.isfinite(result) and result > 0 and result.is_integer(), f"Invalid {name}: {value!r}")
    return int(result)


def merged_values(sheet):
    # Fill only explicit merged regions, never arbitrary blanks in a column.
    result = {}
    for area in sheet.merged_cells.ranges:
        if area.min_row <= 2:
            continue
        value = sheet.cell(area.min_row, area.min_col).value
        for row in range(area.min_row, area.max_row + 1):
            for col in range(area.min_col, area.max_col + 1):
                result[row, col] = value
    return result


def workbook_tables(path):
    require(path.stat().st_size == 444929 and hashlib.md5(path.read_bytes()).hexdigest() == MD5,
            "The workbook is not the verified official GRAPE v1 file.")
    workbook = load_workbook(path, data_only=True)
    records, visits = {}, defaultdict(dict)
    try:
        for sheet_name, vf_start in [("Baseline", 20), ("Follow-up", 9)]:
            sheet = workbook[sheet_name]
            require([sheet.cell(2, c).value for c in range(vf_start, vf_start + 61)] == list(range(61)),
                    f"Unexpected VF indices in {sheet_name}.")
            expanded = merged_values(sheet)
            for row_num, row in enumerate(sheet.values, 1):
                if row_num <= 2 or all(x is None for x in row):
                    continue
                def value(col):
                    x = row[col - 1]
                    return expanded.get((row_num, col)) if x is None else x
                patient = integer(value(1), "patient ID")
                eye = str(value(2)).strip().upper()
                require(eye in {"OD", "OS"}, f"Invalid laterality at {sheet_name}:{row_num}.")
                key = patient, eye
                raw = np.array([number(value(vf_start + i)) for i in range(61)])
                require(np.isfinite(raw).all() and np.all((raw >= 0) | (raw == -1)), "Invalid VF code")
                require(np.all(raw[[21, 32]] == -1), "Blind-spot code differs from the audited data.")
                field = raw[POINTS]
                if sheet_name == "Baseline":
                    require(key not in records, f"Duplicate baseline eye: {key}")
                    sex = str(value(4)).strip().upper()
                    glaucoma = str(value(11)).strip().upper()
                    require(sex in {"M", "F"} and glaucoma in {"OAG", "ACG"}, "Unknown clinical category")
                    measured = field[field >= 0]
                    records[key] = {
                        "patient_id": patient, "eye": eye, "age_years": number(value(3)),
                        "male": int(sex == "M"), "sex": sex,
                        "iop_mmhg": number(value(5)), "cct_um": number(value(6)),
                        "recorded_total_visits": integer(value(7), "total visits"),
                        "open_angle": int(glaucoma == "OAG"), "glaucoma_type": glaucoma,
                        "rnfl_mean_um": number(value(12)),
                        "vf_measurable_mean_db": float(measured.mean()) if len(measured) else np.nan,
                        "vf_measurable_count": len(measured), "vf_below_count": int((field == -1).sum()),
                        "vf_below_percent": float((field == -1).mean() * 100),
                        "baseline_field": field,
                    }
                else:
                    visit = integer(value(3), "visit number")
                    require(visit not in visits[key], f"Duplicate follow-up eye/visit: {key}/{visit}")
                    time = number(value(4))
                    require(np.isfinite(time) and time >= 0, "Invalid follow-up time")
                    visits[key][visit] = (time, field)
    finally:
        workbook.close()
    require(len(records) == 263 and len({k[0] for k in records}) == 144, "Unexpected original cohort")
    require(set(records) == set(visits) and sum(map(len, visits.values())) == 1115,
            "Workbook baseline/follow-up linkage differs from the original audit")
    for key, row in records.items():
        series = visits[key]
        require(set(series) == set(range(1, len(series) + 1)), f"Non-contiguous visits for {key}")
        times = [series[v][0] for v in sorted(series)]
        require(times[0] == 0 and np.all(np.diff(times) > 0), f"Non-increasing visit times for {key}")
        require(len(series) == row["recorded_total_visits"], f"Total visits mismatch for {key}")
        require(np.array_equal(row.pop("baseline_field"), series[1][1]), f"Baseline and visit 1 disagree for {key}")
        row["observed_visits"] = len(series)
        row["observed_followup_years"] = times[-1] - times[0]
        row["visit4_gap_years"] = series[4][0] - series[3][0] if 4 in series else np.nan
    frame = pd.DataFrame(records.values()).sort_values(["patient_id", "eye"]).reset_index(drop=True)
    for _, patient in frame.groupby("patient_id"):
        require(patient.sex.nunique() == 1, "Sex differs between eyes; review patient linkage")
    # Baseline ages are eye-specific workbook values. Different baseline dates
    # may yield different ages; retain and explicitly audit such discrepancies.
    return frame, visits


def read_csv(directory, name):
    return pd.read_csv(directory / name, keep_default_na=False)


def keys(frame):
    return set(zip(frame.patient_id.astype(int), frame.eye.astype(str)))


def align_inputs(directory, frame, visits):
    history = read_csv(directory, INPUTS[1]); target = read_csv(directory, INPUTS[2])
    folds = read_csv(directory, INPUTS[3]); pairs = read_csv(directory, INPUTS[5])
    qc = read_csv(directory, INPUTS[6])
    require(len(history) == 489 and len(target) == 163 and len(folds) == 91, "Unexpected frozen cohort sizes")
    require(not history.duplicated(["patient_id", "eye", "visit"]).any(), "Duplicate history rows")
    require(not target.duplicated(["patient_id", "eye"]).any(), "Duplicate target eye")
    require(not folds.patient_id.duplicated().any() and set(folds.fold) == set(range(1,6)), "Invalid patient folds")
    cohort = {key for key, series in visits.items() if set(range(1,5)).issubset(series)}
    require(cohort == keys(target) == keys(history) and len(cohort) == 163, "Frozen/workbook eligibility mismatch")
    require(set(zip(history.patient_id,history.eye,history.visit)) == {(p,e,v) for p,e in cohort for v in [1,2,3]}, "History visit mismatch")
    require((target.visit == 4).all(), "Non-visit-4 target")
    for row in pd.concat([history,target]).itertuples(index=False):
        time, field = visits[int(row.patient_id),row.eye][int(row.visit)]
        require(abs(row.years_since_baseline-time) < 1e-10 and np.array_equal(np.array([getattr(row,c) for c in VF]),field), "Saved field/time differs from the official workbook")
    require(not pairs.duplicated(["patient_id","eye"]).any() and len(pairs) == 80, "Invalid longitudinal-pair manifest")
    require(not qc.duplicated(["patient_id","eye"]).any() and keys(qc) == keys(pairs), "QC and pair manifest disagree")
    require(set(qc.status) <= {"pass","review","insufficient_matches","fit_failed"}, "Unknown QC status")
    registered = keys(qc[qc.status == "pass"])
    require(len(registered) == 64 and keys(pairs) <= cohort, "Unexpected registered subset")
    pair_index = pairs.set_index(["patient_id","eye"])
    for key, row in qc.set_index(["patient_id","eye"]).iterrows():
        pair = pair_index.loc[key]
        for col in ["fold","early_visit","late_visit","early_full","late_full","early_roi","late_roi"]:
            require(row[col] == pair[col], f"Pair/QC mismatch: {key} {col}")
    fold_index = folds.set_index("patient_id")
    require(set(folds.patient_id) == {k[0] for k in cohort}, "Fold patient set differs")
    for p, group in target.groupby("patient_id"):
        require(len(group) == fold_index.loc[p,"eye_count"], "Frozen patient eye count differs")
    frame["fold"] = [int(fold_index.loc[p,"fold"]) if (p,e) in cohort else pd.NA for p,e in zip(frame.patient_id,frame.eye)]
    for group, members in {
        "original": set(visits), "forecast": cohort, "excluded": set(visits)-cohort,
        "longitudinal": keys(pairs), "no_pair": cohort-keys(pairs),
        "registered": registered, "not_registered": cohort-registered,
        "registration_failed": keys(pairs)-registered,
    }.items():
        frame[group] = [(p,e) in members for p,e in zip(frame.patient_id,frame.eye)]
    require(frame.excluded.sum() == 100 and frame.not_registered.sum() == 99 and frame.registration_failed.sum() == 16,
            "Unexpected complementary group counts")
    require(frame.loc[frame.registered,"patient_id"].nunique() == 39, "Unexpected registered-patient count")
    for row in pairs.itertuples(index=False):
        require(int(row.fold) == int(fold_index.loc[int(row.patient_id),"fold"]), "Pair fold differs")
    return frame


def summary_table(frame, fields):
    rows = []
    for group in GROUPS:
        subset = frame[frame[group]]
        for name,label,unit,kind in fields:
            values = subset[name].dropna().to_numpy(float)
            base = dict(group=group,group_label=LABELS[group],variable=name,label=label,unit=unit,
                        type=kind,eyes=len(subset),patients=subset.patient_id.nunique(),n=len(values),
                        missing=len(subset)-len(values))
            base.update(mean=float(values.mean()) if len(values) else np.nan,
                        sd=float(values.std(ddof=1)) if len(values)>1 else np.nan,
                        median=float(np.median(values)) if len(values) else np.nan,
                        q1=float(np.quantile(values,.25)) if len(values) else np.nan,
                        q3=float(np.quantile(values,.75)) if len(values) else np.nan,
                        count=int(values.sum()) if kind=="binary" else np.nan,
                        percent=float(values.mean()*100) if len(values) and kind=="binary" else np.nan)
            rows.append(base)
    return pd.DataFrame(rows)


def standardized_difference(a,b,kind):
    if not len(a) or not len(b):
        return np.nan
    delta = float(a.mean()-b.mean())
    if kind == "binary":
        variance = (a.mean()*(1-a.mean()) + b.mean()*(1-b.mean()))/2
    else:
        if len(a)<2 or len(b)<2:
            return np.nan
        variance = (a.var(ddof=1)+b.var(ddof=1))/2
    return float(delta/np.sqrt(variance)) if variance>0 else (0.0 if delta==0 else np.nan)


def balance_table(frame, bootstraps, seed):
    rng = np.random.default_rng(seed)
    rows, overlap = [], []
    for comparison,ga,gb in CONTRASTS:
        subset = frame[frame[ga] | frame[gb]].copy()
        ids = sorted(subset.patient_id.unique())
        index = {p:i for i,p in enumerate(ids)}
        positions = np.array([index[p] for p in subset.patient_id])
        # Draw patients jointly across the two groups. A patient with eyes in
        # both groups receives the same bootstrap multiplicity on both sides.
        weights = rng.multinomial(len(ids),np.full(len(ids),1/len(ids)),size=bootstraps).astype(float)
        pa=set(subset.loc[subset[ga],"patient_id"]);pb=set(subset.loc[subset[gb],"patient_id"])
        overlap.append(dict(comparison=comparison,group_a=ga,group_b=gb,eyes_a=int(subset[ga].sum()),
                            eyes_b=int(subset[gb].sum()),patients_a=len(pa),patients_b=len(pb),
                            patients_in_both_groups=len(pa & pb),unique_patients_in_union=len(ids)))
        for name,label,unit,kind in BASELINE+FOLLOWUP:
            x=subset[name].to_numpy(float); finite=np.isfinite(x)
            masks=[subset[g].to_numpy(bool) & finite for g in [ga,gb]]
            a,b=[x[m] for m in masks]
            means=[]
            for m in masks:
                sums=np.bincount(positions,weights=np.where(m,x,0),minlength=len(ids))
                counts=np.bincount(positions,weights=m.astype(float),minlength=len(ids))
                # Avoid starting large native-thread pools for these small
                # reductions; no GPU or parallel fitting is involved.
                denominator=np.einsum("ij,j->i",weights,counts,optimize=False)
                numerator=np.einsum("ij,j->i",weights,sums,optimize=False)
                means.append(np.divide(numerator,denominator,out=np.full(bootstraps,np.nan),where=denominator>0))
            differences=means[0]-means[1]
            valid=differences[np.isfinite(differences)]
            ci=np.quantile(valid,[.025,.975]) if len(valid) else [np.nan,np.nan]
            rows.append(dict(comparison=comparison,group_a=ga,group_b=gb,variable=name,label=label,
                             unit=unit,type=kind,n_a=len(a),n_b=len(b),
                             mean_difference=float(a.mean()-b.mean()) if len(a) and len(b) else np.nan,
                             ci_low=ci[0],ci_high=ci[1],
                             standardized_difference=standardized_difference(a,b,kind),
                             valid_cluster_resamples=len(valid),requested_resamples=bootstraps))
    return pd.DataFrame(rows),pd.DataFrame(overlap)


def persistence_audit(frame,visits,directory):
    # Retain the established endpoint: pool eligible cells within each patient,
    # then give each patient one equal weight. Do not average eye MAEs first.
    eye_rows=[]
    for row in frame[frame.forecast].itertuples(index=False):
        series=visits[row.patient_id,row.eye]
        last,actual=series[3][1],series[4][1]
        valid=actual>=0
        errors=np.abs(np.maximum(last[valid],0)-actual[valid])
        eye_rows.append(dict(patient_id=row.patient_id,eye=row.eye,
                             absolute_error_sum=float(errors.sum()),measurable_cells=int(valid.sum())))
    errors=pd.DataFrame(eye_rows)
    merged=frame.merge(errors,on=["patient_id","eye"],how="left",validate="one_to_one")
    patients=[]; summaries=[]
    for group in ["forecast","registered","not_registered","longitudinal","no_pair","registration_failed"]:
        subset=merged[merged[group]]
        scores=subset.groupby("patient_id")[["absolute_error_sum","measurable_cells"]].sum()
        scores["mae_db"]=scores.absolute_error_sum/scores.measurable_cells
        for patient,r in scores.iterrows():
            patients.append(dict(group=group,patient_id=int(patient),measurable_cells=int(r.measurable_cells),mae_db=float(r.mae_db)))
        summaries.append(dict(group=group,eyes=len(subset),patients=len(scores),
                              measurable_cells=int(scores.measurable_cells.sum()),patient_weighted_mae_db=float(scores.mae_db.mean())))
    patient_table=pd.DataFrame(patients)
    old=read_csv(directory,"05_persistence_patient_scores.csv").set_index("patient_id")
    replay=patient_table[patient_table.group=="forecast"].set_index("patient_id")
    require(set(old.index)==set(replay.index) and np.allclose(old.loc[replay.index,"mae_db"],replay.mae_db,rtol=0,atol=1e-12),
            "Full-cohort persistence patient scores do not reproduce Step 5")
    path=directory/"24_grape_change_forecast_patient_scores.csv"
    verified24=False
    if path.exists():
        old24=read_csv(directory,path.name)
        old24=old24[old24.method=="persistence"].set_index("patient_id")
        now=patient_table[patient_table.group=="registered"].set_index("patient_id")
        require(set(now.index)==set(old24.index) and np.allclose(old24.loc[now.index,"mae_db"],now.mae_db,rtol=0,atol=1e-12),
                "Registered-subset persistence does not reproduce Step 24")
        verified24=True
    return pd.DataFrame(summaries),patient_table,verified24


def formatted(row):
    if not row.n:
        return "Not available"
    if row.type=="binary":
        return f"{int(row['count'])}/{int(row.n)} ({row.percent:.1f}%)"
    return f"{row['mean']:.2f} ({row.sd:.2f}); n={int(row.n)}"


def write_displays(summary,followup,balance,output):
    columns=["original","forecast","excluded","registered","not_registered"]
    wide={"Characteristic":[]}
    for group in columns:wide[LABELS[group]]=[]
    for name,label,unit,kind in BASELINE:
        wide["Characteristic"].append(label+(f" ({unit})" if kind!="binary" else ""))
        for group in columns:
            row=summary[(summary.group==group)&(summary.variable==name)].iloc[0]
            wide[LABELS[group]].append(formatted(row))
    pd.DataFrame(wide).to_csv(output/"39_baseline_table.csv",index=False,encoding="utf-8-sig")
    figure,axes=plt.subplots(1,2,figsize=(10,4.5),layout="constrained",sharey=True)
    for axis,(comparison,title) in zip(axes,[(CONTRASTS[0][0],"Forecast minus excluded"),(CONTRASTS[1][0],"Registered minus other forecast")]):
        rows=balance[(balance.comparison==comparison)&balance.variable.isin([r[0] for r in BASELINE])].set_index("variable").loc[[r[0] for r in BASELINE]]
        y=np.arange(len(rows))
        axis.axvline(0,color="#777777",lw=.8)
        axis.scatter(rows.standardized_difference,y,color="#245e85",s=32,zorder=3)
        axis.set_title(title,fontsize=10)
        axis.set_xlabel("Standardized difference (A minus B)")
        axis.grid(axis="x",alpha=.2)
    axes[0].set_yticks(range(len(BASELINE)),[x[1] for x in BASELINE],fontsize=8)
    axes[0].invert_yaxis()
    figure.suptitle("Descriptive baseline differences between selected eye cohorts",fontsize=12)
    for ext in ["pdf","png"]:
        figure.savefig(output/f"39_cohort_selection_balance.{ext}",dpi=300,bbox_inches="tight")
    plt.close(figure)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir",type=Path,default=Path(__file__).resolve().parent)
    parser.add_argument("--output-dir",type=Path)
    parser.add_argument("--bootstraps",type=int,default=20000)
    parser.add_argument("--seed",type=int,default=20261203)
    args=parser.parse_args()
    directory=args.input_dir.resolve();output=(args.output_dir or directory).resolve()
    require(args.bootstraps>=1000,"Use at least 1,000 patient-cluster resamples")
    output.mkdir(parents=True,exist_ok=True)
    for name in INPUTS:require((directory/name).is_file(),f"Missing required input: {name}")
    input_hashes={name:sha(directory/name) for name in INPUTS}
    plan=dict(analysis="Additional internal descriptive selection audit",created_utc=datetime.now(timezone.utc).isoformat(),
              seed=args.seed,bootstrap_resamples=args.bootstraps,source_md5=MD5,input_sha256=input_hashes,
              baseline_fields=[r[0] for r in BASELINE],followup_descriptors=[r[0] for r in FOLLOWUP],
              contrasts=CONTRASTS,summary_unit="Eye-level summaries; unique-patient counts reported separately",
              uncertainty="Joint patient-cluster resampling across both eye groups; descriptive mean-difference intervals",
              smd="(mean A - mean B)/sqrt((variance A + variance B)/2); Bernoulli variance for binary fields",
              unavailable=["Baseline MD in dB","Baseline PSD","Independent clinical progression labels"],
              no_model_training=True,no_new_p_values=True,
              outcome_note="Follow-up duration and visit count are observed follow-up descriptors, not baseline covariates",
              vf_note="Mean measurable sensitivity excludes -1 locations; report their burden separately; this is not MD or PSD")
    (output/"39_analysis_plan.json").write_text(json.dumps(plan,indent=2)+"\n")
    frame,visits=workbook_tables(directory/INPUTS[0])
    frame=align_inputs(directory,frame,visits)
    counts=pd.DataFrame([dict(group=g,label=LABELS[g],eyes=int(frame[g].sum()),patients=int(frame.loc[frame[g],"patient_id"].nunique())) for g in GROUPS])
    summary=summary_table(frame,BASELINE)
    followup=summary_table(frame,FOLLOWUP)
    balance,overlap=balance_table(frame,args.bootstraps,args.seed)
    persistence,patient_scores,verified24=persistence_audit(frame,visits,directory)
    availability=pd.DataFrame([
        dict(requested_measure="Baseline MD (dB)",available=False,handling="Not reconstructed: workbook MD is a binary follow-up progression status, not baseline MD"),
        dict(requested_measure="Baseline PSD",available=False,handling="Not supplied; not derived from uncorrected sensitivities"),
        dict(requested_measure="Age, sex, IOP and CCT",available=True,handling="Recorded baseline values"),
        dict(requested_measure="Mean RNFL thickness",available=True,handling="Recorded baseline OCT value; / treated as missing without imputation"),
        dict(requested_measure="Baseline raw VF sensitivity",available=True,handling="59 locations, blind spots excluded; measurable-only mean and below-range burden reported separately"),
    ])
    demographics=frame.groupby("patient_id").agg(
        eyes=("eye","size"),recorded_age_min=("age_years","min"),
        recorded_age_max=("age_years","max"),distinct_ages=("age_years","nunique"),
        distinct_sex_values=("sex","nunique")).reset_index()
    age_discordant=int((demographics.distinct_ages>1).sum())
    outputs={"39_eye_cohort_membership.csv":frame,"39_group_counts.csv":counts,
             "39_baseline_summary.csv":summary,"39_followup_descriptors.csv":followup,
             "39_cohort_contrasts.csv":balance,"39_patient_group_overlap.csv":overlap,
             "39_persistence_by_subset.csv":persistence,"39_persistence_patient_scores.csv":patient_scores,
             "39_field_availability.csv":availability,"39_between_eye_demographics.csv":demographics}
    for name,table in outputs.items():table.to_csv(output/name,index=False,encoding="utf-8-sig")
    write_displays(summary,followup,balance,output)
    with pd.ExcelWriter(output/"39_cohort_selection_results.xlsx",engine="openpyxl") as writer:
        for name,table in outputs.items():
            table.to_excel(writer,sheet_name=name.removeprefix("39_").removesuffix(".csv")[:31],index=False)
            sheet=writer.book.worksheets[-1]
            sheet.freeze_panes="A2";sheet.auto_filter.ref=sheet.dimensions
            for col in sheet.columns:
                sheet.column_dimensions[col[0].column_letter].width=min(55,max(14,max(len(str(c.value or "")) for c in col[:20])+2))
    require(input_hashes=={name:sha(directory/name) for name in INPUTS},"An input file changed during the analysis")
    lines=["STEP 39: baseline characteristics and cohort selection", "Verified official workbook and all saved cohort/visit/fold keys."]
    lines += [f"{r.label}: {r.eyes} eyes / {r.patients} patients" for r in counts.itertuples(index=False)]
    lines += ["", "Patient overlap across disjoint eye groups:"]
    lines += [f"{r.comparison}: {r.patients_in_both_groups} patients have eyes in both groups" for r in overlap.itertuples(index=False)]
    lines += [f"Patients with different recorded baseline ages between eyes: {age_discordant}; eye-specific recorded ages retained."]
    for comparison,ga,gb in CONTRASTS[:2]:
        lines += ["",f"{LABELS[ga]} versus {LABELS[gb]} (A minus B):"]
        for name,label,unit,kind in BASELINE:
            a=summary[(summary.group==ga)&(summary.variable==name)].iloc[0]
            b=summary[(summary.group==gb)&(summary.variable==name)].iloc[0]
            delta=balance[(balance.comparison==comparison)&(balance.variable==name)].iloc[0]
            lines.append(f"{label}: A {formatted(a)} | B {formatted(b)} | SMD={delta.standardized_difference:+.3f}")
    lines += ["", "Recomputed persistence MAE at measurable visit 4 targets:"]
    lines += [f"{LABELS[r.group]}: {r.patient_weighted_mae_db:.4f} dB ({r.eyes} eyes / {r.patients} patients; {r.measurable_cells} cells)" for r in persistence.itertuples(index=False)]
    lines += [f"Saved Step 5 patient scores reproduced: YES; Step 24 registered-subset scores reproduced: {'YES' if verified24 else 'not available for cross-check'}.",
              "", "Baseline MD and PSD were not supplied; neither was invented or estimated from raw sensitivity.",
              "Mean measurable sensitivity is conditional on measurable locations; below-range burden is reported separately.",
              "Clinical summaries are by eye; 20,000 joint patient-cluster resamples account for two eyes and cross-group patient overlap.".replace("20,000",f"{args.bootstraps:,}"),
              "Follow-up duration and visit count are post-baseline descriptors, not baseline predictors.",
              "Different subset MAEs reflect different patients/eyes; they do not establish a causal effect of selection or registration.",
              "This audit describes selection; it does not remove selection bias or provide clinical/external validation.",
              "Saved 39_* CSV tables, Excel workbook, PDF/PNG balance figure, plan and report; earlier files were preserved."]
    report="\n".join(lines)+"\n"
    (output/"39_cohort_selection_report.txt").write_text(report,encoding="utf-8")
    audit=dict(status="completed",groups=counts.to_dict(orient="records"),input_sha256=input_hashes,
               workbook_md5=MD5,bootstraps=args.bootstraps,seed=args.seed,
               step5_patient_scores_reproduced=True,step24_patient_scores_reproduced=verified24,
               baseline_missing_rnfl_eyes=int(frame.rnfl_mean_um.isna().sum()),
               patients_with_between_eye_age_differences=age_discordant,
               baseline_md_available=False,baseline_psd_available=False,
               versions={"python":platform.python_version(),"numpy":np.__version__,"pandas":pd.__version__},
               inputs_unchanged=True,models_refitted=False)
    (output/"39_cohort_selection_audit.json").write_text(json.dumps(audit,indent=2)+"\n")
    print(report,end="")


if __name__ == "__main__":
    main()
