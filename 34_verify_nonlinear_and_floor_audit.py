"""Verify saved Step 33 forecasts by serial refitting, then audit below-range data.

No candidates are retuned. Original results and data are preserved.
All generated files use prefix 34_ and are saved beside this script.
"""
from __future__ import annotations

import os
os.environ['OMP_NUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'

from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import platform
import warnings

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parent
SOURCE33_SHA='90e9f5a8cee858464b9c39656755e75a8bae0dc59b8664c0283486ec782164bc'
TOLERANCE=1e-9
METHODS=('persistence','hgb_perimetry','hgb_full_photo','hgb_onh_crop')
LINES=[]
STATUS={'status':'started','started_utc':datetime.now(timezone.utc).isoformat()}

def log(message):
    LINES.append(str(message)); print(message,flush=True)

def require(condition,message):
    if not condition: raise ValueError(message)

def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b''): h.update(block)
    return h.hexdigest()

def write_json(name,value):
    (ROOT/name).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def load_sources():
    path=ROOT/'33_compare_nonlinear_forecasts.py'
    require(path.is_file() and sha256(path)==SOURCE33_SHA,
            'The Step 33 script differs from the supplied version. Show this error before continuing.')
    spec=importlib.util.spec_from_file_location('grape_verified_step33',path)
    module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    plan=json.loads((ROOT/'33_analysis_plan.json').read_text(encoding='utf-8-sig'))
    report=json.loads((ROOT/'33_nonlinear_report.json').read_text(encoding='utf-8-sig'))
    require(report['status']=='complete','Step 33 did not finish successfully.')
    require(plan['script_sha256']==SOURCE33_SHA,'Step 33 plan and implementation differ.')
    hashes=report['output_hashes']
    require(len({r['file'] for r in hashes})==len(hashes),'Duplicate Step 33 output names.')
    for row in hashes:
        name=row['file']; require(Path(name).name==name,'Unexpected Step 33 output path.')
        p=ROOT/name
        require(p.is_file() and sha256(p)==row['sha256'],f'Step 33 output differs or is missing: {name}')
    return module,report,hashes

def serial_forecast(module,data,train,test,x,z,option,seed):
    """Call the unchanged pointwise fit directly; no executor or joblib wrapper."""
    result=np.full_like(data['last'][test],np.nan)
    records=[]
    for location in range(59):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            j,values=module.fit_location(location,x,z,data['last'][train],data['last'][test],
                         data['actual'][train],data['patients'][train],[option],seed)
        result[:,j]=values[option]
        records.extend(dict(location=module.VF[location],category=w.category.__name__,
                            message=str(w.message)) for w in caught)
    require(np.isfinite(result).all(),'Nonfinite serial replay predictions.')
    return result,records

def load_reference(data,cohort):
    with np.load(ROOT/f'33_{cohort}_oof_arrays.npz',allow_pickle=False) as a:
        require(list(zip(a['patient_id'].tolist(),a['eye'].tolist()))==data['keys'],
                f'{cohort}: patient-eye order differs.')
        require(np.array_equal(a['fold'],data['folds']),f'{cohort}: folds differ.')
        require(np.array_equal(a['visit3'],data['last']) and np.array_equal(a['visit4'],data['actual']),
                f'{cohort}: anchors or targets differ.')
        return {method:a[f'forecast_{method}'].copy() for method in METHODS}

def replay_cohort(module,base,data,cohort,settings):
    expected=load_reference(data,cohort)
    forecasts={'persistence':data['last'].copy(),**{m:np.full_like(data['actual'],np.nan) for m in module.INPUTS}}
    checks,warning_rows=[],[]
    offset=0 if cohort=='full_cohort' else 100000
    for outer in range(1,6):
        train,test=data['folds']!=outer,data['folds']==outer
        require(not(set(data['patients'][train])&set(data['patients'][test])),'Patient overlap in replay.')
        for method,input_method in module.INPUTS.items():
            rows=settings[(settings.cohort==cohort)&(settings.outer_fold==outer)&(settings.method==method)]
            require(len(rows)==1,f'{cohort} fold {outer} {method}: expected one saved setting.')
            option=str(rows.iloc[0].selected_option)
            require(option in module.OPTIONS,'Unknown saved candidate.')
            x,z,_=base.design_pair(data,input_method,train,test)
            seed=module.SEED+offset+outer*1000
            prediction,records=serial_forecast(module,data,train,test,x,z,option,seed)
            forecasts[method][test]=prediction
            error=float(np.max(np.abs(prediction-expected[method][test])))
            require(error<=TOLERANCE,
                    f'{cohort} fold {outer} {method}: serial predictions differ by {error:.6g} dB. Stop before interpreting new results.')
            checks.append(dict(cohort=cohort,outer_fold=outer,method=method,selected_option=option,
                               eyes=int(test.sum()),max_absolute_difference_db=error,passed=True))
            warning_rows.extend(dict(cohort=cohort,outer_fold=outer,method=method,**r) for r in records)
        log(f'{cohort}: selected outer-fold {outer}/5 forecasts reproduced serially.')
    scores=[]
    for method,prediction in forecasts.items():
        require(np.isfinite(prediction).all(),'Incomplete replay array.')
        require(np.max(np.abs(prediction-expected[method]))<=TOLERANCE,'Full-array replay mismatch.')
        ids,values=base.patient_errors(prediction,data['actual'],data['patients'])
        _,old=base.patient_errors(expected[method],data['actual'],data['patients'])
        require(np.max(np.abs(values-old))<=TOLERANCE,'Patient-score replay mismatch.')
        scores.extend(dict(cohort=cohort,patient_id=int(p),method=method,mae_db=float(v))
                      for p,v in zip(ids,values))
    np.savez_compressed(ROOT/f'34_{cohort}_selected_replay_arrays.npz',patient_id=data['patients'],
        eye=np.array([e for _,e in data['keys']]),fold=data['folds'],
        **{f'forecast_{m}':v for m,v in forecasts.items()})
    return forecasts,checks,warning_rows,scores

def audit_floor(data,cohort,forecasts):
    history=data['numeric'][:,:177].reshape(len(data['patients']),3,59)
    require(np.array_equal(history[:,2],data['last']),'History and anchor arrays differ.')
    require(set(np.unique(history[history<0])).issubset({-1.0}), 'Unexpected negative history codes.')
    actual=data['actual']; measurable=actual>=0
    eye_rows=[]
    for i,(patient,eye) in enumerate(data['keys']):
        eye_rows.append(dict(cohort=cohort,patient_id=int(patient),eye=eye,fold=int(data['folds'][i]),
            image_visit=int(data['image_visit'][i]),history_below_cells=int((history[i]<0).sum()),
            visit3_below_cells=int((data['last'][i]<0).sum()),visit4_below_cells=int((actual[i]<0).sum()),
            measurable_visit4_cells=int(measurable[i].sum())))
    cell_strata={'all_measurable':measurable,
                 'visit3_measurable_to_visit4_measurable':measurable&(data['last']>=0),
                 'visit3_below_to_visit4_measurable':measurable&(data['last']<0)}
    require(np.array_equal(cell_strata['visit3_measurable_to_visit4_measurable']|
                           cell_strata['visit3_below_to_visit4_measurable'],measurable),'Target strata are incomplete.')
    strata=[]
    for name,mask in cell_strata.items():
        for method,prediction in forecasts.items():
            patient_scores=[]
            for patient in np.unique(data['patients']):
                sub=data['patients']==patient
                if mask[sub].any():
                    errors=np.abs(np.maximum(prediction[sub],0)-actual[sub])
                    patient_scores.append(float(errors[mask[sub]].mean()))
            strata.append(dict(cohort=cohort,stratum=name,method=method,target_cells=int(mask.sum()),
                               patients=len(patient_scores),patient_weighted_mae_db=float(np.mean(patient_scores))
                               if patient_scores else None))
    detection=[]
    truth=actual<0
    for method,prediction in forecasts.items():
        flag=prediction<0
        tp=int((truth&flag).sum());fn=int((truth&~flag).sum())
        fp=int((~truth&flag).sum());tn=int((~truth&~flag).sum())
        require(tp+fn+fp+tn==actual.size,'Detection counts do not sum to all targets.')
        detection.append(dict(cohort=cohort,method=method,tp=tp,fp=fp,fn=fn,tn=tn,
            sensitivity=tp/(tp+fn) if tp+fn else None,
            specificity=tn/(tn+fp) if tn+fp else None,
            precision=tp/(tp+fp) if tp+fp else None))
    if cohort=='full_cohort':
        require(int((history<0).sum())==1252 and int((actual<0).sum())==479,'Original floor counts differ.')
        p=detection[0]
        require((p['tp'],p['fp'],p['fn'],p['tn'])==(281,118,198,9020),'Persistence detection differs from Step 5.')
    return eye_rows,strata,detection

def main():
    import sklearn
    from sklearn import get_config
    log('STEP 34: serial verification and below-range input audit')
    module,old_report,hashes=load_sources()
    require(sklearn.__version__==old_report['runtime']['sklearn'],
            'scikit-learn differs from Step 33. Use the same version before checking numerical reproduction.')
    source32=module.load_step32();base=source32.load_base()
    full,input_hashes=source32.load_inputs(base)
    concurrent=source32.subset(full,full['image_visit']==3)
    settings=pd.read_csv(ROOT/'33_fold_settings.csv')
    require(len(settings)==30 and not settings.duplicated(['cohort','outer_fold','method']).any(),
            'Expected thirty saved outer settings.')
    write_json('34_verification_plan.json',dict(created_before_replay_utc=datetime.now(timezone.utc).isoformat(),
        purpose='verify previously selected outer models; descriptive floor audit; no retuning or model selection',
        script_sha256=sha256(Path(__file__)),step33_script_sha256=SOURCE33_SHA,
        tolerance_db=TOLERANCE,execution='serial across all locations and folds; one native thread',
        source33_hashes=hashes,input_hashes=input_hashes,sklearn_configuration=get_config(),
        limits=['not a replay of inner candidate tuning','not a censored-outcome model',
                'not pipeline-refit uncertainty or clinical/external validation']))
    all_checks=[];all_warnings=[];all_scores=[];all_eyes=[];all_strata=[];all_detection=[]
    with threadpool_limits(limits=1):
        for cohort,data in [('full_cohort',full),('concurrent',concurrent)]:
            forecasts,checks,warning_rows,scores=replay_cohort(module,base,data,cohort,settings)
            eyes,strata,detection=audit_floor(data,cohort,forecasts)
            all_checks.extend(checks);all_warnings.extend(warning_rows);all_scores.extend(scores)
            all_eyes.extend(eyes);all_strata.extend(strata);all_detection.extend(detection)
    tables={'selected_model_replay':pd.DataFrame(all_checks),
            'serial_warnings':pd.DataFrame(all_warnings,columns=['cohort','outer_fold','method','location','category','message']),
            'replay_patient_scores':pd.DataFrame(all_scores),'floor_eye_audit':pd.DataFrame(all_eyes),
            'measurable_target_strata':pd.DataFrame(all_strata),'below_range_detection':pd.DataFrame(all_detection)}
    for name,table in tables.items(): table.to_csv(ROOT/f'34_{name}.csv',index=False)
    with pd.ExcelWriter(ROOT/'34_verification_and_floor_audit.xlsx',engine='openpyxl') as writer:
        for name,table in tables.items():table.to_excel(writer,sheet_name=name[:31],index=False)
    log(f"PASS: all {len(all_checks)} selected outer models matched saved forecasts within {TOLERANCE:g} dB.")
    log(f"Maximum absolute forecast difference: {max(r['max_absolute_difference_db'] for r in all_checks):.6g} dB.")
    log(f'Serial replay warning records: {len(all_warnings)} (details saved).')
    for cohort in ['full_cohort','concurrent']:
        eyes=tables['floor_eye_audit'];eyes=eyes[eyes.cohort==cohort]
        log(f"\n{cohort}: eyes={len(eyes)}, patients={eyes.patient_id.nunique()}, "
            f"history below-range cells={eyes.history_below_cells.sum()}, visit3 below={eyes.visit3_below_cells.sum()}, "
            f"visit4 below={eyes.visit4_below_cells.sum()}.")
        for row in tables['measurable_target_strata'].query('cohort==@cohort').itertuples(index=False):
            value='not estimable' if pd.isna(row.patient_weighted_mae_db) else f'{row.patient_weighted_mae_db:.4f} dB'
            log(f'{row.stratum} | {row.method}: MAE={value}; patients={row.patients}; cells={row.target_cells}')
        for row in tables['below_range_detection'].query('cohort==@cohort').itertuples(index=False):
            log(f'{row.method}: below-range counts TP={row.tp}, FP={row.fp}, FN={row.fn}, TN={row.tn}')
    log('\nThe negative-forecast rule is a threshold proxy, not a separately trained or clinically validated detector.')
    log('The strata are descriptive and differ in severity; they are not a comparison of randomized groups.')
    log('Serial reproduction checks selected outer fits only; inner candidate tuning was not repeated.')
    log('This step did not replace -1 histories or impute target sensitivities; encoding sensitivity remains separate.')
    log('No new forecasting method, clinical validation, or pipeline-refit interval was produced.')
    log('Saved 34_* verification CSVs, replay NPZ arrays, Excel workbook and report. Earlier files were preserved.')
    outputs=[ROOT/f'34_{name}.csv' for name in tables]
    outputs.extend([ROOT/'34_verification_and_floor_audit.xlsx',
                    ROOT/'34_full_cohort_selected_replay_arrays.npz',ROOT/'34_concurrent_selected_replay_arrays.npz'])
    STATUS.update(status='complete',completed_utc=datetime.now(timezone.utc).isoformat(),
        runtime={'python':platform.python_version(),'numpy':np.__version__,'sklearn':sklearn.__version__},
        selected_replays=len(all_checks),maximum_forecast_difference_db=max(r['max_absolute_difference_db'] for r in all_checks),
        serial_warning_records=len(all_warnings),output_hashes=[dict(file=p.name,sha256=sha256(p),bytes=p.stat().st_size) for p in outputs])

if __name__=='__main__':
    try:main()
    except Exception as error:
        STATUS.update(status='failed',error=f'{type(error).__name__}: {error}')
        log('ERROR: '+STATUS['error']);raise
    finally:
        (ROOT/'34_verification_report.txt').write_text('\n'.join(LINES)+'\n',encoding='utf-8')
        write_json('34_verification_report.json',STATUS)
