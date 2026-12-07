"""Nested sensitivity to history predictors encoded as floor value plus flag.

Retains raw visit 3 anchors and all targets. No clinical grades are created.
New results use prefix 35_ in the folder containing this file.
"""
from __future__ import annotations
import os
os.environ['OMP_NUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
from contextlib import nullcontext
from datetime import datetime,timezone
import hashlib,importlib.util,json,multiprocessing,platform,warnings
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parent
SHA33='90e9f5a8cee858464b9c39656755e75a8bae0dc59b8664c0283486ec782164bc'
SHA34='f37de0f04e87d6fec7ffe0ce2d8e8bc19d9da40f7d95335c829a7625beb9f182'
INPUTS={'floor_perimetry':'perimetry_metadata','floor_full_photo':'full_imagenet_center_crop','floor_onh_crop':'roi_imagenet_center_crop'}
REFERENCES={'raw_perimetry':'hgb_perimetry','raw_full_photo':'hgb_full_photo','raw_onh_crop':'hgb_onh_crop'}
PAIRS=[('floor_full_photo','floor_perimetry'),('floor_onh_crop','floor_perimetry'),
       ('floor_perimetry','persistence'),('floor_full_photo','persistence'),('floor_onh_crop','persistence'),
       ('floor_perimetry','raw_perimetry'),('floor_full_photo','raw_full_photo'),('floor_onh_crop','raw_onh_crop')]
VF=[f'vf_{i:02d}' for i in range(61) if i not in (21,32)]
LINES=[];WARNING_ROWS=[];FITTER=None
STATUS={'status':'started','started_utc':datetime.now(timezone.utc).isoformat()}

def log(message): LINES.append(str(message));print(message,flush=True)
def require(condition,message):
    if not condition:raise ValueError(message)
def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()
def write_json(name,value): (ROOT/name).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def import_source(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

def verify_previous():
    import sklearn
    p=ROOT/'34_verify_nonlinear_and_floor_audit.py'
    require(p.is_file() and sha256(p)==SHA34,'Step 34 implementation differs from the supplied file.')
    audit=import_source('grape_audit34',p)
    source,report33,_=audit.load_sources()
    require(sklearn.__version__==report33['runtime']['sklearn'],'Use the same scikit-learn version as Step 33.')
    report34=json.loads((ROOT/'34_verification_report.json').read_text(encoding='utf-8-sig'))
    require(report34['status']=='complete' and report34['selected_replays']==30 and
            report34['maximum_forecast_difference_db']<=1e-9,'Step 34 did not pass all selected-model checks.')
    plan34=json.loads((ROOT/'34_verification_plan.json').read_text(encoding='utf-8-sig'))
    require(plan34['script_sha256']==SHA34,'Step 34 plan does not match its implementation.')
    for r in report34['output_hashes']:
        require(Path(r['file']).name==r['file'],'Unexpected saved audit path.')
        p=ROOT/r['file'];require(p.is_file() and sha256(p)==r['sha256'],f'Changed Step 34 output: {r["file"]}')
    return source

def floor_encode(data):
    history=data['numeric'][:,:177]
    require(np.array_equal(history.reshape(-1,3,59)[:,2],data['last']),'History/anchor order differs.')
    require(set(np.unique(history[history<0])).issubset({-1.0}),'Unrecognized history codes.')
    flag=(history<0).astype(float);floor=np.maximum(history,0)
    require(np.array_equal(floor-flag,history),'Encoding is not reversible for the supplied codes.')
    result=dict(data)
    result['numeric']=np.column_stack([floor,flag,data['numeric'][:,177:]])
    require(np.array_equal(result['last'],data['last']) and np.array_equal(result['actual'],data['actual']),
            'The encoding changed anchors or outcomes.')
    return result

def initialize_worker():
    global FITTER
    p=ROOT/'33_compare_nonlinear_forecasts.py'
    require(sha256(p)==SHA33,'Step 33 source changed before worker initialization.')
    FITTER=import_source('grape_pointwise33',p)

def worker_fit(j,x,z,last_train,last_test,actual,patients,options,seed):
    if FITTER is None:initialize_worker()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        location,prediction=FITTER.fit_location(j,x,z,last_train,last_test,actual,patients,options,seed)
    return location,prediction,[dict(location=VF[j],category=w.category.__name__,message=str(w.message)) for w in caught]

def forecast(data,train,test,x,z,options,seed,pool,context):
    products={o:np.full_like(data['last'][test],np.nan) for o in options}
    args=(x,z,data['last'][train],data['last'][test],data['actual'][train],data['patients'][train],options,seed)
    if pool is None:
        results=(worker_fit(j,*args) for j in range(59))
    else:
        futures=[pool.submit(worker_fit,j,*args) for j in range(59)]
        results=(f.result() for f in as_completed(futures))
    for j,values,records in results:
        for option,vector in values.items(): products[option][:,j]=vector
        WARNING_ROWS.extend(dict(**context,**r) for r in records)
    require(all(np.isfinite(v).all() for v in products.values()),'Incomplete encoding-sensitivity forecasts.')
    return products

def load_references(data,cohort):
    with np.load(ROOT/f'33_{cohort}_oof_arrays.npz',allow_pickle=False) as a:
        require(list(zip(a['patient_id'].tolist(),a['eye'].tolist()))==data['keys'],'Reference eye order differs.')
        for name,key in [('fold','folds'),('visit3','last'),('visit4','actual')]:
            require(np.array_equal(a[name],data[key]),f'Reference {name} differs.')
        predictions={'persistence':a['forecast_persistence'].copy(),
                     **{new:a['forecast_'+old].copy() for new,old in REFERENCES.items()}}
        ids=a['bootstrap_patient_ids'].copy();draws=a['bootstrap_draw_indices'].copy()
    require(np.array_equal(ids,np.unique(data['patients'])) and draws.shape==(20000,len(ids)),
            'Patient bootstrap references differ.')
    return predictions,ids,draws

def fit_case(source,base,data,cohort,pool):
    predictions,ids,draws=load_references(data,cohort)
    predictions.update({m:np.full_like(data['actual'],np.nan) for m in INPUTS})
    settings=[];tuning=[];splits=[]
    fold=data['folds'];p=data['patients'];seed=source.SEED+(0 if cohort=='full_cohort' else 100000)
    for outer in range(1,6):
        loss={m:{o:[] for o in source.OPTIONS} for m in INPUTS}
        for inner in range(1,6):
            if inner==outer:continue
            train,test=(fold!=outer)&(fold!=inner),fold==inner
            require(not(set(p[train])&set(p[test])),'Patient overlap in inner fitting.')
            splits.append(dict(cohort=cohort,outer_fold=outer,inner_fold=inner,
                training_patients=len(set(p[train])),validation_patients=len(set(p[test])),patient_overlap=0))
            for method,input_method in INPUTS.items():
                x,z,_=base.design_pair(data,input_method,train,test)
                context=dict(cohort=cohort,outer_fold=outer,inner_fold=inner,method=method)
                products=forecast(data,train,test,x,z,source.OPTIONS,seed+outer*1000+inner*100,pool,context)
                for option,values in products.items():
                    _,scores=base.patient_errors(values,data['actual'][test],p[test]);loss[method][option].extend(scores.tolist())
                print(f'{cohort}: outer{outer} inner{inner} {method} complete (59 locations).',flush=True)
        train,test=fold!=outer,fold==outer
        require(not(set(p[train])&set(p[test])),'Patient overlap in outer fitting.')
        for method,input_method in INPUTS.items():
            means={o:float(np.mean(v)) for o,v in loss[method].items()}
            chosen=min(source.OPTIONS,key=lambda o:(round(means[o],12),source.OPTIONS.index(o)))
            x,z,categories=base.design_pair(data,input_method,train,test)
            context=dict(cohort=cohort,outer_fold=outer,inner_fold=0,method=method)
            predictions[method][test]=forecast(data,train,test,x,z,[chosen],seed+outer*1000,pool,context)[chosen]
            settings.append(dict(cohort=cohort,outer_fold=outer,method=method,selected_option=chosen,
                inner_mae_db=means[chosen],feature_count=x.shape[1],camera_categories=' | '.join(categories)))
            tuning.extend(dict(cohort=cohort,outer_fold=outer,method=method,option=o,
                inner_mae_db=means[o],selected=int(o==chosen)) for o in source.OPTIONS)
        print(f'{cohort}: outer fold {outer}/5 complete.',flush=True)
    return predictions,ids,draws,settings,tuning,splits

def export_case(base,data,cohort,predictions,ids,draws):
    vectors={};patient_rows=[];long=[];summary=[];contrasts=[];detection=[]
    old=pd.read_csv(ROOT/'33_patient_scores.csv').set_index(['cohort','patient_id','method'])
    for method,prediction in predictions.items():
        p,scores=base.patient_errors(prediction,data['actual'],data['patients'])
        require(np.array_equal(p,ids),'Patient ordering changed.')
        vectors[method]=scores
        old_method={'persistence':'persistence',**REFERENCES}.get(method)
        if old_method:
            saved=np.array([float(old.loc[(cohort,int(i),old_method),'mae_db']) for i in ids])
            require(np.max(np.abs(saved-scores))<1e-10,'Saved raw-encoding reference scores changed.')
        patient_rows.extend(dict(cohort=cohort,patient_id=int(i),method=method,mae_db=float(v)) for i,v in zip(ids,scores))
        low,high=np.quantile(scores[draws].mean(axis=1),[.025,.975])
        summary.append(dict(cohort=cohort,method=method,patients=len(ids),eyes=len(data['patients']),
            patient_weighted_mae_db=float(scores.mean()),ci95_low_db=float(low),ci95_high_db=float(high)))
        long.append(pd.DataFrame(dict(cohort=cohort,patient_id=np.repeat(data['patients'],59),
            eye=np.repeat([e for _,e in data['keys']],59),outer_fold=np.repeat(data['folds'],59),
            method=method,location=np.tile(VF,len(data['patients'])),visit3_db=data['last'].ravel(),
            visit4_db=data['actual'].ravel(),visit4_measurable=(data['actual'].ravel()>=0).astype(int),
            raw_forecast_db=prediction.ravel(),forecast_for_mae_db=np.maximum(prediction,0).ravel())))
        truth=data['actual']<0;flag=prediction<0
        tp=int((truth&flag).sum());fp=int((~truth&flag).sum());fn=int((truth&~flag).sum());tn=int((~truth&~flag).sum())
        detection.append(dict(cohort=cohort,method=method,tp=tp,fp=fp,fn=fn,tn=tn,
            sensitivity=tp/(tp+fn),specificity=tn/(tn+fp),precision=tp/(tp+fp) if tp+fp else None))
    for model,comparator in PAIRS:
        delta=vectors[model]-vectors[comparator];low,high=np.quantile(delta[draws].mean(axis=1),[.025,.975])
        contrasts.append(dict(cohort=cohort,model=model,comparator=comparator,paired_difference_db=float(delta.mean()),
            ci95_low_db=float(low),ci95_high_db=float(high),patients_lower=int((delta < -1e-10).sum()),
            patients_tied=int((np.abs(delta)<=1e-10).sum()),patients_higher=int((delta>1e-10).sum())))
    patients=pd.DataFrame(patient_rows);points=pd.concat(long,ignore_index=True)
    points.to_csv(ROOT/f'35_{cohort}_oof_predictions.csv',index=False)
    observed=points[points.visit4_measurable==1].copy()
    observed['error']=np.abs(observed.forecast_for_mae_db-observed.visit4_db)
    again=observed.groupby(['patient_id','method']).error.mean()
    saved=patients.set_index(['patient_id','method']).mae_db.reindex(again.index)
    require(np.max(np.abs(again-saved))<1e-10,'OOF point exports do not reproduce patient scores.')
    np.savez_compressed(ROOT/f'35_{cohort}_oof_arrays.npz',patient_id=data['patients'],
        eye=np.array([e for _,e in data['keys']]),fold=data['folds'],locations=np.array(VF),
        visit3=data['last'],visit4=data['actual'],bootstrap_patient_ids=ids,bootstrap_draw_indices=draws,
        **{'forecast_'+m:v for m,v in predictions.items()})
    return [pd.DataFrame(summary),pd.DataFrame(contrasts),patients,pd.DataFrame(detection)]

def make_figure(contrasts):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    pairs=[('floor_full_photo','floor_perimetry'),('floor_onh_crop','floor_perimetry'),
           ('floor_perimetry','raw_perimetry'),('floor_full_photo','raw_full_photo'),('floor_onh_crop','raw_onh_crop')]
    labels=['Full versus matched perimetry','Crop versus matched perimetry','Perimetry: floor+flag versus raw',
            'Full: floor+flag versus raw','Crop: floor+flag versus raw']
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),sharex=True,sharey=True)
    for ax,cohort in zip(axes,['full_cohort','concurrent']):
        for y,(m,c) in enumerate(pairs):
            r=contrasts[(contrasts.cohort==cohort)&(contrasts.model==m)&(contrasts.comparator==c)].iloc[0]
            ax.plot([r.ci95_low_db,r.ci95_high_db],[y,y],color='#005f73',lw=1.8)
            ax.plot(r.paired_difference_db,y,'o',color='#005f73')
        ax.axvline(0,color='#888888',ls='--',lw=1);ax.set_xlabel('Paired MAE difference (dB)')
        ax.set_title('Full: 91 patients' if cohort=='full_cohort' else 'Concurrent: 34 patients')
        ax.spines[['top','right']].set_visible(False)
    axes[0].set_yticks(range(5),labels);axes[0].invert_yaxis()
    fig.suptitle('History encoding sensitivity: conditional patient-bootstrap intervals')
    fig.tight_layout();fig.savefig(ROOT/'35_floor_encoding_contrasts.pdf');fig.savefig(ROOT/'35_floor_encoding_contrasts.png',dpi=220);plt.close(fig)

def main():
    import sklearn
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--jobs',type=int,default=min(4,os.cpu_count() or 1))
    args=parser.parse_args();require(args.jobs>0,'--jobs must be positive.')
    log('STEP 35: nested history floor-plus-indicator sensitivity')
    source=verify_previous();module=source.load_step32();base=module.load_base()
    raw,hashes=module.load_inputs(base)
    full=floor_encode(raw);concurrent=module.subset(full,full['image_visit']==3)
    require(len(full['patients'])==163 and len(set(full['patients']))==91 and
            len(concurrent['patients'])==56 and len(set(concurrent['patients']))==34,
            'The frozen full or concurrent cohort changed.')
    require(int((raw['numeric'][:,:177]<0).sum())==1252 and
            int(concurrent['numeric'][:,177:354].sum())==243,
            'Below-range history counts differ from the verified audit.')
    write_json('35_analysis_plan.json',dict(created_before_fitting_utc=datetime.now(timezone.utc).isoformat(),
        analysis='additional internal sensitivity after observing prior results; not preregistered',
        script_sha256=sha256(Path(__file__)),source33_sha256=SHA33,source34_sha256=SHA34,input_hashes=hashes,
        change='Replace only 177 history predictors by max(value,0) plus 177 below-range indicators; preserve every shared metadata predictor.',
        anchors_and_targets='Raw visit3 anchors, residual targets and below-range visit4 exclusions unchanged.',
        interpretation='Explicit lower-bound feature encoding, not imputation of latent below-range sensitivity or a censored likelihood.',
        image_protocol='ImageNet normalization + centre crop; all1024 dimensions; CLS pooling; no PCA',
        candidates=list(source.OPTIONS),tree_parameters=source.TREE_PARAMS,seed=source.SEED,
        grouping='Original outer patient folds and four inner patient groups; all preprocessing fitted on training patients only',
        candidate_selection='Pooled inner patient MAE; tie-breaking unchanged',
        bootstrap='Reuse 20000 saved paired patient draws per cohort; conditional, descriptive, unadjusted',
        execution=dict(jobs=args.jobs,backend='spawn process workers' if args.jobs>1 else 'serial',native_threads=1),
        limitations=['below-range targets remain excluded from regression','not pipeline-refit uncertainty','no independent clinical/external validation']))
    log(f'History cells re-encoded: 1252 full-cohort below-range cells; raw anchors/targets retained. Workers={args.jobs}.')
    log('The same seven candidates and fixed patient folds are used for all three branches.')
    outputs=[];settings=[];tuning=[];splits=[]
    context=ProcessPoolExecutor(max_workers=args.jobs,mp_context=multiprocessing.get_context('spawn'),initializer=initialize_worker) if args.jobs>1 else nullcontext(None)
    with threadpool_limits(limits=1),context as pool:
        for cohort,data in [('full_cohort',full),('concurrent',concurrent)]:
            predictions,ids,draws,a,b,c=fit_case(source,base,data,cohort,pool)
            outputs.append(export_case(base,data,cohort,predictions,ids,draws));settings.extend(a);tuning.extend(b);splits.extend(c)
    names=['summary','paired_contrasts','patient_scores','below_range_detection']
    tables={name:pd.concat([r[i] for r in outputs],ignore_index=True) for i,name in enumerate(names)}
    tables.update(fold_settings=pd.DataFrame(settings),inner_tuning=pd.DataFrame(tuning),split_audit=pd.DataFrame(splits),
        warning_records=pd.DataFrame(WARNING_ROWS,columns=['cohort','outer_fold','inner_fold','method','location','category','message']))
    for name,table in tables.items():table.to_csv(ROOT/f'35_{name}.csv',index=False)
    with pd.ExcelWriter(ROOT/'35_floor_encoding_results.xlsx',engine='openpyxl') as writer:
        for name,table in tables.items():table.to_excel(writer,sheet_name=name[:31],index=False)
    make_figure(tables['paired_contrasts'])
    for cohort in ['full_cohort','concurrent']:
        log('\n'+cohort+': patient-weighted MAE [95% conditional patient-bootstrap interval], dB')
        for r in tables['summary'].query('cohort==@cohort').itertuples(index=False):
            log(f'{r.method}: {r.patient_weighted_mae_db:.4f} [{r.ci95_low_db:.4f}, {r.ci95_high_db:.4f}]')
        log('Paired differences: first model minus comparator; negative favours first model.')
        for r in tables['paired_contrasts'].query('cohort==@cohort').itertuples(index=False):
            log(f'{r.model} minus {r.comparator}: {r.paired_difference_db:+.4f} [{r.ci95_low_db:+.4f}, {r.ci95_high_db:+.4f}] | lower/tied/higher={r.patients_lower}/{r.patients_tied}/{r.patients_higher}')
        for method in INPUTS:
            rows=tables['fold_settings'].query('cohort==@cohort and method==@method')
            log(f'{cohort} | {method} selected: '+', '.join(rows.selected_option))
        for r in tables['below_range_detection'].query('cohort==@cohort').itertuples(index=False):
            log(f'{r.method}: below-range proxy TP={r.tp}, FP={r.fp}, FN={r.fn}, TN={r.tn}')
    log(f'Warning records: {len(WARNING_ROWS)}; messages saved without suppressing them.')
    log('PASS: point exports reproduced patient MAEs and saved raw-encoding reference scores.')
    log('Only history predictors changed; all raw anchors, targets, image features and patient folds were retained.')
    log('This is an encoding sensitivity, not a censored-likelihood model or clinical validation.')
    log('Intervals remain conditional on fitted models/folds; no pipeline-refitting uncertainty was estimated.')
    log('Saved 35_* predictions, CSV/Excel tables, NPZ arrays, PDF/PNG figure and report. Earlier files preserved.')
    files=[ROOT/f'35_{name}.csv' for name in tables]
    files.extend(ROOT/f'35_{c}_oof_{kind}.{ext}' for c in ['full_cohort','concurrent'] for kind,ext in [('predictions','csv'),('arrays','npz')])
    files.extend([ROOT/'35_floor_encoding_results.xlsx',ROOT/'35_floor_encoding_contrasts.pdf',ROOT/'35_floor_encoding_contrasts.png'])
    STATUS.update(status='complete',completed_utc=datetime.now(timezone.utc).isoformat(),
        runtime=dict(python=platform.python_version(),numpy=np.__version__,sklearn=sklearn.__version__),
        output_hashes=[dict(file=p.name,bytes=p.stat().st_size,sha256=sha256(p)) for p in files])

if __name__=='__main__':
    try:main()
    except Exception as e:
        STATUS.update(status='failed',error=f'{type(e).__name__}: {e}');log('ERROR: '+STATUS['error']);raise
    finally:
        (ROOT/'35_floor_encoding_report.txt').write_text('\n'.join(LINES)+'\n',encoding='utf-8')
        write_json('35_floor_encoding_report.json',STATUS)
