"""Calibrate a left-censored Gaussian ridge implementation for GRAPE.

This is an implementation and runtime probe, not a new forecasting result.
Run beside the existing Step 29/31/32 files: python 43_calibrate_censored_ridge.py --jobs 4
All new files use prefix 43_. No earlier results or manuscript are edited.
"""
from __future__ import annotations
import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import multiprocessing
from pathlib import Path
import platform
import time
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import log_ndtr, ndtr
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
SHA32 = "cfe2b52bcbab2f31063b4fa35da177f7e34921d0f1cce9fe1f00e668bcc22308"
VF = [f"vf_{j:02d}" for j in range(61) if j not in (21,32)]
PROBES = ("vf_00", "vf_30", "vf_60")
BRANCHES = ("perimetry_metadata", "full_imagenet_center_crop", "roi_imagenet_center_crop")
PENALTIES = np.r_[np.inf, np.power(10., np.arange(8,-5,-1,dtype=float))]
SIGMA_BOUNDS = (.5, 50.)
LOG2PI = float(np.log(2*np.pi))
GRAD_TOL = 2e-4
LINES = []


def require(condition, message):
    if not condition:
        raise ValueError(message)


def log(message):
    LINES.append(str(message))
    print(message, flush=True)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4*1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_file(name, value):
    (ROOT/name).write_text(json.dumps(value, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def penalty_name(penalty):
    return "intercept_only" if np.isinf(penalty) else f"{penalty:g}"


def patient_weights(patients):
    _, inverse, counts = np.unique(patients, return_inverse=True, return_counts=True)
    weights = 1./counts[inverse]
    return weights/weights.sum()


def objective(theta, design, anchor, actual, weights, ridge, sigma_scale):
    """Convex Tobit likelihood in (b, beta/sigma, sigma_scale/sigma).

    eta = anchor/sigma + b + design @ theta_features.
    Each negative target supplies only the event Y* < 0. Its stored
    numerical value is never used as a sensitivity or as an imputation.
    """
    inverse_sigma = theta[-1]/sigma_scale
    eta = anchor*inverse_sigma + theta[0] + design@theta[1:-1]
    measured = actual >= 0
    safe_actual = np.where(measured, actual, 0.)
    residual = safe_actual*inverse_sigma-eta
    cutoff = -eta
    log_probability = log_ndtr(cutoff)
    loss = np.where(measured, .5*residual**2+.5*LOG2PI-np.log(inverse_sigma), -log_probability)
    mills = np.exp(-.5*cutoff**2-.5*LOG2PI-log_probability)
    d_eta = np.where(measured, -residual, mills)
    d_precision = np.where(measured, residual*safe_actual-1./inverse_sigma, 0.) + d_eta*anchor
    gradient = np.r_[np.dot(weights,d_eta), design.T@(weights*d_eta)+ridge*theta[1:-1],
                     np.dot(weights,d_precision)/sigma_scale]
    value = float(weights@loss + .5*ridge*np.dot(theta[1:-1],theta[1:-1]))
    return value, gradient


def projected_gradient(theta, gradient, bounds):
    g = gradient.copy()
    for i,(low,high) in enumerate(bounds):
        if low is not None and theta[i] <= low+1e-9 and g[i] > 0:
            g[i] = 0.
        if high is not None and theta[i] >= high-1e-9 and g[i] < 0:
            g[i] = 0.
    return float(np.max(np.abs(g)))


def fit_censored(x, z, anchor_train, anchor_test, actual, patients, penalty,
                 warm=None, maxiter=3000):
    """Fit one location, receiving training outcomes only.

    x and z may be an exact orthogonal rotation of the original feature
    matrices. All positive singular directions are retained. This is not
    a choice of a small number of PCA components.
    """
    require(np.isfinite(actual).all() and (actual >= 0).any(), "No measurable training outcome.")
    weights = patient_weights(patients)
    measured = actual >= 0
    residual = actual[measured]-anchor_train[measured]
    sigma_scale = float(np.clip(np.sqrt(np.average(residual**2,weights=weights[measured])),1.,20.))
    if np.isinf(penalty):
        feature_scale = 1.
        design = np.empty((len(x),0))
        test_design = np.empty((len(z),0))
        ridge = 0.
    else:
        curvature = float(np.linalg.norm(np.sqrt(weights[:,None])*x,ord=2)**2) if x.shape[1] else 0.
        feature_scale = 1./np.sqrt(penalty+max(curvature,1e-10))
        design, test_design = x*feature_scale, z*feature_scale
        ridge = float(penalty*feature_scale**2)
    theta = np.zeros(design.shape[1]+2)
    theta[-1] = 1.
    theta[0] = float(np.average(residual,weights=weights[measured]))/sigma_scale
    if warm is not None:
        theta[0],theta[-1] = warm["intercept"],sigma_scale*warm["precision"]
        if not np.isinf(penalty) and len(warm["coefficient"]) == design.shape[1]:
            theta[1:-1] = warm["coefficient"]/feature_scale
    bounds = [(None,None)]*(len(theta)-1)+[(sigma_scale/SIGMA_BOUNDS[1],sigma_scale/SIGMA_BOUNDS[0])]
    theta[-1] = np.clip(theta[-1],bounds[-1][0],bounds[-1][1])
    arguments = (design,anchor_train,actual,weights,ridge,sigma_scale)
    started = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = minimize(objective,theta,args=arguments,jac=True,method="L-BFGS-B",bounds=bounds,
                          options=dict(maxiter=maxiter,maxls=60,ftol=1e-13,gtol=1e-8,maxcor=30))
    value, gradient = objective(result.x,*arguments)
    pgrad = projected_gradient(result.x,gradient,bounds)
    precision = float(result.x[-1]/sigma_scale)
    eta = anchor_test*precision + result.x[0] + test_design@result.x[1:-1]
    mean = eta/precision
    sigma = float(1./precision)
    probability = ndtr(-eta)
    require(np.isfinite(mean).all() and np.isfinite(sigma) and np.isfinite(probability).all(), "Nonfinite prediction.")
    require(((probability >= 0)&(probability <= 1)).all(), "Invalid below-range probability.")
    coefficient = result.x[1:-1]*feature_scale
    state = dict(intercept=float(result.x[0]),precision=precision,coefficient=coefficient)
    diagnostic = dict(penalty=penalty_name(penalty),objective=value,iterations=int(result.nit),
                      optimizer_success=bool(result.success),projected_gradient=pgrad,
                      accepted=bool(result.success and pgrad <= GRAD_TOL and not caught),
                      sigma_db=sigma,scale_at_bound=bool(abs(sigma-SIGMA_BOUNDS[0])<1e-6 or abs(sigma-SIGMA_BOUNDS[1])<1e-6),
                      seconds=time.perf_counter()-started,warning_count=len(caught),
                      warnings=" | ".join(str(w.message) for w in caught),message=str(result.message))
    return mean,sigma,probability,state,diagnostic


def exact_rotation(x,z):
    u,s,vt = np.linalg.svd(x,full_matrices=False)
    tolerance = np.finfo(float).eps*max(x.shape)*(s[0] if len(s) else 0.)
    keep = s > tolerance
    q = x@vt[keep].T
    r = z@vt[keep].T
    error = float(np.max(np.abs(q@q.T-x@x.T)))
    require(error < 1e-8*max(1.,float(np.max(np.abs(x@x.T)))), "Exact feature rotation changed the training Gram matrix.")
    return q,r,dict(original_features=x.shape[1],retained_training_rank=int(keep.sum()),gram_max_difference=error)


def verification_checks():
    rng = np.random.default_rng(20261207)
    x = rng.normal(size=(12,4))
    anchor = rng.uniform(0,20,size=12)
    actual = np.array([-1.,0.,4.,-1.,10.,20.,-1.,12.,7.,1.,25.,-1.])
    weights = np.arange(1.,13.);weights /= weights.sum()
    theta = np.r_[.2,rng.normal(0,.15,4),1.1]
    args = (x,anchor,actual,weights,.3,5.)
    value,gradient = objective(theta,*args)
    numerical = np.empty_like(theta)
    for j in range(len(theta)):
        step = 1e-6*max(1.,abs(theta[j]))
        plus,minus = theta.copy(),theta.copy()
        plus[j] += step;minus[j] -= step
        numerical[j] = (objective(plus,*args)[0]-objective(minus,*args)[0])/(2*step)
    gradient_error = float(np.max(np.abs(gradient-numerical)/np.maximum(1.,np.abs(numerical))))
    require(gradient_error < 1e-6,"Analytic likelihood gradient failed its finite-difference check.")
    recoded = actual.copy();recoded[recoded<0] = -999.
    other,other_gradient = objective(theta,x,anchor,recoded,weights,.3,5.)
    require(value == other and np.array_equal(gradient,other_gradient), "A below-range numerical code affected the likelihood.")
    x = rng.normal(size=(80,4));anchor = rng.uniform(12,20,size=80)
    actual = anchor+2.+x@np.array([1.,-.3,.4,.8])+rng.normal(0,2.,80)
    require((actual>=0).all(),"Uncensored implementation check accidentally contains censoring.")
    patients = np.repeat(np.arange(40),2)
    mean,sigma,_,_,fit = fit_censored(x,x,anchor,anchor,actual,patients,0.)
    design = np.column_stack([np.ones(80),x])
    closed = np.linalg.lstsq(design,actual-anchor,rcond=None)[0]
    reference = anchor+design@closed
    sigma_reference = float(np.sqrt(np.mean((actual-reference)**2)))
    mean_error = float(np.max(np.abs(mean-reference)))
    sigma_error = abs(sigma-sigma_reference)
    require(fit["accepted"] and mean_error < 2e-5 and sigma_error < 2e-5,
            "Uncensored limit failed to reproduce ordinary Gaussian regression.")
    # Check the numerically exact wide-feature rotation as well.
    x = rng.normal(size=(25,60));z = rng.normal(size=(8,60))
    q,r,rotation = exact_rotation(x,z)
    kernel_error = float(np.max(np.abs(r@q.T-z@x.T)))
    require(kernel_error < 1e-8,"Rotated test/train kernel does not reproduce all original feature directions.")
    return [dict(check="analytic_gradient",value=gradient_error,threshold=1e-6,passed=True),
            dict(check="negative_code_invariance",value=0.,threshold=0.,passed=True),
            dict(check="uncensored_mean_limit",value=mean_error,threshold=2e-5,passed=True),
            dict(check="uncensored_sigma_limit",value=sigma_error,threshold=2e-5,passed=True),
            dict(check="exact_training_gram",value=rotation["gram_max_difference"],threshold=1e-8,passed=True),
            dict(check="exact_test_training_kernel",value=kernel_error,threshold=1e-8,passed=True)]


def load_inputs():
    path = ROOT/"32_compare_protocol_forecasts.py"
    require(path.is_file() and sha256(path)==SHA32,"Step 32 source is missing or changed.")
    spec = importlib.util.spec_from_file_location("grape_censoring_input32",path)
    source = importlib.util.module_from_spec(spec);spec.loader.exec_module(source)
    base = source.load_base()
    data,hashes = source.load_inputs(base)
    report = json.loads((ROOT/"32_protocol_forecast_report.json").read_text(encoding="utf-8-sig"))
    require(report["status"]=="complete","Step 32 did not complete.")
    reference = ROOT/"32_full_cohort_oof_arrays.npz"
    expected = {r["file"]:r["sha256"] for r in report["output_hashes"]}
    require(sha256(reference)==expected.get(reference.name),"Saved Step 32 reference arrays changed.")
    with np.load(reference,allow_pickle=False) as arrays:
        require(list(zip(arrays["patient_id"].tolist(),arrays["eye"].tolist()))==data["keys"],"Reference eye order differs.")
        for old,new in (("fold","folds"),("visit3","last"),("visit4","actual")):
            require(np.array_equal(arrays[old],data[new]),f"Reference {old} differs.")
    history = data["numeric"][:,:177]
    require(np.array_equal(history.reshape(-1,3,59)[:,2],data["last"]),"History order differs.")
    require(set(np.unique(history[history<0])).issubset({-1.}),"Unexpected negative history codes.")
    require(set(np.unique(data["actual"][data["actual"]<0])).issubset({-1.}),"Unexpected negative target codes.")
    encoded = dict(data)
    encoded["numeric"] = np.column_stack([np.maximum(history,0.),(history<0).astype(float),data["numeric"][:,177:]])
    # This baseline anchor is explicitly a floor proxy, never an imputed target.
    encoded["last"] = np.maximum(data["last"],0.)
    return source,base,encoded,hashes


def split_audit(source,data):
    rows = []
    for cohort,case in (("full_cohort",data),("concurrent",source.subset(data,data["image_visit"]==3))):
        fold,patient,actual = (case[n] for n in ("folds","patients","actual"))
        for outer in range(1,6):
            for inner in (0,*[k for k in range(1,6) if k!=outer]):
                train = fold!=outer if inner==0 else (fold!=outer)&(fold!=inner)
                test = fold==outer if inner==0 else fold==inner
                require(not(set(patient[train])&set(patient[test])),"Patient overlap in a planned split.")
                for j,location in enumerate(VF):
                    rows.append(dict(cohort=cohort,outer_fold=outer,inner_fold=inner,location=location,
                        training_patients=len(set(patient[train])),validation_patients=len(set(patient[test])),
                        training_eyes=int(train.sum()),validation_eyes=int(test.sum()),patient_overlap=0,
                        training_below=int((actual[train,j]<0).sum()),training_measurable=int((actual[train,j]>=0).sum()),
                        validation_below=int((actual[test,j]<0).sum()),validation_measurable=int((actual[test,j]>=0).sum())))
    return pd.DataFrame(rows)


def worker_probe(task):
    x,z,anchor_train,anchor_test,actual,patients,branch,location = task
    records,predictions = [],[]
    warm = None
    with threadpool_limits(limits=1):
        for penalty in PENALTIES:
            mean,sigma,probability,warm,record = fit_censored(x,z,anchor_train,anchor_test,actual,patients,penalty,warm)
            records.append(dict(branch=branch,location=location,**record))
            predictions.append(np.column_stack([mean,np.full(len(mean),sigma),probability]))
    return branch,location,records,np.stack(predictions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs",type=int,default=4)
    parser.add_argument("--self-check-only",action="store_true",help="Numerical implementation checks only; no clinical inputs read.")
    args = parser.parse_args()
    require(args.jobs>=1,"Use a positive --jobs value.")
    started = time.perf_counter()
    report = dict(status="started",started_utc=datetime.now(timezone.utc).isoformat(),
                  scope="Implementation/runtime calibration, not a complete nested forecasting experiment")
    log("STEP 43: censored-Gaussian ridge calibration and outcome audit")
    try:
        with threadpool_limits(limits=1):
            checks = verification_checks()
        pd.DataFrame(checks).to_csv(ROOT/"43_numerical_checks.csv",index=False)
        log("PASS: analytic gradient, negative-code invariance, uncensored Gaussian limit and exact feature rotation.")
        if args.self_check_only:
            report.update(status="self_check_complete",checks=checks)
            log("Self-check only: generated numerical cases were implementation tests, not retinal observations or validation data.")
            return
        source,base,data,hashes = load_inputs()
        audit = split_audit(source,data)
        require((audit.training_measurable>0).all(),"A planned fit has no measurable target at a location.")
        audit.to_csv(ROOT/"43_split_location_audit.csv",index=False)
        plan = dict(created_before_clinical_fitting_utc=datetime.now(timezone.utc).isoformat(),
            script_sha256=sha256(Path(__file__)),step32_sha256=SHA32,input_hashes=hashes,
            probe=dict(outer_fold=1,inner_fold=2,locations=list(PROBES),branches=list(BRANCHES)),
            penalties=[penalty_name(p) for p in PENALTIES],sigma_bounds_db=list(SIGMA_BOUNDS),
            model="Y*=anchor_floor+intercept+X beta+Normal(0,sigma^2); -1 records event Y*<0, not an exact value",
            measured_likelihood="Gaussian density at the recorded nonnegative dB value; rounding is not separately modelled",
            censored_likelihood="Phi(-mu/sigma), evaluated using log_ndtr; censoring threshold fixed at 0 dB",
            reparameterization="eta=mu/sigma; inverse sigma positive; L2 penalty on beta/sigma, not unscaled beta",
            objective="patient-weighted mean negative log likelihood plus lambda/2 times squared standardized coefficient norm",
            weight="equal patient weight within each location, divided among eligible eyes; all target states retained",
            predictors="history floor plus below-range flags, shared timing/camera metadata; add all 1024 image features",
            anchor="max(visit3,0), a documented predictor floor proxy; visit4 is never imputed",
            exact_rotation="all nonzero training singular directions retained to compute the same L2 solution in the training row span",
            folds="unchanged original biological-patient groups; outer test patients absent from calibration",
            calibration_only=True,no_hyperparameter_selection=True,no_new_confidence_intervals=True,
            numerical_tests="Artificial arrays only for derivative/OLS algebra checks, never clinical validation",
            limitations=["Gaussian latent-response and 0-dB censoring assumptions","scale constrained to 0.5-50 dB",
                         "three locations and one inner split only","no clinical or external validation",
                         "no full out-of-fold or population performance estimate"],jobs=args.jobs,
            primary_source="https://doi.org/10.1038/s41597-023-02424-4")
        json_file("43_analysis_plan.json",plan)
        log(f"Verified full cohort: {len(data['keys'])} eyes / {len(set(data['patients']))} patients; 59 locations.")
        log(f"All visit4 states retained: measurable={int((data['actual']>=0).sum())}; below-range={int((data['actual']<0).sum())}.")
        log("Histories use floor plus flag; anchors use max(visit3,0); below-range targets contribute censoring events.")
        log("Assumed likelihood: left-censored Gaussian at 0 dB; this distributional assumption is not clinical validation.")
        train,test = (data["folds"]!=1)&(data["folds"]!=2),data["folds"]==2
        log(f"Probe: outer fold1 held out; inner fold2 validation; training={len(set(data['patients'][train]))} patients.")
        tasks,rotation_rows = [],[]
        with threadpool_limits(limits=1):
            for branch in BRANCHES:
                x,z,categories = base.design_pair(data,branch,train,test)
                q,r,rotation = exact_rotation(x,z)
                rotation_rows.append(dict(branch=branch,**rotation,camera_categories=" | ".join(categories)))
                for location in PROBES:
                    j = VF.index(location)
                    tasks.append((q,r,data["last"][train,j],data["last"][test,j],data["actual"][train,j],
                                  data["patients"][train],branch,location))
        serial_started = time.perf_counter()
        serial = {}
        for n,task in enumerate(tasks,1):
            branch,location,records,products = worker_probe(task)
            serial[(branch,location)] = (records,products)
            log(f"Serial calibration {n}/9 complete: {branch}, {location}, all 14 penalties.")
        serial_seconds = time.perf_counter()-serial_started
        parallel_started = time.perf_counter()
        parallel = {}
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=min(args.jobs,len(tasks)),mp_context=context) as pool:
            futures = [pool.submit(worker_probe,task) for task in tasks]
            for n,future in enumerate(as_completed(futures),1):
                branch,location,records,products = future.result()
                parallel[(branch,location)] = (records,products)
                log(f"Parallel calibration {n}/9 complete.")
        parallel_seconds = time.perf_counter()-parallel_started
        diagnostics,point_rows,replay = [],[],[]
        largest = 0.
        for key,(records,products) in serial.items():
            other_records,other_products = parallel[key]
            difference = float(np.max(np.abs(products-other_products)))
            largest = max(largest,difference)
            replay.append(dict(branch=key[0],location=key[1],max_prediction_difference=difference,
                               convergence_agreed=[r["accepted"] for r in records]==[r["accepted"] for r in other_records]))
            diagnostics.extend(dict(mode="serial",**r) for r in records)
            diagnostics.extend(dict(mode="parallel",**r) for r in other_records)
            j = VF.index(key[1])
            for k,penalty in enumerate(PENALTIES):
                for row,eye_index in enumerate(np.flatnonzero(test)):
                    point_rows.append(dict(branch=key[0],location=key[1],penalty=penalty_name(penalty),
                        patient_id=int(data["patients"][eye_index]),eye=data["keys"][eye_index][1],fold=2,
                        visit4_code=float(data["actual"][eye_index,j]),below_range=int(data["actual"][eye_index,j]<0),
                        gaussian_location_db=float(products[k,row,0]),sigma_db=float(products[k,row,1]),
                        probability_below=float(products[k,row,2])))
        tables = dict(numerical_checks=pd.DataFrame(checks),split_location_audit=audit,
                      probe_fits=pd.DataFrame(diagnostics),probe_predictions=pd.DataFrame(point_rows),
                      feature_rotation=pd.DataFrame(rotation_rows),serial_parallel=pd.DataFrame(replay))
        for name,table in tables.items():
            table.to_csv(ROOT/f"43_{name}.csv",index=False)
        with pd.ExcelWriter(ROOT/"43_censored_calibration.xlsx",engine="openpyxl") as writer:
            for name,table in tables.items():
                table.to_excel(writer,sheet_name=name[:31],index=False)
        np.savez_compressed(ROOT/"43_probe_predictions.npz",penalties=np.array([penalty_name(p) for p in PENALTIES]),
            patient_id=data["patients"][test],eye=np.array([data["keys"][i][1] for i in np.flatnonzero(test)]),
            **{f"{branch}_{location}":products for (branch,location),(_,products) in serial.items()})
        failed = int((~tables["probe_fits"].accepted).sum())
        bound = int(tables["probe_fits"].scale_at_bound.sum())
        parallel_ok = largest <= 1e-8 and all(r["convergence_agreed"] for r in replay)
        projected_serial_seconds = serial_seconds/9.*(3*59)*(5*4+5)
        report.update(status="complete" if failed==0 and parallel_ok else "needs_review",
                      fitted_probe_models=len(diagnostics),unaccepted_probe_models=failed,scale_bound_hits=bound,
                      scale_bounds_require_review=bool(bound),
                      maximum_serial_parallel_prediction_difference=largest,serial_parallel_passed=parallel_ok,
                      serial_seconds=serial_seconds,parallel_seconds=parallel_seconds,
                      rough_full_cohort_serial_minutes=projected_serial_seconds/60.,checks=checks,
                      runtime=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,
                                   scipy=__import__("scipy").__version__),input_hashes=hashes)
        log(f"Probe fits accepted: {len(diagnostics)-failed}/{len(diagnostics)}; scale-bound hits: {bound}.")
        if bound:
            log("Scale-bound fits were retained and flagged. Weakly regularized wide models can interpolate training outcomes;")
            log("the full experiment must report selected variance-bound hits and assess variance-floor sensitivity.")
        log(f"Serial/parallel maximum difference: {largest:.3g}; pass={parallel_ok}.")
        log(f"Serial nine-task path: {serial_seconds:.1f} s; parallel replay: {parallel_seconds:.1f} s.")
        log(f"Rough serial projection for full-cohort nested fitting: {projected_serial_seconds/60.:.1f} minutes.")
        log("Projection only: three locations and one inner split; actual full-run time and convergence can differ.")
        log("No penalties were selected for a scientific comparison. No full-cohort OOF result or new interval was produced.")
        log("The Gaussian/zero-threshold assumptions require sensitivity assessment; clinical/external validation remains separate.")
        log("Saved 43_* checks, split audit, probe fits/predictions, NPZ arrays, Excel workbook, plan and report.")
        log("Share this report before the complete censored-outcome experiment. Earlier results and manuscript were preserved.")
    except Exception as error:
        report.update(status="failed",error=f"{type(error).__name__}: {error}")
        log("ERROR: "+report["error"])
        raise
    finally:
        report["elapsed_seconds"] = time.perf_counter()-started
        json_file("43_censored_calibration_report.json",report)
        (ROOT/"43_censored_calibration_report.txt").write_text("\n".join(LINES)+"\n",encoding="utf-8")


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
