"""Audit inputs for a separate EyeLiner registration-replacement experiment.

Run beside the existing GRAPE outputs:
    python 51_audit_registration_replacement.py --fetch-upstream

This audit fits no model, installs no packages, reads no visit-4 outcomes,
and replaces none of the previous registration/contour results. Optional
fetching clones only the official, pinned EyeLiner source into a new folder.
All generated reports/manifests are saved beside this file.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import csv
import hashlib
from importlib import metadata, util
import json
import math
from pathlib import Path
import platform
import re
import subprocess
import sys
from zipfile import ZipFile

ROOT=Path(__file__).resolve().parent
UPSTREAM="https://github.com/QTIM-Lab/EyeLiner.git"
REVISION="4b5e86c93faf0f85710a7de2d1928a3c50f10958"
SOURCE_FOLDER="51_eyeliner_upstream"
PREFIX="51_registration_replacement_"
LINES=[]

def log(value):
    LINES.append(str(value));print(value,flush=True)

def require(condition,message):
    if not condition:raise ValueError(message)

def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b""):h.update(block)
    return h.hexdigest()

def rows(path):
    with Path(path).open(encoding="utf-8-sig",newline="") as handle:
        return list(csv.DictReader(handle))

def write_csv(name,records,fields):
    with (ROOT/(PREFIX+name+".csv")).open("w",encoding="utf-8",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=fields);writer.writeheader();writer.writerows(records)

def safe_reference(reference):
    require("::" in reference,"A GRAPE photograph lacks its archive/member reference.")
    archive,member=reference.split("::",1)
    require(Path(archive).name==archive and archive.lower().endswith(".zip"),"Unexpected archive path.")
    require(not member.startswith(("/","\\")) and ".." not in member.replace("\\","/").split("/"),"Unsafe member reference.")
    return archive,member

def check_pairs():
    path=ROOT/"18_longitudinal_fundus_pairs.csv"
    require(path.is_file(),"Missing 18_longitudinal_fundus_pairs.csv; retain the Step 18 audit first.")
    pairs=rows(path)
    required={"patient_id","eye","fold","early_visit","late_visit","early_full","late_full"}
    require(len(pairs)==80 and required<=set(pairs[0]),"Expected the original 80 longitudinal pairs and Step 18 columns.")
    keys=[(int(p["patient_id"]),p["eye"]) for p in pairs]
    require(len(set(keys))==80 and len({p for p,_ in keys})==48,"Longitudinal eye/patient keys differ from the original audit.")
    folds={int(p["patient_id"]):set() for p in pairs}
    for p in pairs:
        folds[int(p["patient_id"])].add(int(p["fold"]))
        require(1<=int(p["early_visit"])<int(p["late_visit"])<=3,"An image is outside the visit 1--3 landmark.")
        require(p["early_full"]!=p["late_full"],"A pair repeats the same photograph reference.")
        safe_reference(p["early_full"]);safe_reference(p["late_full"])
    require(all(len(f)==1 and next(iter(f)) in range(1,6) for f in folds.values()),"A biological patient spans folds.")
    old_path=ROOT/"19_fundus_registration_qc.csv"
    require(old_path.is_file(),"Missing original Step 19 QC table.")
    old=rows(old_path)
    lookup={(int(p["patient_id"]),p["eye"]):p for p in old}
    require(len(old)==80 and set(lookup)==set(keys),"Old QC keys differ from the 80 candidate pairs.")
    statuses=Counter(p["status"] for p in old)
    require(statuses=={"pass":64,"insufficient_matches":10,"review":6},"Original registration outcomes changed.")
    log("GRAPE: 80 pairs / 48 patients verified; original QC: 64 pass, 10 insufficient matches, 6 review.")
    log("Replacement evaluation retains all 80 candidates, including the 16 earlier failures/reviews.")
    return pairs,lookup

def photograph_inventory(pairs):
    from PIL import Image
    import io
    references=sorted({p[field] for p in pairs for field in ("early_full","late_full")})
    inventory=[];archives={}
    try:
        for reference in references:
            archive,member=safe_reference(reference)
            if archive not in archives:
                require((ROOT/archive).is_file(),"Missing original photograph archive: "+archive)
                archives[archive]=ZipFile(ROOT/archive)
            raw=archives[archive].read(member)
            with Image.open(io.BytesIO(raw)) as image:
                image.load();width,height=image.size;mode=image.mode
            require(width>0 and height>0,"Invalid image dimensions.")
            inventory.append(dict(reference=reference,sha256=hashlib.sha256(raw).hexdigest(),width=width,height=height,mode=mode,
                                  vessel_mask="",vessel_mask_status="not_assumed_or_generated"))
    finally:
        for archive in archives.values():archive.close()
    write_csv("grape_photographs",inventory,["reference","sha256","width","height","mode","vessel_mask","vessel_mask_status"])
    log(f"Original GRAPE photographs decoded and fingerprinted: {len(inventory)}.")
    log("The vessel-mask column is an input manifest, not a graded or segmented result. No vessel mask was invented.")
    return inventory

def upstream_source(fetch):
    destination=ROOT/SOURCE_FOLDER
    info=dict(repository=UPSTREAM,pinned_revision=REVISION,available=False,revision_verified=False)
    if not destination.exists() and fetch:
        result=subprocess.run(["git","clone","--no-checkout",UPSTREAM,str(destination)],capture_output=True,text=True,timeout=180)
        require(result.returncode==0,"Official source clone failed. No model installation or registration was attempted.")
        result=subprocess.run(["git","-C",str(destination),"checkout","--detach",REVISION],capture_output=True,text=True,timeout=60)
        require(result.returncode==0,"Could not select the pinned upstream revision.")
    if not destination.exists():
        log("Pinned EyeLiner source is absent; --fetch-upstream downloads source only.");return info
    result=subprocess.run(["git","-C",str(destination),"rev-parse","HEAD"],capture_output=True,text=True,timeout=30)
    require(result.returncode==0 and result.stdout.strip()==REVISION,"Existing EyeLiner folder differs from the pinned revision; it was not overwritten.")
    result=subprocess.run(["git","-C",str(destination),"status","--porcelain"],capture_output=True,text=True,timeout=30)
    require(result.returncode==0 and not result.stdout.strip(),"The upstream source tree has local modifications; preserve it for inspection.")
    info.update(available=True,revision_verified=True,source_files={p:sha(destination/p) for p in ("README.md","pyproject.toml","src/eyeliner.py") if (destination/p).is_file()})
    log("Official EyeLiner source verified at "+REVISION+"; no package was installed.")
    return info

def environment():
    versions={}
    for package in ("torch","torchvision","numpy","opencv-python","Pillow","kornia","monai","eyeliner"):
        try:versions[package]=metadata.version(package)
        except metadata.PackageNotFoundError:versions[package]="not installed"
    info=dict(python=platform.python_version(),packages=versions,cuda_checked=False)
    if util.find_spec("torch") is not None:
        try:
            import torch
            info.update(cuda_checked=True,cuda_available=bool(torch.cuda.is_available()),torch_cuda_version=torch.version.cuda)
            if info["cuda_available"]:
                info["gpu_name"]=torch.cuda.get_device_name(0)
                info["gpu_memory_gib"]=torch.cuda.get_device_properties(0).total_memory/2**30
        except Exception as exc:info["torch_import_error_type"]=type(exc).__name__
    log("Installed Python: "+info["python"]+"; package versions saved.")
    log("The pinned upstream project specified NumPy ^1.26.4 and Python ^3.10. Do not downgrade the existing forecasting environment to satisfy it.")
    log("Source availability does not establish that the published pipeline and its segmentation dependencies are runnable in this environment.")
    return info

def pair_id(name):
    match=re.fullmatch(r"control_points_([APS])(\d+)_1_2\.txt",name,re.I)
    return match[1].upper()+f"{int(match[2]):02d}" if match else None

def inspect_fire():
    from PIL import Image
    candidates=[]
    for folder in (ROOT/"FIRE_official",ROOT/"fire_official",ROOT/"FIRE",ROOT/"FIRE Dataset"):
        if folder.is_dir():
            candidates.append(folder)
            candidates.extend(p for p in folder.iterdir() if p.is_dir())
    found=[]
    for folder in candidates:
        if (folder/"Images").is_dir() and (folder/"Ground Truth").is_dir() and folder not in found:found.append(folder)
    if not found:
        old=ROOT/"fire"/"gt_kps"
        count=len(list(old.glob("control_points_*.txt"))) if old.is_dir() else 0
        log(f"Official-layout FIRE inputs not found. Existing derivative-layout reference files: {count}.")
        log("The earlier GPOreg subset is not substituted for the complete official FIRE input.")
        return dict(official_layout_available=False,derivative_reference_files=count,official_source="https://projects.ics.forth.gr/cvrl/fire/")
    require(len(found)==1,"Several official-layout FIRE folders were found. Specify one unambiguously before fitting.")
    folder=found[0];inventory=[];categories=Counter();fingerprints=set()
    for ground_truth in sorted((folder/"Ground Truth").glob("control_points_*.txt")):
        identifier=pair_id(ground_truth.name)
        if identifier is None:continue
        prefix=ground_truth.name[len("control_points_"):-len("_1_2.txt")]
        images=[]
        for view in (1,2):
            path=folder/"Images"/f"{prefix}_{view}.jpg"
            require(path.is_file(),"Missing FIRE photograph: "+path.name)
            with Image.open(path) as image:
                image.load();size=image.size
                raw=image.convert("RGB").tobytes()
            decoded_sha=hashlib.sha256(str(size).encode()+raw).hexdigest();fingerprints.add(decoded_sha)
            images.append((path,size,decoded_sha))
        points=[]
        for line in ground_truth.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():continue
            values=list(map(float,line.split()))
            require(len(values)==4 and all(math.isfinite(x) for x in values),"Malformed FIRE reference file: "+ground_truth.name)
            points.append(values)
        require(len(points)==10,"FIRE reference count is not ten: "+ground_truth.name)
        # Only audit coordinate ranges here. A base-zero/base-one convention is
        # not inferred from their extrema and no transform is fitted or scored.
        inventory.append(dict(pair_id=identifier,category=identifier[0],fixed_image=str(images[0][0].relative_to(ROOT)),moving_image=str(images[1][0].relative_to(ROOT)),
                              fixed_width=images[0][1][0],fixed_height=images[0][1][1],moving_width=images[1][1][0],moving_height=images[1][1][1],
                              fixed_decoded_sha256=images[0][2],moving_decoded_sha256=images[1][2],reference_sha256=sha(ground_truth),reference_points=len(points),
                              coordinate_min=min(min(p) for p in points),coordinate_max=max(max(p) for p in points)))
        categories[identifier[0]]+=1
    if inventory:write_csv("official_fire_inventory",inventory,list(inventory[0]))
    expected={"A":14,"P":49,"S":71}
    complete=dict(categories)==expected and len(inventory)==134
    log(f"Official-layout FIRE: {len(inventory)} pairs; categories {dict(categories)}; complete expected counts={complete}.")
    log("Folder layout and count checks do not by themselves establish byte identity to the authors' original archive.")
    log("FIRE field-of-view masks are not retinal-vessel segmentations.")
    return dict(official_layout_available=True,complete_expected_pair_counts=complete,pairs=len(inventory),categories=dict(categories),unique_decoded_images=len(fingerprints),source_archive_sha256_verified=False)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch-upstream",action="store_true",help="Clone only the official pinned EyeLiner source into a new project subfolder; install nothing.")
    args=parser.parse_args()
    log("STEP 51: registration replacement input and environment audit")
    report=dict(started_utc=datetime.now(timezone.utc).isoformat(),status="started",script_sha256=sha(Path(__file__)),registration_fitted=False,outcomes_read=False)
    try:
        pairs,old=check_pairs();photos=photograph_inventory(pairs)
        report.update(grape_pairs=len(pairs),grape_patients=48,grape_photographs=len(photos),input_hashes={name:sha(ROOT/name) for name in ("18_longitudinal_fundus_pairs.csv","19_fundus_registration_qc.csv")})
        report["upstream"]=upstream_source(args.fetch_upstream)
        report["environment"]=environment();report["fire"]=inspect_fire()
        plan=dict(scope="Separate technical replacement experiment; no clinical-validation claim",all_grape_candidates=80,
                  method="Published EyeLiner, with fixed source/weights and documented vessel preprocessing before evaluation",
                  primary_transform="Affine; nonrigid TPS considered separately because local warping can alter the contour-change signal",
                  reference_separation="No manual FIRE reference coordinates enter transform fitting or parameter selection",
                  comparators=["Identity","Original frozen SIFT similarity","Published replacement with frozen preprocessing"],
                  scoring="Native-coordinate per-pair mean TRE and AUC@25; failures retained; category A/P/S summaries",
                  dependence="Shared decoded-image connected components must be identified before any calibration/test split; these are not verified patient IDs",
                  uncertainty="Landmark-resampling spread alone is not a calibrated interval; independent reference-error coverage and residual error must be assessed on held-out image components",
                  contour_preservation="Apply no-change and injected local structural-change controls before interpreting measured disc/cup displacement",
                  stopping_rule="No replacement is called validated merely because it was published or aligns an attractive example",
                  completion="This audit produces no registration result, new contour map, uncertainty calibration or clinical validation")
        (ROOT/(PREFIX+"plan.json")).write_text(json.dumps(plan,indent=2)+"\n",encoding="utf-8")
        report["status"]="audit_complete"
        log("Audit complete. No registration model was run and no previous result or manuscript was changed.")
        log("Share this report before choosing the isolated runtime, vessel segmentation and full reference-scored comparison.")
    except Exception as exc:
        report.update(status="input_or_environment_error",error_type=type(exc).__name__,error=str(exc));log(f"STOP: {type(exc).__name__}: {exc}")
    finally:
        report["finished_utc"]=datetime.now(timezone.utc).isoformat()
        (ROOT/(PREFIX+"report.json")).write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
        (ROOT/(PREFIX+"report.txt")).write_text("\n".join(LINES)+"\n",encoding="utf-8")
    if report["status"]!="audit_complete":raise SystemExit(1)

if __name__=="__main__":main()
