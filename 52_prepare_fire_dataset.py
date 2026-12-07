"""Acquire the pinned full FIRE mirror and record registration-runtime readiness.

Run beside the completed Step 51 outputs:
    python 52_prepare_fire_dataset.py

The authors-hosted archive was unavailable during preparation. This step
explicitly uses Kaggle dataset version 1 as a mirror, not as proof of byte
identity to the authors' archive. It downloads approximately 457 MiB,
supports interrupted-download resumption, validates the ZIP before writing,
and preserves the existing 28-pair subset and previous study results.
No package is installed and no registration or forecasting model is fitted.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import csv
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from urllib.error import HTTPError
from urllib.parse import urlparse
from urllib.request import Request, urlopen
from zipfile import ZipFile

ROOT=Path(__file__).resolve().parent
PREFIX="52_fire_"
MIRROR_PAGE="https://www.kaggle.com/datasets/andrewmvd/fundus-image-registration"
MIRROR_URL="https://www.kaggle.com/api/v1/datasets/download/andrewmvd/fundus-image-registration?datasetVersionNumber=1"
AUTHORS_PAGE="https://projects.ics.forth.gr/cvrl/fire/"
AUTHORS_ARCHIVE="https://projects.ics.forth.gr/cvrl/fire/FIRE.7z"
UPSTREAM_REVISION="4b5e86c93faf0f85710a7de2d1928a3c50f10958"
MIRROR_BYTES=478814951
# Observed hash of Kaggle v1, after complete download/CRC extraction and
# 134-pair inventory verification. It is NOT an authors-published checksum.
MIRROR_SHA256="1dbeac908b2f4d1c3928e179c9181db90b0bc3d89180afddf5533080ff333a7a"
EXPECTED={"A":14,"P":49,"S":71}
OLD_IDS={*(f"A{i:02d}" for i in range(12,15)),*(f"P{i:02d}" for i in range(40,50)),*(f"S{i:02d}" for i in range(57,72))}
LINES=[]

def log(value):
    LINES.append(str(value));print(value,flush=True)

def require(condition,message):
    if not condition:raise ValueError(message)

def digest(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b""):h.update(block)
    return h.hexdigest()

def write_json(path,value):
    temporary=Path(str(path)+".tmp")
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    temporary.replace(path)

def write_csv(name,records,fields=None):
    require(records or fields is not None,"A table lacks its schema.")
    with (ROOT/(PREFIX+name+".csv")).open("w",encoding="utf-8",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=fields or list(records[0]));writer.writeheader();writer.writerows(records)

def verify_step51():
    path=ROOT/"51_registration_replacement_report.json"
    require(path.is_file(),"Missing completed Step 51 JSON report. Keep it beside this script.")
    report=json.loads(path.read_text(encoding="utf-8-sig"))
    require(report.get("status")=="audit_complete","Step 51 did not complete successfully.")
    require(report.get("grape_pairs")==80 and report.get("grape_patients")==48 and report.get("grape_photographs")==160,"Step 51 cohort or image count differs.")
    require(report.get("upstream",{}).get("revision_verified") and report["upstream"]["pinned_revision"]==UPSTREAM_REVISION,"EyeLiner source was not verified at the pinned revision.")
    protected={}
    for name,checksum in report["input_hashes"].items():
        require(Path(name).name==name and (ROOT/name).is_file() and digest(ROOT/name)==checksum,"A protected GRAPE input changed: "+name)
        protected[name]=checksum
    for name in ("fire_pair_metrics.csv","FIRE_source_SHA256.txt"):
        if (ROOT/name).is_file():protected[name]=digest(ROOT/name)
    return report,protected

def download_mirror(archive):
    archive=Path(archive)
    if archive.is_file():
        require(archive.stat().st_size==MIRROR_BYTES,"Existing archive size differs; preserve it and share the report.")
        checksum=digest(archive)
        require(MIRROR_SHA256 is None or checksum==MIRROR_SHA256,"Existing mirror archive checksum differs from the prepared copy.")
        log("Reusing the existing full-dataset mirror archive.")
        return dict(requested_url=MIRROR_URL,source_page=MIRROR_PAGE,dataset_version=1,sha256=checksum,bytes=archive.stat().st_size,reused=True)
    require(shutil.disk_usage(ROOT).free>1200*1024**2,"Less than 1.2 GiB free in the project drive; space is needed for the archive and extracted copy.")
    partial=archive.with_suffix(archive.suffix+".part")
    metadata_path=ROOT/(PREFIX+"download_checkpoint.json")
    previous={}
    if metadata_path.is_file():previous=json.loads(metadata_path.read_text(encoding="utf-8-sig"))
    if partial.exists():
        require(previous.get("requested_url")==MIRROR_URL,"An existing partial download lacks matching source metadata; preserve it.")
        require(partial.stat().st_size<=MIRROR_BYTES,"The partial download exceeds the pinned archive size.")
    started=time.perf_counter();last_print=0;attempts=0
    while not partial.exists() or partial.stat().st_size<MIRROR_BYTES:
        offset=partial.stat().st_size if partial.exists() else 0
        headers={"User-Agent":"GRAPE-registration-input-acquisition/1.0","Accept-Encoding":"identity","Cache-Control":"no-cache"}
        if offset:
            headers["Range"]=f"bytes={offset}-"
            validator=previous.get("etag") or previous.get("last_modified")
            if validator:headers["If-Range"]=validator
        log(f"Downloading full FIRE mirror: {offset/1024**2:.1f} / {MIRROR_BYTES/1024**2:.1f} MiB already saved.")
        request=Request(MIRROR_URL,headers=headers)
        with urlopen(request,timeout=45) as response:
            final_host=(urlparse(response.geturl()).hostname or "").lower()
            require(final_host=="www.kaggle.com" or final_host.endswith(".googleapis.com") or final_host.endswith(".kaggleusercontent.com"),"Unexpected mirror redirect host; no dataset was accepted.")
            require("text/html" not in response.headers.get("Content-Type","").lower(),"Download returned a web page, not the archive. Open the mirror page manually if it requests sign-in.")
            status=response.status;content_range=response.headers.get("Content-Range")
            if status==206:
                match=re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)",content_range or "")
                require(match is not None and int(match[1])==offset and int(match[3])==MIRROR_BYTES,"Partial-content coordinates differ from the requested archive.")
                mode="ab" if offset else "wb"
            else:
                require(status==200,"Unexpected HTTP download status.")
                length=response.headers.get("Content-Length")
                require(length is None or int(length)==MIRROR_BYTES,"The mirror version/size changed.")
                mode="wb";offset=0
            current=dict(requested_url=MIRROR_URL,source_page=MIRROR_PAGE,dataset_version=1,expected_bytes=MIRROR_BYTES,
                         etag=response.headers.get("ETag"),last_modified=response.headers.get("Last-Modified"),redirect_host=final_host,
                         first_started_utc=previous.get("first_started_utc",datetime.now(timezone.utc).isoformat()))
            write_json(metadata_path,current);previous=current
            with partial.open(mode) as handle:
                while True:
                    block=response.read(1024*1024)
                    if not block:break
                    handle.write(block)
                    require(handle.tell()<=MIRROR_BYTES,"Archive exceeded its pinned size.")
                    if time.perf_counter()-last_print>20:
                        log(f"Download saved: {handle.tell()/1024**2:.1f} MiB.");last_print=time.perf_counter()
                handle.flush();os.fsync(handle.fileno())
        attempts+=1
        require(attempts<=20,"Too many partial HTTP responses. Rerun the same command to resume.")
        require(partial.stat().st_size>offset,"The server returned no additional archive bytes.")
    require(partial.stat().st_size==MIRROR_BYTES,"Incomplete mirror download; rerun to resume.")
    with partial.open("rb") as stream:require(stream.read(4)==b"PK\x03\x04","Downloaded file is not a ZIP archive.")
    checksum=digest(partial)
    require(MIRROR_SHA256 is None or checksum==MIRROR_SHA256,"Mirror SHA-256 differs from the preparation copy; no extraction occurred.")
    partial.replace(archive)
    log(f"Complete archive saved: {archive.name}; SHA-256 {checksum}.")
    return dict(requested_url=MIRROR_URL,source_page=MIRROR_PAGE,dataset_version=1,sha256=checksum,bytes=archive.stat().st_size,
                reused=False,redirect_host=previous.get("redirect_host"),seconds=time.perf_counter()-started)

def validate_zip_members(archive):
    with ZipFile(archive) as source:
        names=[];seen=set();uncompressed=0
        for member in source.infolist():
            normalized=member.filename.replace("\\","/")
            path=PurePosixPath(normalized)
            require(not path.is_absolute() and not PureWindowsPath(normalized).drive and ".." not in path.parts,"Unsafe archive member path.")
            require(not stat.S_ISLNK(member.external_attr>>16),"Archive contains a symbolic link.")
            if not member.is_dir():
                folded=normalized.casefold()
                require(folded not in seen,"Archive has duplicate/case-colliding paths.");seen.add(folded)
                names.append(normalized);uncompressed+=member.file_size
        require(100<len(names)<2000 and uncompressed<2*1024**3,"Unexpected archive contents or expanded size.")
    return names,uncompressed

def extract_mirror(archive,acquisition):
    destination=ROOT/"FIRE_full_mirror"
    names,uncompressed=validate_zip_members(archive)
    if destination.exists():
        marker=destination/"52_SOURCE.json"
        require(marker.is_file(),"FIRE_full_mirror exists without this step's source marker; it was not overwritten.")
        saved=json.loads(marker.read_text())
        require(saved.get("archive_sha256")==acquisition["sha256"],"Existing extracted data refer to a different archive; they were preserved.")
        log("Reusing the existing extracted mirror; all inputs are checked again.")
        return destination
    require(shutil.disk_usage(ROOT).free>uncompressed+200*1024**2,"Insufficient space for the extracted dataset.")
    log(f"Extracting {len(names)} archive members after path checks.")
    with tempfile.TemporaryDirectory(prefix="52_fire_extract_",dir=ROOT) as temporary:
        stage=Path(temporary)
        with ZipFile(archive) as source:source.extractall(stage)  # ZipFile verifies CRC while each member is read.
        roots=[p.parent for p in stage.rglob("Images") if p.is_dir() and (p.parent/"Ground Truth").is_dir()]
        require(len(roots)==1,"The full mirror lacks one unambiguous Images/Ground Truth root.")
        root=roots[0]
        write_json(root/"52_SOURCE.json",dict(source_type="public_full_dataset_mirror",source_page=MIRROR_PAGE,dataset_version=1,
                   archive_sha256=acquisition["sha256"],archive_bytes=acquisition["bytes"],authors_archive_byte_identity_verified=False,
                   original_dataset_page=AUTHORS_PAGE,original_dataset_doi="10.35119/maio.v1i4.42"))
        shutil.move(str(root),str(destination))
    return destination

def canonical_id(name):
    match=re.fullmatch(r"control_points_([APS])(\d+)_1_2\.txt",name,re.I)
    return match[1].upper()+f"{int(match[2]):02d}" if match else None

def components(pairs):
    parents={p["pair_id"]:p["pair_id"] for p in pairs};owner={}
    def find(key):
        while parents[key]!=key:parents[key]=parents[parents[key]];key=parents[key]
        return key
    def unite(a,b):
        a,b=find(a),find(b)
        if a!=b:parents[max(a,b)]=min(a,b)
    for pair in pairs:
        for column in ("fixed_decoded_sha256","moving_decoded_sha256"):
            key=pair[column]
            if key in owner:unite(pair["pair_id"],owner[key])
            else:owner[key]=pair["pair_id"]
    groups=defaultdict(list)
    for pair in pairs:groups[find(pair["pair_id"])].append(pair["pair_id"])
    result=[]
    for index,ids in enumerate(sorted(groups.values(),key=min),1):
        exposed=bool(set(ids)&OLD_IDS)
        for identifier in sorted(ids):result.append(dict(pair_id=identifier,image_component=index,pairs_in_component=len(ids),
                  pair_identifier_previously_examined=identifier in OLD_IDS,component_contains_previously_examined_pair=exposed))
    return result

def inventory_dataset(folder):
    from PIL import Image
    gt=folder/"Ground Truth";images=folder/"Images"
    refs=sorted(gt.glob("control_points_*.txt"));pairs=[];photographs={};categories=Counter()
    expected_ids={category+f"{i:02d}" for category,n in EXPECTED.items() for i in range(1,n+1)}
    require({canonical_id(p.name) for p in refs}==expected_ids,"The mirror does not contain the complete 134-pair reference set.")
    for index,reference in enumerate(refs,1):
        identifier=canonical_id(reference.name);prefix=reference.name[len("control_points_"):-len("_1_2.txt")]
        paths=[images/f"{prefix}_{view}.jpg" for view in (1,2)]
        for path in paths:
            require(path.is_file(),"Missing full-mirror photograph: "+path.name)
            if path.name not in photographs:
                with Image.open(path) as im:
                    im.load();size=im.size;rgb=im.convert("RGB");raw=rgb.tobytes()
                require(size==(2912,2912),"Image dimensions differ from the native FIRE specification: "+path.name)
                photographs[path.name]=dict(filename=path.name,width=size[0],height=size[1],file_sha256=digest(path),
                      decoded_sha256=hashlib.sha256(str(size).encode()+raw).hexdigest(),bytes=path.stat().st_size)
        points=[]
        for line in reference.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():continue
            values=list(map(float,line.split()))
            require(len(values)==4 and all(math.isfinite(x) for x in values),"Malformed reference coordinates: "+reference.name)
            points.append(values)
        require(len(points)==10,"A FIRE pair lacks ten reference point pairs: "+reference.name)
        within=all(0<=x<=2912 for row in points for x in row)
        require(within or identifier=="P37","Out-of-range reference coordinates: "+reference.name)
        pair=dict(pair_id=identifier,category=identifier[0],fixed_image=paths[0].relative_to(ROOT).as_posix(),moving_image=paths[1].relative_to(ROOT).as_posix(),
             reference_file=reference.relative_to(ROOT).as_posix(),reference_sha256=digest(reference),reference_points=len(points),
             fixed_decoded_sha256=photographs[paths[0].name]["decoded_sha256"],moving_decoded_sha256=photographs[paths[1].name]["decoded_sha256"],
             coordinates_within_image_bounds=within,known_P37_reference_concern=identifier=="P37")
        pairs.append(pair);categories[identifier[0]]+=1
        if index%25==0 or index==len(refs):log(f"Verified full-mirror image/reference inputs: {index}/{len(refs)} pairs.")
    require(dict(categories)==EXPECTED and len(photographs)==268,"Unexpected full FIRE category or filename counts.")
    overlap=components(pairs)
    write_csv("pairs",pairs);write_csv("photographs",list(photographs.values()));write_csv("image_components",overlap)
    files=[dict(dataset_relative_path=p.relative_to(folder).as_posix(),bytes=p.stat().st_size,sha256=digest(p)) for p in sorted(folder.rglob("*")) if p.is_file()]
    write_csv("source_files",files)
    count=len({p["decoded_sha256"] for p in photographs.values()})
    log(f"Full FIRE mirror: {len(pairs)} pairs, {len(photographs)} photograph filenames, {count} distinct decoded photographs.")
    log("The source article reported 129 retinal images. That count and this exact-pixel uniqueness count are retained separately; their correspondence has not been resolved.")
    log(f"Category counts: {dict(categories)}; reference point pairs: {sum(p['reference_points'] for p in pairs)}.")
    log("P37 is retained and flagged for its reported reference concern; no reference exclusion was hidden.")
    log("Shared-image components are overlap units, not independently verified patient identifiers.")
    return dict(pair_count=len(pairs),image_filenames=len(photographs),distinct_decoded_photographs=count,article_reported_images=129,
                distinct_file_hashes=len({p["file_sha256"] for p in photographs.values()}),article_to_pixel_uniqueness_correspondence_resolved=False,categories=dict(categories),reference_point_pairs=1340,
                image_components=len({p["image_component"] for p in overlap}),components_containing_previous_pairs=len({p["image_component"] for p in overlap if p["component_contains_previously_examined_pair"]}),
                all_reference_files_ten_points=True,known_reference_issue="P37 retained and flagged",native_image_size=[2912,2912],dataset_folder=folder.name)

def runtime_report(step51):
    env=step51.get("environment",{}).copy();launcher=shutil.which("py");installed=[]
    if os.name=="nt" and launcher:
        try:
            result=subprocess.run([launcher,"-0p"],capture_output=True,text=True,timeout=20)
            labels=re.findall(r"-(?:V:)?(3\.\d+)",result.stdout+"\n"+result.stderr)
            installed=sorted(set(labels),key=lambda x:tuple(map(int,x.split('.'))))
        except (OSError,subprocess.TimeoutExpired):pass
    env.update(installed_windows_python_versions=installed,python_launcher_available=launcher is not None,environment_created=False,packages_installed_by_step52=False)
    log("Current Python: "+str(env.get("python","not recorded")))
    log("CUDA available: "+str(env.get("cuda_available","not recorded"))+"; GPU: "+str(env.get("gpu_name","not recorded")))
    if env.get("gpu_memory_gib") is not None:log(f"Reported GPU memory: {env['gpu_memory_gib']:.2f} GiB.")
    log("Installed Python versions reported by the Windows launcher: "+(", ".join(installed) or "none detected"))
    log("Current forecasting packages and interpreter were preserved. Runtime installation awaits these hardware/version details.")
    return env

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",type=Path,help="Use an already downloaded copy of this exact mirror ZIP.")
    args=parser.parse_args()
    log("STEP 52: full FIRE mirror acquisition, input validation and runtime details")
    report=dict(started_utc=datetime.now(timezone.utc).isoformat(),status="started",script_sha256=digest(Path(__file__)),registration_fitted=False,
                clinical_validation_produced=False,source_type="explicit_public_mirror",authors_archive_byte_identity_verified=False)
    protected={}
    try:
        step51,protected=verify_step51()
        report["runtime"]=runtime_report(step51)
        log("Source: Kaggle full FIRE mirror, dataset version 1. This is separate from the original 28-pair derivative subset.")
        log("The authors' old archive URL was unavailable during preparation; authors-archive byte identity is not claimed.")
        archive=args.archive.resolve() if args.archive else ROOT/"52_FIRE_full_mirror_v1.zip"
        if args.archive:
            require(archive.is_file() and archive.stat().st_size==MIRROR_BYTES,"The supplied mirror archive is missing or has a different size.")
            checksum=digest(archive);require(MIRROR_SHA256 is None or checksum==MIRROR_SHA256,"The supplied mirror archive checksum differs.")
            acquisition=dict(requested_url=MIRROR_URL,source_page=MIRROR_PAGE,dataset_version=1,sha256=checksum,bytes=archive.stat().st_size,reused=True)
        else:acquisition=download_mirror(archive)
        report["acquisition"]=acquisition
        folder=extract_mirror(archive,acquisition);report["inventory"]=inventory_dataset(folder)
        require(all(digest(ROOT/name)==old for name,old in protected.items()),"A protected earlier input changed.")
        report.update(status="complete",protected_inputs_unchanged=True)
        log("Completed acquisition and input checks. Earlier GRAPE and 28-pair FIRE results were preserved.")
        log("No registration score, uncertainty calibration, contour-change map or clinical result was produced.")
        log("Share 52_fire_report.txt before installing the separate model environment.")
    except KeyboardInterrupt:
        report.update(status="interrupted",partial_download_preserved=True);log("Stopped with partial download preserved. Rerun the same command to resume.")
    except Exception as exc:
        report.update(status="error",error_type=type(exc).__name__,error=str(exc));log(f"STOP: {type(exc).__name__}: {exc}")
        log("The partial archive and earlier results were preserved. Share this report rather than replacing datasets or disabling verification.")
    finally:
        report["finished_utc"]=datetime.now(timezone.utc).isoformat()
        write_json(ROOT/(PREFIX+"report.json"),report)
        (ROOT/(PREFIX+"report.txt")).write_text("\n".join(LINES)+"\n",encoding="utf-8")
    if report["status"]!="complete":raise SystemExit(1)

if __name__=="__main__":main()
