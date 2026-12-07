"""Reproduce GRAPE RETFound features, then test fixed preprocessing protocols.

Run beside the existing GRAPE files. Outputs use prefix 31_.
Uses the audited cached checkpoint without downloading model weights.
The same frozen CLS-token encoder is used in all three protocols.
No visit 4 outcomes are read and no prediction model is fitted here.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
from datetime import datetime, timezone
import csv
import hashlib
from importlib.metadata import version
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parent
MODEL = "bitfount/RETFound_MAE"
REVISION = "0f81b6df4222edacc026f9fab2aa81bc71ebb1cf"
WEIGHTS_SHA256 = "12ee276633be42dd87dd8c2536feaa57981e6d5384eb942d87e22b7ccc867b68"
META = ("patient_id", "eye", "fold", "image_visit", "image_lag_years")
VIEWS = {"full": "original_archive_member", "roi": "roi_archive_member"}
PROTOCOLS = {
    "reproduction": {"resize": "square_224", "mean": [0.5]*3, "std": [0.5]*3},
    "imagenet_norm": {"resize": "square_224", "mean": [0.485, 0.456, 0.406],
                      "std": [0.229, 0.224, 0.225]},
    "imagenet_center_crop": {"resize": "short_side_256_center_crop_224",
                             "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
}
audit = {"started_utc": datetime.now(timezone.utc).isoformat(), "status": "started",
         "model": MODEL, "checkpoint_revision": REVISION, "checkpoint_sha256": WEIGHTS_SHA256,
         "pooling": "CLS token with checkpoint's learned norm; unchanged across protocols",
         "reproduction_tolerance": {"rtol": 1e-4, "atol": 1e-4},
         "protocols": PROTOCOLS, "files": [], "outputs": {}, "baseline_checks": []}
lines = []


def log(value):
    lines.append(str(value))
    print(value, flush=True)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def file_record(path):
    return {"file": path.name, "bytes": path.stat().st_size, "sha256": sha256(path)}


def read_csv(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def load_inputs():
    names = ("30_retfound_protocol_audit.json", "11_grape_matched_images.csv",
             "12_grape_image_qc.csv", "05_patient_folds.csv", "13_grape_retfound_embeddings.npz")
    for name in names:
        require((ROOT / name).is_file(), f"Missing required input: {name}")
        audit["files"].append(file_record(ROOT / name))
    previous_audit = json.loads((ROOT / names[0]).read_text(encoding="utf-8-sig"))
    require(previous_audit.get("cached_revision") == REVISION, "Step 30 checkpoint revision differs.")
    require(previous_audit.get("checkpoint", {}).get("sha256") == WEIGHTS_SHA256,
            "Step 30 checkpoint hash differs or is missing.")
    require(all(previous_audit.get("upstream_code_checks", {}).values()) and
            len(previous_audit.get("upstream_code_checks", {})) == 6,
            "Step 30 upstream-source checks require review.")
    manifest = read_csv(names[1])
    keys = [(int(r["patient_id"]), r["eye"].strip().upper()) for r in manifest]
    require(len(keys) == len(set(keys)) == 163 and len({p for p, _ in keys}) == 91,
            "Expected the original 163-eye, 91-patient image cohort.")
    folds = read_csv(names[3])
    patient_fold = {int(r["patient_id"]): int(r["fold"]) for r in folds}
    require(len(folds) == len(patient_fold) == 91 and set(patient_fold.values()) == set(range(1, 6)),
            "Frozen patient-fold file differs.")
    qc = read_csv(names[2])
    qc_lookup = {(int(r["patient_id"]), r["eye"].strip().upper(), r["view"]): r for r in qc}
    require(len(qc) == len(qc_lookup) == 326, "Unexpected image QC keys.")
    with np.load(ROOT / names[4], allow_pickle=False) as source:
        old_keys = list(zip(source["patient_id"].tolist(), source["eye"].tolist()))
        require(len(old_keys) == len(set(old_keys)) == 163 and set(old_keys) == set(keys),
                "Saved RETFound eye keys differ.")
        index = {k: i for i, k in enumerate(old_keys)}
        order = [index[k] for k in keys]
        metadata = {name: source[name][order].copy() for name in META}
        previous = {view: source[view][order].copy() for view in VIEWS}
    for i, (key, row) in enumerate(zip(keys, manifest)):
        require(int(row["fold"]) == patient_fold[key[0]] == int(metadata["fold"][i]),
                "Patient folds disagree between files.")
        require(int(row["image_visit"]) == int(metadata["image_visit"][i]), "Image visit mismatch.")
        require(np.isclose(float(row["image_lag_years"]), metadata["image_lag_years"][i], rtol=0, atol=1e-10),
                "Image lag mismatch.")
        for view, column in VIEWS.items():
            q = qc_lookup[(*key, view)]
            require(not q["decode_error"] and f"{q['archive']}::{q['member']}" == row[column],
                    "Image manifest and QC records disagree.")
            archive_name, member = row[column].split("::", 1)
            require(Path(archive_name).name == archive_name and (ROOT / archive_name).is_file(),
                    f"Required photograph archive is missing: {archive_name}")
    for view in VIEWS:
        require(previous[view].shape == (163, 1024) and np.isfinite(previous[view]).all(),
                "Invalid saved feature matrix.")
    for archive_name in sorted({r[column].split("::", 1)[0] for r in manifest for column in VIEWS.values()}):
        audit["files"].append(file_record(ROOT / archive_name))
    audit["cohort"] = {"eyes": 163, "patients": 91,
                       "image_visits": {str(k): int(v) for k, v in Counter(metadata["image_visit"]).items()}}
    return manifest, metadata, previous


def differences(new, old):
    x, y = new.astype(np.float64), old.astype(np.float64)
    cosine = np.sum(x*y, axis=1) / (np.linalg.norm(x, axis=1)*np.linalg.norm(y, axis=1))
    cosine = np.clip(cosine, -1, 1)
    relative = np.linalg.norm(x-y, axis=1) / np.linalg.norm(y, axis=1)
    return cosine, relative


def save_features(name, features, metadata):
    path = ROOT / f"31_retfound_{name}.npz"
    np.savez_compressed(path, **metadata, **features,
                        protocol=np.array(name), checkpoint_revision=np.array(REVISION),
                        checkpoint_sha256=np.array(WEIGHTS_SHA256))
    audit["outputs"][name] = file_record(path)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=None)
    args = parser.parse_args()
    log("STEP 31: pinned RETFound reproduction and preprocessing sensitivity")
    manifest, metadata, previous = load_inputs()
    log("Input alignment: 163 eyes, 91 patients, original patient folds.")
    import torch
    import timm
    from huggingface_hub import hf_hub_download
    from PIL import Image
    from torchvision import transforms

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size = args.batch_size or (8 if device.type == "cuda" else 2)
    require(batch_size > 0, "Batch size must be positive.")
    audit["runtime"] = {name: version(name) for name in ("torch", "torchvision", "timm", "numpy", "huggingface_hub")}
    audit["runtime"].update(device=str(device), batch_size=batch_size,
                            gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                            matmul_precision=torch.get_float32_matmul_precision())
    config_path = Path(hf_hub_download(MODEL, "config.json", revision=REVISION, local_files_only=True))
    config = json.loads(config_path.read_text(encoding="utf-8-sig"))
    require(config.get("architecture") == "vit_large_patch16_224" and config.get("global_pool") == "token",
            "Cached model configuration changed.")
    weights = Path(hf_hub_download(MODEL, "pytorch_model.bin", revision=REVISION, local_files_only=True))
    log("Verifying the cached checkpoint SHA-256...")
    require(sha256(weights) == WEIGHTS_SHA256, "Cached checkpoint fails the Step 30 SHA-256 check.")
    log(f"Checkpoint verified: {REVISION}")
    try:
        state = torch.load(weights, map_location="cpu", weights_only=True, mmap=True)
    except RuntimeError as error:
        if "mmap" not in str(error).lower():
            raise
        state = torch.load(weights, map_location="cpu", weights_only=True)
    require(isinstance(state, dict) and "norm.weight" in state and "fc_norm.weight" not in state,
            "Unexpected checkpoint normalization keys.")
    require(set(k for k in state if k.startswith("head.")) == {"head.weight", "head.bias"},
            "Unexpected classifier keys.")
    state = {k: v for k, v in state.items() if not k.startswith("head.")}
    model = timm.create_model("vit_large_patch16_224", pretrained=False, num_classes=0,
                              global_pool="token")
    model.load_state_dict(state, strict=True, assign=True)
    require(isinstance(model.norm, torch.nn.LayerNorm) and model.norm.eps == 1e-6,
            "Unexpected encoder LayerNorm.")
    model.eval().requires_grad_(False).to(device)
    del state
    log(f"Encoder loaded strictly; CLS pooling; device={device}; batch size={batch_size}.")
    per_eye_rows = []

    with ExitStack() as stack, torch.inference_mode():
        archives = {}
        for protocol, settings in PROTOCOLS.items():
            resize = ([transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC, antialias=True)]
                      if settings["resize"] == "square_224" else
                      [transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC, antialias=True),
                       transforms.CenterCrop(224)])
            preprocess = transforms.Compose([*resize, transforms.ToTensor(),
                                              transforms.Normalize(settings["mean"], settings["std"])])
            features = {}
            for view, column in VIEWS.items():
                batches = []
                for start in range(0, len(manifest), batch_size):
                    tensors = []
                    for row in manifest[start:start+batch_size]:
                        archive_name, member = row[column].split("::", 1)
                        if archive_name not in archives:
                            archives[archive_name] = stack.enter_context(ZipFile(ROOT / archive_name))
                        with Image.open(io.BytesIO(archives[archive_name].read(member))) as image:
                            tensors.append(preprocess(image.convert("RGB")))
                    output = model(torch.stack(tensors).to(device))
                    require(output.ndim == 2 and output.shape[1] == 1024, "Unexpected encoder output.")
                    batches.append(output.float().cpu().numpy())
                    done = min(start+batch_size, len(manifest))
                    print(f"{protocol} | {view}: {done}/{len(manifest)}", flush=True)
                matrix = np.concatenate(batches, axis=0)
                require(matrix.shape == (163, 1024) and np.isfinite(matrix).all()
                        and (np.linalg.norm(matrix, axis=1) > 0).all(), "Invalid extracted features.")
                features[view] = matrix
            save_features(protocol, features, metadata)
            for view in VIEWS:
                matrix, reference = features[view], previous[view]
                cosine, relative = differences(matrix, reference)
                if protocol == "reproduction":
                    # A failed check stops extraction of alternative protocols.
                    # GPU rounding is allowed; substantial mismatches require review.
                    maximum = float(np.max(np.abs(matrix.astype(float)-reference.astype(float))))
                    matched = bool(np.allclose(matrix, reference, rtol=1e-4, atol=1e-4))
                    check = {"view": view, "matches_original": matched,
                             "max_absolute_error": maximum, "min_cosine": float(cosine.min()),
                             "max_relative_l2": float(relative.max())}
                    audit["baseline_checks"].append(check)
                    log(f"Reproduction {view}: matched={matched}; max_abs={maximum:.7g}; "
                        f"min_cosine={cosine.min():.9f}; max_relative_L2={relative.max():.7g}")
                else:
                    log(f"{protocol} {view}: median cosine versus original={np.median(cosine):.6f}; "
                        f"median relative L2={np.median(relative):.6f}")
                for i in range(163):
                    per_eye_rows.append([int(metadata["patient_id"][i]), str(metadata["eye"][i]),
                                         int(metadata["fold"][i]), protocol, view, float(cosine[i]), float(relative[i])])
            if protocol == "reproduction":
                require(all(c["matches_original"] for c in audit["baseline_checks"]),
                        "Old embeddings were not reproduced within tolerance. Stop and show the Step 31 report before proceeding.")

    csv_path = ROOT / "31_retfound_embedding_comparisons.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["patient_id", "eye", "fold", "protocol", "view", "cosine_vs_original", "relative_l2_vs_original"])
        writer.writerows(per_eye_rows)
    audit["comparison_csv"] = file_record(csv_path)
    require(sha256(ROOT / "13_grape_retfound_embeddings.npz") ==
            next(r["sha256"] for r in audit["files"] if r["file"] == "13_grape_retfound_embeddings.npz"),
            "Original embedding file changed during extraction.")
    audit["status"] = "complete"
    audit["completed_utc"] = datetime.now(timezone.utc).isoformat()
    log("Completed: three protocols, two views, 163 eyes per feature set.")
    log("Pooling remained fixed to CLS; average pooling was not evaluated in this comparison.")
    log("Embedding differences measure protocol sensitivity, not clinical retinal change.")
    log("Original Step 13 embeddings retained. No visit 4 outcomes were read.")
    log("Saved: 31_retfound_reproduction.npz, 31_retfound_imagenet_norm.npz,")
    log("31_retfound_imagenet_center_crop.npz, 31_retfound_embedding_comparisons.csv,")
    log("31_retfound_protocol_report.txt and 31_retfound_protocol_report.json")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        audit["status"] = "failed"
        audit["error"] = f"{type(error).__name__}: {error}"
        log("ERROR: " + audit["error"])
        raise
    finally:
        (ROOT / "31_retfound_protocol_report.txt").write_text("\n".join(lines)+"\n", encoding="utf-8")
        (ROOT / "31_retfound_protocol_report.json").write_text(json.dumps(audit, indent=2)+"\n", encoding="utf-8")
