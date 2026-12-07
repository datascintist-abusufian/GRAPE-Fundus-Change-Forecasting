"""Audit saved RETFound extraction and cached weights before changing features."""
import ast
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version, PackageNotFoundError
import json
from pathlib import Path
import re
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
MODEL = "bitfount/RETFound_MAE"
UPSTREAM = "2ac90ad33826911289bdfb403b6da63cf5bf9f99"
audit = {"time_utc": datetime.now(timezone.utc).isoformat(),
         "model": MODEL, "upstream_revision": UPSTREAM,
         "warnings": [], "files": [], "sources": {}}
lines = []


def log(message):
    lines.append(str(message))
    print(message, flush=True)


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def record(path):
    item = {"file": path.name, "bytes": path.stat().st_size,
            "sha256": sha256(path)}
    audit["files"].append(item)
    return item


def cached_file(filename, revision=None):
    try:
        from huggingface_hub import hf_hub_download
        options = {"repo_id": MODEL, "filename": filename,
                   "local_files_only": True}
        if revision:
            options["revision"] = revision
        return Path(hf_hub_download(**options))
    except Exception as error:
        audit["warnings"].append(
            f"Cache lookup {filename}: {type(error).__name__}")
        return None


def source_file(name, relative):
    url = (f"https://huggingface.co/open-eye/RETFound_MAE/resolve/"
           f"{UPSTREAM}/{relative}")
    log(f"Reading pinned upstream source: {relative}")
    destination = ROOT / f"30_upstream_{name}.txt"
    try:
        request = Request(url, headers={"User-Agent": "GRAPE-protocol-audit/1"})
        with urlopen(request, timeout=30) as response:
            data = response.read()
        text = data.decode("utf-8-sig")
        ast.parse(text)
        destination.write_bytes(data)
        audit["sources"][name] = {"url": url, **record(destination)}
        return text
    except Exception as error:
        audit["warnings"].append(f"Upstream {relative}: {type(error).__name__}: {error}")
        return ""


def inspect_checkpoint(path):
    """Read tensor names/shapes on the meta device, without model inference."""
    import torch
    try:
        checkpoint = torch.load(path, map_location="meta", weights_only=True, mmap=True)
    except RuntimeError as error:
        if "mmap" not in str(error).lower():
            raise
        checkpoint = torch.load(path, map_location="meta", weights_only=True)
    state = checkpoint
    container = "root"
    for candidate in ("state_dict", "model", "module"):
        if isinstance(state, dict) and isinstance(state.get(candidate), dict):
            state = state[candidate]
            container += "." + candidate
    if not isinstance(state, dict):
        raise ValueError("Checkpoint did not contain a tensor dictionary.")
    shapes = {}
    for key, value in state.items():
        if not isinstance(key, str) or not hasattr(value, "shape"):
            continue
        if any(key.endswith(s) for s in (
            "cls_token", "pos_embed", "norm.weight", "norm.bias",
            "fc_norm.weight", "fc_norm.bias", "head.weight", "head.bias")):
            shapes[key] = list(value.shape)
    return {"container": container, "state_entries": len(state),
            "selected_tensor_shapes": shapes}


def main():
    log("STEP 30: RETFound checkpoint and preprocessing audit")
    for package in ("torch", "torchvision", "timm", "huggingface_hub"):
        try:
            audit.setdefault("versions", {})[package] = version(package)
        except PackageNotFoundError:
            audit.setdefault("versions", {})[package] = "not installed"
    log("Installed versions: " + json.dumps(audit["versions"]))

    script = ROOT / "13_extract_grape_retfound.py"
    if not script.is_file():
        raise FileNotFoundError(f"Required original extraction script: {script.name}")
    record(script)
    text = script.read_text(encoding="utf-8-sig")
    tree = ast.parse(text)
    calls = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if isinstance(node.func.value, ast.Name) and node.func.value.id == "transforms":
                calls.append(ast.unparse(node))
    audit["saved_extractor_transform_calls"] = calls
    for call in calls:
        log("Saved extractor: " + call)

    report_path = ROOT / "13_grape_embedding_report.txt"
    if report_path.is_file():
        record(report_path)
        previous = report_path.read_text(encoding="utf-8-sig")
        audit["previous_embedding_report"] = previous
        for line in previous.splitlines():
            if line.startswith(("Encoder:", "Input size:", "Normalization")):
                log("Previous report: " + line)
    embeddings = ROOT / "13_grape_retfound_embeddings.npz"
    if embeddings.is_file():
        audit["previous_embedding_file"] = record(embeddings)

    config_path = cached_file("config.json")
    revision = None
    if config_path is None:
        log("Cached configuration: NOT FOUND; see warnings.")
    else:
        # Take the snapshot name before resolving any cache symlink.
        if re.fullmatch(r"[0-9a-fA-F]{40}", config_path.parent.name):
            revision = config_path.parent.name
        config = json.loads(config_path.read_text(encoding="utf-8-sig"))
        copied_config = ROOT / "30_cached_retfound_config.json"
        copied_config.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        record(copied_config)
        audit["cached_config"] = config
        audit["cached_revision"] = revision
        log(f"Cached model revision: {revision or 'not recovered'}")
        cfg = config.get("pretrained_cfg", {})
        for key in ("mean", "std", "input_size", "crop_pct", "crop_mode"):
            log(f"Packaged config {key}: {cfg.get(key)}")
        log(f"Packaged feature pooling: {config.get('global_pool')}")

    # Download only three small source files, which are stored for inspection.
    # No downloaded Python source is imported or executed.
    datasets = source_file("datasets", "util/datasets.py")
    models = source_file("models_vit", "models_vit.py")
    training = source_file("main_finetune", "main_finetune.py")
    checks = {
        "upstream_uses_imagenet_mean": "mean = IMAGENET_DEFAULT_MEAN" in datasets,
        "upstream_uses_imagenet_std": "std = IMAGENET_DEFAULT_STD" in datasets,
        "upstream_evaluation_center_crop": "transforms.CenterCrop(args.input_size)" in datasets,
        "upstream_training_default_global_pool": "set_defaults(global_pool=True)" in training,
        "upstream_model_has_patch_average_pooling": "x[:, 1:, :].mean(dim=1)" in models,
        "upstream_model_has_cls_token_path": "outcome = x[:, 0]" in models,
    }
    audit["upstream_code_checks"] = checks
    for key, value in checks.items():
        log(f"{key}: {value}")

    if revision is None:
        log("Checkpoint inspection: skipped because a cached revision was not recovered.")
    else:
        # Restrict lookup to the exact cached snapshot, without downloading weights.
        weights = cached_file("pytorch_model.bin", revision=revision)
        if weights is None:
            log("Cached pytorch_model.bin: NOT FOUND at that revision.")
        else:
            log("Computing SHA-256 of the existing cached checkpoint...")
            audit["checkpoint"] = {"cached_path": str(weights), **record(weights)}
            log("Checkpoint SHA-256: " + audit["checkpoint"]["sha256"])
            try:
                details = inspect_checkpoint(weights)
                audit["checkpoint"].update(details)
                log(f"Checkpoint tensor dictionary: {details['container']}; {details['state_entries']} entries")
                for key, shape in details["selected_tensor_shapes"].items():
                    log(f"Checkpoint tensor {key}: {shape}")
            except Exception as error:
                audit["warnings"].append(f"Checkpoint shape inspection: {type(error).__name__}: {str(error)[:800]}")
                log("Checkpoint shape inspection requires review; see warnings.")

    log("Audit conclusion: review normalization, evaluation crop, and feature pooling together.")
    log("A cached checkpoint hash records the current file; the old embedding report did not record its original hash.")
    log("Existing features remain the reference for the next comparison.")
    if audit["warnings"]:
        log("WARNINGS:")
        for warning in audit["warnings"]:
            log(warning)
    log("Saved: 30_retfound_protocol_audit.txt and 30_retfound_protocol_audit.json")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        audit["fatal_error"] = f"{type(error).__name__}: {error}"
        log("ERROR: " + audit["fatal_error"])
        raise
    finally:
        (ROOT / "30_retfound_protocol_audit.json").write_text(
            json.dumps(audit, indent=2) + "\n", encoding="utf-8")
        (ROOT / "30_retfound_protocol_audit.txt").write_text(
            "\n".join(lines) + "\n", encoding="utf-8")
