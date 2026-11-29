import csv
import io
from contextlib import ExitStack
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import timm
import torch
from PIL import Image
from timm.data import resolve_model_data_config
from torchvision import transforms

project = Path(__file__).resolve().parent
model_id = "hf-hub:bitfount/RETFound_MAE"
views = {
    "full": "original_archive_member",
    "roi": "roi_archive_member",
}


def main():
    with (project / "11_grape_matched_images.csv").open(
        encoding="utf-8-sig", newline=""
    ) as handle:
        manifest = list(csv.DictReader(handle))

    with (project / "12_grape_image_qc.csv").open(
        encoding="utf-8-sig", newline=""
    ) as handle:
        qc = list(csv.DictReader(handle))

    eye_keys = {(row["patient_id"], row["eye"]) for row in manifest}
    qc_images = {
        (row["patient_id"], row["eye"], row["view"]):
        f"{row['archive']}::{row['member']}"
        for row in qc if not row["decode_error"]
    }
    if len(manifest) != 163 or len(eye_keys) != 163 or len(qc) != 326:
        raise ValueError("Unexpected image manifest or QC row count.")
    for row in manifest:
        for view, column in views.items():
            key = row["patient_id"], row["eye"], view
            if qc_images.get(key) != row[column]:
                raise ValueError(f"Manifest image is missing from verified QC: {key}.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size = 8 if device.type == "cuda" else 2
    print(f"Loading {model_id} on {device}...", flush=True)

    model = timm.create_model(model_id, pretrained=True, num_classes=0)
    model.eval().requires_grad_(False).to(device)
    config = resolve_model_data_config(model)
    channels, height, width = config["input_size"]
    if channels != 3:
        raise ValueError(f"Unexpected model input size: {config['input_size']}.")

    preprocess = transforms.Compose([
        transforms.Resize(
            (height, width),
            interpolation=transforms.InterpolationMode.BICUBIC,
            antialias=True,
        ),
        transforms.ToTensor(),
        transforms.Normalize(mean=config["mean"], std=config["std"]),
    ])

    def load_tensor(reference, archives, stack):
        archive_name, member = reference.split("::", 1)
        if Path(archive_name).name != archive_name:
            raise ValueError("Archive must be in the project folder.")
        if archive_name not in archives:
            archives[archive_name] = stack.enter_context(ZipFile(project / archive_name))
        with Image.open(io.BytesIO(archives[archive_name].read(member))) as image:
            return preprocess(image.convert("RGB"))

    features = {}
    with ExitStack() as stack, torch.inference_mode():
        archives = {}
        for view, column in views.items():
            batches = []
            for start in range(0, len(manifest), batch_size):
                rows = manifest[start:start + batch_size]
                batch = torch.stack([
                    load_tensor(row[column], archives, stack) for row in rows
                ]).to(device)

                batch_features = model(batch)
                if batch_features.ndim != 2 or batch_features.shape[0] != len(rows):
                    raise ValueError(f"Unexpected encoder output: {batch_features.shape}.")
                batches.append(batch_features.float().cpu().numpy())
                done = start + len(rows)
                if done == len(manifest) or start // batch_size % 10 == 0:
                    print(f"{view}: {done}/{len(manifest)} encoded", flush=True)

            matrix = np.concatenate(batches, axis=0)
            if matrix.shape != (163, 1024) or not np.isfinite(matrix).all():
                raise ValueError(f"Invalid {view} embeddings: {matrix.shape}.")
            if np.any(np.linalg.norm(matrix, axis=1) == 0):
                raise ValueError(f"Zero embedding found for {view}.")
            features[view] = matrix

    np.savez_compressed(
        project / "13_grape_retfound_embeddings.npz",
        patient_id=np.array([int(row["patient_id"]) for row in manifest]),
        eye=np.array([row["eye"] for row in manifest]),
        fold=np.array([int(row["fold"]) for row in manifest]),
        image_visit=np.array([int(row["image_visit"]) for row in manifest]),
        image_lag_years=np.array([float(row["image_lag_years"]) for row in manifest]),
        full=features["full"],
        roi=features["roi"],
    )

    lines = [
        f"Encoder: {model_id}",
        f"Versions: torch={torch.__version__}, timm={timm.__version__}",
        f"Device: {device}",
        f"Input size: {height} x {width}, RGB",
        f"Normalization mean: {config['mean']}",
        f"Normalization std: {config['std']}",
        f"Full photograph embeddings: {features['full'].shape}",
        f"ROI crop embeddings: {features['roi'].shape}",
        "All embeddings are finite and nonzero.",
        "Saved: 13_grape_retfound_embeddings.npz",
    ]
    report = "\n".join(lines) + "\n"
    (project / "13_grape_embedding_report.txt").write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
