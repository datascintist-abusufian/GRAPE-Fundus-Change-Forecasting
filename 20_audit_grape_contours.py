import csv
import json
import subprocess
from collections import Counter, defaultdict
from contextlib import ExitStack
from io import BytesIO
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

project = Path(__file__).resolve().parent
rar_path = project / "json.rar"


def tar(*args):
    return subprocess.run(
        ["tar.exe", *args], check=True, capture_output=True
    ).stdout


def stem(name):
    return PurePosixPath(name.replace("\\", "/")).stem.casefold()


def read_image(reference, archives, stack):
    filename, member = reference.split("::", 1)
    if filename not in archives:
        archives[filename] = stack.enter_context(ZipFile(project / filename))
    with Image.open(BytesIO(archives[filename].read(member))) as image:
        return image.convert("RGB")


def audit_annotation(reference, candidates, archives, stack):
    _, roi_member = reference.split("::", 1)
    members = candidates.get(stem(roi_member), [])
    record = {
        "roi_member": roi_member,
        "json_member": "",
        "roi_width": "",
        "roi_height": "",
        "json_width": "",
        "json_height": "",
        "labels": "",
        "status": "missing" if not members else "ambiguous",
    }
    if len(members) != 1:
        return record, None

    record["json_member"] = members[0]
    annotation = json.loads(tar("-xOf", str(rar_path), members[0]))
    image = read_image(reference, archives, stack)
    width, height = image.size
    shapes = annotation.get("shapes")
    record.update(
        roi_width=width, roi_height=height,
        json_width=annotation.get("imageWidth"),
        json_height=annotation.get("imageHeight"),
    )
    if not isinstance(shapes, list) or not shapes:
        record["status"] = "no_shapes"
        return record, None

    labels = Counter(str(shape.get("label", "")).strip() for shape in shapes)
    record["labels"] = json.dumps(dict(labels), ensure_ascii=False)
    polygons = []
    for shape in shapes:
        points = np.asarray(shape.get("points", []), dtype=float)
        if (
            shape.get("shape_type") not in (None, "polygon")
            or points.ndim != 2 or points.shape[1] != 2
            or len(points) < 3 or not np.isfinite(points).all()
        ):
            record["status"] = "unsupported_shape"
            return record, None
        polygons.append((str(shape.get("label", "")), points))

    all_points = np.concatenate([points for _, points in polygons])
    if (
        (all_points < 0).any()
        or (all_points[:, 0] > width - 1).any()
        or (all_points[:, 1] > height - 1).any()
    ):
        record["status"] = "points_outside_roi"
        return record, None

    declared = record["json_width"], record["json_height"]
    if declared == (width, height):
        record["status"] = "roi_dimensions_match"
    elif declared == (None, None):
        record["status"] = "points_fit_roi_dimensions_absent"
    else:
        record["status"] = "json_roi_dimension_mismatch"
        return record, None
    return record, (image, polygons)


def main():
    with (project / "19_fundus_registration_qc.csv").open(
        encoding="utf-8-sig", newline=""
    ) as handle:
        pairs = [row for row in csv.DictReader(handle) if row["status"] == "pass"]
    if len(pairs) != 64:
        raise ValueError(f"Expected 64 passing pairs, found {len(pairs)}.")

    candidates = defaultdict(list)
    for member in tar("-tf", str(rar_path)).decode("utf-8-sig").splitlines():
        if member.lower().endswith(".json"):
            candidates[stem(member)].append(member)

    rows, complete = [], []
    example = None
    with ExitStack() as stack:
        archives = {}
        for pair in pairs:
            overlays = []
            for visit in ("early", "late"):
                record, overlay = audit_annotation(
                    pair[f"{visit}_roi"], candidates, archives, stack
                )
                rows.append({
                    "patient_id": pair["patient_id"], "eye": pair["eye"],
                    "fold": pair["fold"], "timepoint": visit, **record,
                })
                overlays.append(overlay)
            if all(overlay is not None for overlay in overlays):
                complete.append(pair)
                if example is None:
                    example = overlays

    with (project / "20_grape_contour_audit.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    states = Counter(row["status"] for row in rows)
    label_sets = Counter(row["labels"] for row in rows if row["labels"])
    lines = [
        f"JSON files indexed: {sum(map(len, candidates.values()))}",
        f"Annotations audited: {len(rows)}",
        f"Coordinate checks: {dict(states)}",
        f"Annotation label combinations: {dict(label_sets)}",
        f"Pairs eligible for visual contour checks: {len(complete)}/64",
        f"Patients with an eligible pair: {len({r['patient_id'] for r in complete})}/39",
    ]

    if example is not None:
        figure, axes = plt.subplots(1, 2, figsize=(7.5, 4), layout="constrained")
        label_order = sorted({label for _, shapes in example for label, _ in shapes})
        palette = ["#69d9ff", "#ffd34e", "#cf8eff", "#78e28d"]
        colors = {label: palette[i % len(palette)] for i, label in enumerate(label_order)}
        for axis, title, (image, polygons) in zip(axes, ("Early crop", "Later crop"), example):
            axis.imshow(image)
            for label, points in polygons:
                closed = np.vstack([points, points[0]])
                axis.plot(closed[:, 0], closed[:, 1], color=colors[label], label=label)
            axis.set_title(title)
            axis.axis("off")
            axis.legend(loc="lower right", fontsize=8)
        for extension in ("pdf", "png"):
            figure.savefig(project / f"20_grape_contour_qc.{extension}", dpi=300)
        plt.close(figure)
        lines.append("Saved early and later crop overlays.")

    report = "\n".join(lines) + "\n"
    (project / "20_grape_contour_report.txt").write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
