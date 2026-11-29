import csv
import json
from collections import Counter
from contextlib import ExitStack
from importlib import import_module
from pathlib import Path
from zipfile import ZipFile

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

registration = import_module("19_register_fundus_pairs")
annotations = import_module("20_audit_grape_contours")
project = Path(__file__).resolve().parent
size = registration.size
labels = ("OD", "OC")
minimum_match = 0.90
minimum_margin = 0.05


def read_rows(name):
    with (project / name).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def locate_crop(full, crop):
    # Localise in native pixels before applying the registration transform.
    full_green = np.ascontiguousarray(full[:, :, 1])
    crop_green = np.ascontiguousarray(crop[:, :, 1])
    height, width = crop_green.shape
    if height > full_green.shape[0] or width > full_green.shape[1]:
        raise ValueError("Crop is larger than the full photograph.")

    scores = cv2.matchTemplate(full_green, crop_green, cv2.TM_CCOEFF_NORMED)
    _, best, _, (x, y) = cv2.minMaxLoc(scores)

    # Exclude the immediate neighbourhood of the best match before
    # looking for a competing crop location.
    radius = max(12, min(height, width) // 8)
    scores[max(0, y-radius):y+radius+1, max(0, x-radius):x+radius+1] = -2
    second = float(scores.max())
    return (x, y), float(best), float(best - second)


def load_visit(pair, visit, indexed, archives, stack):
    full = np.asarray(annotations.read_image(pair[f"{visit}_full"], archives, stack))
    crop = np.asarray(annotations.read_image(pair[f"{visit}_roi"], archives, stack))
    if full.shape[0] != full.shape[1]:
        raise ValueError("Expected a square full photograph.")

    origin, score, margin = locate_crop(full, crop)
    if score < minimum_match or margin < minimum_margin:
        return score, margin, None, None

    key = pair["patient_id"], pair["eye"], visit
    member = indexed[key]
    data = json.loads(annotations.tar("-xOf", str(annotations.rar_path), member))
    if Counter(shape["label"] for shape in data["shapes"]) != {"OD": 1, "OC": 1}:
        raise ValueError("Unexpected optic disc or cup labels.")

    # OpenCV resize uses pixel-centre coordinates.
    scale = size / full.shape[0]
    contours = {
        shape["label"]: (
            (np.asarray(shape["points"], dtype=float) + origin + 0.5) * scale - 0.5
        ).astype(np.float32)
        for shape in data["shapes"]
    }
    photo = cv2.resize(full, (size, size), interpolation=cv2.INTER_AREA)
    return score, margin, photo, contours


def sample_boundary(points, count=180):
    closed = np.vstack([points, points[0]])
    length = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(closed, axis=0), axis=1))]
    if length[-1] <= 0:
        raise ValueError("Degenerate contour.")
    positions = np.linspace(0, length[-1], count, endpoint=False)
    return np.column_stack([
        np.interp(positions, length, closed[:, axis]) for axis in (0, 1)
    ])


def measure(early, later):
    points = sample_boundary(early)
    distances = np.array([
        cv2.pointPolygonTest(later, (float(x), float(y)), True) for x, y in points
    ])
    return points, distances


def show_example(example):
    _, early, later, first, second, measurements = example
    figure, axes = plt.subplots(1, 3, figsize=(10.5, 4.0), layout="constrained")
    all_points = np.vstack([*first.values(), *second.values()])
    lo = all_points.min(axis=0) - 35
    hi = all_points.max(axis=0) + 35
    bound = max(1.0, max(float(np.max(np.abs(d))) for _, d in measurements.values()))
    contour_colors = {"OD": "#61dbff", "OC": "#ffe061"}

    for axis, image, title in zip(
        axes, (early, later, early),
        ("A  Early photograph", "B  Later photograph, aligned", "C  Signed boundary difference"),
    ):
        axis.imshow(image)
        axis.set_xlim(lo[0], hi[0])
        axis.set_ylim(hi[1], lo[1])
        axis.set_title(title, fontsize=10)
        axis.axis("off")

    for axis, contours in zip(axes[:2], (first, second)):
        for label, points in contours.items():
            closed = np.vstack([points, points[0]])
            axis.plot(*closed.T, color=contour_colors[label], lw=1.4, label=label)
        axis.legend(loc="lower right", fontsize=8)

    for points, distances in measurements.values():
        dots = axes[2].scatter(
            *points.T, c=distances, cmap="coolwarm", vmin=-bound, vmax=bound,
            s=10, linewidths=0,
        )
    figure.colorbar(dots, ax=axes[2], shrink=0.65, label="Signed distance (pixels)")
    for extension in ("pdf", "png"):
        figure.savefig(project / f"21_grape_boundary_example.{extension}", dpi=300)
    plt.close(figure)


def main():
    pairs = [row for row in read_rows("19_fundus_registration_qc.csv")
             if row["status"] == "pass"]
    indexed = {
        (row["patient_id"], row["eye"], row["timepoint"]): row["json_member"]
        for row in read_rows("20_grape_contour_audit.csv")
        if row["status"] == "roi_dimensions_match"
    }
    if len(pairs) != 64 or len(indexed) != 128:
        raise ValueError("Unexpected Step 19 or Step 20 counts.")

    rows, eligible, examples = [], [], []
    with ExitStack() as stack:
        archives: dict[str, ZipFile] = {}
        for pair in sorted(pairs, key=lambda row: float(row["held_out_median_px"])):
            early_score, early_margin, early, first = load_visit(
                pair, "early", indexed, archives, stack
            )
            late_score, late_margin, late, second = load_visit(
                pair, "late", indexed, archives, stack
            )
            passed = first is not None and second is not None
            row = {
                "patient_id": pair["patient_id"], "eye": pair["eye"],
                "fold": pair["fold"], "interval_years": pair["image_interval_years"],
                "early_crop_match": early_score, "early_match_margin": early_margin,
                "late_crop_match": late_score, "late_match_margin": late_margin,
                "crop_status": "pass" if passed else "review",
            }
            for label in labels:
                row[f"{label}_median_signed_px"] = ""
                row[f"{label}_median_absolute_px"] = ""

            if passed:
                matrix = np.array([
                    [float(pair[f"m{i}{j}"]) for j in range(3)] for i in range(2)
                ])
                aligned = {
                    label: cv2.transform(points[None], matrix)[0]
                    for label, points in second.items()
                }
                measurements = {}
                for label in labels:
                    points, distances = measure(first[label], aligned[label])
                    measurements[label] = points, distances
                    row[f"{label}_median_signed_px"] = float(np.median(distances))
                    row[f"{label}_median_absolute_px"] = float(np.median(np.abs(distances)))

                eligible.append(row)
                examples.append(pair)
                if len(eligible) == 1:
                    first_example = (
                        pair, early, cv2.warpAffine(late, matrix, (size, size)),
                        first, aligned, measurements,
                    )
            rows.append(row)

        if eligible:
            pair = examples[len(examples) // 2]
            if len(examples) == 1:
                show_example(first_example)
            else:
                _, _, early, first = load_visit(pair, "early", indexed, archives, stack)
                _, _, late, second = load_visit(pair, "late", indexed, archives, stack)
                matrix = np.array([
                    [float(pair[f"m{i}{j}"]) for j in range(3)] for i in range(2)
                ])
                aligned = {
                    label: cv2.transform(points[None], matrix)[0]
                    for label, points in second.items()
                }
                show_example((
                    pair, early, cv2.warpAffine(late, matrix, (size, size)),
                    first, aligned, {k: measure(first[k], aligned[k]) for k in labels},
                ))

    with (project / "21_grape_boundary_measurements.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        f"Crop localisation outcomes: {dict(Counter(r['crop_status'] for r in rows))}",
        f"Pairs with both crops localised: {len(eligible)}/64",
        f"Patients represented: {len({r['patient_id'] for r in eligible})}/39",
    ]
    for label in labels:
        if eligible:
            values = [r[f"{label}_median_absolute_px"] for r in eligible]
            lines.append(
                f"{label} median of pair-level median absolute distances: "
                f"{np.median(values):.2f} px"
            )
    if eligible:
        lines.append("Saved the signed boundary map for the median registration-error pair.")
    report = "\n".join(lines) + "\n"
    (project / "21_grape_boundary_report.txt").write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
