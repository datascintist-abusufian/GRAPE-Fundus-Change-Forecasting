import csv
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from zipfile import ZipFile

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

project = Path(__file__).resolve().parent
size = 1024
minimum_held_out = 8
maximum_median_error = 4.0
maximum_p90_error = 10.0
detector = cv2.SIFT_create(nfeatures=3000)
matcher = cv2.BFMatcher(cv2.NORM_L2)
contrast = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def read_photo(reference, archives, stack):
    archive_name, member = reference.split("::", 1)
    if archive_name not in archives:
        archives[archive_name] = stack.enter_context(ZipFile(project / archive_name))
    data = np.frombuffer(archives[archive_name].read(member), dtype=np.uint8)
    photo = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if photo is None:
        raise ValueError(f"Could not decode {member}.")
    if photo.shape[0] != photo.shape[1]:
        raise ValueError(f"Expected a square full photograph: {member}.")
    return cv2.resize(photo, (size, size), interpolation=cv2.INTER_AREA)


def landmarks(photo):
    green = photo[:, :, 1]
    illuminated = (green > 15).astype(np.uint8) * 255
    mask = cv2.erode(illuminated, np.ones((17, 17), dtype=np.uint8))
    return detector.detectAndCompute(contrast.apply(green), mask)


def ratio_matches(first, second):
    return {
        best.queryIdx: best.trainIdx
        for group in matcher.knnMatch(first, second, k=2)
        if len(group) == 2
        for best, alternative in [group]
        if best.distance < 0.75 * alternative.distance
    }


def register(early, late, seed):
    early_points, early_desc = landmarks(early)
    late_points, late_desc = landmarks(late)
    stats = {
        "mutual_matches": 0, "fit_inliers": 0, "held_out_matches": 0,
        "held_out_median_px": "", "held_out_p90_px": "",
        "scale": "", "rotation_deg": "", "status": "insufficient_matches",
    }
    if early_desc is None or late_desc is None:
        return stats, None

    forward = ratio_matches(late_desc, early_desc)
    reverse = ratio_matches(early_desc, late_desc)
    pairs = [(i, j) for i, j in sorted(forward.items()) if reverse.get(j) == i]
    stats["mutual_matches"] = len(pairs)
    if len(pairs) < 24:
        return stats, None

    source = np.float32([late_points[i].pt for i, _ in pairs])
    target = np.float32([early_points[j].pt for _, j in pairs])
    order = np.random.default_rng(seed).permutation(len(pairs))
    count = max(minimum_held_out, len(pairs) // 4)
    held_out, fit = order[:count], order[count:]
    stats["held_out_matches"] = count

    matrix, inliers = cv2.estimateAffinePartial2D(
        source[fit], target[fit], method=cv2.RANSAC,
        ransacReprojThreshold=4.0, maxIters=3000, confidence=0.99,
    )
    if matrix is None or not np.isfinite(matrix).all():
        stats["status"] = "fit_failed"
        return stats, None

    predicted = cv2.transform(source[held_out][None, :, :], matrix)[0]
    error = np.linalg.norm(predicted - target[held_out], axis=1)
    scale = float(np.hypot(matrix[0, 0], matrix[1, 0]))
    rotation = float(np.degrees(np.arctan2(matrix[1, 0], matrix[0, 0])))
    stats.update(
        fit_inliers=int(inliers.sum()),
        held_out_median_px=float(np.median(error)),
        held_out_p90_px=float(np.quantile(error, 0.9)),
        scale=scale,
        rotation_deg=rotation,
        status="pass",
    )
    if (
        stats["fit_inliers"] < 12
        or stats["held_out_median_px"] > maximum_median_error
        or stats["held_out_p90_px"] > maximum_p90_error
        or not 0.65 <= scale <= 1.55
        or abs(rotation) > 35
    ):
        stats["status"] = "review"
    return stats, matrix


def make_figure(examples, archives, stack):
    figure, axes = plt.subplots(
        len(examples), 3, figsize=(9, 3.0 * len(examples)), squeeze=False,
        layout="constrained",
    )
    for panels, (label, row, stats, matrix) in zip(axes, examples):
        early = read_photo(row["early_full"], archives, stack)
        late = read_photo(row["late_full"], archives, stack)
        aligned = cv2.warpAffine(late, matrix, (size, size))

        # Use green-channel edges to make residual landmark offsets visible.
        early_edges = cv2.Canny(contrast.apply(early[:, :, 1]), 45, 110)
        late_edges = cv2.Canny(contrast.apply(aligned[:, :, 1]), 45, 110)
        overlap = cv2.warpAffine(
            np.full((size, size), 255, dtype=np.uint8), matrix, (size, size)
        )
        overlap = cv2.erode(overlap, np.ones((11, 11), dtype=np.uint8))
        valid = overlap == 255
        overlay = np.dstack([early_edges, late_edges, late_edges])
        overlay[~valid] = 0

        panels[0].imshow(cv2.cvtColor(early, cv2.COLOR_BGR2RGB))
        panels[1].imshow(cv2.cvtColor(aligned, cv2.COLOR_BGR2RGB))
        panels[2].imshow(overlay)
        panels[0].set_title(f"{label}: early photo")
        panels[1].set_title("Later photo, registered")
        panels[2].set_title(
            f"Edge overlay: early red, later cyan\n"
            f"Held-out median error: {stats['held_out_median_px']:.1f} px",
            fontsize=10,
        )
        for panel in panels:
            panel.axis("off")

    for extension in ("pdf", "png"):
        figure.savefig(project / f"19_fundus_registration_qc.{extension}", dpi=300)
    plt.close(figure)


def main():
    cv2.setRNGSeed(2026)
    with (project / "18_longitudinal_fundus_pairs.csv").open(
        encoding="utf-8-sig", newline=""
    ) as handle:
        pairs = list(csv.DictReader(handle))
    if len(pairs) != 80 or len({r["patient_id"] for r in pairs}) != 48:
        raise ValueError("Unexpected longitudinal cohort size.")

    transforms = [f"m{a}{b}" for a in range(2) for b in range(3)]
    results = []
    rendered = []
    with ExitStack() as stack:
        archives = {}
        for index, row in enumerate(pairs):
            early = read_photo(row["early_full"], archives, stack)
            late = read_photo(row["late_full"], archives, stack)
            stats, matrix = register(early, late, 2026 + index)
            coefficients = matrix.ravel() if matrix is not None else [""] * 6
            results.append({**row, **stats, **dict(zip(transforms, coefficients))})
            if matrix is not None:
                rendered.append((row, stats, matrix))

        passed = sorted(
            (item for item in rendered if item[1]["status"] == "pass"),
            key=lambda item: item[1]["held_out_median_px"],
        )
        flagged = sorted(
            (item for item in rendered if item[1]["status"] == "review"),
            key=lambda item: item[1]["held_out_median_px"],
        )
        examples = []
        if passed:
            examples.append(("Median passing example", *passed[len(passed) // 2]))
        if len(passed) > 1 and passed[-1] is not passed[len(passed) // 2]:
            examples.append(("Highest-error passing example", *passed[-1]))
        if flagged:
            examples.append(("Flagged example", *flagged[len(flagged) // 2]))
        if examples:
            make_figure(examples, archives, stack)

    with (project / "19_fundus_registration_qc.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)

    accepted = [row for row in results if row["status"] == "pass"]
    lines = [
        f"Registration outcomes: {dict(Counter(row['status'] for row in results))}",
        f"Passing pairs: {len(accepted)}/80",
        f"Patients with a passing pair: {len({r['patient_id'] for r in accepted})}/48",
    ]
    if accepted:
        errors = [row["held_out_median_px"] for row in accepted]
        lines.append(f"Median held-out landmark error among passing pairs: {np.median(errors):.2f} px")
    for fold in range(1, 6):
        subset = [row for row in accepted if int(row["fold"]) == fold]
        lines.append(f"Fold {fold}: {len(subset)} passing eyes, {len({r['patient_id'] for r in subset})} patients")
    lines.append(f"QC examples rendered: {len(examples)}")
    report = "\n".join(lines) + "\n"
    (project / "19_fundus_registration_report.txt").write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
