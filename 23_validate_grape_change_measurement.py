import csv
from collections import Counter
from contextlib import ExitStack
from importlib import import_module

import cv2
import matplotlib.pyplot as plt
import numpy as np

stability = import_module("22_resample_fundus_registration")
boundary = stability.boundary
registration = stability.registration
project = boundary.project
size = boundary.size
injected_sector = 0
injected_pixels = 4.0


def perturb(photo, index):
    # Known acquisition changes. All parameters are independent of outcomes.
    angle = (4.0, -6.0, 8.0)[index % 3]
    scale = (0.98, 1.02)[index % 2]
    transform = cv2.getRotationMatrix2D(((size - 1) / 2, (size - 1) / 2), angle, scale)
    transform[:, 2] += [9.0, -7.0]
    moved = cv2.warpAffine(photo, transform, (size, size))
    moved = np.clip(moved.astype(np.float32) * 0.86, 0, 255).astype(np.uint8)
    return moved, transform


def inject(points, center):
    # Resample densely so the injected deformation is independent of the
    # number or spacing of vertices in the supplied annotation.
    dense = boundary.sample_boundary(points, count=720)
    offset = dense - center
    radius = np.linalg.norm(offset, axis=1)
    angle = np.mod(np.arctan2(offset[:, 1], offset[:, 0]), 2 * np.pi)
    width = 2 * np.pi / stability.n_sectors
    inside = (angle >= injected_sector * width) & (angle < (injected_sector + 1) * width)
    phase = (angle[inside] - injected_sector * width) / width
    shift = injected_pixels * np.sin(np.pi * phase)
    dense[inside] += offset[inside] * (shift / np.maximum(radius[inside], 1e-6))[:, None]
    return dense.astype(np.float32)


def control_sectors(original, perturbed, center, fits):
    points = boundary.sample_boundary(original)
    sectors = stability.sector_indices(points, center)
    draws = np.vstack([
        stability.signed_distances(points, stability.align(perturbed, fit))
        for fit in fits
    ])
    for sector in range(stability.n_sectors):
        at_sector = sectors == sector
        if at_sector.sum() < 5:
            continue
        low, middle, high = np.quantile(
            np.median(draws[:, at_sector], axis=1), [0.025, 0.5, 0.975]
        )
        flag = int(np.sign(middle)) if abs(middle) >= 1.0 and (low > 0 or high < 0) else 0
        yield sector, float(low), float(middle), float(high), flag


def make_plot(rows):
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
    for axis, label in zip(axes, boundary.labels):
        selected = [r for r in rows if r["contour"] == label]
        datasets = [
            [r["median_px"] for r in selected if r["condition"] == "no_change"],
            [r["median_px"] for r in selected if r["condition"] == "injected"
             and r["sector"] == injected_sector],
        ]
        axis.boxplot(datasets)
        axis.set_xticks([1, 2], ["No change\n(all sectors)", "Injected change\n(target sector)"])
        axis.axhline(0, color="#666666", linestyle="--", linewidth=1)
        axis.axhline(1, color="#999999", linestyle=":", linewidth=1)
        axis.set_title("Optic disc" if label == "OD" else "Optic cup")
        axis.set_ylabel("Median signed sector difference (pixels)")
        axis.spines[["top", "right"]].set_visible(False)

    for extension in ("pdf", "png"):
        figure.savefig(project / f"23_grape_registration_controls.{extension}", dpi=300)
    plt.close(figure)


def main():
    cv2.setRNGSeed(2026)
    rng = np.random.default_rng(2026)
    pairs = [r for r in boundary.read_rows("19_fundus_registration_qc.csv")
             if r["status"] == "pass"]
    contours = {
        (r["patient_id"], r["eye"], r["timepoint"]): r["json_member"]
        for r in boundary.read_rows("20_grape_contour_audit.csv")
        if r["status"] == "roi_dimensions_match"
    }
    if len(pairs) != 64 or len(contours) != 128:
        raise ValueError("Unexpected registration or annotation counts.")

    results = []
    qc = Counter()
    with ExitStack() as stack:
        archives = {}
        for index, pair in enumerate(pairs):
            _, _, photo, original = boundary.load_visit(pair, "early", contours, archives, stack)
            if original is None:
                raise ValueError("An accepted early crop could not be located.")
            moved, known = perturb(photo, index)
            stats, matrix = registration.register(
                photo[:, :, ::-1].copy(), moved[:, :, ::-1].copy(), 2026 + index
            )
            qc[stats["status"]] += 1
            if stats["status"] != "pass":
                continue

            source, target = stability.consensus_landmarks(photo, moved, matrix)
            if len(source) < 12:
                qc["insufficient_consensus_after_pass"] += 1
                continue
            fits = []
            for _ in range(stability.n_refits):
                sample = rng.integers(len(source), size=len(source))
                fit = stability.similarity(source[sample], target[sample])
                if fit is not None:
                    fits.append(fit)
            if len(fits) < 190:
                qc["insufficient_refits_after_pass"] += 1
                continue
            qc["analysed"] += 1

            center = original["OD"].mean(axis=0)
            for label, polygon in original.items():
                for condition, comparison in [
                    ("no_change", polygon), ("injected", inject(polygon, center))
                ]:
                    transformed = stability.align(comparison, known)
                    for sector, low, middle, high, flag in control_sectors(
                        polygon, transformed, center, fits
                    ):
                        results.append({
                            "patient_id": pair["patient_id"], "eye": pair["eye"],
                            "fold": pair["fold"], "contour": label,
                            "condition": condition, "sector": sector,
                            "low_px": low, "median_px": middle, "high_px": high,
                            "flag_direction": flag,
                        })

    if not results:
        raise RuntimeError(f"No control pairs could be scored: {dict(qc)}.")
    with (project / "23_grape_registration_controls.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)

    lines = [
        f"Control registration and scoring: {dict(qc)}",
        f"Injected sector: {injected_sector}; peak displacement: {injected_pixels:g} px",
    ]
    for label in boundary.labels:
        records = [r for r in results if r["contour"] == label]
        null = [r for r in records if r["condition"] == "no_change"]
        injected = [r for r in records if r["condition"] == "injected"]
        target = [r for r in injected if r["sector"] == injected_sector]
        other = [r for r in injected if r["sector"] != injected_sector]
        lines.extend([
            f"{label} no-change sectors flagged: "
            f"{sum(r['flag_direction'] != 0 for r in null)}/{len(null)}",
            f"{label} injected sectors recovered in the positive direction: "
            f"{sum(r['flag_direction'] == 1 for r in target)}/{len(target)}",
            f"{label} sectors outside the injection flagged: "
            f"{sum(r['flag_direction'] != 0 for r in other)}/{len(other)}",
        ])

    make_plot(results)
    report = "\n".join(lines) + "\n"
    (project / "23_grape_registration_control_report.txt").write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
