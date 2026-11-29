from collections import Counter
from contextlib import ExitStack
from importlib import import_module

import cv2
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

boundary = import_module("21_measure_grape_boundaries")
registration = boundary.registration
project = boundary.project
n_refits = 200
n_sectors = 8


def consensus_landmarks(early, later, matrix):
    # Match on the same BGR green-channel features used in Step 19.
    p, d = registration.landmarks(early[:, :, ::-1].copy())
    q, e = registration.landmarks(later[:, :, ::-1].copy())
    if d is None or e is None:
        return np.empty((0, 2)), np.empty((0, 2))

    forward = registration.ratio_matches(e, d)
    reverse = registration.ratio_matches(d, e)
    matches = [(i, j) for i, j in sorted(forward.items()) if reverse.get(j) == i]
    source = np.asarray([q[i].pt for i, _ in matches], dtype=np.float32).reshape(-1, 2)
    target = np.asarray([p[j].pt for _, j in matches], dtype=np.float32).reshape(-1, 2)
    if not len(source):
        return source, target

    fitted = cv2.transform(source[None], matrix)[0]
    keep = np.linalg.norm(fitted - target, axis=1) <= 4.0
    return source[keep], target[keep]


def similarity(source, target):
    # x' = a*x - b*y + tx; y' = b*x + a*y + ty.
    x, y = source.T
    ones, zeros = np.ones(len(x)), np.zeros(len(x))
    equations = np.vstack([
        np.column_stack([x, -y, ones, zeros]),
        np.column_stack([y, x, zeros, ones]),
    ])
    values = np.r_[target[:, 0], target[:, 1]]
    parameters, _, rank, _ = np.linalg.lstsq(equations, values, rcond=None)
    if rank < 4:
        return None
    a, b, tx, ty = parameters
    return np.array([[a, -b, tx], [b, a, ty]])


def align(points, matrix):
    return cv2.transform(points[None], matrix)[0]


def signed_distances(points, polygon):
    return np.array([
        cv2.pointPolygonTest(polygon, (float(x), float(y)), True)
        for x, y in points
    ])


def sector_indices(points, center):
    delta = points - center
    angles = np.mod(np.arctan2(delta[:, 1], delta[:, 0]), 2 * np.pi)
    return np.floor(angles * n_sectors / (2 * np.pi)).astype(int)


def plot_example(example):
    early, later, first, second, maps = example
    figure, axes = plt.subplots(1, 3, figsize=(11, 4), layout="constrained")
    coordinates = np.vstack([*first.values(), *second.values()])
    lo, hi = coordinates.min(axis=0) - 30, coordinates.max(axis=0) + 30
    titles = ("A  Early photograph", "B  Registered later photograph",
              "C  Registration-stable signed differences")
    colors = {"OD": "#66d9ff", "OC": "#ffe466"}

    for axis, photo, title in zip(axes, (early, later, early), titles):
        axis.imshow(photo)
        axis.set_xlim(lo[0], hi[0])
        axis.set_ylim(hi[1], lo[1])
        axis.set_title(title, fontsize=10)
        axis.axis("off")

    for label, polygon in first.items():
        closed = np.vstack([polygon, polygon[0]])
        axes[0].plot(*closed.T, color=colors[label], lw=1.5, label=label)
        axes[1].plot(*closed.T, color=colors[label], lw=1.3, ls="--")
        later_polygon = np.vstack([second[label], second[label][0]])
        axes[1].plot(*later_polygon.T, color=colors[label], lw=1.5)

    axes[0].legend(loc="lower right", fontsize=8)
    axes[1].legend(handles=[
        Line2D([0], [0], color="white", ls="--", label="Early contour"),
        Line2D([0], [0], color="white", label="Later contour"),
    ], loc="lower right", fontsize=8, facecolor="#333333", labelcolor="white")

    limit = max(1.0, max(float(np.max(np.abs(values))) for _, values, _ in maps))
    for points, values, stable in maps:
        axes[2].scatter(*points[~stable].T, color="#9b9b9b", s=9, linewidths=0)
        axes[2].scatter(
            *points[stable].T, c=values[stable], cmap="coolwarm",
            vmin=-limit, vmax=limit, s=13, linewidths=0,
        )
    scale = plt.cm.ScalarMappable(norm=plt.Normalize(-limit, limit), cmap="coolwarm")
    figure.colorbar(scale, ax=axes[2], shrink=0.65, label="Sector median (pixels)")
    axes[2].text(
        0.5, -0.04, "Grey: unstable, small, or sparsely sampled",
        transform=axes[2].transAxes, ha="center", fontsize=8,
    )

    for extension in ("pdf", "png"):
        figure.savefig(project / f"22_grape_registration_stability.{extension}", dpi=300)
    plt.close(figure)


def main():
    pairs = [row for row in boundary.read_rows("19_fundus_registration_qc.csv")
             if row["status"] == "pass"]
    contour_index = {
        (r["patient_id"], r["eye"], r["timepoint"]): r["json_member"]
        for r in boundary.read_rows("20_grape_contour_audit.csv")
        if r["status"] == "roi_dimensions_match"
    }
    if len(pairs) != 64 or len(contour_index) != 128:
        raise ValueError("Unexpected registration or contour audit counts.")

    pairs.sort(key=lambda row: float(row["held_out_median_px"]))
    example_index = len(pairs) // 2
    rng = np.random.default_rng(2026)
    output, accepted, skipped = [], [], []
    example = None

    with ExitStack() as stack:
        archives = {}
        for index, pair in enumerate(pairs):
            key = pair["patient_id"], pair["eye"]
            _, _, early, first = boundary.load_visit(
                pair, "early", contour_index, archives, stack
            )
            _, _, later, second = boundary.load_visit(
                pair, "late", contour_index, archives, stack
            )
            if first is None or second is None:
                raise ValueError("A crop previously accepted could not be localised.")

            matrix = np.array([[float(pair[f"m{i}{j}"]) for j in range(3)]
                               for i in range(2)])
            source, target = consensus_landmarks(early, later, matrix)
            if len(source) < 12:
                skipped.append(key)
                continue

            matrices = []
            for _ in range(n_refits):
                draw = rng.integers(len(source), size=len(source))
                fit = similarity(source[draw], target[draw])
                if fit is not None:
                    matrices.append(fit)
            if len(matrices) < 190:
                skipped.append(key)
                continue

            accepted.append(pair)
            # Use the early disc centre for both contours. Sectors describe
            # image coordinates and are not labelled as anatomical sectors.
            center = first["OD"].mean(axis=0)
            maps = []
            for label in boundary.labels:
                points = boundary.sample_boundary(first[label])
                sector_ids = sector_indices(points, center)
                values = np.vstack([
                    signed_distances(points, align(second[label], fit))
                    for fit in matrices
                ])
                plot_values = np.zeros(len(points))
                plot_stable = np.zeros(len(points), dtype=bool)

                for sector in range(n_sectors):
                    mask = sector_ids == sector
                    count = int(mask.sum())
                    result = {
                        "patient_id": key[0], "eye": key[1], "fold": pair["fold"],
                        "contour": label, "image_sector": sector,
                        "boundary_points": count, "consensus_landmarks": len(source),
                        "valid_refits": len(matrices), "signed_median_px": "",
                        "p025_px": "", "p975_px": "", "stable": "",
                    }
                    if count >= 5:
                        estimates = np.median(values[:, mask], axis=1)
                        low, mid, high = np.quantile(estimates, [0.025, 0.5, 0.975])
                        stable = bool(abs(mid) >= 1.0 and (low > 0 or high < 0))
                        result.update(
                            signed_median_px=mid, p025_px=low, p975_px=high,
                            stable=int(stable),
                        )
                        plot_values[mask] = mid
                        plot_stable[mask] = stable
                    output.append(result)
                maps.append((points, plot_values, plot_stable))

            if index == example_index:
                example = (
                    early, cv2.warpAffine(later, matrix, (boundary.size, boundary.size)),
                    first, {label: align(polygon, matrix) for label, polygon in second.items()},
                    maps,
                )

    if not output:
        raise RuntimeError("No pair supported the registration resampling analysis.")
    registration_csv = project / "22_grape_stable_sectors.csv"
    import csv
    with registration_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)

    if example is not None:
        plot_example(example)

    scored = Counter(r["contour"] for r in output if r["stable"] != "")
    stable = Counter(r["contour"] for r in output if r["stable"] == 1)
    eyes_with_stable = {(r["patient_id"], r["eye"]) for r in output if r["stable"] == 1}
    lines = [
        f"Pairs with sufficient registration refits: {len(accepted)}/64",
        f"Patients represented: {len({r['patient_id'] for r in accepted})}/39",
        f"Pairs excluded at resampling: {len(skipped)}",
        f"Optic disc sectors flagged stable: {stable['OD']}/{scored['OD']}",
        f"Optic cup sectors flagged stable: {stable['OC']}/{scored['OC']}",
        f"Eyes with at least one stable sector: {len(eyes_with_stable)}/{len(accepted)}",
    ]
    for fold in range(1, 6):
        rows = [r for r in accepted if int(r["fold"]) == fold]
        lines.append(f"Fold {fold}: {len(rows)} eyes, {len({r['patient_id'] for r in rows})} patients")
    lines.append(f"Median registration-error example rendered: {example is not None}")
    report = "\n".join(lines) + "\n"
    (project / "22_grape_stability_report.txt").write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
