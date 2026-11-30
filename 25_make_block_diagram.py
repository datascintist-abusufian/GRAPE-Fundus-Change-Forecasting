"""Block diagram of the GRAPE change-measurement and forecasting pipeline.

Every picture in the diagram is real data from the median registration-error
eye (patient 63, OS), the same eye shown in Steps 19 and 22. Fundus panels are
cut from the Step 19 and Step 22 figures, so this script runs from the
repository alone. Visual field rows are read from the cohort CSV files, and the
visit 4 forecast is refitted here with the Step 24 stable-map model, using the
outer-fold penalty in 24_grape_change_forecast_settings.csv. The refit is
checked against 24_grape_change_forecast_patient_scores.csv before plotting.
"""
import csv
from importlib import import_module
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch
from PIL import Image

project = Path(__file__).resolve().parent
base = import_module("08_compare_adaptive_graph")

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.size": 6.5,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
})

INK = "#1f2a36"
EDGE = "#55657a"
PANEL = "#f3f5f8"
BLOCK = "#ffffff"
ACCENT = "#2f6690"
SIZE_MM = (183, 128)


def read_rows(name):
    with (project / name).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


# ---------------------------------------------------------------- example eye
passing = [r for r in read_rows("19_fundus_registration_qc.csv") if r["status"] == "pass"]
passing.sort(key=lambda r: float(r["held_out_median_px"]))
example = passing[len(passing) // 2]
example_key = int(example["patient_id"]), example["eye"]
if example_key != (63, "OS"):
    raise ValueError(f"Expected the Step 19/22 example eye, found {example_key}.")


# ------------------------------------------------------------- fundus panels
def panels(name, columns, rows):
    image = np.asarray(Image.open(project / name).convert("RGB"))
    return [[image[r0:r1, c0:c1] for c0, c1 in columns] for r0, r1 in rows]


# Panel bounds (pixels) of the 300 dpi figures written by Steps 19 and 22.
qc = panels("19_fundus_registration_qc.png",
            [(68, 832), (968, 1732), (1868, 2632)], [(124, 887)])[0]
early_full, later_full, edge_overlay = qc
onh = panels("22_grape_registration_stability.png",
             [(13, 1008), (1033, 2028), (2053, 3049)], [(82, 1118)])[0]
# Zoom on the disc and leave out the legends drawn in the corners.
onh = [panel[70:905, 80:915] for panel in onh]
early_onh, later_onh, change_map = onh


# ----------------------------------------------------------- forecast refit
def stable_map_forecast():
    patients, folds, _, last, slopes, gaps, actual = base.load_data()
    history = read_rows("04_grape_history_v1_v3.csv")
    keys = sorted({(int(r["patient_id"]), r["eye"]) for r in history})
    pairs = {(int(r["patient_id"]), r["eye"]): r for r in passing}
    selected = [i for i, key in enumerate(keys) if key in pairs]
    keys = [keys[i] for i in selected]
    patients, folds, last, slopes, gaps, actual = [
        a[selected] for a in (patients, folds, last, slopes, gaps, actual)
    ]
    sectors = {
        (int(r["patient_id"]), r["eye"], r["contour"], int(r["image_sector"])): r
        for r in read_rows("22_grape_stable_sectors.csv")
    }
    stable = np.array([
        [float(sectors[(*k, c, s)]["signed_median_px"])
         * (sectors[(*k, c, s)]["stable"] == "1")
         for c in ("OD", "OC") for s in range(8)]
        for k in keys
    ])
    metadata = np.array([[float(pairs[k]["image_interval_years"]),
                          float(pairs[k]["late_image_lag_to_visit_3_years"]),
                          float(pairs[k]["held_out_median_px"])] for k in keys])
    with np.load(project / "13_grape_retfound_embeddings.npz") as data:
        index = {k: i for i, k in enumerate(zip(data["patient_id"].tolist(),
                                                  data["eye"].tolist()))}
        image = data["full"][[index[k] for k in keys]].astype(float)

    outer = int(example["fold"])
    penalty = {
        (int(r["outer_fold"]), r["method"]): float(r["ridge_penalty"])
        for r in read_rows("24_grape_change_forecast_settings.csv")
    }[outer, "stable_map"]
    train, test = folds != outer, folds == outer

    center = image[train].mean(axis=0)
    _, singular, axes = np.linalg.svd(image[train] - center, full_matrices=False)
    rank = min(8, int(np.count_nonzero(singular > singular[0] * 1e-7)))
    design = np.column_stack([last, slopes, gaps, metadata,
                              (image - center) @ axes[:rank].T, stable])
    mean, scale = design[train].mean(axis=0), design[train].std(axis=0)
    scale[scale < 1e-8] = 1.0
    x = (design - mean) / scale

    forecast = last[test].copy()
    for j in range(last.shape[1]):
        observed = actual[train, j] >= 0
        p = patients[train][observed]
        if not len(p):
            continue
        _, inverse, counts = np.unique(p, return_inverse=True, return_counts=True)
        weight = 1.0 / counts[inverse]
        a = np.column_stack([np.ones(len(p)), x[train][observed]])
        target = actual[train, j][observed] - last[train, j][observed]
        reg = np.eye(a.shape[1]) * penalty
        reg[0, 0] = 0
        beta = np.linalg.solve(a.T @ (weight[:, None] * a) + reg, a.T @ (weight * target))
        forecast[:, j] += beta[0] + x[test] @ beta[1:]

    scores = {p: s for p, s, *_ in base.patient_scores(forecast, actual[test], patients[test])}
    reported = {
        int(r["patient_id"]): float(r["mae_db"])
        for r in read_rows("24_grape_change_forecast_patient_scores.csv")
        if r["method"] == "stable_map"
    }
    if any(abs(scores[p] - reported[p]) > 1e-9 for p in scores):
        raise ValueError("The refitted forecast does not reproduce Step 24.")

    row = [k for k, t in zip(keys, test) if t].index(example_key)
    history_rows = {int(r["visit"]): r for r in history
                    if (int(r["patient_id"]), r["eye"]) == example_key}
    fields = np.array([[float(history_rows[v][c]) for c in base.locations]
                       for v in (1, 2, 3)])
    return fields, forecast[row], actual[test][row]


fields, forecast, observed = stable_map_forecast()
measurable = observed >= 0
eye_mae = np.abs(forecast - observed)[measurable].mean()

cohort = {}
for line in (project / "24_grape_change_forecast_report.txt").read_text().splitlines():
    name, _, value = line.partition(": ")
    if value.endswith(" dB") and "minus" not in name:
        cohort[name] = float(value.split()[0])

# ------------------------------------------------------------------ drawing
figure = plt.figure(figsize=(SIZE_MM[0] / 25.4, SIZE_MM[1] / 25.4))
ax = figure.add_axes([0, 0, 1, 1])
ax.set_xlim(0, SIZE_MM[0])
ax.set_ylim(0, SIZE_MM[1])
ax.set_aspect("equal")
ax.axis("off")


def module(x, y, w, h, letter, title):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.6",
                                fc=PANEL, ec=EDGE, lw=0.6, zorder=0))
    ax.text(x + 1.6, y + h - 1.6, letter, weight="bold", fontsize=8.5,
            va="top", ha="left", color=INK)
    ax.text(x + 5.4, y + h - 1.85, title, weight="bold", fontsize=6.8,
            va="top", ha="left", color=INK)


def block(x, y, w, h, text, fc=BLOCK, ec=EDGE, color=INK, size=6.0, weight="normal"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.8",
                                fc=fc, ec=ec, lw=0.6, zorder=2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size,
            color=color, weight=weight, zorder=3, linespacing=1.25)


def picture(x, y, size, array, caption=None, below=True):
    ax.imshow(array, extent=(x, x + size, y, y + size), zorder=2, interpolation="lanczos")
    ax.add_patch(plt.Rectangle((x, y), size, size, fill=False, ec=INK, lw=0.4, zorder=3))
    if caption:
        ax.text(x + size / 2, y - 1.0 if below else y + size + 1.0, caption,
                ha="center", va="top" if below else "bottom", fontsize=5.8, color=INK)


def arrow(points, color=ACCENT, lw=0.9):
    xs, ys = zip(*points)
    ax.plot(xs[:-1] + (xs[-1],), ys[:-1] + (ys[-1],), color=color, lw=lw,
            solid_capstyle="butt", zorder=1.5)
    ax.annotate("", xy=points[-1], xytext=points[-2],
                arrowprops=dict(arrowstyle="-|>,head_length=0.32,head_width=0.18",
                                color=color, lw=lw, shrinkA=0, shrinkB=0), zorder=4)


def strip(x, y, w, h, values, cmap, vmin, vmax, mask=None):
    data = np.ma.masked_array(values[None, :], mask=None if mask is None else ~mask[None, :])
    colormap = plt.get_cmap(cmap).copy()
    colormap.set_bad("#c9ced6")
    ax.imshow(data, extent=(x, x + w, y, y + h), cmap=colormap, vmin=vmin, vmax=vmax,
              aspect="auto", interpolation="nearest", zorder=2)
    ax.add_patch(plt.Rectangle((x, y), w, h, fill=False, ec=INK, lw=0.35, zorder=3))


def colour_key(x, y, w, h, cmap, vmin, vmax, label):
    ax.imshow(np.linspace(0, 1, 256)[None, :], extent=(x, x + w, y, y + h),
              cmap=cmap, aspect="auto", zorder=2)
    ax.add_patch(plt.Rectangle((x, y), w, h, fill=False, ec=INK, lw=0.35, zorder=3))
    ax.text(x - 0.8, y + h / 2, f"{vmin:g}", ha="right", va="center", fontsize=5.4)
    ax.text(x + w + 0.8, y + h / 2, f"{vmax:g}", ha="left", va="center", fontsize=5.4)
    ax.text(x + w / 2, y + h + 0.7, label, ha="center", va="bottom", fontsize=5.4)


# --- top row: change measurement ------------------------------------------
top, top_h = 66, 60
module(2, top, 36, top_h, "a", "Serial fundus input")
picture(8.5, top + 31.5, 23, early_full, "Visit 1")
picture(8.5, top + 5, 23, later_full,
        f"Visit 2 (+{float(example['image_interval_years']):.2f} y)")

module(42, top, 40, top_h, "b", "Landmark registration")
block(45, top + 44, 34, 9, "Green channel + CLAHE\nSIFT, mutual ratio test")
block(45, top + 32, 34, 9, "RANSAC similarity fit\nheld-out landmark check")
arrow([(62, top + 44), (62, top + 41)])
picture(50, top + 5, 24, edge_overlay)
ax.text(62, top + 4.2, f"Vessel edges: visit 1 (red), visit 2 (cyan)\n"
        f"median held-out error {float(example['held_out_median_px']):.2f} px",
        ha="center", va="top", fontsize=5.3, linespacing=1.2)
arrow([(62, top + 32), (62, top + 29)])

module(86, top, 52, top_h, "c", "Optic disc and cup contour transfer")
block(89, top + 44, 46, 9, "Warp visit 2 photograph and its OD/OC\nannotations onto the visit 1 frame")
picture(89, top + 13, 22, early_onh, "Visit 1: OD (blue),\nOC (yellow)")
picture(113, top + 13, 22, later_onh, "Registered visit 2\n(dashed: visit 1 contours)")
arrow([(112, top + 44), (112, top + 36)])

module(142, top, 39, top_h, "d", "Signed boundary change")
block(145, top + 44, 33, 9, "200 bootstrap refits\n8 sectors × OD, OC")
picture(150, top + 17, 23, change_map)
colour_key(152, top + 9.5, 19, 1.6, "coolwarm", -6, 6, "Sector median (px)")
ax.text(161.5, top + 7.6, "grey: not stable across refits", ha="center", va="top",
        fontsize=5.2, color="#555555")
arrow([(161.5, top + 44), (161.5, top + 40.5)])

arrow([(38, top + 30), (42, top + 30)])
arrow([(82, top + 30), (86, top + 30)])
arrow([(138, top + 30), (142, top + 30)])

# --- bottom row: forecasting ----------------------------------------------
bottom, bottom_h = 2, 60
module(2, bottom, 179, bottom_h, "e", "Visit 4 visual field forecast")
CHANGE = "#b5523b"

in_x, in_w = 8, 50
ax.text(in_x, bottom + 51, "Perimetry, visits 1–3 (59 test locations)",
        fontsize=6.0, weight="bold", va="center")
for i, visit in enumerate((1, 2, 3)):
    yy = bottom + 45.5 - i * 4.2
    strip(in_x + 6, yy, in_w - 6, 3.0, fields[i], "gray", 0, 35, fields[i] >= 0)
    ax.text(in_x + 5, yy + 1.5, f"V{visit}", ha="right", va="center", fontsize=5.8)
colour_key(in_x + 12, bottom + 30, 22, 1.6, "gray", 0, 35, "Sensitivity (dB)")

field_y, photo_y = bottom + 19, bottom + 8
block(in_x, field_y, in_w, 7, "Latest value, pointwise slope,\nfollow-up gap")
block(in_x, photo_y, in_w, 7, "Frozen RETFound encoder → 1,024 features\n→ training-fold PCA (≤ 8)")
arrow([(in_x + in_w - 3, bottom + 37.1), (in_x + in_w - 3, field_y + 7)], color=EDGE, lw=0.7)

# visit 2 photograph from a into the encoder
arrow([(8.5, top + 16.5), (3.0, top + 16.5), (3.0, photo_y + 3.5), (in_x, photo_y + 3.5)],
      color=EDGE, lw=0.7)

node_x, node_y = 70, bottom + 17
arrow([(in_x + in_w, field_y + 3.5), (node_x - 4, field_y + 3.5), (node_x - 4, node_y),
       (node_x - 2.2, node_y)], color=EDGE, lw=0.7)
ax.plot([in_x + in_w, node_x - 4, node_x - 4], [photo_y + 3.5, photo_y + 3.5, node_y],
        color=EDGE, lw=0.7, zorder=1.5)
# stable change vector from d
arrow([(161.5, top), (161.5, top - 2.2), (node_x, top - 2.2), (node_x, node_y + 2.2)],
      color=CHANGE, lw=0.8)
ax.text(node_x + 1.0, bottom + 35, "16 stable sector\nchanges from d", ha="left",
        va="center", fontsize=5.4, color=CHANGE, linespacing=1.2)
ax.add_patch(Circle((node_x, node_y), 2.2, fc=BLOCK, ec=INK, lw=0.7, zorder=3))
ax.text(node_x, node_y - 0.1, "‖", ha="center", va="center", fontsize=7, zorder=4)
ax.text(node_x + 2.0, node_y - 2.6, "concatenate", ha="left", va="top", fontsize=5.2)

model_x, model_w = 78, 30
block(model_x, node_y - 9, model_w, 18,
      "Ridge residual model\nper test location\n\nvisit 4 = visit 3 + Δ\n"
      "penalty tuned on inner\npatient folds",
      fc="#e9f0f6", ec=ACCENT, color=INK)
arrow([(node_x + 2.2, node_y), (model_x, node_y)])

out_x, out_w = 116, 50
arrow([(model_x + model_w, node_y), (112, node_y), (112, bottom + 47), (out_x + 1, bottom + 47)])
ax.text(out_x, bottom + 51, "Output for this eye (held-out fold)", fontsize=6.0,
        weight="bold", va="center")
rows = [("Forecast", forecast, "gray", 0, 35),
        ("Observed", observed, "gray", 0, 35),
        ("|Error|", np.abs(forecast - observed), "magma_r", 0, 15)]
for i, (label, values, cmap, lo, hi) in enumerate(rows):
    yy = bottom + 45.5 - i * 4.2
    strip(out_x + 12, yy, out_w - 6, 3.0, values, cmap, lo, hi, measurable)
    ax.text(out_x + 11, yy + 1.5, label, ha="right", va="center", fontsize=5.8)
colour_key(out_x + 15, bottom + 30, 14, 1.6, "gray", 0, 35, "Sensitivity (dB)")
colour_key(out_x + 38, bottom + 30, 13, 1.6, "magma_r", 0, 15, "|Error| (dB)")
ax.text(out_x + 12 + (out_w - 6) / 2, bottom + 27.2,
        f"Eye MAE {eye_mae:.2f} dB · light grey: below measurable range",
        ha="center", va="top", fontsize=5.3)

# cohort comparison: dot plot on a labelled axis
names = [("persistence", "Visit 3 carried forward"), ("perimetry", "Perimetry only"),
         ("latest_photo", "+ latest photo"), ("stable_map", "+ photo + change map")]
ax.text(out_x, bottom + 20, "Cohort MAE, 39 patients", fontsize=6.0,
        weight="bold", va="center")
axis_x0, axis_x1, lo, hi = out_x + 30, out_x + 60, 3.0, 3.25
to_x = lambda v: axis_x0 + (v - lo) / (hi - lo) * (axis_x1 - axis_x0)
for i, (key, label) in enumerate(names):
    yy = bottom + 16 - i * 3.0
    value = cohort[key]
    ax.plot([axis_x0, axis_x1], [yy, yy], color="#d5dae1", lw=0.4, zorder=1)
    ax.add_patch(Circle((to_x(value), yy), 0.85, zorder=3, ec="none",
                        fc="#8a96a6" if key == "persistence" else ACCENT))
    ax.text(axis_x0 - 1, yy, label, ha="right", va="center", fontsize=5.6)
    ax.text(axis_x1 + 1, yy, f"{value:.2f}", ha="left", va="center", fontsize=5.6)
axis_y = bottom + 5.4
ax.plot([axis_x0, axis_x1], [axis_y, axis_y], color=INK, lw=0.5)
for tick in (3.0, 3.1, 3.2):
    ax.plot([to_x(tick)] * 2, [axis_y, axis_y - 0.8], color=INK, lw=0.5)
    ax.text(to_x(tick), axis_y - 1.2, f"{tick:.1f}", ha="center", va="top", fontsize=5.2)
ax.text(axis_x1 + 1, axis_y - 1.2, "dB", ha="left", va="top", fontsize=5.2)

for extension in ("pdf", "png", "svg"):
    output = project / f"25_grape_block_diagram.{extension}"
    figure.savefig(output, dpi=600 if extension == "png" else None, facecolor="white")
    print(f"Saved {output}")
print(f"Example eye {example_key}: refitted forecast matches Step 24; eye MAE {eye_mae:.3f} dB")
plt.close(figure)
