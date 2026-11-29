import csv
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

project = Path(__file__).resolve().parent
with (project / "11_grape_matched_images.csv").open(
    encoding="utf-8-sig", newline=""
) as handle:
    manifest = list(csv.DictReader(handle))

eligible = [row for row in manifest if int(row["image_visit"]) == 3]
if not eligible:
    raise ValueError("No matched image pairs are available at visit 3.")
example = min(eligible, key=lambda row: (int(row["patient_id"]), row["eye"]))


def read_image(reference):
    filename, member = reference.split("::", 1)
    with ZipFile(project / filename) as archive:
        with Image.open(BytesIO(archive.read(member))) as image:
            return image.convert("RGB")


figure = plt.figure(figsize=(9.4, 6.5), layout="constrained")
grid = figure.add_gridspec(2, 2, height_ratios=[3.2, 1.4])

for index, (field, title) in enumerate([
    ("original_archive_member", "A  Full colour fundus photograph"),
    ("roi_archive_member", "B  Optic nerve head crop"),
]):
    axis = figure.add_subplot(grid[0, index])
    axis.imshow(read_image(example[field]))
    axis.set_title(title, loc="left", fontsize=11, fontweight="bold")
    axis.axis("off")

pipeline = figure.add_subplot(grid[1, :])
pipeline.axis("off")
pipeline.set_title("C  Image processing and visual field forecasting",
                   loc="left", fontsize=11, fontweight="bold")
stages = [
    "Full photo or crop\n224 × 224 RGB",
    "Frozen RETFound\n1,024 features",
    "Training-fold PCA\nUp to 8 components",
    "Gate + perimetry\nVisit 4 forecast",
]
positions = [0.12, 0.37, 0.62, 0.87]

for position, label in zip(positions, stages):
    pipeline.text(
        position, 0.58, label, transform=pipeline.transAxes,
        ha="center", va="center", fontsize=10,
        bbox={"boxstyle": "round,pad=0.55", "facecolor": "#edf3f7",
              "edgecolor": "#315974"},
    )

for left, right in zip(positions, positions[1:]):
    pipeline.annotate(
        "", xy=(right - 0.107, 0.58), xytext=(left + 0.107, 0.58),
        xycoords="axes fraction", textcoords="axes fraction",
        arrowprops={"arrowstyle": "->", "color": "#315974", "lw": 1.3},
    )

pipeline.text(
    0.5, 0.13, "The same encoder processes both views in separate model runs.",
    transform=pipeline.transAxes, ha="center", fontsize=9,
)

for extension in ("pdf", "png"):
    output = project / f"17_grape_fundus_imaging_workflow.{extension}"
    figure.savefig(output, dpi=300, bbox_inches="tight", facecolor="white")
    print(f"Saved {output}")

plt.close(figure)
