# GRAPE fundus change measurement and visual field forecasting

This repository contains the code, figures, and derived results for measuring optic disc and cup boundary differences between serial colour fundus photographs and testing their value for forecasting the next visual field.

## Imaging workflow

![Block diagram of the pipeline with real images from one GRAPE eye: serial fundus input, landmark registration, optic disc and cup contour transfer, signed boundary change map, and the visit 4 visual field forecast](25_grape_block_diagram.png)

**a,** Visit 1 and visit 2 colour fundus photographs of the same eye. **b,** Landmark registration of the visit 2 photograph; the overlay shows vessel edges from both visits after alignment. **c,** Optic disc (OD) and optic cup (OC) annotations placed in the visit 1 frame. **d,** Signed sector-wise boundary change, with sectors that are not stable across 200 bootstrap refits shown in grey. **e,** The visit 4 forecast. Perimetry features, frozen RETFound features of the latest photograph and the 16 stable sector changes are concatenated and passed to a per-location ridge model of change from visit 3. Strips show the 59 test locations in data order, not their spatial layout. The output rows are the held-out forecast for this eye, the observed field and the absolute error. The dot plot gives cohort MAE from Step 24. All images and values come from the median registration-error eye (patient 63, left eye), which was chosen without reference to visual field outcomes. [Open the figure PDF](25_grape_block_diagram.pdf) · [SVG](25_grape_block_diagram.svg).

### Actual input and output from a matched GRAPE eye

![Actual early and registered later fundus images with optic disc and cup contours and the resulting signed sector change map](22_grape_registration_stability.png)

**Left:** Early photograph with supplied annotations. **Middle:** Registered later photograph. Dashed lines show the early contours and solid lines show the later contours. **Right:** The measured signed boundary differences, with sectors that fail the display criteria shown in grey. Positive values mean an early boundary point lies inside the later contour. Distances are measured in pixels on the 1,024-pixel registration canvas. [Open the figure PDF](22_grape_registration_stability.pdf).

The example was selected by median registration error, independently of visual field outcomes. The map shows observed annotation displacement. Registration uncertainty and differences between graders can contribute to the signal, and clinical progression was not independently adjudicated.

## Analysis and outputs

| Steps | Analysis | Start here |
| --- | --- | --- |
| 01–06 | Verify the source workbook, build the cohort, freeze patient folds, and run reference forecasts | [Workbook audit](02_verify_grape_visits.txt) · [Patient folds](05_patient_folds.csv) · [Pointwise trend report](06_pointwise_report.txt) |
| 07–10 | Build training-fold graphs and compare field-only models | [Graph script](07_build_training_graphs.py) · [Results workbook](10_grape_final_results.xlsx) · [Forecast figure](10_grape_forecast_comparison.pdf) |
| 11–17 | Match and decode fundus images, extract RETFound embeddings, and compare full photographs with optic nerve head crops | [Matching audit](11_grape_image_match_audit.txt) · [Encoder script](13_extract_grape_retfound.py) · [Imaging workbook](16_grape_imaging_results.xlsx) · [Single-visit workflow figure](17_grape_fundus_imaging_workflow.pdf) |
| 18–22 | Identify serial pairs, register images, map crop contours, and assess stability | [Pair audit](18_longitudinal_fundus_audit.txt) · [Registration QC](19_fundus_registration_qc.pdf) · [Crop overlays](20_grape_contour_qc.pdf) · [Unfiltered map](21_grape_boundary_example.pdf) · [Sector measurements](22_grape_stable_sectors.csv) |
| 23 | Test unchanged contours and injected contour displacement | [Control script](23_validate_grape_change_measurement.py) · [Control figure](23_grape_registration_controls.pdf) · [Control report](23_grape_registration_control_report.txt) |
| 24 | Compare longitudinal forecasts on the same eyes under nested patient-fold evaluation | [Forecast script](24_test_grape_change_forecast.py) · [Fold settings](24_grape_change_forecast_settings.csv) · [Patient scores](24_grape_change_forecast_patient_scores.csv) · [Final report](24_grape_change_forecast_report.txt) |
| 25 | Draw the pipeline block diagram from the Step 19 and 22 figures and a refit of the Step 24 forecast, checked against the Step 24 scores | [Figure script](25_make_block_diagram.py) · [Block diagram](25_grape_block_diagram.pdf) |

## Main findings

- **Registration:** 64 of 80 candidate longitudinal pairs passed QC, representing 39 patients. Median held-back landmark error was 1.11 pixels.
- **Measurement controls:** The pipeline flagged 0 of 1,024 unchanged sectors and recovered the direction in 128 of 128 target sectors after a known contour-only perturbation. These controls held the original annotations fixed.
- **Forecasting:** On the 39-patient subset, the stability-filtered map increased MAE by 0.0428 dB relative to the latest-photograph model (conditional paired bootstrap 95% interval 0.0169 to 0.0727 dB). Visit 3 persistence had the lowest observed MAE, 3.0774 dB.

## Data and reproduction

### Dataset sources

| Dataset | Role in this project | Source |
| --- | --- | --- |
| **GRAPE v1** | Main study data, including colour fundus photographs, optic nerve head crops, disc and cup annotations, and visual field and clinical records | [Official Figshare collection](https://doi.org/10.6084/m9.figshare.c.6406319.v1) |
| **FIRE, 28-pair test subset** | External registration benchmark with 56 photographs and 28 reference landmark files | [Exact GPOreg data version used in this study](https://github.com/xintian-99/GPOreg/tree/eebf952b6fea9c5243dfbb7a11a41ac263bec4c6/data/fire) |

GRAPE acquisition and annotation details are documented in the [GRAPE data descriptor](https://doi.org/10.1038/s41597-023-02424-4). The FIRE benchmark is described in the [FIRE dataset paper](https://doi.org/10.35119/maio.v1i4.42). The linked FIRE subset contains pairs A12–A14, P40–P49 and S57–S71. Its reference coordinates assess image registration.

### Download GRAPE

Open the [GRAPE v1 collection](https://doi.org/10.6084/m9.figshare.c.6406319.v1) and download the clinical workbook, colour fundus photographs, ROI images and JSON annotations needed by the scripts. The collection also provides annotated images and the drawing helper. Place the source files next to the scripts using the filenames listed below. Step 02 downloads and verifies the official workbook as `GRAPE_official_v1.xlsx`.

### Download the FIRE benchmark subset

For a fresh download, run the following in the repository folder using PowerShell.

```powershell
git clone https://github.com/xintian-99/GPOreg.git fire_upstream
if ($LASTEXITCODE -ne 0) { throw 'FIRE source download failed.' }
git -C fire_upstream checkout --detach eebf952b6fea9c5243dfbb7a11a41ac263bec4c6
if ($LASTEXITCODE -ne 0) { throw 'Could not select the study data version.' }
Copy-Item -LiteralPath '.\fire_upstream\data\fire' -Destination '.\fire' -Recurse -ErrorAction Stop
```

The resulting `fire/img` directory contains the photographs and `fire/gt_kps` contains the reference landmark files. The upstream `geo_kps_1000` directory contains additional matched keypoints. Dataset attribution and reuse terms are provided by the original data authors and the [GPOreg data notice](https://github.com/xintian-99/GPOreg/blob/eebf952b6fea9c5243dfbb7a11a41ac263bec4c6/LICENSE).

Scripts resolve their inputs relative to the script directory and write numbered outputs there. Keep the scripts, source archives, and derived files together. Use the archive names expected by Steps 11 and 20, or update those paths for your downloads. The workflow was run in Windows PowerShell. It requires Python with NumPy, SciPy, openpyxl, Pillow, Matplotlib, OpenCV, PyTorch, torchvision, timm and huggingface_hub. The annotation scripts use Windows `tar.exe` to read `json.rar`. Step 13 downloads the [RETFound colour fundus checkpoint](https://huggingface.co/bitfount/RETFound_MAE) when needed.

For the longitudinal experiment, use the supplied cohort and embeddings to start at Step 18, then run Steps 19–24 in order. Steps 18–23 also require the original colour fundus photographs, ROI archives, and JSON annotations from Figshare.

### Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python 18_audit_longitudinal_fundus.py
```

On Linux or macOS, install `bsdtar` (libarchive) and change `"tar.exe"` to `"bsdtar"` in `20_audit_grape_contours.py` so `json.rar` can be read.

### Source files expected in the repository folder

These files are not included. Download them from Figshare and place them next to the scripts.

| File | Used by | Notes |
| --- | --- | --- |
| `VF and clinical information*.xlsx` | Step 01 | Checked against the Figshare API |
| `GRAPE_official_v1.xlsx` | Steps 02–04, 11, 14–15 | Written by Step 02 from the Figshare workbook |
| `Colour Fundus Photos*.zip` | Steps 11–13, 18–23 | Original colour fundus photographs |
| `ROI images*.zip` | Steps 11–13, 18–23 | Optic nerve head crops |
| `json.rar` | Steps 20–23 | Disc and cup contour annotations |

## Citation

If you refer to this work, please cite this repository (see [`CITATION.cff`](CITATION.cff), or use **Cite this repository** on GitHub) and the GRAPE data descriptor:

> Huang X, Kong X, Shen Z, Jin K, Ye J. GRAPE: A multi-modal dataset of longitudinal follow-up visual field and fundus images for glaucoma management. *Scientific Data*. 2023. https://doi.org/10.1038/s41597-023-02424-4

## Licence

Copyright © 2026 Md Abu Sufian. All rights reserved. The repository is shared for viewing and academic review; reuse requires written permission. See [`LICENSE`](LICENSE). GRAPE data and the RETFound checkpoint remain under their own terms.

This is research code. It is not a medical device and must not be used for clinical decisions.

## Author

**Md Abu Sufian**, PhD researcher in Computer Science, University of East London  
[abusufian.dev](https://abusufian.dev) · [ORCID 0009-0007-3503-6942](https://orcid.org/0009-0007-3503-6942) · [Google Scholar](https://scholar.google.com/citations?user=8ozStcUAAAAJ)
