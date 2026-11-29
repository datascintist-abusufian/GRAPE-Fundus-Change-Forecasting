import csv
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from statistics import median
from zipfile import ZipFile

from PIL import Image

project = Path(__file__).resolve().parent
views = {
    "full": "original_archive_member",
    "roi": "roi_archive_member",
}


def describe(values):
    return f"min={min(values):.3f}, median={median(values):.3f}, max={max(values):.3f}"


def main():
    with (project / "11_grape_matched_images.csv").open(
        encoding="utf-8-sig", newline=""
    ) as handle:
        manifest = list(csv.DictReader(handle))

    eyes = {(row["patient_id"], row["eye"]) for row in manifest}
    patients = {row["patient_id"] for row in manifest}
    if len(manifest) != 163 or len(eyes) != 163 or len(patients) != 91:
        raise ValueError("Image manifest does not match the frozen cohort.")

    fold_by_patient = {}
    visits = Counter()
    lags = []
    results = []
    valid_pairs = Counter()

    with ExitStack() as stack:
        archives = {}
        for row in manifest:
            patient = row["patient_id"]
            fold = int(row["fold"])
            visit = int(row["image_visit"])
            lag = float(row["image_lag_years"])
            if fold not in range(1, 6) or fold_by_patient.setdefault(patient, fold) != fold:
                raise ValueError("Invalid or inconsistent patient fold.")
            if visit not in (1, 2, 3) or not 0 <= lag < float("inf"):
                raise ValueError("Invalid image timing in the matching manifest.")
            if (visit == 3) != (abs(lag) < 1e-10):
                raise ValueError("Image visit and lag are inconsistent.")
            visits[visit] += 1
            lags.append(lag)

            decoded_views = 0
            for view, column in views.items():
                archive_name, member = row[column].split("::", 1)
                if Path(archive_name).name != archive_name:
                    raise ValueError("Expected a ZIP filename in the project folder.")

                width = height = image_format = mode = error = ""
                try:
                    if archive_name not in archives:
                        archives[archive_name] = stack.enter_context(
                            ZipFile(project / archive_name)
                        )
                    with archives[archive_name].open(member) as stream:
                        with Image.open(stream) as image:
                            image.load()
                            width, height = image.size
                            image_format, mode = image.format, image.mode
                            if min(width, height) < 2:
                                raise ValueError("Invalid image dimensions.")
                    decoded_views += 1
                except (OSError, KeyError, ValueError, RuntimeError) as exc:
                    error = f"{type(exc).__name__}: {exc}"

                results.append([
                    patient, row["eye"], fold, visit, lag, view, archive_name,
                    member, width, height, image_format, mode, error,
                ])

            if decoded_views == len(views):
                valid_pairs[fold] += 1

    with (project / "12_grape_image_qc.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "patient_id", "eye", "fold", "image_visit", "image_lag_years",
            "view", "archive", "member", "width_px", "height_px",
            "format", "mode", "decode_error",
        ])
        writer.writerows(results)

    expected_by_fold = Counter(int(row["fold"]) for row in manifest)
    lines = [
        f"Selected image pairs: {len(manifest)}",
        f"Fully decodable image pairs: {sum(valid_pairs.values())}/{len(manifest)}",
        f"Image lag relative to visit 3 (years): {describe(lags)}",
        f"Selected image visit counts: {dict(sorted(visits.items()))}",
    ]
    for view in views:
        rows = [item for item in results if item[5] == view]
        good = [item for item in rows if not item[12]]
        modes = Counter(item[11] for item in good)
        dimensions = Counter((item[8], item[9]) for item in good)
        lines.append(f"{view}: decoded {len(good)}/{len(rows)} | modes: {dict(modes)}")
        lines.append(f"{view}: five most common dimensions: {dimensions.most_common(5)}")

    for fold in sorted(expected_by_fold):
        lines.append(f"Fold {fold}: {valid_pairs[fold]}/{expected_by_fold[fold]} decodable pairs")

    report = "\n".join(lines) + "\n"
    (project / "12_grape_image_qc_report.txt").write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
