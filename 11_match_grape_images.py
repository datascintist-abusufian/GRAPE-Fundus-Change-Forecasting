import csv
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from openpyxl import load_workbook

project = Path(__file__).resolve().parent
image_extensions = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


def read_csv(filename):
    with (project / filename).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def image_key(value):
    return PurePosixPath(str(value).strip().replace("\\", "/")).stem.casefold()


def index_archive(pattern):
    archives = sorted(project.glob(pattern))
    if not archives:
        raise FileNotFoundError(f"No archive matches {pattern!r}.")

    index = defaultdict(list)
    for path in archives:
        with ZipFile(path) as archive:
            for item in archive.infolist():
                member = PurePosixPath(item.filename)
                if item.is_dir() or member.suffix.casefold() not in image_extensions:
                    continue
                if "__MACOSX" in member.parts or member.name.startswith("._"):
                    continue
                index[image_key(member.name)].append(f"{path.name}::{item.filename}")
    return index


def get_references(history_keys):
    workbook = load_workbook(project / "GRAPE_official_v1.xlsx", data_only=True)
    try:
        sheet = workbook["Follow-up"]
        if str(sheet.cell(1, 6).value).strip() != "Corresponding CFP":
            raise ValueError("Unexpected workbook image-reference column.")

        merged = {}
        for region in sheet.merged_cells.ranges:
            if region.min_col == region.max_col and region.min_col in (1, 2):
                value = sheet.cell(region.min_row, region.min_col).value
                for row in range(region.min_row + 1, region.max_row + 1):
                    merged[row, region.min_col] = value

        references = {}
        for row_number, row in enumerate(sheet.values, start=1):
            if row_number <= 2 or all(value is None for value in row):
                continue
            subject = row[0] if row[0] is not None else merged.get((row_number, 1))
            side = row[1] if row[1] is not None else merged.get((row_number, 2))
            key = int(float(subject)), str(side).strip().upper(), int(float(row[2]))
            if key in history_keys:
                if key in references:
                    raise ValueError(f"Duplicate workbook visit key: {key}")
                references[key] = row[5]

        if references.keys() != history_keys:
            raise ValueError("Workbook visits do not match the frozen history cohort.")
        return references
    finally:
        workbook.close()


def main():
    history = read_csv("04_grape_history_v1_v3.csv")
    folds = {
        int(row["patient_id"]): int(row["fold"])
        for row in read_csv("05_patient_folds.csv")
    }
    times = {
        (int(row["patient_id"]), row["eye"], int(row["visit"])):
        float(row["years_since_baseline"])
        for row in history
    }
    if len(history) != 489 or len(times) != 489:
        raise ValueError("Expected 489 unique history visits.")

    references = get_references(set(times))
    originals = index_archive("Colour Fundus Photos*.zip")
    crops = index_archive("ROI images*.zip")
    stats = Counter()
    latest_pair = {}
    full_eyes = set()

    for (patient, eye, visit), time in sorted(times.items()):
        value = references[patient, eye, visit]
        if value is None or not str(value).strip():
            stats["blank_reference"] += 1
            continue

        key = image_key(value)
        full_matches = originals.get(key, [])
        crop_matches = crops.get(key, [])
        stats["nonblank_reference"] += 1
        stats["original_unmatched"] += len(full_matches) == 0
        stats["crop_unmatched"] += len(crop_matches) == 0
        stats["original_ambiguous"] += len(full_matches) > 1
        stats["crop_ambiguous"] += len(crop_matches) > 1

        if len(full_matches) == 1:
            stats["original_unique"] += 1
            full_eyes.add((patient, eye))
        if len(crop_matches) == 1:
            stats["crop_unique"] += 1
        if len(full_matches) == len(crop_matches) == 1:
            stats["paired_visits"] += 1
            # Retain the latest visit with both views of the same photograph.
            latest_pair[patient, eye] = (visit, time, full_matches[0], crop_matches[0])

    with (project / "11_grape_matched_images.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "patient_id", "eye", "fold", "image_visit", "image_lag_years",
            "original_archive_member", "roi_archive_member",
        ])
        for (patient, eye), (visit, time, original, crop) in sorted(latest_pair.items()):
            lag = times[patient, eye, 3] - time
            writer.writerow([patient, eye, folds[patient], visit, lag, original, crop])

    eligible_patients = {patient for patient, _ in latest_pair}
    lines = [
        f"Original image members indexed: {sum(map(len, originals.values()))}",
        f"ROI image members indexed: {sum(map(len, crops.values()))}",
        f"Candidate history visits: {len(times)}",
        f"Blank / nonblank workbook references: "
        f"{stats['blank_reference']} / {stats['nonblank_reference']}",
        f"Unique original / ROI matches: {stats['original_unique']} / {stats['crop_unique']}",
        f"Unmatched nonblank references, original / ROI: "
        f"{stats['original_unmatched']} / {stats['crop_unmatched']}",
        f"Ambiguous references, original / ROI: "
        f"{stats['original_ambiguous']} / {stats['crop_ambiguous']}",
        f"Visits with both views: {stats['paired_visits']}",
        f"Eyes with an original photograph: {len(full_eyes)}/163",
        f"Eyes with a same-visit original and ROI crop: {len(latest_pair)}/163",
        f"Patients with at least one paired eye: {len(eligible_patients)}/91",
    ]
    for fold in range(1, 6):
        eyes = [key for key in latest_pair if folds[key[0]] == fold]
        patients = {patient for patient, _ in eyes}
        lines.append(f"Fold {fold}: {len(eyes)} paired eyes, {len(patients)} patients")

    report = "\n".join(lines) + "\n"
    (project / "11_grape_image_match_audit.txt").write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
