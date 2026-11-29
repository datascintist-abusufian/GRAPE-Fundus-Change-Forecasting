import csv
from collections import Counter, defaultdict
from importlib import import_module
from statistics import median

matching = import_module("11_match_grape_images")
project = matching.project


def main():
    history = matching.read_csv("04_grape_history_v1_v3.csv")
    folds = {
        int(row["patient_id"]): int(row["fold"])
        for row in matching.read_csv("05_patient_folds.csv")
    }
    times = {
        (int(row["patient_id"]), row["eye"], int(row["visit"])):
        float(row["years_since_baseline"])
        for row in history
    }
    if len(history) != 489 or len(times) != 489:
        raise ValueError("Expected 489 distinct history visits.")
    if {key[2] for key in times} != {1, 2, 3}:
        raise ValueError("Only visits 1 through 3 are eligible.")

    references = matching.get_references(set(times))
    originals = matching.index_archive("Colour Fundus Photos*.zip")
    crops = matching.index_archive("ROI images*.zip")
    matched = defaultdict(list)

    for key in sorted(times):
        reference = references[key]
        if reference is None or not str(reference).strip():
            continue
        stem = matching.image_key(reference)
        full = originals.get(stem, [])
        roi = crops.get(stem, [])
        if len(full) == 1 and len(roi) == 1:
            patient, eye, visit = key
            matched[patient, eye].append((visit, times[key], full[0], roi[0]))

    if len(matched) != 163 or sum(map(len, matched.values())) != 279:
        raise ValueError("Image match counts disagree with Step 11.")

    pairs = []
    spans = []
    pair_patients = set()
    for (patient, eye), records in sorted(matched.items()):
        if len(records) < 2:
            continue
        early, late = records[0], records[-1]
        span = late[1] - early[1]
        if span <= 0 or early[2] == late[2] or early[3] == late[3]:
            raise ValueError("A candidate pair repeats an image or has invalid timing.")
        spans.append(span)
        pair_patients.add(patient)
        pairs.append([
            patient, eye, folds[patient], early[0], late[0], span,
            times[patient, eye, 3] - late[1],
            early[2], late[2], early[3], late[3],
        ])

    with (project / "18_longitudinal_fundus_pairs.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "patient_id", "eye", "fold", "early_visit", "late_visit",
            "image_interval_years", "late_image_lag_to_visit_3_years",
            "early_full", "late_full", "early_roi", "late_roi",
        ])
        writer.writerows(pairs)

    visits_per_eye = Counter(map(len, matched.values()))
    visit_pairs = Counter((row[3], row[4]) for row in pairs)
    lines = [
        f"Eyes by number of matched imaging visits: {dict(sorted(visits_per_eye.items()))}",
        f"Eyes with a longitudinal image pair: {len(pairs)}/163",
        f"Patients with at least one longitudinal pair: {len(pair_patients)}/91",
        f"Early and late visit combinations: {dict(sorted(visit_pairs.items()))}",
    ]
    if spans:
        lines.append(
            f"Time between photographs (years): min={min(spans):.3f}, "
            f"median={median(spans):.3f}, max={max(spans):.3f}"
        )
    for fold in range(1, 6):
        rows = [row for row in pairs if row[2] == fold]
        lines.append(f"Fold {fold}: {len(rows)} eyes, {len({row[0] for row in rows})} patients")

    report = "\n".join(lines) + "\n"
    (project / "18_longitudinal_fundus_audit.txt").write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
