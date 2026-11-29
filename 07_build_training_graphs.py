import csv
from collections import Counter, defaultdict
from itertools import combinations
from math import isfinite, sqrt
from pathlib import Path
from statistics import mean, median

project = Path(__file__).resolve().parent
locations = [f"vf_{i:02d}" for i in range(61) if i not in {21, 32}]
neighbours_per_location = 4


def read_csv(filename):
    with (project / filename).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def change_profile(visits):
    times = [float(visits[v]["years_since_baseline"]) for v in (1, 2, 3)]
    if not all(map(isfinite, times)) or not times[0] < times[1] < times[2]:
        raise ValueError("History visit times must be finite and increasing.")

    time_mean = mean(times)
    centered_times = [time - time_mean for time in times]
    time_variation = sum(time * time for time in centered_times)
    slopes = []
    for location in locations:
        values = [float(visits[v][location]) for v in (1, 2, 3)]
        if any(not isfinite(value) or (value < 0 and value != -1) for value in values):
            raise ValueError(f"Unexpected history value at {location}.")
        # Project the below-range code to the measurable floor for graph construction.
        values = [max(0.0, value) for value in values]
        slopes.append(sum(t * value for t, value in zip(centered_times, values))
                      / time_variation)

    eye_wide_change = median(slopes)
    return [slope - eye_wide_change for slope in slopes]


def build_graph(profiles):
    columns = list(zip(*profiles))
    standardized = []
    for column in columns:
        center = mean(column)
        residuals = [value - center for value in column]
        norm = sqrt(sum(value * value for value in residuals))
        standardized.append([value / norm for value in residuals] if norm else residuals)

    candidates = defaultdict(list)
    for i, j in combinations(range(len(locations)), 2):
        correlation = sum(a * b for a, b in zip(standardized[i], standardized[j]))
        if correlation > 0:
            candidates[i].append((correlation, j))
            candidates[j].append((correlation, i))

    edges = {}
    for i, options in candidates.items():
        strongest = sorted(options, key=lambda item: (-item[0], item[1]))
        for correlation, j in strongest[:neighbours_per_location]:
            edges[min(i, j), max(i, j)] = correlation
    return edges


def count_components(edges):
    adjacency = [set() for _ in locations]
    for i, j in edges:
        adjacency[i].add(j)
        adjacency[j].add(i)

    remaining = set(range(len(locations)))
    components = 0
    while remaining:
        components += 1
        stack = [remaining.pop()]
        while stack:
            for neighbour in adjacency[stack.pop()] & remaining:
                remaining.remove(neighbour)
                stack.append(neighbour)
    return components


def main():
    fold_rows = read_csv("05_patient_folds.csv")
    folds = {int(row["patient_id"]): int(row["fold"]) for row in fold_rows}
    if len(fold_rows) != 91 or len(folds) != 91 or set(folds.values()) != set(range(1, 6)):
        raise ValueError("Unexpected patient fold file.")

    histories = defaultdict(dict)
    for row in read_csv("04_grape_history_v1_v3.csv"):
        key = int(row["patient_id"]), row["eye"]
        visit = int(row["visit"])
        if visit in histories[key]:
            raise ValueError("Duplicate eye and visit in the history file.")
        histories[key][visit] = row

    if len(histories) != 163 or {patient for patient, _ in histories} != set(folds):
        raise ValueError("History patients and eyes disagree with the frozen cohort.")

    profiles_by_patient = defaultdict(list)
    for (patient, _), visits in sorted(histories.items()):
        if set(visits) != {1, 2, 3}:
            raise ValueError("Expected three history visits per eye.")
        profiles_by_patient[patient].append(change_profile(visits))

    patient_profiles = {
        patient: [mean(values) for values in zip(*profiles)]
        for patient, profiles in profiles_by_patient.items()
    }

    graph_sets, output_rows = [], []
    lines = ["Training-only graphs of co-changing visual field locations"]
    for fold in range(1, 6):
        training = [patient_profiles[p] for p in sorted(folds) if folds[p] != fold]
        edges = build_graph(training)
        graph_sets.append(set(edges))
        degree = Counter(node for edge in edges for node in edge)
        isolated = len(locations) - len(degree)
        components = count_components(edges)
        strength = f"{median(edges.values()):.3f}" if edges else "undefined"

        lines.append(
            f"Fold {fold}: {len(training)} training patients, "
            f"{len(edges)} edges, {isolated} isolated locations, "
            f"{components} components, median edge correlation={strength}"
        )

        for (i, j), correlation in sorted(edges.items()):
            output_rows.append([fold, locations[i], locations[j], correlation])

    overlaps = [
        len(first & second) / len(first | second)
        for first, second in combinations(graph_sets, 2)
        if first | second
    ]
    if overlaps:
        lines.append(
            f"Pairwise edge overlap (Jaccard): min={min(overlaps):.3f}, "
            f"median={median(overlaps):.3f}, max={max(overlaps):.3f}"
        )

    with (project / "07_training_graph_edges.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(["held_out_fold", "location_a", "location_b", "correlation"])
        writer.writerows(output_rows)

    report = "\n".join(lines) + "\n"
    (project / "07_training_graph_audit.txt").write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
