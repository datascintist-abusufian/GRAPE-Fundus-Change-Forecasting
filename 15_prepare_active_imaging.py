from pathlib import Path

project = Path(__file__).resolve().parent
source = project / "14_compare_fundus_gates.py"
destination = project / "15_compare_active_fundus_gates.py"

code = source.read_text(encoding="utf-8-sig")
edits = {
    "options = [(0.0, 0.0)] + [(s, p) for s in strengths for p in penalties]":
        "options = [(s, p) for s in strengths for p in penalties]",
    "Internal imaging evaluation with nested patient folds":
        "Exploratory imaging comparison with an active trend gate",
    "14_imaging_fold_settings.csv":
        "15_active_imaging_fold_settings.csv",
    "14_imaging_patient_scores.csv":
        "15_active_imaging_patient_scores.csv",
    "14_imaging_model_report.txt":
        "15_active_imaging_report.txt",
}

for old, new in edits.items():
    if code.count(old) != 1:
        raise ValueError(f"Expected exactly one occurrence in Step 14: {old}")
    code = code.replace(old, new, 1)

compile(code, str(destination), "exec")
destination.write_text(code, encoding="utf-8")
print(f"Saved {destination}")
