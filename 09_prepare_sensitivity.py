from pathlib import Path

project = Path(__file__).resolve().parent
source = project / "08_compare_adaptive_graph.py"
destination = project / "09_forced_trend_sensitivity.py"

code = source.read_text(encoding="utf-8-sig")
replacements = [
    (
        '"uniform": [(strength, 0.0) for strength in strengths],',
        '"uniform": [(strength, 0.0) for strength in strengths if strength > 0],',
    ),
    (
        '[(s, m) for s in strengths for m in mixes if s > 0 or m == 0]',
        '[(s, m) for s in strengths for m in mixes if s > 0 and m > 0]',
    ),
    (
        '"Nested patient-fold evaluation"',
        '"Sensitivity analysis: nested evaluation with mandatory trend adjustment"',
    ),
    ('08_nested_model_settings.csv', '09_forced_trend_settings.csv'),
    ('08_nested_patient_scores.csv', '09_forced_trend_patient_scores.csv'),
    ('08_nested_model_report.txt', '09_forced_trend_report.txt'),
]

for old, new in replacements:
    expected = 2 if old.startswith("[(s, m)") else 1
    if code.count(old) != expected:
        raise ValueError(f"Step 8 script differs from the expected version: {old}")
    code = code.replace(old, new)

compile(code, str(destination), "exec")
destination.write_text(code, encoding="utf-8")
print(f"Saved {destination}")
