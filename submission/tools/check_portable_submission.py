"""Check submission filenames with case-sensitive semantics, even on Windows.

This supplements the frozen checker without changing it. It also distinguishes
script success from the student-authored analysis still required by the rubric.
"""
from pathlib import Path
import fnmatch
import hashlib
import json

ROOT = Path(__file__).resolve().parents[2]


def main():
    problems = []
    for relative in ("submission/s1/STACK.md", "submission/s1/OPTIMISE.md",
                     "submission/s2/FINDINGS.md", "submission/s3/design.yaml",
                     "report/individual/2A202603809_ChuQuangLinh.md"):
        path = ROOT / relative
        if path.name not in {p.name for p in path.parent.iterdir()}:
            problems.append("Missing exact filename: " + relative)
    designs = [p for p in (ROOT / "submission/s3").iterdir()
               if p.is_file() and fnmatch.fnmatchcase(p.name, "DESIGN*")]
    if not designs:
        problems.append("Missing case-sensitive DESIGN artifact; lowercase design.yaml is not a substitute.")
    for line in (ROOT / "FROZEN.sha256").read_text().splitlines():
        expected, relative = line.split(maxsplit=1)
        actual = hashlib.sha256((ROOT / relative.strip()).read_bytes()).hexdigest()
        if actual != expected:
            problems.append("FROZEN changed: " + relative)
    s1 = json.loads((ROOT / "results/s1.json").read_text())
    selected = json.loads((ROOT / "results/s1" / s1["source"]).read_text())
    current = hashlib.sha256((ROOT / "lab/s1/pipeline.py").read_bytes()).hexdigest()[:16]
    if current != selected["config"]["pipeline_sha"]:
        problems.append("Current pipeline does not match the selected benchmark's source hash.")
    matrix = json.loads((ROOT / "results/s2/matrix.json").read_text())
    predictions = ROOT / "submission/s2/predictions.yaml"
    actual_predictions = hashlib.sha256(predictions.read_bytes()).hexdigest()[:16]
    if actual_predictions != matrix["predictions_sha"]:
        problems.append("Current predictions differ from the exact pre-matrix bytes. Preserve/restore the original committed record; never rewrite predictions after measuring.")
    print("FROZEN and selected-pipeline checks completed.")
    if problems:
        for issue in problems:
            print("TODO:", issue)
        raise SystemExit(1)
    print("All required artifact names present; review their content before submitting.")


if __name__ == "__main__":
    main()
