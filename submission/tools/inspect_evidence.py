"""Print calculations from raw lab outputs; never rewrite measured JSON.

Run from the repository root: python submission/tools/inspect_evidence.py
AI-assisted utility. Interpret the output yourself in your personal analysis.
"""
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def read(relative):
    return json.loads((ROOT / relative).read_text(encoding="utf-8"))


def main():
    matrix_path = ROOT / "results/s2/matrix.json"
    if matrix_path.exists():
        matrix = read("results/s2/matrix.json")["seconds"]
        print("S2 speed-up relative to each sequential workload:")
        for workload in ("w1", "w2", "w3"):
            base = matrix[f"{workload}/sequential"]
            for mode in ("threads", "processes", "async"):
                duration = matrix[f"{workload}/{mode}"]
                print(workload, mode, None if duration is None else base / duration)

    scaling_path = ROOT / "results/s2/scale_w1_processes.json"
    if scaling_path.exists():
        seconds = read("results/s2/scale_w1_processes.json")["seconds"]
        ns = np.array(sorted(map(int, seconds)), dtype=float)
        durations = np.array([seconds[str(int(n))] for n in ns])
        if 1 not in ns:
            raise ValueError("Amdahl fit needs the measured n=1 baseline")
        speedups = seconds["1"] / durations
        x, y = 1 - 1 / ns, 1 / speedups - 1 / ns
        serial = float(np.clip(np.dot(x, y) / np.dot(x, x), 0, 1))
        print("Amdahl s (least squares in normalized time):", serial)
        print("Includes process startup and IPC; not a direct code serial fraction measurement.")
        for n, speedup in zip(ns, speedups):
            fitted = 1 / (serial + (1 - serial) / n)
            print(f"n={int(n)} measured={speedup:.6f} fitted={fitted:.6f} efficiency={speedup/n:.6f}")

    for path in sorted((ROOT / "results/s1").glob("bench_*.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        print(path.name, "GPU-valid:", run.get("valid"))
        for stage in ("train", "infer"):
            print(stage, {k: v for k, v in run.get(stage, {}).items()
                          if k not in ("losses", "per_batch_ms", "batch_sizes")})


if __name__ == "__main__":
    main()
