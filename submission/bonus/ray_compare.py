"""AI-assisted comparison of the frozen W1 workload on one local machine.

Run from repository root with the Ray-enabled virtual environment:
  .venv/Scripts/python.exe submission/bonus/ray_compare.py --output results/bonus/ray_compare.json

Startup costs are reported separately. Warm timings use already running workers,
while cold timings include startup and the first identical W1 task batch. Ray's
Windows support is beta; no claim is made about multi-node operation.
References: https://docs.ray.io/en/latest/ray-overview/installation.html
            https://docs.ray.io/en/latest/ray-core/api/doc/ray.init.html
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import platform
import statistics
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from lab.s2.workloads import W1_STEPS, w1_route_cost


def invoke(task):
    return w1_route_cost(*task)


def timed(function):
    start = time.perf_counter()
    value = function()
    return time.perf_counter() - start, value


def probe(_):
    time.sleep(0.05)
    return os.getpid()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=4)
    parser.add_argument("--tasks", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, default=Path("results/bonus/ray_compare.json"))
    args = parser.parse_args()
    if min(args.n, args.tasks, args.repeats) < 1:
        parser.error("n, tasks and repeats must be positive")
    if args.output.exists():
        parser.error(f"refusing to overwrite evidence: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tasks = [(i + 1,) for i in range(args.tasks)]
    evidence = {
        "time": time.time(), "python": platform.python_version(), "os": platform.platform(),
        "cpu_count": os.cpu_count(), "n": args.n, "tasks": tasks, "w1_steps": W1_STEPS,
        "ai_assisted": True,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "workload_sha256": hashlib.sha256((ROOT / "lab/s2/workloads.py").read_bytes()).hexdigest(),
        "limitations": "One Windows machine; startup and warm paths separated; no multi-node claim.",
    }
    ray = None
    try:
        first_s, expected = timed(lambda: [invoke(t) for t in tasks])
        seq_samples = []
        for _ in range(args.repeats):
            elapsed, actual = timed(lambda: [invoke(t) for t in tasks])
            assert actual == expected
            seq_samples.append(elapsed)
        evidence["sequential"] = {"first_batch_s": first_s, "warm_seconds": seq_samples,
                                  "warm_median_s": statistics.median(seq_samples)}
        print("sequential", evidence["sequential"], flush=True)

        def cold_pool():
            with ProcessPoolExecutor(args.n, mp_context=mp.get_context("spawn")) as pool:
                return list(pool.map(invoke, tasks))
        cold_s, actual = timed(cold_pool)
        assert actual == expected
        pool = ProcessPoolExecutor(args.n, mp_context=mp.get_context("spawn"))
        try:
            startup_s, pids = timed(lambda: list(pool.map(probe, range(args.n))))
            process_samples = []
            for _ in range(args.repeats):
                elapsed, actual = timed(lambda: list(pool.map(invoke, tasks)))
                assert actual == expected
                process_samples.append(elapsed)
        finally:
            shutdown_s, _ = timed(pool.shutdown)
        evidence["processes"] = {
            "start_method": "spawn", "cold_start_first_batch_shutdown_s": cold_s,
            "startup_and_50ms_probe_batch_s": startup_s, "probe_worker_count": len(set(pids)),
            "warm_seconds": process_samples, "warm_median_s": statistics.median(process_samples),
            "shutdown_s": shutdown_s,
        }
        print("processes", evidence["processes"], flush=True)

        # Disable telemetry explicitly. Use an isolated local instance, never connect to another cluster.
        os.environ["RAY_USAGE_STATS_ENABLED"] = "0"
        os.environ["PYTHONPATH"] = str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", "")
        import ray as ray_module
        ray = ray_module
        evidence["ray_version"] = ray.__version__
        init_s, _ = timed(lambda: ray.init(address="local", num_cpus=args.n, num_gpus=0,
                                          object_store_memory=128 * 1024**2,
                                          include_dashboard=False, log_to_driver=False))
        remote = ray.remote(num_cpus=1)(invoke)

        def ray_batch():
            return ray.get([remote.remote(t) for t in tasks])

        first_ray_s, actual = timed(ray_batch)
        assert actual == expected
        ray_samples = []
        for _ in range(args.repeats):
            elapsed, actual = timed(ray_batch)
            assert actual == expected
            ray_samples.append(elapsed)
        shutdown_s, _ = timed(ray.shutdown)
        evidence["ray"] = {
            "local_mode": False, "init_s": init_s, "first_batch_s": first_ray_s,
            "cold_init_and_first_batch_s": init_s + first_ray_s,
            "warm_seconds": ray_samples, "warm_median_s": statistics.median(ray_samples),
            "shutdown_s": shutdown_s,
        }
        sequential = statistics.median(seq_samples)
        evidence["warm_speedup"] = {
            "processes": sequential / statistics.median(process_samples),
            "ray": sequential / statistics.median(ray_samples),
        }
        evidence["results_correct"] = True
        evidence["result_sha256"] = hashlib.sha256(json.dumps(expected).encode()).hexdigest()
        print("ray", evidence["ray"], "speedup", evidence["warm_speedup"], flush=True)
    except Exception as error:
        evidence["results_correct"] = False
        evidence["error"] = {"type": type(error).__name__, "message": str(error),
                             "traceback": traceback.format_exc()}
        raise
    finally:
        if ray is not None and ray.is_initialized():
            ray.shutdown()
        args.output.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
        print("Wrote actual run evidence:", args.output, flush=True)


if __name__ == "__main__":
    main()
