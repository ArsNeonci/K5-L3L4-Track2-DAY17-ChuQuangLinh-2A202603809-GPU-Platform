"""Calculate sizing from measured evidence and explicit student assumptions.

Prints calculations only: does not write design.yaml, DESIGN.*, or measured JSON.
AI-assisted utility; the student must justify assumptions and interpret the output.

Example (the numbers below are CLI syntax examples, not measured capacity):
  python submission/tools/size_design.py --peak-rps 100 --peak-to-avg 4 \
    --cpu-rps 50 --cpu-mean-latency-ms 20 --cpu-cold-s 2 \
    --gpu-mean-latency-ms 30 --gpu-hour-usd 0.5
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def positive(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be finite and greater than zero")
    return number


def nonnegative(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("must be finite and nonnegative")
    return number


def tier(peak_rps: float, average_rps: float, capacity: float,
         util: float, mean_latency_s: float, cold_s: float) -> dict:
    return {
        "replicas_peak": math.ceil(peak_rps / (capacity * util)),
        "replicas_average_load": math.ceil(average_rps / (capacity * util)),
        "in_flight_peak": peak_rps * mean_latency_s,
        "cold_start_headroom_requests": peak_rps * cold_s,
        "inputs": {"peak_rps": peak_rps, "average_rps": average_rps,
                   "per_replica_rps": capacity, "target_util": util,
                   "mean_latency_s": mean_latency_s, "cold_start_s": cold_s},
        "formulas": {"replicas": "ceil(lambda / (X * rho))",
                     "in_flight": "lambda * mean_W",
                     "cold_start_headroom": "lambda * T_cold"},
    }


def read_evidence(relative: str) -> dict:
    path = ROOT / relative
    if not path.exists():
        raise SystemExit(f"Missing {relative}; export the measured evidence first.")
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--peak-rps", type=positive, required=True)
    parser.add_argument("--peak-to-avg", type=positive, required=True)
    parser.add_argument("--target-util", type=positive, default=0.7)
    parser.add_argument("--cpu-rps", type=positive, required=True,
                        help="Measured or explicitly assumed capacity of the actual CPU tier")
    parser.add_argument("--cpu-mean-latency-ms", type=positive, required=True)
    parser.add_argument("--cpu-cold-s", type=nonnegative, required=True)
    parser.add_argument("--gpu-mean-latency-ms", type=positive, required=True,
                        help="Mean request residence time, not p95 or batch latency divided by batch")
    parser.add_argument("--gpu-hour-usd", type=positive,
                        help="Explicit price assumption; includes only GPU rental in this calculator")
    args = parser.parse_args()
    if args.peak_to_avg < 1:
        parser.error("--peak-to-avg must be at least 1")
    if not 0 < args.target_util <= 1:
        parser.error("--target-util must be in (0, 1]")

    s1, s2 = read_evidence("results/s1.json"), read_evidence("results/s2.json")
    gpu_rps = float(s1["X_gpu_img_s"])
    gpu_cold = float(s1["T_cold_s"])
    if not math.isfinite(gpu_rps) or gpu_rps <= 0 or not math.isfinite(gpu_cold) or gpu_cold < 0:
        raise SystemExit("Invalid throughput/cold start in results/s1.json")
    avg = args.peak_rps / args.peak_to_avg
    cpu = tier(args.peak_rps, avg, args.cpu_rps, args.target_util,
               args.cpu_mean_latency_ms / 1000, args.cpu_cold_s)
    gpu = tier(args.peak_rps, avg, gpu_rps, args.target_util,
               args.gpu_mean_latency_ms / 1000, gpu_cold)
    output = {
        "sources": {"s1": "results/s1.json", "s1_valid": s1.get("valid"),
                    "s1_benchmark": s1.get("source"), "s2": "results/s2.json"},
        "assumptions": vars(args),
        "cpu_tier": cpu,
        "gpu_tier_one_image_per_request": gpu,
        "s2_wait_evidence_seconds": {
            name: (s2.get(f"autoscale_{name}_sim") or {}).get("p95_wait_s")
            for name in ("cpu", "queue")
        },
        "limits": [
            "S1 throughput is benchmark capacity, not a validated production service SLO.",
            "CPU capacity and mean latencies must be independently justified.",
            "Little's Law uses mean residence time; S1 p95 and batch time are not substitutes.",
            "replicas_average_load is a capacity estimate, not an availability policy.",
            "Headroom counts arrivals during cold start; warm capacity may serve part of them.",
        ],
    }
    if args.gpu_hour_usd:
        daily_requests = avg * 86400
        output["gpu_rental_cost_envelopes"] = {
            "daily_requests_at_assumed_average": daily_requests,
            "all_day_at_average_replicas": {
                "gpu_hours": gpu["replicas_average_load"] * 24,
                "usd_per_1000_requests": gpu["replicas_average_load"] * 24
                * args.gpu_hour_usd / daily_requests * 1000,
            },
            "all_day_at_peak_replicas": {
                "gpu_hours": gpu["replicas_peak"] * 24,
                "usd_per_1000_requests": gpu["replicas_peak"] * 24
                * args.gpu_hour_usd / daily_requests * 1000,
            },
            "excluded": "CPU, storage, queue, network, control plane, tax and spare rollout GPU",
        }
    print(json.dumps(output, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
