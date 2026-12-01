"""Transcribe the student's selected assumptions and recompute numeric S3 fields.

This utility does not write DESIGN.*, OPTIMISE.md, FINDINGS.md or a personal report.
The student must explain and defend this record; passing the checker is not a design review.
"""
from pathlib import Path
import json
import math
import statistics
import yaml

ROOT = Path(__file__).resolve().parents[2]


def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def main():
    s1, s2 = read("results/s1.json"), read("results/s2.json")
    cpu = read("results/s3/preprocess.json")["summary"]
    selected = read("results/s1/" + s1["source"])
    peak, average, utilization, price = 1000, 250, 0.7, 0.50
    cpu_x = cpu["median_images_per_second"]
    cpu_w = cpu["mean_image_latency_ms"] / 1000
    gpu_w = statistics.mean(selected["infer"]["per_batch_ms"]) / 1000

    def tier(name, bound, throughput, service_s, cold_s, gpu):
        return {
            "name": name, "kind": "Deployment", "bound": bound, "load_share": 1.0,
            "per_replica_rps": throughput, "target_util": utilization,
            "replicas_peak": math.ceil(peak / (throughput * utilization)),
            "replicas_min": 1, "latency_s": service_s, "in_flight": peak * service_s,
            "cold_start_s": cold_s, "cold_start_headroom_requests": peak * cold_s,
            "scale_signal": "queue_depth", "gpu": gpu,
        }

    tiers = [
        tier("decoded-rgb-preprocessing", "cpu", cpu_x, cpu_w, 0.5,
             {"type": "none", "per_replica": 0, "sharing": "none"}),
        tier("parcel-classifier", "gpu", s1["X_gpu_img_s"], gpu_w, s1["T_cold_s"],
             {"type": s1["gpu"], "per_replica": 1, "sharing": "dedicated"}),
    ]
    daily_requests = average * 86400
    minimum_hours = tiers[1]["replicas_min"] * 24
    peak_hours = tiers[1]["replicas_peak"] * 24
    design = {
        "provenance": {
            "ai_assisted": True,
            "student_selected": ["1000 images/s peak; 250 average; 20 lanes x 50 images/s; 100x from 10/s",
                                 "p95 SLO 500 ms", "USD 0.50/GPU-hour as a hypothetical budget",
                                 "One warm GPU; accept interruption; durable queue and manual fallback",
                                 "Damaged/blurred image, wrong model version, GPU OOM and queue growth"],
            "calculated_by": "submission/tools/record_s3.py",
            "not_measured": ["production end-to-end SLO", "CPU process cold start (assumed 0.5s)",
                             "cloud GPU price", "production partial-batch capacity", "node provisioning time",
                             "accuracy and throughput on real labeled parcel-camera data"],
        },
        "app": {"name": "Parcel image classification", "one_line": "Classify parcel images at sorting lanes."},
        "load": {"peak_rps": peak, "peak_to_avg": peak / average, "slo_p95_ms": 500,
                 "assumption_why": "Student selected a hypothetical 20 lanes x 50 images/s, scaling 100x from 10 images/s; average is one quarter of peak."},
        "tiers": tiers,
        "evidence": {
            "from_s1": {"X_gpu_img_s": s1["X_gpu_img_s"], "T_cold_s": s1["T_cold_s"]},
            "from_s2": {"queue_policy_p95_wait_s": s2["autoscale_queue_sim"]["p95_wait_s"],
                        "cpu_policy_p95_wait_s": s2["autoscale_cpu_sim"]["p95_wait_s"]},
            "cpu_preprocessing": {"source": "results/s3/preprocess.json", "scope": "Decoded RGB resize and normalize only; excludes JPEG, network and serving."},
            "gpu_capacity_scope": "S1 exported throughput includes CPU preprocessing and GPU execution; it is a conservative component-sizing proxy, not isolated GPU kernel throughput.",
            "dataset_scope": "The lab uses CIFAR-10 as a throughput proxy. A real parcel classifier needs representative labeled data and accuracy validation before deployment.",
        },
        "latency_interpretation": {
            "latency_s_fields": "Mean active service time of the measured stage, excluding queue wait; GPU batch service time applies to each image in that batch and is NOT divided by batch size.",
            "little_in_flight_fields": "Mean images actively in each measured stage at the assumed peak arrival rate; not total system backlog.",
            "gpu_batch_size": s1["batch"],
            "batch_fill_seconds_at_peak_if_waiting_for_full_batch": s1["batch"] / peak,
            "batch_flush_timeout_ms_initial_assumption": 100,
            "production_validation_required": "Measure partial batches, queue residence, JPEG decode, transfer, persistence and response together against the 500ms SLO.",
            "cold_start_scope": "S1 model preparation and first batch; excludes container image pull, node boot and GPU scheduling.",
        },
        "gpu_policy": {"sharing": "dedicated", "teams": 1, "baseline_gpu_quota": 1,
                       "emergency_max_replicas": 2, "emergency_capacity": "Requires a second allocatable GPU and additional budget; not included in normal peak cost.",
                       "availability": "Student accepts single-GPU downtime; durable queue and manual sorting are fallbacks."},
        "cost": {"gpu_hour_usd": price, "gpu_hours_per_day_min": minimum_hours,
                 "gpu_hours_per_day_peak": peak_hours,
                 "usd_per_1k_requests": minimum_hours * price / daily_requests * 1000,
                 "daily_gpu_usd_min": minimum_hours * price,
                 "daily_gpu_usd_peak": peak_hours * price,
                 "daily_requests_at_assumed_average": daily_requests,
                 "price_basis": "Student-selected hypothetical budget, not an observed quote; excludes CPU, storage, network, queue, tax and emergency GPU capacity."},
        "failure_modes": [
            {"what": "Damaged or blurred camera image", "detect": "Decode failures and image-quality rejection counters by camera", "respond": "Reject corrupt input, quarantine image and route parcel to manual inspection."},
            {"what": "Wrong model version loaded for the sorting rules", "detect": "Model checksum/version mismatch at readiness and result metadata", "respond": "Keep pod unready and roll back to the verified model version."},
            {"what": "GPU OOM while the image queue grows", "detect": "CUDA OOM counter, pending images and oldest queued image age", "respond": "Reduce batch size, retry idempotently with parcel ID and route work to fallback/manual inspection."},
        ],
        "submission_state": "Numeric transcription and calculation only; student-authored DESIGN and analysis remain required.",
    }
    output = ROOT / "submission/s3/design.yaml"
    output.write_text(yaml.safe_dump(design, allow_unicode=True, sort_keys=False), encoding="utf-8")
    print(output)
    print("CPU replicas:", tiers[0]["replicas_peak"], "GPU replicas:", tiers[1]["replicas_peak"])
    print("GPU rental/day USD:", design["cost"]["daily_gpu_usd_min"])
    print("GPU rental/1000 requests USD:", design["cost"]["usd_per_1k_requests"])


if __name__ == "__main__":
    main()
