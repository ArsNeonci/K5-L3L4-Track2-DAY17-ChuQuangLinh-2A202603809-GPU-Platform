"""Measure the current ParcelImages CPU preprocessing path, without CUDA.

Constructor/decompression and warmup are excluded. This is one caller processing
already decoded RGB images; it excludes JPEG decode, network, queues and serving.
The result is emitted by this benchmark, never edited by hand.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
from PIL import __version__ as pillow_version
import torch
import torchvision

from lab.s1.pipeline import IMAGE_SIZE, ParcelImages


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--passes", type=int, default=7)
    parser.add_argument("--warmup", type=int, default=100)
    args = parser.parse_args()
    if args.passes < 1 or args.warmup < 0:
        parser.error("passes must be positive and warmup nonnegative")

    assert not torch.cuda.is_initialized(), "CUDA was initialized before the CPU benchmark"
    dataset = ParcelImages("test")
    image, label = dataset[0]
    assert image.device.type == "cpu"
    assert tuple(image.shape) == (3, IMAGE_SIZE, IMAGE_SIZE)
    for index in range(args.warmup):
        dataset[index % len(dataset)]

    measurements = []
    all_latencies = []
    for pass_index in range(args.passes):
        latencies_ns = []
        wall_start = time.perf_counter_ns()
        for index in range(len(dataset)):
            image_start = time.perf_counter_ns()
            image, label = dataset[index]
            latencies_ns.append(time.perf_counter_ns() - image_start)
        wall_ns = time.perf_counter_ns() - wall_start
        assert image.device.type == "cpu"
        assert not torch.cuda.is_initialized(), "CPU preprocessing unexpectedly initialized CUDA"
        measurements.append({
            "pass": pass_index + 1,
            "images": len(dataset),
            "wall_ns": wall_ns,
            "images_per_second": len(dataset) * 1e9 / wall_ns,
            "mean_image_latency_ms": statistics.mean(latencies_ns) / 1e6,
            "p95_image_latency_ms": float(np.percentile(latencies_ns, 95)) / 1e6,
            "per_image_latency_ns": latencies_ns,
        })
        all_latencies.extend(latencies_ns)

    pipeline = ROOT / "lab/s1/pipeline.py"
    output = {
        "benchmark": "single_caller_decoded_rgb_preprocessing",
        "time": time.time(),
        "source": "submission/tools/bench_preprocess.py",
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "pipeline_sha256": hashlib.sha256(pipeline.read_bytes()).hexdigest(),
        "dataset": "data/cifar10k.npz:test",
        "data_sha256": hashlib.sha256((ROOT / "data/cifar10k.npz").read_bytes()).hexdigest(),
        "images_per_pass": len(dataset),
        "passes": args.passes,
        "warmup_images_excluded": args.warmup,
        "constructor_excluded": True,
        "cuda_initialized": torch.cuda.is_initialized(),
        "output_device": image.device.type,
        "output_shape": list(image.shape),
        "scope": "PIL resize to 64x64 + numpy float32 normalization + CPU tensor conversion",
        "excluded": ["dataset construction/decompression", "network", "JPEG decode",
                     "request parsing", "batch assembly", "GPU transfer", "GPU inference",
                     "queue waiting", "serving framework", "warmup"],
        "environment": {
            "python": sys.version.split()[0], "platform": platform.platform(),
            "cpu_count": os.cpu_count(), "torch": torch.__version__,
            "torchvision": torchvision.__version__, "numpy": np.__version__,
            "pillow": pillow_version, "torch_num_threads": torch.get_num_threads(),
            "callers": 1,
        },
        "summary": {
            "median_images_per_second": statistics.median(
                row["images_per_second"] for row in measurements),
            "mean_image_latency_ms": statistics.mean(all_latencies) / 1e6,
            "p95_image_latency_ms": float(np.percentile(all_latencies, 95)) / 1e6,
            "total_measured_images": len(all_latencies),
        },
        "measurements": measurements,
    }
    path = ROOT / "results/s3/preprocess.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"path": str(path.relative_to(ROOT)), "summary": output["summary"],
                      "cuda_initialized": output["cuda_initialized"],
                      "scope": output["scope"], "excluded": output["excluded"]}, indent=2))


if __name__ == "__main__":
    main()
