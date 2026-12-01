"""AI-assisted, reproducible CPU/Gloo experiment; no generated or edited timings.

Examples (run from repository root, after the GPU experiments finish):
  python submission/bonus/gloo_allreduce.py --output results/bonus/gloo.json
  python submission/bonus/gloo_allreduce.py --measure-link --output results/bonus/gloo_link.json

The ring estimate is a bandwidth-only model, not a claim about Gloo's algorithm.
On one laptop the transport is loopback and shares CPU/memory resources. Supply an
independently measured link bandwidth with --link-bandwidth-gbps, or measure a
separate rank-0/rank-1 ping-pong using --measure-link. Never infer a supposedly
independent link bandwidth from the all-reduce measurement being compared.
"""
from __future__ import annotations

import argparse
from datetime import timedelta
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import platform
import socket
import statistics
import time

import torch
import torch.distributed as dist


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def worker(rank, world_size, port, sizes, warmup, repeats, bandwidth_gbps, measure_link, output):
    torch.set_num_threads(1)
    # Explicit IPv4 avoids a hostname lookup; libuv is not built into all Windows wheels.
    init_method = f"tcp://127.0.0.1:{port}?use_libuv=0"
    dist.init_process_group("gloo", init_method=init_method, rank=rank,
                            world_size=world_size, timeout=timedelta(seconds=120))
    try:
        results = []
        for requested_mib in sizes:
            count = max(1, int(requested_mib * 1024**2 / 4))
            tensor = torch.empty(count, dtype=torch.float32)
            size_bytes = tensor.numel() * tensor.element_size()
            measured_bandwidth = None
            ping_pong_samples = []
            if measure_link:
                peer_tensor = torch.empty_like(tensor)
                for iteration in range(warmup + repeats):
                    dist.barrier()
                    if rank == 0:
                        start = time.perf_counter()
                        dist.send(tensor, dst=1)
                        dist.recv(peer_tensor, src=1)
                        elapsed = time.perf_counter() - start
                        if iteration >= warmup:
                            ping_pong_samples.append(elapsed)
                    elif rank == 1:
                        dist.recv(peer_tensor, src=0)
                        dist.send(peer_tensor, dst=0)
                if rank == 0:
                    measured_bandwidth = 2 * size_bytes / statistics.median(ping_pong_samples)
            samples = []
            expected = world_size * (world_size + 1) / 2
            for iteration in range(warmup + repeats):
                tensor.fill_(rank + 1)
                dist.barrier()
                start = time.perf_counter()
                dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
                elapsed = time.perf_counter() - start
                # A synchronous collective completes before stopping its local clock.
                # Compare the slowest rank; the timing reduction itself is excluded.
                duration = torch.tensor(elapsed, dtype=torch.float64)
                dist.reduce(duration, dst=0, op=dist.ReduceOp.MAX)
                correct = torch.tensor(int(bool(torch.all(tensor == expected))), dtype=torch.int32)
                dist.all_reduce(correct, op=dist.ReduceOp.MIN)
                if not correct.item():
                    raise AssertionError(f"incorrect all-reduce sum for N={world_size}, bytes={size_bytes}")
                if rank == 0 and iteration >= warmup:
                    samples.append(duration.item())
            if rank == 0:
                bandwidth = bandwidth_gbps * 1e9 / 8 if bandwidth_gbps else measured_bandwidth
                model_seconds = (2 * (world_size - 1) / world_size * size_bytes / bandwidth
                                 if bandwidth else None)
                median_seconds = statistics.median(samples)
                results.append({
                    "world_size": world_size, "size_bytes": size_bytes,
                    "dtype": "float32", "warmup": warmup, "repeats": repeats,
                    "max_rank_seconds": samples, "median_seconds": median_seconds,
                    "sum_correct": True,
                    "link_bandwidth_bytes_per_second": bandwidth,
                    "link_bandwidth_source": ("CLI independently measured input" if bandwidth_gbps
                                               else "separate two-rank ping-pong" if measure_link else None),
                    "ping_pong_round_trip_seconds": ping_pong_samples,
                    "ring_bandwidth_model_seconds": model_seconds,
                    "measured_to_ring_model_ratio": median_seconds / model_seconds if model_seconds else None,
                })
                print(f"N={world_size} bytes={size_bytes} median={median_seconds*1000:.3f} ms "
                      f"ring_model_ms={None if model_seconds is None else round(model_seconds*1000, 6)} "
                      "correct=True", flush=True)
        if rank == 0:
            Path(output).write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    finally:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--world-sizes", default="2,4")
    parser.add_argument("--sizes-mib", default="0.001,1,16")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--link-bandwidth-gbps", type=float,
                        help="independent bandwidth in decimal gigabits/s, not derived from all-reduce")
    parser.add_argument("--measure-link", action="store_true",
                        help="separately measure two-rank ping-pong bandwidth for each payload size")
    parser.add_argument("--output", type=Path, default=Path("results/bonus/gloo.json"))
    args = parser.parse_args()
    worlds = [int(x) for x in args.world_sizes.split(",")]
    sizes = [float(x) for x in args.sizes_mib.split(",")]
    if (not worlds or min(worlds) < 2 or not sizes or min(sizes) <= 0
            or args.warmup < 0 or args.repeats < 1
            or (args.link_bandwidth_gbps is not None and args.link_bandwidth_gbps <= 0)):
        parser.error("world sizes >=2, sizes >0, warmup >=0, repeats >=1, bandwidth >0 are required")
    if args.measure_link and args.link_bandwidth_gbps:
        parser.error("choose either --measure-link or --link-bandwidth-gbps")
    if not dist.is_available() or not dist.is_gloo_available():
        parser.error("this PyTorch build does not provide Gloo")
    if args.output.exists():
        parser.error(f"refusing to overwrite existing evidence: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context("spawn")
    all_results = []
    for world in worlds:
        rank_output = args.output.with_name(f".{args.output.stem}_n{world}_{time.time_ns()}.json")
        port = free_port()
        processes = [ctx.Process(target=worker, args=(rank, world, port, sizes, args.warmup,
                     args.repeats, args.link_bandwidth_gbps, args.measure_link, str(rank_output)))
                     for rank in range(world)]
        for process in processes:
            process.start()
        for process in processes:
            process.join(timeout=180)
        if any(process.is_alive() or process.exitcode != 0 for process in processes):
            for process in processes:
                if process.is_alive():
                    process.terminate()
                    process.join()
            raise RuntimeError(f"Gloo workers failed for N={world}: {[p.exitcode for p in processes]}")
        all_results.extend(json.loads(rank_output.read_text(encoding="utf-8")))
        rank_output.unlink()
    evidence = {
        "time": time.time(), "python": platform.python_version(), "os": platform.platform(),
        "torch": torch.__version__, "backend": "gloo", "transport": "localhost IPv4",
        "torch_threads_per_process": 1,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "ai_assisted": True,
        "ring_model": "2*(N-1)/N*S/B; bandwidth-only, not a claim about the Gloo algorithm",
        "limitations": "Localhost shares CPU and memory; ping-pong bandwidth does not model all collective contention.",
        "runs": all_results,
    }
    args.output.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote real measurements: {args.output}")


if __name__ == "__main__":
    main()
