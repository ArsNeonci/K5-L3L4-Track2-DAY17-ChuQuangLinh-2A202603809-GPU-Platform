"""AI-assisted, lightweight checks of S2 contracts. No benchmark outputs are edited.

Run from the repository root: python submission/tools/verify_s2.py
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from lab.s2.executors import run_async, run_processes, run_sequential, run_threads
from lab.s2.policy import MAX_WORKERS, MIN_WORKERS, Obs, policy_queue
from lab.s2.sim import replay


def delayed_result(value, delay_ms):
    time.sleep(delay_ms / 1000)
    return (value, value * value)


def failure(value):
    raise ValueError(f"task {value}")


async def verify_async():
    state = {"active": 0, "peak": 0}

    async def one(value, delay_ms):
        state["active"] += 1
        state["peak"] = max(state["peak"], state["active"])
        try:
            await asyncio.sleep(delay_ms / 1000)
            return value
        finally:
            state["active"] -= 1

    tasks = [(1, 6), (2, 3), (3, 1), (4, 2)]
    assert await run_async(one, tasks, 2) == [1, 2, 3, 4]
    assert state == {"active": 0, "peak": 2}, state
    assert await run_async(one, [], 2) == []
    try:
        await run_async(one, tasks, 0)
    except ValueError:
        pass
    else:
        raise AssertionError("zero concurrency must fail")

    async def fail(value):
        raise RuntimeError(str(value))

    try:
        await run_async(fail, [(7,)], 1)
    except RuntimeError as error:
        assert str(error) == "7"
    else:
        raise AssertionError("task exceptions must propagate")
    print("PASS async task order, bounded concurrency, empty input, invalid n, exceptions")


def verify_shard_stability():
    code = (
        "import json; from lab.s2.shard import shard_key,shard_of; "
        "print(json.dumps([shard_of(shard_key(f'HCM-0042-{i:07d}'),4) for i in range(32)]))"
    )
    results = []
    for seed in ("1", "99"):
        env = os.environ.copy()
        env["PYTHONHASHSEED"] = seed
        result = subprocess.run(
            [sys.executable, "-c", code], cwd=ROOT, env=env,
            text=True, capture_output=True, check=True, timeout=20,
        )
        results.append(json.loads(result.stdout))
    assert results[0] == results[1]
    assert len(set(results[0])) == 4
    print("PASS shard assignment stable under independent PYTHONHASHSEED values")


def verify_policy():
    count = 0
    for seed in (201, 307, 509, 701):
        for cold in (0.25, 10.0, 40.0):
            result = replay(policy_queue, seed, cold)
            assert result["served"] > 0
            assert all(MIN_WORKERS <= row["ready"] + row["starting"] <= MAX_WORKERS
                       for row in result["timeline"])
            assert result["p95_wait_s"] >= 0 and result["cost"] > 0
            count += 1
    observations = [
        Obs(0, 0, 0, 1, 0, 0.0, 20, 8),
        Obs(5, 40, 8, 1, 2, 0.0, 20, 8),
        Obs(10, 90, 8, 1, 4, 0.0, 20, 8),
        Obs(15, 60, 32, 4, 1, 0.0, 20, 8),
    ]
    memory_a, memory_b = {}, {}
    for observation in observations:
        a = policy_queue(observation, memory_a)
        observation.cpu = 1.0
        b = policy_queue(observation, memory_b)
        assert a == b, "queue policy should not depend on CPU utilization"
    print(f"PASS policy bounds on {count} additional scenarios and independence from CPU utilization")


def verify_frozen():
    for line in (ROOT / "FROZEN.sha256").read_text().splitlines():
        expected, relative = line.split(maxsplit=1)
        actual = hashlib.sha256((ROOT / relative.strip()).read_bytes()).hexdigest()
        assert actual == expected, relative
    print("PASS all FROZEN.sha256 entries unchanged")


def main():
    tasks = [(1, 6), (2, 3), (3, 1), (4, 2)]
    expected = [(value, value * value) for value, _ in tasks]
    for runner in (run_sequential, run_threads, run_processes):
        assert runner(delayed_result, tasks, 2) == expected
        assert runner(delayed_result, [], 2) == []
        try:
            runner(failure, [(7,)], 2)
        except ValueError as error:
            assert str(error) == "task 7"
        else:
            raise AssertionError(f"{runner.__name__} swallowed a task exception")
    print("PASS sequential/thread/spawn results, order, empty inputs and exception propagation")
    asyncio.run(verify_async())
    verify_shard_stability()
    verify_policy()
    verify_frozen()


if __name__ == "__main__":
    main()
