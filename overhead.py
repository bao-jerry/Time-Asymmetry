"""Measure or summarize the Time-Asymmetry CPU costs reported in Section 8.1."""

import argparse
import csv
import ctypes as ct
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np
from numba import njit

from schedulers.time_asymmetry import _conflict, schedule
from workloads import CAPACITIES, LOADS, SEEDS, TRACES, Case

BURST_SIZES = (1000, 100000)


@njit
def replay(x, M, horizon, counter):
    """Time one scheduling decision per timestep with new arrivals.

    Every simultaneous arrival group passed Step 1 on an empty GPU, so the
    planned start is the arrival time. Reject streams without that property.
    Follow every request through the drain to verify all start times.
    """
    n = len(x)
    stamps = np.zeros(2, np.int64)
    elapsed = np.empty(n, np.int64)
    measured = 0
    starts = np.full(n, -1, np.int64)
    capacity_failure = starts.copy()
    retry_failure = starts.copy()
    volume = np.empty(n, np.int64)
    queue = np.empty(n, np.int64)
    longest = x[:, 2].max()
    used = np.zeros(horizon + longest, np.int64)
    excess = np.zeros_like(used)
    i = size = peak = t = guard = 0
    while t < horizon or size:
        if t + longest > len(used):  # drain only
            pad = np.zeros(max(longest, 65536), np.int64)
            used = np.concatenate((used, pad))
            excess = np.concatenate((excess, pad))
        counter(stamps.ctypes.data)
        first = i
        peak_sum = 0
        while i < n and x[i, 0] == t:
            s, o = x[i, 1], x[i, 2]
            peak_sum += s + o
            peak = max(peak, s + o)
            volume[i] = s * o + o * (o + 1) // 2
            j = size
            while j and volume[queue[j - 1]] > volume[i]:
                queue[j] = queue[j - 1]
                j -= 1
            queue[j] = i
            size += 1
            i += 1
        if first != i:
            # All new requests start in the empty-GPU plan, so e_i=a_i.
            if peak_sum > M:
                raise ValueError("This benchmark requires all new peaks to fit together")
            guard = int(np.sqrt(M * peak))
            assert guard * guard <= M * peak < (guard + 1) * (guard + 1)
        waiting = 0
        stopped = False
        for pos in range(size):
            j = queue[pos]
            a, s, o = x[j]
            if not stopped and a < t:
                retry_failure[j] = _conflict(excess, t, s, o, guard, retry_failure[j])
                if retry_failure[j] >= 0:
                    queue[waiting] = j
                    waiting += 1
                    continue
            if not stopped:
                capacity_failure[j] = _conflict(used, t, s, o, M, capacity_failure[j])
                stopped = capacity_failure[j] >= 0
            if stopped:
                queue[waiting] = j
                waiting += 1
                if a == t:
                    for k in range(o):
                        excess[t + k] -= s + k + 1
            else:
                starts[j] = t
                for k in range(o):
                    used[t + k] += s + k + 1
                    if a < t:
                        excess[t + k] += s + k + 1
        size = waiting
        counter(stamps.ctypes.data + 8)
        if first != i:
            elapsed[measured] = stamps[1] - stamps[0]
            measured += 1
        t += 1
    assert i == n
    return starts, elapsed[:measured]


def measure(directory, target):
    """Warm both kernels, then verify all starts outside the timed regions."""
    if not hasattr(ct, "WinDLL"):
        raise SystemExit("Measuring live decisions requires Windows QueryPerformanceCounter.")
    kernel = ct.WinDLL("kernel32")
    counter = kernel.QueryPerformanceCounter
    counter.argtypes = [ct.c_void_p]
    counter.restype = ct.c_int
    frequency = ct.c_longlong()
    if not kernel.QueryPerformanceFrequency(ct.byref(frequency)):
        raise OSError("Cannot read the performance counter frequency")
    schedule(np.array([[0, 7, 2], [0, 2, 3], [0, 7, 1], [0, 8, 2]], np.int64), 15)
    replay(np.array([[0, 1, 5], [1, 3, 1], [1, 1, 1]], np.int64), 7, 4, counter)
    jobs = [Case(**r) for r in json.loads((directory / "cases.json").read_text())]
    jobs = [c for c in jobs if not c.L and (c.rho or c.n in BURST_SIZES)]
    random.Random(854).shuffle(jobs)
    target.mkdir(parents=True, exist_ok=False)
    with (target / "burst.csv").open("w", newline="") as b, (
        target / "continuous.csv"
    ).open("w", newline="") as c:
        burst, stream = csv.writer(b), csv.writer(c)
        burst.writerow(["trace", "M", "n", "seed", "ns"])
        stream.writerow(["trace", "M", "rho", "seed", "ns", "count"])
        for case in jobs:
            with np.load(directory / (case.label + ".npz")) as data:
                x, expected = data["requests"], data["time_asymmetry"]
                horizon = json.loads(str(data["rows"]))[0]["arrival_steps"]
            if case.n:
                start = perf_counter_ns()
                result = schedule(x, case.M)
                elapsed = perf_counter_ns() - start
                np.testing.assert_array_equal(result, expected)
                burst.writerow([case.trace, case.M, case.n, case.seed, elapsed])
            else:
                result, ticks = replay(x, case.M, horizon, counter)
                np.testing.assert_array_equal(result, expected)
                if len(ticks) != len(np.unique(x[:, 0])) or np.any(ticks < 0):
                    raise ValueError(f"Invalid timing sample for {case.label}")
                values, counts = np.unique(ticks, return_counts=True)
                for duration, count in zip(values, counts):
                    ns = round(int(duration) * 1_000_000_000 / frequency.value)
                    stream.writerow([case.trace, case.M, case.rho, case.seed, ns, count])


def summarize(directory):
    """Take burst medians and pool arrival timesteps for the continuous statistics."""
    grid = {(t, M, seed) for t in TRACES for M in CAPACITIES for seed in SEEDS}
    bursts = defaultdict(dict)
    with (directory / "burst.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            key = r["trace"], int(r["M"]), int(r["seed"])
            group = bursts[int(r["n"])]
            if key in group:
                raise ValueError("Duplicate burst measurement")
            group[key] = int(r["ns"])
    for n in BURST_SIZES:
        if set(bursts[n]) != grid:
            raise ValueError(f"Incomplete timings for n={n}")
        print(f"Burst of {n:,} requests, median {median(bursts[n].values()) / 1e6:.2f} ms")

    hist = Counter()
    streams = set()
    with (directory / "continuous.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            streams.add((r["trace"], int(r["M"]), int(r["seed"]), float(r["rho"])))
            hist[int(r["ns"])] += int(r["count"])
    if streams != {(*k, rho) for k in grid for rho in LOADS}:
        raise ValueError("Incomplete continuous timings")
    total = hist.total()
    avg = sum(ns * count for ns, count in hist.items()) / total
    count = 0
    for ns in sorted(hist):
        count += hist[ns]
        if 100 * count >= 99 * total:
            print(f"{total:,} timesteps with arrivals, mean {avg/1000:.2f} us, p99 {ns/1000:.1f} us")
            break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Saved experiment directory")
    parser.add_argument("--measure", type=Path, help="Write a new set of timings in this folder")
    args = parser.parse_args()
    if args.measure:
        measure(args.out, args.measure)
    summarize(args.measure or args.out / "timings")
