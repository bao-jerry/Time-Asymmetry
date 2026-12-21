"""Measure the highest tested load that passes the finite backlog screen."""

import argparse
import csv
import ctypes
import json
import math
import statistics
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from numba import njit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from workloads import CAPACITIES, DATA, TRACES, load_pool

# These indices are the policy codes in simulate.cpp and in the saved filenames.
METHODS = ("time_asymmetry", "fcfs", "sjf", "sorted_f", "svf", "aog")
SEEDS = range(2026121801, 2026121807)
LOADS = (50, 60, 70, 80, 85, 90, 92, 94, 96, 97, 98, 99, 100)
T_CRITICAL = 2.570581835636305  # Two-sided 95% t interval, five degrees of freedom.


def backend():
    library = HERE / ("throughput.dll" if sys.platform == "win32" else "throughput.so")
    f = ctypes.CDLL(str(library)).simulate
    f.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                  ctypes.c_int, ctypes.c_void_p]
    f.restype = ctypes.c_int

    def simulate(x, M, horizon, method):
        starts = np.empty(len(x), np.int32)
        if f(x.ctypes.data, len(x), M, horizon, method, starts.ctypes.data):
            raise ValueError("This simulator requires each arrival group to fit an empty GPU")
        return starts

    return simulate


def python_starts(x, M, horizon, method):
    """Reuse the trace schedulers. Starts after the window count as unserved."""
    from schedulers import schedule
    starts = schedule(x.astype(np.int64), M, METHODS[method], "continuous")
    return np.minimum(starts, horizon).astype(np.int32)


def trace_inputs(trace, data):
    pool, mean = load_pool(trace, data)
    total = weighted = 0
    for chunk in np.array_split(pool, 64):
        s, o = chunk.astype(np.int64).T
        volume = s * o + o * (o + 1) // 2
        total += int(volume.sum())
        weighted += int((volume * o).sum())
    return pool, mean, weighted / total


def workload(inputs, trace, M, seed, load, scale):
    pool, mean, duration = inputs
    horizon = 4 * math.ceil(max(30000 * mean / M, 12 * duration) / 4) * scale
    rate = load / 100 * M / mean
    # Reuse both streams across loads, capacities, methods and extended runs.
    key = [seed, list(TRACES).index(trace), 3]
    count = int(rate * horizon * 1.02) + 10000
    times = np.random.default_rng(key + [1]).exponential(size=count).cumsum()
    if times[-1] <= rate * horizon:
        raise RuntimeError("Arrival sample does not span the observation window")
    n = int(times.searchsorted(rate * horizon))
    if n == 0 or max(n, horizon) >= 2**30:
        raise OverflowError("Request count or horizon outside simulator limits")
    indices = np.random.default_rng(key + [0]).integers(len(pool), size=n)
    x = np.empty((n, 3), dtype=np.int32)
    x[:, 0] = times[:n] / rate
    x[:, 1:] = pool[indices]
    if x[-1, 0] >= horizon:
        raise ValueError("Arrival beyond observation window")
    return x, horizon


@njit(nogil=True)
def excess_work(x, starts, horizon):
    """Extra unfinished volume versus immediate starts at each checkpoint."""
    excess = np.zeros(33, np.int64)
    for i in range(len(x)):
        a, s, o = x[i]
        t = starts[i]
        if not a <= t <= horizon:
            raise ValueError("Invalid start time")
        if a == t:
            continue
        for j in range(1 + (32 * a) // horizon, 33):
            now = j * horizon // 32
            if now >= t + o:
                break
            ideal, actual = min(o, now - a), max(0, now - t)
            excess[j] += (ideal - actual) * s + (
                ideal * (ideal + 1) - actual * (actual + 1)
            ) // 2
    return excess


def filename(folder, trace, M, seed, load, method, scale):
    return folder / f"{trace}_{M}_{seed}_{load}_{method}_{scale}.json"


def simulate_seed(folder, simulate, inputs, trace, M, seed, load, scale, methods):
    x = None
    for method in methods:
        path = filename(folder, trace, M, seed, load, method, scale)
        if path.exists():
            continue
        if x is None:
            x, horizon = workload(inputs, trace, M, seed, load, scale)
        starts = simulate(x, M, horizon, method)
        excess = excess_work(x, starts, horizon)
        row = dict(trace=trace, M=M, seed=seed, load=load, method=METHODS[method],
                   scale=scale, H=horizon, n=len(x), excess=excess.tolist())
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(row))
        tmp.replace(path)


def interval(folder, trace, M, load, method, scale):
    """One slope per seed, using the final three quarters of the window."""
    slopes, series = [], []
    for seed in SEEDS:
        path = filename(folder, trace, M, seed, load, method, scale)
        row = json.loads(path.read_text())
        expected = (trace, M, seed, load, METHODS[method], scale)
        fields = ("trace", "M", "seed", "load", "method", "scale")
        if tuple(row[k] for k in fields) != expected:
            raise ValueError(f"Mismatched run: {path}")
        # Earlier runs stored additional counters alongside excess work.
        values = row["excess"] if "excess" in row else [v[0] for v in row["stats"]]
        if len(values) != 33 or row["H"] <= 0 or row["H"] % 32:
            raise ValueError(f"Invalid checkpoints: {path}")
        series.append((row["H"], values))
        times = [row["H"] * j // 32 for j in range(8, 33)]
        center = sum(times) / len(times)
        xy = sum((u - center) * v for u, v in zip(times, values[8:]))
        xx = sum((u - center) ** 2 for u in times)
        slopes.append(100 * xy / (M * xx))
    mu = statistics.mean(slopes)
    width = T_CRITICAL * statistics.stdev(slopes) / math.sqrt(len(SEEDS))
    return mu - width, mu + width, series


def screen(folder, trace, M, executor, simulate, inputs):
    passed = [0] * len(METHODS)
    for load in LOADS:
        methods = list(range(len(METHODS)))
        original = {}
        for scale in (16, 64):
            if not methods:
                break
            if simulate is not None:
                jobs = [executor.submit(simulate_seed, folder, simulate, inputs, trace, M,
                                        seed, load, scale, methods) for seed in SEEDS]
                for job in jobs:
                    job.result()
            extend = []
            for method in methods:
                low, high, series = interval(folder, trace, M, load, method, scale)
                if scale == 64:
                    for (h, old), (h2, new) in zip(original[method], series):
                        if h2 != 4 * h or old[::4] != new[:9]:
                            raise ValueError(f"Extended stream mismatch: {trace}, {M}, {load}")
                if load == 100:  # Control only.
                    continue
                if low <= 0 and high <= 0.1:
                    passed[method] = load
                elif scale == 16 and low <= 0.1:
                    original[method] = series
                    extend.append(method)
            methods = extend
    return [(trace, M, METHODS[i], value) for i, value in enumerate(passed)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--runs", type=Path, help="Run or resume a fresh sweep in this directory")
    mode.add_argument("--saved", type=Path, help="Read completed JSON runs without simulation")
    parser.add_argument("--out", type=Path, required=True, help="Output CSV file")
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--python", action="store_true", help="Use the slower Python schedulers without a native library")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Expected a positive worker count")
    if args.python and args.saved:
        parser.error("--python applies only to --runs")
    folder = args.runs or args.saved
    simulate = None
    if args.runs:
        folder.mkdir(parents=True, exist_ok=True)
        simulate = python_starts if args.python else backend()
    rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        for trace in TRACES:
            inputs = trace_inputs(trace, args.data) if simulate else None
            for M in CAPACITIES:
                rows.extend(screen(folder, trace, M, executor, simulate, inputs))
                print(f"Completed {trace}, M={M:,}", flush=True)
            del inputs
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(("trace", "M", "method", "passed"))
        writer.writerows(sorted(rows))


if __name__ == "__main__":
    main()
