"""CPU sweeps for burst size n and Poisson load rho. See README.md."""

import argparse
import csv
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import numpy as np

import adversarial
import bounds
from schedulers import METHODS, schedule
from validation import validate
from workloads import (
    ADVERSARIAL_LENGTHS,
    CAPACITIES,
    DATA,
    LOADS,
    PERCENTILES,
    SEEDS,
    SIZES,
    TRACES,
    Case,
    inputs,
    theorem_burst,
)


def fingerprint(x):
    return sha256(x.astype("<i8", copy=False).tobytes()).hexdigest()


def evaluate(case, x, rate, horizon, mean_volume, saved=None):
    M = case.M
    digest = fingerprint(x)
    result = {"requests": x}
    if case.L:
        n = case.n
        lower, _ = bounds.burst_counts({(1, case.L): n}, M)
        max_time_lower = max(case.L, (n * mean_volume + M - 1) // M)
        quantiles = {}
        grouped = adversarial.grouped_schedules(case)
        metrics = {}
        for name, counts in grouped.items():
            if saved is not None and not np.array_equal(saved[name], counts):
                raise ValueError(f"Start counts mismatch for {case.label}, {name}")
            metrics[name] = adversarial.measure(case, counts)
        result.update(grouped)
    else:
        n = len(x)
        arrivals, s, o = x.T
        if x.dtype != np.int64 or not n or arrivals[0] < 0 or np.any(np.diff(arrivals) < 0):
            raise ValueError("Invalid input order or type")
        if min(s.min(), o.min()) < 1 or int((s + o).max()) > M:
            raise ValueError("Invalid request size")
        lower, _ = bounds.burst_total(x, M) if case.n else (bounds.continuous_total(x), None)
        volumes = s * o + o * (o + 1) // 2
        max_time_lower = ""
        if case.n:
            max_time_lower = max(int(o.max()), (int(volumes.sum()) + M - 1) // M)
        quantiles = {q: bounds.percentile(o, volumes, M if case.n else None, q)
                     for q in PERCENTILES}
    rows = []
    for method in METHODS:
        if case.L:
            key = "time_asymmetry_counts" if method == "time_asymmetry" else "baseline_counts"
            total, _, peak = metrics[key]
            last = int(np.flatnonzero(grouped[key])[-1]) + case.L
            tails = {}
        else:
            starts = saved[method] if saved is not None else schedule(x, M, method, case.setting)
            if fingerprint(x) != digest:
                raise ValueError(f"{method} modified the input")
            peak = validate(x, M, starts)
            wait = starts - arrivals
            total = int(wait.sum()) + int(o.sum())
            result[method] = starts.copy()
            times = np.sort(wait + o)
            last = int(times[-1]) if case.n else ""
            tails = {q: int(times[(q*n + 99)//100 - 1]) for q in quantiles}
            if any(tails[q] < quantiles[q] for q in quantiles):
                raise ValueError("Percentile below the OPT lower bound")
        if last and last < max_time_lower:
            raise ValueError("Finish time below the OPT lower bound")
        if not 0 < lower <= total:
            raise ValueError(f"Invalid bound or schedule for {method}")
        rows.append(
            {
                "trace": case.trace,
                "setting": case.setting,
                "M": M,
                "seed": case.seed,
                "n": n,
                **{f"P{q}": tails.get(q, "") for q in PERCENTILES},
                **{f"P{q}_lower_bound": quantiles.get(q, "") for q in PERCENTILES},
                "p100": last,
                "makespan_lower": max_time_lower,
                "L": case.L or "",
                "m": case.m or "",
                "rho": case.rho if horizon else "",
                "arrival_steps": horizon,
                "method": method,
                "total_latency": total,
                "mean_latency": total / n,
                "opt_lower_total": lower,
                "ratio_upper": total / lower,
                "peak_used": peak,
                "input_sha256": digest,
            }
        )
    return result, rows


def run_one(directory, case, x, rate, horizon, mean_volume):
    directory = Path(directory)
    path = directory / (case.label + ".npz")
    result, rows = evaluate(case, x, rate, horizon, mean_volume)
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as f:
        np.savez_compressed(f, **result, rows=json.dumps(rows))
    temp.replace(path)
    return case.label


def verify(directory, cases, data):
    """Regenerate the inputs and recompute all metrics from saved start times."""
    for case, x, rate, horizon, mean in inputs(cases, data):
        with np.load(directory / (case.label + ".npz")) as saved:
            if not np.array_equal(x, saved["requests"]):
                raise ValueError(f"Workload mismatch for {case.label}")
            _, rows = evaluate(case, x, rate, horizon, mean, saved)
            if rows != json.loads(str(saved["rows"])):
                raise ValueError(f"Measurement mismatch for {case.label}")


def summarize(directory, cases):
    """Write individual runs and both adversarial series."""
    table = []
    comparisons = []
    for case in cases:
        with np.load(directory / (case.label + ".npz")) as z:
            rows = json.loads(str(z["rows"]))
        if [r["method"] for r in rows] != list(METHODS):
            raise ValueError(f"Missing scheduler for {case.label}")
        table.extend(rows)
        if not case.L:
            continue
        time_asymmetry = next(r for r in rows if r["method"] == "time_asymmetry")
        baselines = [r for r in rows if r["method"] != "time_asymmetry"]
        if len({r["total_latency"] for r in baselines}) != 1:
            raise ValueError(f"Distinct baseline latencies for {case.label}")
        if len({r["p100"] for r in baselines}) != 1:
            raise ValueError(f"Distinct baseline throughputs for {case.label}")
        comparisons.append({
            "time_asymmetry_share": time_asymmetry["makespan_lower"] / time_asymmetry["p100"],
            "baseline_share": baselines[0]["makespan_lower"] / baselines[0]["p100"],
            "L": case.L,
            "m": case.m,
            "M": case.M,
            "n": case.n,
            "time_asymmetry_over_lower": time_asymmetry["ratio_upper"],
            "baseline_over_lower": baselines[0]["ratio_upper"],
        })
    tables = [("runs", table)]
    if comparisons:
        tables.append(("adversarial", comparisons))
    for name, data in tables:
        with (directory / f"{name}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]))
            # Case-insensitive CSV readers otherwise treat M and m as the same field.
            writer.writerow({key: "multiplier" if key == "m" else key for key in data[0]})
            writer.writerows(data)


def experiment_cases():
    settings = [(n, 0) for n in SIZES] + [(0, r) for r in LOADS]
    cases = [Case(t, M, seed, n, r) for t in TRACES for M in CAPACITIES
             for seed in SEEDS for n, r in settings]
    return cases + [theorem_burst(L, 4) for L in ADVERSARIAL_LENGTHS]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--workers", type=int, default=4)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true", help="Validate saved schedules and recompute metrics")
    mode.add_argument("--resume", action="store_true", help="Finish an interrupted sweep")
    args = p.parse_args()
    if args.workers < 1:
        p.error("Expected a positive worker count")
    directory = args.out.resolve()
    manifest = directory / "cases.json"
    cases = experiment_cases()
    if args.verify or args.resume:
        if json.loads(manifest.read_text()) != [asdict(c) for c in cases]:
            raise ValueError("Saved workloads differ from the experiment grid")
    else:
        directory.mkdir(parents=True, exist_ok=False)
        manifest.write_text(json.dumps([asdict(c) for c in cases], indent=2))
    if args.verify:
        verify(directory, cases, DATA)
        print(f"Verified {len(cases)} workloads and {len(cases) * len(METHODS)} schedules")
    else:
        todo = [c for c in cases if not (directory / (c.label + ".npz")).exists()]
        begin = time.monotonic()
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            jobs = [executor.submit(run_one, directory, *params) for params in inputs(todo)]
            for i, task in enumerate(as_completed(jobs), len(cases)-len(todo)+1):
                print(f"{i}/{len(cases)} {task.result()} after {time.monotonic()-begin:.1f}s", flush=True)
    summarize(directory, cases)


if __name__ == "__main__":
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    main()
