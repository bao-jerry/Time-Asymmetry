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
        lower, shift = bounds.burst_counts({(1, case.L): n}, M)
        batch = min(n, M // 2)
        alpha = (case.L + 1) / M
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
        alpha = int((s + o).max()) / M
        if case.n:
            lower, shift = bounds.burst_total(x, M)
            batch = int(np.searchsorted(np.cumsum(np.sort(s + 1)), M, side="right"))
        else:
            lower, shift = bounds.continuous_total(x), None
            batch = ""
            v = s * o + o * (o + 1) // 2
    rows = []
    for method in METHODS:
        if case.L:
            total, waited, peak = metrics[
                "time_asymmetry_counts" if method == "time_asymmetry" else "baseline_counts"
            ]
        else:
            starts = saved[method] if saved is not None else schedule(x, M, method, case.setting)
            if fingerprint(x) != digest:
                raise ValueError(f"{method} modified the input")
            peak = validate(x, M, starts)
            wait = starts - arrivals
            waited = int(np.count_nonzero(wait))
            total = int(wait.sum()) + int(o.sum())
            result[method] = starts.copy()
        if not 0 < lower <= total:
            raise ValueError(f"Invalid bound or schedule for {method}")
        rows.append(
            {
                "trace": case.trace,
                "setting": case.setting,
                "M": M,
                "seed": case.seed,
                "n": n,
                "B": batch,
                "n_over_B": n / batch if batch else "",
                "L": case.L or "",
                "m": case.m or "",
                "rho": case.rho if horizon else "",
                "arrival_rate": rate if horizon else "",
                "arrival_steps": horizon,
                "population_mean_volume": mean_volume,
                "realized_rho": int(v.sum()) / (M * horizon) if horizon else "",
                "sample_alpha": alpha,
                "method": method,
                "total_latency": total,
                "mean_latency": total / n,
                "opt_lower_total": lower,
                "opt_lower_mean": lower / n,
                "ratio_upper": total / lower,
                "price_shift": shift if shift is not None else "",
                "waited": waited,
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
    """Write individual runs and the two series plotted in Figure 3."""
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
        comparisons.append({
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


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--data", type=Path, default=DATA, help="Prepared length-pair directory")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--suite", choices=("all", "traces", "adversarial"), default="all")
    p.add_argument(
        "--sizes",
        nargs="*",
        type=int,
        default=SIZES,
        help="Trace burst sizes. Pass no values to skip.",
    )
    p.add_argument(
        "--loads", nargs="*", type=float, default=LOADS, help="Trace loads. Pass no values to skip."
    )
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--traces", nargs="+", choices=TRACES, default=list(TRACES))
    p.add_argument("--memory", nargs="+", type=int, choices=CAPACITIES, default=CAPACITIES)
    p.add_argument(
        "--length",
        nargs="+",
        type=int,
        default=ADVERSARIAL_LENGTHS,
        help="Corollary 4.1 output lengths L",
    )
    p.add_argument(
        "--multipliers", nargs="+", type=int, default=(4,), help="Corollary 4.1 values of m"
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--verify", action="store_true", help="Verify the saved cases and rebuild tables"
    )
    mode.add_argument("--resume", action="store_true", help="Complete the saved cases")
    args = p.parse_args()
    directory = args.out.resolve()
    manifest = directory / "cases.json"
    if args.workers < 1:
        p.error("Expected a positive worker count")
    if args.verify or args.resume:
        cases = [Case(**item) for item in json.loads(manifest.read_text())]
        if args.verify:
            verify(directory, cases, args.data)
            summarize(directory, cases)
            print(f"Verified {len(cases)} workloads and {len(cases) * len(METHODS)} schedules")
            return
    else:
        if (
            any(i <= 0 for i in args.sizes)
            or any(not 0 < r < 1 for r in args.loads)
            or min(args.seeds) < 0
        ):
            p.error("Use positive n, nonnegative seeds and 0 < rho < 1")
        cases = []
        if args.suite != "adversarial":
            settings = [(n, 0) for n in args.sizes] + [(0, r) for r in args.loads]
            cases.extend(
                Case(t, M, s, n, r)
                for t in args.traces
                for M in args.memory
                for s in args.seeds
                for n, r in settings
            )
        if args.suite != "traces":
            cases.extend(theorem_burst(L, m) for L in args.length for m in args.multipliers)
        if not cases or len({c.label for c in cases}) != len(cases):
            p.error("Expected a nonempty grid of unique cases")
        directory.mkdir(parents=True, exist_ok=False)
        manifest.write_text(json.dumps([asdict(c) for c in cases], indent=2))
    begin = time.monotonic()
    todo = [c for c in cases if not (directory / (c.label + ".npz")).exists()]
    done = len(cases) - len(todo)
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        jobs = [executor.submit(run_one, directory, *args_) for args_ in inputs(todo, args.data)]
        for task in as_completed(jobs):
            label = task.result()
            done += 1
            print(f"{done}/{len(cases)} {label} after {time.monotonic() - begin:.1f}s", flush=True)
    summarize(directory, cases)


if __name__ == "__main__":
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    main()
