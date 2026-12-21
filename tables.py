"""Reproduce the four improvement tables and the all-scheduler OPT comparison."""

import argparse
import csv
from collections import defaultdict
from fractions import Fraction
from itertools import product
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from workloads import CAPACITIES, LOADS, PERCENTILES, SEEDS, SIZES, TRACES


LABELS = {
    "time_asymmetry": "Time-Asymmetry",
    "fcfs": "FCFS",
    "sjf": "SJF",
    "sorted_f": "Sorted-F",
    "svf": "SVF",
    "aog": "AOG",
}
METRICS = ("Mean", *(f"P{q}" for q in PERCENTILES), "Throughput")
SETTINGS = ("burst", "continuous")
REFERENCE = "time_asymmetry"


def read(directory):
    """Each cell contains paired (measurement, OPT benchmark) by scheduler."""
    data = defaultdict(dict)
    paired = {}
    with (directory / "runs.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            if r["L"]:
                continue
            setting = r["setting"]
            burst = setting == "burst"
            n, method = int(r["n"]), r["method"]
            x = n if burst else float(r["rho"])
            case = (setting, r["trace"], int(r["M"]), x, int(r["seed"]))
            values = {
                "Mean": (Fraction(int(r["total_latency"]), n), Fraction(int(r["opt_lower_total"]), n)),
            }
            for q in PERCENTILES:
                values[f"P{q}"] = (int(r[f"P{q}"]), int(r[f"P{q}_lower_bound"]))
            if burst:
                values["Throughput"] = (Fraction(n, int(r["p100"])), Fraction(n, int(r["makespan_lower"])))
            check = n, r["input_sha256"], [bound for _, bound in values.values()]
            if paired.setdefault(case, check) != check or method in data[case]:
                raise ValueError(f"Unpaired or duplicate run: {case}, {method}")
            for metric, (value, bound) in values.items():
                if min(value, bound) <= 0 or (value > bound if metric == "Throughput" else value < bound):
                    raise ValueError(f"Invalid {metric} bound: {case}, {method}")
            data[case][method] = values

    # The same rate M/E[v] scales every scheduler at a given trace and capacity.
    with (directory / "continuous_throughput.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            case = ("continuous", r["trace"], int(r["M"]), None, None)
            rate = int(r["passed"])
            if r["method"] in data[case] or not 0 < rate < 100:
                raise ValueError(f"Invalid or duplicate throughput measurement: {case}")
            data[case][r["method"]] = {"Throughput": (rate, 100)}

    expected = set(product(["burst"], TRACES, CAPACITIES, SIZES, SEEDS))
    expected.update(product(["continuous"], TRACES, CAPACITIES, LOADS, SEEDS))
    expected.update(product(["continuous"], TRACES, CAPACITIES, [None], [None]))
    if data.keys() != expected or any(d.keys() != LABELS.keys() for d in data.values()):
        raise ValueError("Expected every trace, capacity, sweep point, seed and scheduler")
    return data


def summarize(data):
    """Compare seed means to each baseline, but average per-run ratios for OPT."""
    measurements = defaultdict(list)
    ratios = defaultdict(list)
    for (setting, trace, capacity, x, seed), methods in data.items():
        for method, metrics in methods.items():
            for metric, (value, bound) in metrics.items():
                measurements[metric, setting, trace, capacity, x, method].append(value)
                ratios[metric, setting, method].append(Fraction(value, bound))

    averages = {key: Fraction(sum(values), len(values)) for key, values in measurements.items()}
    improvements = defaultdict(list)
    for (metric, setting, trace, capacity, x, method), baseline in averages.items():
        if method == REFERENCE:
            continue
        ta = averages[metric, setting, trace, capacity, x, REFERENCE]
        gain = (100 if metric == "Throughput" else -100) * (ta / baseline - 1)
        improvements[metric, setting, "all", method].append(gain)
        if setting == "burst" and x == max(SIZES):
            improvements[metric, setting, "largest_n", method].append(gain)
        if setting == "continuous" and capacity == max(CAPACITIES):
            improvements[metric, setting, "largest_M", method].append(gain)

    cells = {}
    for (metric, setting, group, method), values in improvements.items():
        cells["improvement_pct", metric, setting, group, method] = f"{float(mean(values)):.3f}"
    for (metric, setting, method), values in ratios.items():
        # Outward rounding preserves both directions of the certified bounds.
        scaled = mean(values) * 10000
        if metric != "Throughput":
            units = -(-scaled // 1)
        elif setting == "burst":
            units = scaled // 1
        else:
            units = round(scaled)
        cells["opt_ratio", metric, setting, "all", method] = f"{units / 10000:.4f}"
    return cells


INK, GREEN = "#142d43", "#00685e"


def table(fig, box, headers, rows, winners=()):
    ax = fig.add_axes(box)
    ax.axis("off")
    width = 0.22 if len(headers) == 5 else 0.16
    grid = ax.table(cellText=rows, colLabels=headers, cellLoc="right", colLoc="right",
                    colWidths=[width] + [(1 - width) / (len(headers) - 1)] * (len(headers) - 1),
                    bbox=(0, 0, 1, 1))
    grid.auto_set_font_size(False)
    for (i, j), cell in grid.get_celld().items():
        win = i and j and winners and winners[j - 1] == i - 1
        cell.set_linewidth(0)
        cell.set_height(1.65 if i == 0 and len(headers) == 5 else 1)
        cell.set_facecolor("#e6eef2" if not i else "#f1f5f7" if i % 2 == 0 else "white")
        label = cell.get_text()
        label.set_ha("left" if not j else "right")
        label.set_fontsize(9 if i else 8.5)
        label.set_weight("bold" if win or not i or not j else "normal")
        if i and j and not winners:
            value = float(label.get_text().rstrip("%").replace("−", "-"))
            label.set_color("#00683f" if value > 0 else "#a12525" if value < 0 else "black")
        elif win:
            label.set_color("black")


def render(cells, path):
    plt.rcParams.update({"pdf.fonttype": 42, "text.color": INK})
    with PdfPages(path, metadata={"CreationDate": None}) as pdf:
        fig = plt.figure(figsize=(8.5, 11.7))
        fig.text(.06, .946, "Time-Asymmetry relative to five baselines", size=17, weight="bold")
        fig.text(.06, .918, "Positive values favor Time-Asymmetry. Each row uses the baseline as its denominator.", size=10)
        groups = [("burst", "all"), ("burst", "largest_n"), ("continuous", "all"), ("continuous", "largest_M")]
        headers = ["Baseline", "Burst\nOverall", f"Burst\nn = {max(SIZES):,}",
                   "Continuous\nOverall", f"Continuous\nM = {max(CAPACITIES):,}"]
        for i, metric in enumerate(METRICS):
            title = "Request throughput improvement" if i == 3 else f"{metric} request latency reduction"
            y = .875 - .199 * i
            fig.text(.06, y, f"Table {i + 1}.  {title}", size=11.5, color=GREEN, weight="bold")
            rows = [[name] + [cells["improvement_pct", metric, setting, group, m].replace("-", "−") + "%"
                              for setting, group in groups] for m, name in LABELS.items() if m != REFERENCE]
            table(fig, [.06, y - .166, .88, .153], headers, rows)
        fig.text(.06, .044, "Latency and burst throughput use three seeds per scheduler. Each configuration has equal weight.\n"
                 "Continuous throughput uses the highest tested subcritical load that passed the six-seed backlog check\n"
                 "for each trace and capacity. This finite test only estimates sustainable throughput.", size=9)
        pdf.savefig(fig)
        plt.close(fig)

        fig = plt.figure(figsize=(12, 6))
        fig.text(.05, .88, "All six schedulers relative to OPT", size=18, weight="bold")
        fig.text(.05, .81, "Bold marks the best average in each column. Lower latency and higher throughput are better.", size=11)
        cols = list(product(METRICS, SETTINGS))
        headers = ["Scheduler"] + [f"{metric}\n{setting.title()}" for metric, setting in cols]
        rows = [[name] + [cells["opt_ratio", metric, setting, "all", m] + "×"
                          for metric, setting in cols] for m, name in LABELS.items()]
        winners = [(max if metric == "Throughput" else min)(range(len(rows)), key=lambda i: float(rows[i][j][:-1]))
                   for j, (metric, _) in enumerate(cols, start=1)]
        table(fig, [.05, .315, .90, .435], headers, rows, winners)
        fig.text(.05, .093, "Latency ratios use lower bounds on OPT and round up. Burst throughput ratios use an upper bound on OPT and round down.\n"
                 "These columns average 180 per-run ratios each. Continuous throughput averages the highest passing load across 12 trace\n"
                 "and capacity pairs, expressed as a fraction of the OPT upper bound. It is an empirical estimate.", size=10, linespacing=1.6)
        pdf.savefig(fig)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Directory containing both input CSV files")
    directory = parser.parse_args().out
    cells = summarize(read(directory))
    with (directory / "tables.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["table", "metric", "setting", "group", "method", "value"])
        for key, value in cells.items():
            writer.writerow([*key, value])
    render(cells, directory / "tables.pdf")
