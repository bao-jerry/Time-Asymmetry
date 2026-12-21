"""Plot trace latency and the two adversarial metrics from the paired sweep."""

import argparse
import csv
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import fmean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
from matplotlib.transforms import Bbox

from schedulers import METHODS
from workloads import ADVERSARIAL_LENGTHS, CAPACITIES, SEEDS, SIZES, LOADS

SWEEPS = {"burst": SIZES, "continuous": LOADS}
# Render the smaller markers last so coincident points remain visible.
STYLES = {
    "time_asymmetry": ("Time-Asymmetry", "#007568", "o", 5, "-"),
    "svf": ("SVF", "#c65100", "s", 7.0, "--"),
    "aog": ("AOG", "#8251a6", "D", 5.3, "-"),
    "sjf": ("SJF", "#1779bb", "^", 6.5, "-"),
    "sorted_f": ("Sorted-F", "#bd3872", "v", 6.5, "--"),
}

TRACES = {
    "azure_chat": "Azure 2024 Conversation",
    "azure_code": "Azure 2024 Code",
    "mooncake": "Mooncake ToolAgent",
    "qwen": "Qwen-Bailian Thinking",
}
DETAIL = ("time_asymmetry", "svf")


def read_runs(directory):
    """Weight the seeds equally, including when their request counts differ."""
    groups = defaultdict(dict)
    paired = {}
    with (directory / "runs.csv").open(newline="") as file:
        for row in csv.DictReader(file):
            if row["L"]:
                continue
            setting = row["setting"]
            x = int(row["n"]) if setting == "burst" else float(row["rho"])
            case = (setting, row["trace"], int(row["M"]), x)
            key = (*case, row["method"])
            seed = int(row["seed"])
            workload = (row["input_sha256"], row["opt_lower_total"], row["n"])
            if paired.setdefault((*case, seed), workload) != workload:
                raise ValueError(f"Unmatched workloads for {case}, seed {seed}")
            if seed in groups[key]:
                raise ValueError(f"Duplicate {key}, seed {seed}")
            total = int(row["total_latency"])
            groups[key][seed] = total / int(row["opt_lower_total"])
    expected = {key for s, xs in SWEEPS.items()
                for key in product([s], TRACES, CAPACITIES, xs, METHODS)}
    if set(groups) != expected or any(set(g) != set(SEEDS) for g in groups.values()):
        raise ValueError("Incomplete trace sweep")
    return {k: fmean(g.values()) for k, g in groups.items()}


def axis(ax, burst, xs, series, detail):
    methods = DETAIL if detail else tuple(STYLES)
    gap = max(max(series[m]) for m in methods) - 1
    intervals = 1 if detail else 3
    step = next(a * 10**b for b in range(-5, 1) for a in (1, 1.5, 2, 2.5, 3, 4, 5, 6, 8)
                if intervals * a * 10**b >= gap)
    top = intervals * step
    ax.set_ylim(1 - top * (0.18 if detail else 0.065), 1 + top * (1.18 if detail else 1.06))
    ticks = [1 + i * step for i in range(intervals + 1)]
    ax.set_yticks(ticks, [f"{y:g}" for y in ticks])
    ax.tick_params(length=0, pad=2, labelsize=7.6)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#d2dce3", lw=0.52)
    ax.axhline(1, color="#8194a2", lw=0.65, ls="--")
    if burst:
        ax.set_xscale("log")
        ax.xaxis.set_minor_locator(NullLocator())
    labels = [f"{x//1000}k" for x in xs] if burst else [".25", ".50", ".75", ".9", ".98"]
    ax.set_xticks(xs, labels)
    ax.margins(x=0.045)
    ax.tick_params(axis="x", labelbottom=detail, pad=3)
    if detail:
        ax.set_facecolor("#eff5f7")
    handles = {}
    for key in reversed(methods):
        label, color, marker, size, style = STYLES[key]
        primary = key == "time_asymmetry"
        handles[key], = ax.plot(
            xs, series[key], label=label, color=color, marker=marker,
            markersize=size * (0.78 if key == "svf" else 0.68),
            markeredgewidth=0.9, markerfacecolor=color if primary else "white",
            lw=1.4 if primary else 1.05, ls=style,
        )
    return handles


def plot_trace(directory, setting, points):
    burst = setting == "burst"
    xs = SWEEPS[setting]
    fig = plt.figure(figsize=(7.5, 8.3))
    fig.text(0.5, 0.969, r"Upper bound for  $\frac{\mathbf{Scheduler\ Latency}}{\mathbf{OPT\ Latency}}$",
             fontsize=13, weight="bold", ha="center", va="center")
    for col, capacity in enumerate(CAPACITIES):
        left = 0.077 + 0.331 * col
        width = 0.248
        fig.text(left + width/2, 0.891, f"$M$ = {capacity:,} tokens",
                 ha="center", weight="bold", fontsize=9.2)
        for row, (trace, title) in enumerate(TRACES.items()):
            y = 0.851 - row * 0.217
            if col == 0:
                fig.text(0.5, y+0.005, title, fontsize=10, weight="bold", ha="center")
                for x in [0.014, 0.686]:
                    fig.add_artist(plt.Line2D([x, x + 0.30], [y+0.011]*2, color="#bdcdd6", lw=0.7))
            series = {m: [points[setting, trace, capacity, x, m] for x in xs] for m in STYLES}
            main = fig.add_axes([left, y-0.110, width, 0.105])
            detail = fig.add_axes([left, y-0.167, width, 0.048])
            handles = axis(main, burst, xs, series, False)
            axis(detail, burst, xs, series, True)
    fig.legend(handles=[handles[m] for m in STYLES], loc="center", bbox_to_anchor=(0.5, 0.933),
               ncol=5, fontsize=9, handlelength=2.0, columnspacing=1.5, frameon=False)
    fig.text(0.5, -0.009, r"Burst size $n$ (requests)" if burst else r"Memory load $\rho$",
             ha="center", fontsize=10)
    fig.savefig(directory / f"trace_{setting}.pdf", bbox_inches="tight", pad_inches=0.025, metadata={"CreationDate": None})
    plt.close(fig)


def adversarial_panel(ax, rows, lengths, throughput, paired):
    ax.set_xscale("log", base=2)
    ax.set_xticks(lengths, [str(x) for x in lengths])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel(r"Output length $L$ (tokens)", labelpad=6, fontsize=11)
    if throughput:
        if not paired:
            ax.set_ylabel("Throughput / [upper bound on OPT throughput]", labelpad=10, fontsize=11)
        ax.set_ylim(0.45 if paired else 0.39, 1.05 if paired else 1.09)
        ticks = [i / 10 for i in range(5 if paired else 4, 11)]
    else:
        if not paired:
            ax.set_ylabel("Mean latency / [lower bound on OPT latency]", labelpad=10, fontsize=11)
        ax.set_ylim(0.95, 2.05)
        ticks = [1 + i / 5 for i in range(6)]
    ax.set_yticks(ticks, [f"{t:.1f}\u00d7" for t in ticks])
    ax.tick_params(length=0, pad=6)
    ax.margins(x=0.108 if paired else 0.065)
    for y in ticks:
        edge = y in (1, 2)
        ax.axhline(
            y,
            color="#738491" if edge else "#e1e7eb",
            lw=0.85,
            ls=(0, (4, 3)) if edge else "-",
            zorder=0,
        )
    for method, label, color, marker, offset in [
        ("time_asymmetry", "Time-Asymmetry", STYLES["time_asymmetry"][1], "o", 11),
        ("baseline", "FCFS, SJF, Sorted-F, SVF, and AOG", "#b14a06", "s", -12),
    ]:
        if paired and throughput:
            offset = -offset
        key = method + ("_share" if throughput else "_over_lower")
        ys = [float(row[key]) for row in rows]
        ax.plot(
            lengths,
            ys,
            color=color,
            label=label,
            marker=marker,
            markersize=6,
            markeredgecolor="white",
            markeredgewidth=0.9,
            lw=2.1,
        )
        for x, y in zip(lengths, ys):
            ax.annotate(
                f"{y:.4f}\u00d7",
                (x, y),
                xytext=(0, offset),
                textcoords="offset points",
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.4},
                ha="center",
                va="bottom" if offset > 0 else "top",
                color=color,
                fontsize=8.6 if paired else 9.5,
                weight="bold",
            )


def plot_adversarial(directory):
    """Plot the final m=4 cases. The five baselines have identical start counts."""
    with (directory / "adversarial.csv").open(newline="") as file:
        rows = sorted(csv.DictReader(file), key=lambda r: int(r["L"]))
    lengths = [int(row["L"]) for row in rows]
    if tuple(lengths) != ADVERSARIAL_LENGTHS or any(int(r["multiplier"]) != 4 for r in rows):
        raise ValueError("Expected the final Corollary 4.1 sweep with m=4")
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 4.45))
    fig.subplots_adjust(left=0.064, right=0.99, top=0.77, bottom=0.15, wspace=0.18)
    titles = (
        r"(a) Upper bound for  $\frac{\mathbf{Scheduler\ Latency}}{\mathbf{OPT\ Latency}}$",
        r"(b) Lower bound for  $\frac{\mathbf{Scheduler\ Throughput}}{\mathbf{OPT\ Throughput}}$",
    )
    for ax, throughput, title in zip(axes, (False, True), titles):
        adversarial_panel(ax, rows, lengths, throughput, paired=True)
        ax.set_title(title, fontsize=11.5, weight="bold", pad=16)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2,
               frameon=False, fontsize=11, handlelength=2.6)
    fig.savefig(directory / "adversarial_combined.pdf", metadata={"CreationDate": None})
    plt.close(fig)

    for throughput in (False, True):
        fig, ax = plt.subplots(figsize=(8.6, 4.8))
        fig.subplots_adjust(left=0.108, right=0.974, top=0.795, bottom=0.226)
        adversarial_panel(ax, rows, lengths, throughput, paired=False)
        fig.legend(
            *ax.get_legend_handles_labels(),
            loc="upper center",
            bbox_to_anchor=(0.5, 0.905),
            ncol=2,
            frameon=False,
            fontsize=10.5,
            handlelength=2.6,
        )
        fig.text(
            0.54,
            0.047,
            r"Adversarial bursts from Corollary 4.1 with $m=4$. Burst size $n$ and memory capacity $M$ increase with $L$.",
            ha="center",
            color="#43596b",
            fontsize=9.5,
        )
        width, height = fig.get_size_inches()
        fig.text(
            0.5,
            1 - 0.12 / height,
            "Burst throughput as a share of the OPT upper bound" if throughput else
            r"Upper Bound on  $\frac{\mathbf{Scheduler\ Latency}}{\mathbf{OPT\ Latency}}$",
            size=18,
            weight="bold",
            ha="center",
            va="center",
        )
        bounds = Bbox.from_bounds(0, 0, width, height + 0.32)
        filename = "adversarial_throughput.pdf" if throughput else "adversarial.pdf"
        fig.savefig(directory / filename, bbox_inches=bounds, metadata={"CreationDate": None})
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results"), help="Results directory")
    directory = parser.parse_args().out
    plt.rcParams.update(
        {
            "pdf.fonttype": 42,
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#bfc9ce",
            "text.color": "#172b3b",
            "axes.labelcolor": "#172b3b",
            "xtick.color": "#33495a",
            "ytick.color": "#33495a",
        }
    )
    plot_adversarial(directory)
    points = read_runs(directory)
    plt.rcdefaults()
    plt.rcParams.update({
        "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
        "axes.spines.bottom": False, "axes.edgecolor": "#b4c5d0", "axes.linewidth": 0.6,
        "text.color": "#172b3b", "xtick.color": "#33495a", "ytick.color": "#33495a",
    })
    for setting in SWEEPS:
        plot_trace(directory, setting, points)
