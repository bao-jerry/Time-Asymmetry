"""Inputs for the paired CPU simulations in Section 8."""

from dataclasses import dataclass
from math import ceil
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
TRACES = {
    "azure_chat": "azure/azure2024_conversation_pairs.npz",
    "azure_code": "azure/azure2024_code_pairs.npz",
    "mooncake": "mooncake/mooncake_fast25_toolagent_pairs.npz",
    "qwen": "qwen/qwen_thinking_pairs.npz",
}
CAPACITIES = (420832, 1189728, 4299600)
SEEDS = (2026121801, 2026121802, 2026121803)
ADVERSARIAL_LENGTHS = (32, 64, 128, 256, 512)
SIZES = (1000, 4000, 10000, 40000, 100000)
LOADS = (0.25, 0.50, 0.75, 0.90, 0.98)
PERCENTILES = (95, 99)


@dataclass(frozen=True)
class Case:
    trace: str
    M: int
    seed: int | None
    n: int = 0
    rho: float = 0
    expected: int = 10000
    min_steps: int = 2048
    L: int = 0
    m: int = 0

    @property
    def setting(self):
        return "burst" if self.n else "continuous"

    @property
    def label(self):
        if self.L:
            return f"theorem_4_1_L{self.L}_m{self.m}"
        size = f"n{self.n}" if self.n else f"rho{self.rho:g}_{self.expected}_{self.min_steps}"
        return f"{self.trace}_{self.M}_{size}_s{self.seed}"


def theorem_burst(L, m):
    """Corollary 4.1, Appendix G. The construction fixes both M and n."""
    if L < 1 or m < 1:
        raise ValueError("L and m must be positive integers")
    p = L + 1
    v = L * (L + 3) // 2
    return Case("theorem_4_1", p * v * m, None, n=p * v * m * m, L=L, m=m)


def load_pool(trace, data=DATA):
    with np.load(data / TRACES[trace]) as z:
        s, o = z["s"], z["o"]
    if s.shape != o.shape or s.ndim != 1 or any(a.dtype.kind not in "iu" for a in (s, o)):
        raise ValueError("Invalid request pair arrays")
    if min(s.min(), o.min()) <= 0 or max(s.max(), o.max()) > min(CAPACITIES):
        raise ValueError("Invalid request lengths")
    pairs = np.column_stack((s, o)).astype(np.int32, copy=False)
    if (pairs[:, 0] + pairs[:, 1]).max() > min(CAPACITIES):
        raise ValueError("Trace includes requests too large for a selected capacity")
    volume = 0
    for chunk in np.array_split(pairs, 32):
        a, b = chunk.astype(np.int64).T
        volume += int((a * b + b * (b + 1) // 2).sum())
    return pairs, volume / len(pairs)


def workload(case, pool, mean_volume):
    """Separate random numbers for arrivals and lengths. Burst prefixes are nested."""
    if case.L:
        # A single (arrival, prompt, output, count) row represents the entire burst.
        if case != theorem_burst(case.L, case.m):
            raise ValueError("Inconsistent Corollary 4.1 parameters")
        return np.array([[0, 1, case.L, case.n]], dtype=np.int64), 0, 0
    trace_id = list(TRACES).index(case.trace)
    if case.n:
        if case.n < 1 or case.rho:
            raise ValueError("Invalid burst specification")
        seed = [case.seed, trace_id, 0]
        arrivals = np.zeros(case.n, dtype=np.int64)
        rate = horizon = 0
    else:
        if not 0 < case.rho < 1 or case.expected < 1 or case.min_steps < 1:
            raise ValueError("Invalid Poisson parameters")
        seed = [case.seed, trace_id, 1]
        rate = case.rho * case.M / mean_volume
        horizon = max(case.min_steps, ceil(case.expected / rate))
        counts = np.random.default_rng(seed + [1]).poisson(rate, size=horizon)
        arrivals = np.repeat(np.arange(horizon, dtype=np.int64), counts)
    if not len(arrivals):
        raise ValueError("Empty stream. Use a longer observation window.")
    indices = np.random.default_rng(seed + [0]).integers(len(pool), size=len(arrivals))
    return np.column_stack((arrivals, pool[indices])), rate, horizon


def inputs(cases, data=DATA):
    """Read each trace once. Share the sampled rows across all six methods."""
    for trace in dict.fromkeys(case.trace for case in cases):
        if trace == "theorem_4_1":
            pool = mean = None
        else:
            pool, mean = load_pool(trace, data)
        for case in cases:
            if case.trace == trace:
                volume = case.L * (case.L + 3) // 2 if case.L else mean
                yield case, *workload(case, pool, volume), volume
        del pool
