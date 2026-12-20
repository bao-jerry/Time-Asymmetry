"""Exact simulation of the identical requests in Corollary 4.1.

The paper's construction changes M and n as well as L. For each L, m is
the scale parameter. All five comparison policies start M/(L+1) requests
together every L timesteps. Queue order is immaterial, and AOG's peak
reservation gives the same groups. Time-Asymmetry forms one sublist and
the resulting plan is feasible without any other arrivals.
"""

import numpy as np
from numba import njit


def reverse_plan(n, M, L):
    """Count starts at each reverse timestep, then reverse the counts."""
    p = L + 1
    counts = []
    active = used = 0
    while n:
        count = min(n, (M - used) // p)
        counts.append(count)
        n -= count
        active += count
        used += count * p
        expired = counts[-L] if len(counts) >= L else 0
        # All active requests lose one slot. Expiring ones also release the prompt.
        used -= active + expired
        active -= expired
    return np.array(counts[::-1], dtype=np.int64)


@njit
def advance(plan, free, L):
    """One pass over identical requests, in their original tie order.

    Original starts are nondecreasing, since reverse planning took the
    requests in reverse index order. Once a candidate start fails, later
    requests cannot make it feasible. On its L steps, removing a later
    request frees at most as much as removing the current one. A move
    to a later candidate only adds occupancy on the failed interval.
    So the candidate cursor can only advance. At a feasible start, move
    as many identical requests as the binding timestep permits.
    """
    starts = np.zeros_like(plan)
    t = 0
    for old in range(len(plan)):
        left = plan[old]
        while left and t < old:
            shift = old - t
            take = left
            for k in range(L):
                # Memory increase on the proposed interval, net of the old run.
                extra = k + 2 if k < shift else shift
                take = min(take, free[t + k] // extra)
                if not take:
                    break
            if take:
                for k in range(L):
                    free[t + k] -= (k + 2) * take
                    free[old + k] += (k + 2) * take
                starts[t] += take
                left -= take
            if left:
                t += 1
        if left:
            starts[old] += left
            t = old
    return starts


def grouped_schedules(case):
    """Return the number of starts at each timestep for both distinct schedules."""
    n, M, L = case.n, case.M, case.L
    if n * (n * L // (M // (L + 1)) + 2 * L) >= 2**62:
        raise OverflowError("Total latency exceeds safe integer range")
    plan = reverse_plan(n, M, L)
    profile = np.arange(2, L + 2, dtype=np.int64)
    free = M - np.convolve(plan, profile)
    if free.min() < 0 or plan.sum() != n:
        raise ValueError("Invalid reverse plan")
    starts = advance(plan, free, L)
    np.testing.assert_array_equal(M - np.convolve(starts, profile), free)
    batch = M // (L + 1)
    baseline = np.zeros((n // batch - 1) * L + 1, dtype=np.int64)
    baseline[::L] = batch
    return {"time_asymmetry_counts": starts, "baseline_counts": baseline}


def measure(case, counts):
    """Check the grouped schedule using the forward memory recurrence."""
    L = case.L
    if counts.min() < 0 or int(counts.sum()) != case.n:
        raise ValueError("Incorrect start counts")
    # A start uses two slots. Survivors grow by one and completions release L+1.
    counts = np.pad(counts, (0, L - 1))
    live = np.cumsum(counts)
    live[L:] -= live[:-L].copy()
    change = 2 * counts
    change[1:] += live[:-1]
    change[L:] -= (L + 2) * counts[:-L]
    peak = int(np.cumsum(change).max())
    if peak > case.M:
        raise ValueError("Corollary 4.1 schedule exceeded capacity")
    total = case.n * L + int(np.arange(len(counts), dtype=np.int64) @ counts)
    return total, case.n - int(counts[0]), peak
