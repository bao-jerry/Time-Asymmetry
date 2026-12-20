"""Clairvoyant Area-Order Greedy, Feng et al. (2026), Appendix A.1, Algorithm 5.

https://arxiv.org/pdf/2607.09248#page=32

The published algorithm is for a burst. Our continuous extension inserts
new arrivals into the same priority queue before admission at each timestep.
"""

from heapq import heappop, heappush
from operator import index

import numpy as np


def schedule(requests, M):
    """Return start timesteps in input order for (arrival, prompt, output) rows.

    Input rows must be in nondecreasing arrival order. Equal areas are
    resolved by earlier arrival, then row index. Each running request
    reserves its full peak until it completes. A blocked head stops admission
    for the timestep. Between arrivals and completions neither the queue nor
    the free capacity can change, so we skip directly to the next event.
    Each request enters and leaves each heap once, taking O(n log n) time.
    """
    capacity = index(M)
    if capacity < 1:
        raise ValueError("M must be positive")
    rows = np.asarray(requests)
    if rows.ndim != 2 or rows.shape[1] != 3 or rows.dtype.kind not in "iu":
        raise ValueError("expected an integer array with shape (n, 3)")
    n = len(rows)
    starts = np.empty(n, dtype=np.int64)
    if n == 0:
        return starts
    arrivals, prompts, outputs = rows.T
    if arrivals[0] < 0 or np.any(arrivals[1:] < arrivals[:-1]):
        raise ValueError("arrivals must be nonnegative and nondecreasing")
    if np.any(prompts < 1) or np.any(outputs < 1):
        raise ValueError("prompt and output lengths must be positive")

    waiting = []  # (area, row index), with index already in arrival order
    running = []  # (completion, reserved peak)
    free = capacity
    i = 0
    t = int(arrivals[0])
    while i < n or waiting:
        while running and running[0][0] <= t:
            _, peak = heappop(running)
            free += peak
        while i < n and int(arrivals[i]) == t:
            # Use Python integers for exact area comparisons even on long jobs.
            s, o = int(prompts[i]), int(outputs[i])
            if s + o > capacity:
                raise ValueError(f"request {i} exceeds M")
            area = s * o + o * (o + 1) // 2
            heappush(waiting, (area, i))
            i += 1
        while waiting:
            _, j = waiting[0]
            o = int(outputs[j])
            peak = int(prompts[j]) + o
            if peak > free:
                break
            heappop(waiting)
            starts[j] = t
            free -= peak
            heappush(running, (t + o, peak))
        if i < n:
            t = int(arrivals[i])
            if waiting:
                t = min(t, running[0][0])
        elif waiting:
            t = running[0][0]
    return starts
