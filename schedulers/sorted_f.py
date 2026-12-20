"""Wang, Ye and Zhou, https://arxiv.org/pdf/2508.06133v5.

Burst: Sorted-F using Local Swap Search (Algorithms 1 and 3, EC.6.2).
This heuristic does not have the 40x guarantee of exact batch selection.
Continuous: Sorted-F-Online (Sections 6 and 7.1). The paper does not
specify which 300 pending requests to plan when more are waiting. We take
the earliest arrivals, breaking ties by input index. The refresh interval
is measured from the last refresh. Between refreshes new arrivals are
appended in arrival order.

The capacity is M token slots, with usage s+k for output token k starting
at k=1. Return each request's integer start time, in input order.
"""

from collections import deque
from heapq import heapify, heappop, heappush
from operator import index

import numpy as np
from numba import njit

from .simple import _Running, schedule_ordered_burst


@njit(cache=True)
def _swap(ids, weights, outputs, b, slack):
    """Algorithm 3. Candidates are stored by peak, then request index."""
    k = len(ids)
    selected = np.arange(k) < b
    while True:
        # Sweep increasing peaks. At each possible outgoing i, 'best' is
        # the smallest output of any outsider that fits in i's place.
        j = 0
        best = np.iinfo(np.int64).max
        outgoing = -1
        for i in range(k):
            if not selected[i]:
                continue
            limit = weights[i] + slack
            while j < k and weights[j] <= limit:
                if not selected[j]:
                    best = min(best, outputs[j])
                j += 1
            if best < outputs[i] and (outgoing < 0 or ids[i] < ids[outgoing]):
                outgoing = i
        if outgoing < 0:
            return selected

        # Choose the smallest original request index among valid replacements.
        limit = weights[outgoing] + slack
        incoming = -1
        for i in range(k):
            if weights[i] > limit:
                break
            if (
                not selected[i]
                and outputs[i] < outputs[outgoing]
                and (incoming < 0 or ids[i] < ids[incoming])
            ):
                incoming = i
        assert incoming >= 0
        selected[outgoing] = False
        selected[incoming] = True
        slack = limit - weights[incoming]


def _plan(indices, peaks, outputs, M):
    """Concatenate the selected batches. Batches do not constrain execution."""
    pool = [(int(peaks[i]), int(i)) for i in indices]
    heapify(pool)
    order = []
    while pool:
        seed = []
        slack = M
        while pool and pool[0][0] <= slack:
            item = heappop(pool)
            slack -= item[0]
            seed.append(item)
        b = len(seed)
        # Every swap preserves b. Even with the b-1 smallest other
        # requests, a larger peak than this cannot belong to a feasible
        # batch. Requests beyond the cutoff stay in the residual heap.
        cutoff = seed[-1][0] + slack
        while pool and pool[0][0] <= cutoff:
            seed.append(heappop(pool))
        if len(seed) > b:
            ids = np.fromiter((i for _, i in seed), dtype=np.int64, count=len(seed))
            selected = _swap(ids, peaks[ids], outputs[ids], b, slack)
            batch = []
            for member, take in zip(seed, selected):
                if take:
                    batch.append(member[1])
                else:
                    heappush(pool, member)
        else:
            batch = [i for _, i in seed]
        order.extend(sorted(batch, key=lambda i: (outputs[i], i)))
    return order


def _refresh(queue, peaks, outputs, M):
    """Section 6, plan the earliest 300, then sort the rest by peak."""
    by_arrival = sorted(queue)
    front = _plan(by_arrival[:300], peaks, outputs, M)
    front.extend(sorted(by_arrival[300:], key=lambda i: (peaks[i], i)))
    return deque(front)


def _online(x, M, peaks, outputs):
    n = len(x)
    rows = x.tolist()
    starts = np.empty(n, dtype=np.int64)
    pending = deque()
    active = _Running(M)
    t = cursor = 0
    last = -10
    previous_size = new_pending = 0
    changed = False
    while pending or cursor < n:
        if not pending:
            t = rows[cursor][0]
        active.release(t)
        while cursor < n and rows[cursor][0] == t:
            pending.append(cursor)
            new_pending += 1
            cursor += 1
            changed = True
        if t - last >= 10 or new_pending == len(pending) or 2 * new_pending >= previous_size:
            if changed:
                pending = _refresh(pending, peaks, outputs, M)
            previous_size = len(pending)
            new_pending = 0
            last = t
            changed = False
        while pending:
            i = pending[0]
            _, s, o = rows[i]
            retry = active.earliest(t, s, o)
            if retry != t:
                # Stop at the first failure. Any arrival or order refresh
                # can change the front request before it would fit.
                next_t = min(retry, rows[cursor][0]) if cursor < n else retry
                if changed:
                    next_t = min(next_t, last + 10)
                    if new_pending == len(pending):
                        next_t = t + 1
                else:
                    # No-op periodic refreshes strictly before next_t.
                    last += 10 * ((next_t - 1 - last) // 10)
                t = next_t
                break
            starts[i] = t
            pending.popleft()
            new_pending = min(new_pending, len(pending))
            changed = True
            active.add(t, s, o)
    return starts


def schedule(requests, M, method):
    """Use method 'burst' or 'continuous' on (arrival, prompt, output) rows."""
    M = index(M)
    if method not in ("burst", "continuous") or M <= 0:
        raise ValueError("Use burst or continuous and a positive capacity")
    x = np.asarray(requests)
    if x.ndim != 2 or x.shape[1] != 3 or x.dtype.kind not in "iu":
        raise ValueError("Expected integer (arrival, prompt, output) rows")
    x = x.astype(np.int64, copy=False)
    if not len(x):
        return np.empty(0, dtype=np.int64)
    a, s, o = x.T
    if a[0] < 0 or np.any(a[1:] < a[:-1]) or np.any(s <= 0) or np.any(o <= 0) or np.any(s > M - o):
        raise ValueError("Require sorted nonnegative arrivals and feasible lengths")
    peaks = s + o
    if method == "burst":
        if a[-1] != 0:
            raise ValueError("A burst arrives at timestep zero")
        order = np.asarray(_plan(range(len(x)), peaks, o, M), dtype=np.int64)
        return schedule_ordered_burst(x, M, order)
    return _online(x, M, peaks, o)
