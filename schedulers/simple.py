"""FCFS, shortest output first (SJF/MC-SF), and smallest volume first (SVF).

All three use the same nonpreemptive admission rule. At each logical step,
admit the longest feasible prefix of the sorted waiting queue, checking
memory at every future token. Lengths are known at arrival.

Jaillet et al., Algorithm 1: https://arxiv.org/pdf/2502.07115v5
Wang et al., Eq. (1): https://arxiv.org/pdf/2508.06133v5#page=8
Kong et al., theoretical SVF: https://arxiv.org/pdf/2606.22327v3#page=18
"""

from bisect import bisect_left
from heapq import heappop, heappush
from operator import index

import numpy as np


class _Running:
    """Future memory of admitted requests, grouped by completion timestep.

    A request starting at b uses x + (s + 1 - b) slots at timestep x until
    it completes at b + o. While the active set is unchanged, its combined
    usage is count * x + offset. Python integer arithmetic keeps this exact.
    """

    def __init__(self, capacity):
        self.capacity = capacity
        self.ends = []  # sorted (completion, request count, sum of peaks)
        self.count = self.offset = self.peaks = 0

    def release(self, now):
        while self.ends and self.ends[0][0] <= now:
            end, count, peaks = self.ends.pop(0)
            self.count -= count
            self.offset -= peaks - count * (end - 1)
            self.peaks -= peaks

    def add(self, t, s, o):
        self.count += 1
        self.offset += s + 1 - t
        self.peaks += s + o
        end = t + o
        i = bisect_left(self.ends, (end,))
        if i < len(self.ends) and self.ends[i][0] == end:
            _, count, peaks = self.ends[i]
            self.ends[i] = (end, count + 1, peaks + s + o)
        else:
            self.ends.insert(i, (end, 1, s + o))

    def earliest(self, t, s, o):
        """First feasible start >= t if no other requests are admitted."""
        M = self.capacity
        if self.peaks + s + o <= M:
            return t
        count, offset = self.count, self.offset
        for end, leaving, peaks in self.ends:
            # Memory grows until the candidate or an active request finishes.
            # Check the last step of their overlap, where it is greatest.
            x = min(end, t + o) - 1
            used = count * x + offset
            if used + s + x - t + 1 > M:
                # Finishing earlier than 'end' still fails for any later start
                # in this interval. At end-1 the candidate uses s + end - b
                # slots if started at b < end. Solve for the smallest b that
                # fits there, or wait until end to avoid the interval entirely.
                # A later start only reduces usage in intervals already checked.
                last = count * (end - 1) + offset
                t = min(end, last + s + end - M)
            elif t + o <= end:
                return t
            count -= leaving
            offset -= peaks - leaving * (end - 1)
        return t


def _validate(requests, M):
    M = index(M)
    rows = np.asarray(requests)
    if M <= 0 or rows.ndim != 2 or rows.shape[1] != 3 or rows.dtype.kind not in "iu":
        raise ValueError("expected positive M and an integer array of shape (n, 3)")
    a, s, o = rows.T
    if len(a) and (a[0] < 0 or np.any(a[1:] < a[:-1])):
        raise ValueError("arrivals must be nonnegative and nondecreasing")
    if np.any(s < 1) or np.any(o < 1):
        raise ValueError("prompt and output lengths must be positive")
    if M > np.iinfo(rows.dtype).max:
        # A compact integer trace may store all lengths but be too narrow for M.
        oversized = any(int(si) + int(oi) > M for si, oi in zip(s, o))
    else:
        oversized = np.any(o > M) or np.any(s > M - o)
    if oversized:
        raise ValueError("each request must fit individually")
    return rows, M


def _fixed_order(rows, M, order):
    starts = np.empty(len(rows), dtype=np.int64)
    running = _Running(M)
    t = 0
    for i in order:
        a, s, o = map(int, rows[i])
        t = max(a, t)
        running.release(t)
        b = running.earliest(t, s, o)
        if b > t:
            running.release(b)
        running.add(b, s, o)
        starts[i] = t = b
    return starts


def schedule_ordered_burst(requests, M, order):
    """Schedule one simultaneous burst in the given permutation of row indices."""
    rows, M = _validate(requests, M)
    if len(rows) and rows[0, 0] != rows[-1, 0]:
        raise ValueError("an ordered burst must have one arrival time")
    order = list(map(index, order))
    if len(order) != len(rows) or set(order) != set(range(len(rows))):
        raise ValueError("order must be a permutation of request indices")
    return _fixed_order(rows, M, order)


def schedule(requests, M, method):
    """Return int64 start times for (arrival, prompt, output) rows in input order.

    Rows must have nondecreasing arrivals. Equal scores use earliest arrival,
    then row index. Valid methods are 'fcfs', 'sjf', and 'svf'.
    """
    rows, M = _validate(requests, M)
    n = len(rows)
    if method == "fcfs":
        return _fixed_order(rows, M, range(n))
    if method not in ("sjf", "svf"):
        raise ValueError("method must be fcfs, sjf, or svf")

    def priority(i):
        o = int(rows[i, 2])
        return o if method == "sjf" else int(rows[i, 1]) * o + o * (o + 1) // 2

    if n == 0 or rows[0, 0] == rows[-1, 0]:
        return _fixed_order(rows, M, sorted(range(n), key=priority))

    starts = np.empty(n, dtype=np.int64)
    running = _Running(M)
    waiting = []
    i = t = 0
    while i < n or waiting:
        if not waiting:
            t = int(rows[i, 0])
        running.release(t)
        while i < n and rows[i, 0] == t:
            heappush(waiting, (priority(i), i))
            i += 1
        _, j = waiting[0]
        s, o = int(rows[j, 1]), int(rows[j, 2])
        b = running.earliest(t, s, o)
        if i < n and rows[i, 0] <= b:
            # New arrivals can change the queue head before (or at) b.
            # No lower-priority request may bypass the blocked head.
            t = int(rows[i, 0])
            continue
        heappop(waiting)
        if b > t:
            running.release(b)
        running.add(b, s, o)
        starts[j] = t = b
    return starts
