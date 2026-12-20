"""Time-Asymmetry, Section 6 and Appendix A. All times are logical timesteps."""

from heapq import heappop, heappush
from math import frexp
from operator import index

import numpy as np
from numba import njit

from validation import peak_memory

from . import _memory_events as events
from .simple import _validate


# Keep compiled arrays for short timelines. Their work and allocation must
# never scale without bound with a binary-encoded length or arrival time.
_MAX_SLOTS = 1 << 24
_MAX_CAPACITY = 1 << 26
_LENGTH_BITS = _MAX_CAPACITY.bit_length()
_BLOCK = 64


def _prepare(x, M):
    M = index(M)
    rows = np.asarray(x)
    if rows.dtype == object:
        # Python integers also support lengths outside the int64 trace format.
        if M <= 0 or rows.ndim != 2 or rows.shape[1] != 3:
            raise ValueError("expected positive M and an integer array of shape (n, 3)")
        previous = 0
        rows = rows.copy()
        for i, row in enumerate(rows):
            a, s, o = map(index, row)
            if a < previous or min(s, o) < 1 or s + o > M:
                raise ValueError("invalid arrival order, length or capacity")
            rows[i] = a, s, o
            previous = a
    else:
        rows, M = _validate(rows, M)
        if len(rows):
            n = len(rows)
            longest = int(rows[:, 2].max())
            last = int(rows[-1, 0])
            # Bound both token loops and arithmetic (including M * peak).
            if (longest > min(1 << 17, 128 * n)
                    or last >= min(_MAX_SLOTS, 128 * n + n * longest)
                    or M > _MAX_CAPACITY
                    or (last + n * longest + 2 * M + 1) * n >= 1 << 62):
                return rows.astype(object), M
        rows = rows.astype(np.int64, copy=False)
    return rows, M


def _result(starts):
    if starts.dtype == object and max(starts, default=0) <= np.iinfo(np.int64).max:
        return starts.astype(np.int64)
    return starts


def _plan_sublist(pairs, indices, M, clock, offsets):
    """Steps 3-5. Run one sublist backwards, then append its forward schedule."""
    # Empty heap of (first inactive timestep, prompt length) pairs. The empty
    # comprehension gives Numba the tuple type before the first heappush.
    active = [(0, 0) for _ in range(0)]
    t = used = horizon = 0
    for i in indices[::-1]:
        s, o = pairs[i]
        p = s + o
        while used + p > M:
            count = len(active)
            # The load falls by count per slot until the next release.
            step = min(active[0][0] - t, (used + p - M + count - 1) // count)
            used -= step * count
            t += step
            while active and active[0][0] == t:
                used -= heappop(active)[1]
        used += p
        end = t + o
        heappush(active, (end, s))
        horizon = max(horizon, end)
        offsets[i] = -end
    clock += horizon
    offsets[indices] += clock
    return clock


_compiled_sublist = njit(cache=True)(_plan_sublist)


@njit(cache=True)
def _first_fit(free, high, start, stop, s, o):
    """Find the earliest feasible start in [start, stop), or return stop."""
    t = checked = start
    while t < stop:
        if high[t // _BLOCK] < s + 1:
            t = (t // _BLOCK + 1) * _BLOCK
            continue
        if free[t] < s + 1:
            t += 1
            continue
        # A deficit d at u rules out every shift smaller than d that
        # still covers u. Test the last token first to allow long jumps.
        deficit = s + o - free[t + o - 1]
        if deficit > 0:
            t += min(o, deficit)
            continue

        # At a later start the request uses less memory at each overlapping
        # timestep. Previously checked slots stay feasible, so resume the
        # scan after the last conflict instead of rechecking the prefix.
        for u in range(max(t + 1, checked), t + o - 1):
            deficit = s + 1 + u - t - free[u]
            if deficit > 0:
                checked = u + 1
                t += min(u + 1 - t, deficit)
                break
        else:
            return t
    return stop


@njit(cache=True)
def _advance(jobs, order, starts, M):
    """One exact pass, reusing failed checks across requests."""
    H = (starts + jobs[:, 1]).max()
    # _prepare bounds M by 2**26. All free-space values are in [0, M].
    free = np.full(H, M, np.int32)
    for i in range(len(starts)):
        s, o = jobs[i]
        for k in range(o):
            free[starts[i] + k] -= s + k + 1
    high = np.empty((H + _BLOCK - 1) // _BLOCK, np.int32)
    for j in range(len(high)):
        high[j] = free[j * _BLOCK : (j + 1) * _BLOCK].max()

    # Before the earliest original start among unprocessed requests,
    # moving any of them earlier can only decrease available memory.
    boundary = np.empty_like(starts)
    first = H
    for z in range(len(order) - 1, -1, -1):
        i = order[z]
        first = min(first, starts[i])
        boundary[i] = first

    excluded = np.zeros((_LENGTH_BITS, _LENGTH_BITS), np.int64)
    for i in order:
        old = starts[i]
        if old == 0:
            continue
        s, o = jobs[i]
        # Round both lengths down to powers of two. Wherever this smaller
        # request fails, the real one fails too. Only cache failures for
        # windows ending strictly before the boundary, so they stay valid.
        a, b = frexp(s)[1] - 1, frexp(o)[1] - 1
        q = 1 << b
        stop = max(0, boundary[i] - q + 1)
        lower = _first_fit(free, high, excluded[a, b], stop, 1 << a, q)
        excluded[a, b] = lower

        for k in range(o):
            free[old + k] += s + k + 1
        # The previous block maxima still bound free space at every start
        # before old, since removal only frees slots at or after old.
        t = _first_fit(free, high, lower, old, s, o)
        starts[i] = t
        for k in range(o):
            free[t + k] -= s + k + 1
        if t < old:
            for z in (old, t):
                for j in range(z // _BLOCK, (z + o - 1) // _BLOCK + 1):
                    high[j] = free[j * _BLOCK : (j + 1) * _BLOCK].max()
    assert free.min() >= 0


def _plan(x, M):
    """Steps 1-6. Plan each simultaneous arrival group once on an empty GPU."""
    dates = x[:, 0].copy()
    if not len(x):
        return dates
    boundaries = np.r_[0, np.flatnonzero(np.diff(dates)) + 1, len(x)]
    # Sum of peaks is a cheap sufficient check. Exact occupancy decides otherwise.
    peaks = np.add.reduceat(x[:, 1] + x[:, 2], boundaries[:-1])
    for g in np.flatnonzero(peaks > M):
        a, b = boundaries[g : g + 2]
        group = x[a:b]
        zero = np.zeros(len(group), dtype=x.dtype)
        if _fits(zero, group, M):
            continue
        jobs = np.ascontiguousarray(group[:, 1:])
        sublist = _plan_sublist if x.dtype == object else _compiled_sublist
        s, o = jobs.T
        volumes = s * o + o * (o + 1) // 2
        order = np.lexsort((np.arange(len(group)), o, volumes))
        offsets = np.empty(len(group), dtype=x.dtype)
        first = clock = 0
        while first < len(order):
            q = 1 << (int(o[order[first]]) - 1).bit_length()
            end = first + 1
            while end < len(order) and o[order[end]] <= q:
                end += 1
            clock = sublist(jobs, order[first:end], M, clock, offsets)
            first = end
        if x.dtype == object or clock > _MAX_SLOTS:
            events.advance(jobs.tolist(), order, offsets, M)
        else:
            _advance(jobs, order, offsets, M)
        dates[a:b] += offsets
    return dates


def _fits(dates, x, M):
    if x.dtype == object:
        return events.fits(dates, x, M)
    return peak_memory(dates, x) <= M


def planned_starts(x, M):
    """Return the planned start of each request, before admission checks."""
    return _result(_plan(*_prepare(x, M)))


@njit(cache=True)
def _conflict(calendar, t, s, o, limit, previous):
    """Find any step where the proposal would exceed limit, or -1 if all fit."""
    # Recheck the last conflict and the peak first. A retry starts later,
    # so a previous conflict never lies beyond its current final token.
    if previous >= t and calendar[previous] + s + 1 + previous - t > limit:
        return previous
    if calendar[t + o - 1] + s + o > limit:
        return t + o - 1
    for k in range(o - 1):
        if calendar[t + k] + s + k + 1 > limit:
            return t + k
    return -1


@njit(cache=True)
def _admit(x, dates, order, M):
    """Scan by volume, breaking ties by row index (the rows are in arrival order)."""
    n = len(x)
    longest = x[:, 2].max()
    used = np.zeros(dates.max() + longest + 1, np.int64)
    excess = np.zeros_like(used)  # Actual minus planned memory, A - F.
    starts = np.full(n, -1, np.int64)
    retry_conflict = starts.copy()
    capacity_conflict = starts.copy()
    queue = np.empty(n, np.int64)
    volume = x[:, 1] * x[:, 2] + x[:, 2] * (x[:, 2] + 1) // 2
    peak = cursor = t = size = 0
    while cursor < n or size:
        if not size:
            t = dates[order[cursor]]
        if t + longest > len(used):
            if t + longest > _MAX_SLOTS:
                return None  # Recompute from the original dates using events.
            pad = np.zeros(min(_MAX_SLOTS - len(used), max(65536, longest, len(used) // 4)), np.int64)
            used = np.concatenate((used, pad))
            excess = np.concatenate((excess, pad))
        while cursor < n and dates[order[cursor]] == t:
            i = order[cursor]
            peak = max(peak, x[i, 1] + x[i, 2])
            j = size
            while j and (volume[queue[j - 1]], queue[j - 1]) > (volume[i], i):
                queue[j] = queue[j - 1]
                j -= 1
            queue[j] = i
            size += 1
            cursor += 1

        g = int(np.sqrt(M * peak))
        assert g * g <= M * peak < (g + 1) * (g + 1)
        stopped = False
        waiting = 0
        for j in range(size):
            i = queue[j]
            s, o = x[i, 1], x[i, 2]
            first = dates[i] == t
            # A failed retry limit skips this request even if it also cannot fit.
            if not stopped and not first:
                retry_conflict[i] = _conflict(excess, t, s, o, g, retry_conflict[i])
                if retry_conflict[i] >= 0:
                    queue[waiting] = i
                    waiting += 1
                    continue
            if not stopped:
                capacity_conflict[i] = _conflict(used, t, s, o, M, capacity_conflict[i])
                stopped = capacity_conflict[i] >= 0
            if stopped:
                queue[waiting] = i
                waiting += 1
                # Count even the unexamined first attempts in F exactly once.
                if first:
                    for k in range(o):
                        excess[t + k] -= s + k + 1
            else:
                starts[i] = t
                for k in range(o):
                    used[t + k] += s + k + 1
                    # First attempts add equal amounts to A and F.
                    if not first:
                        excess[t + k] += s + k + 1
        size = waiting
        t += 1
    return starts


def schedule(x, M):
    """Steps 7-8. When the complete plan fits, every request starts on time."""
    x, M = _prepare(x, M)
    dates = _plan(x, M)
    if _fits(dates, x, M):
        return _result(dates)
    order = np.argsort(dates, kind="stable")
    if x.dtype != object and dates.max() + x[:, 2].max() < _MAX_SLOTS:
        starts = _admit(x, dates, order, M)
        if starts is not None:
            return starts
    return _result(events.admit(x.astype(object, copy=False), dates.astype(object), order, M))
