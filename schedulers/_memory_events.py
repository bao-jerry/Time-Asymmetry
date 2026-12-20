"""Exact Time-Asymmetry memory checks on integer intervals, without expanding tokens.

With n requests, each profile has at most 2n changes. Each interval between
changes forbids at most one interval of starts per candidate. Step 6 takes
the first start outside their union. During admission, between successive
eligibility or start events, the queue and profiles stay fixed. There are
O(n**2) candidate interval boundaries in such a period. Skipping to one of
them bounds the number of scans independently of the lengths of the gaps.
"""

from math import isqrt


class Memory:
    """A sum of request profiles, stored as changes in slope and intercept."""

    def __init__(self):
        self.events = {}

    def add(self, start, s, o, sign=1):
        # A request occupies u + s + 1 - start for start <= u < start + o.
        for u, delta in ((start, sign), (start + o, -sign)):
            a, c = self.events.get(u, (0, 0))
            a += delta
            c += delta * (s + 1 - start)
            if a or c:
                self.events[u] = a, c
            else:
                self.events.pop(u, None)

    def pieces(self):
        """Yield inclusive intervals [l,r] with occupancy a*u + c."""
        left = a = c = 0
        for u in sorted(self.events):
            if (a or c) and left < u:
                yield left, u - 1, a, c
            da, dc = self.events[u]
            a += da
            c += dc
            left = u

    def blocked(self, s, o, limit):
        """Intervals of starts b violating the limit. The request fits alone.

        On the overlap of [b,b+o-1] and [l,r], the combined slope is a+1.
        Test the endpoint with maximum occupancy. A strict violation means
        (a+1)*u + c + s - b >= limit, since all values are integers.
        """
        for l, r, a, c in self.pieces():
            if a >= 0:
                # Last overlapping step is b+o-1 or r.
                if a * r + c + s + o <= limit:
                    continue
                first = l if not a else max(l, (limit - c - s - o) // a + 1)
                yield first - o + 1, min(r, a * r + c + s + r - limit)
            else:
                # For actual minus planned memory the slope can be negative.
                # First overlapping step is l or b.
                hi = min(l, a * l + c + s + l - limit)
                if hi == l:
                    hi = min(r, (c + s - limit) // (-a))
                if hi >= l - o + 1:
                    yield l - o + 1, hi

    def earliest(self, s, o, limit):
        start = 0
        for lo, hi in sorted(self.blocked(s, o, limit)):
            if lo > start:
                break
            start = max(start, hi + 1)
        return start

    def test(self, t, s, o, limit, next_check):
        """Return whether t fits and the next time the answer could change."""
        for lo, hi in self.blocked(s, o, limit):
            if lo <= t <= hi:
                return False, min(next_check, hi + 1)
            if t < lo:
                next_check = min(next_check, lo)
        return True, next_check


def fits(starts, rows, M):
    memory = Memory()
    for b, (_, s, o) in zip(starts, rows):
        memory.add(b, s, o)
    return all(a * r + c <= M for _, r, a, c in memory.pieces())


def advance(jobs, order, starts, M):
    """Step 6. Each request's original start remains a feasible upper bound."""
    memory = Memory()
    for b, (s, o) in zip(starts, jobs):
        memory.add(b, s, o)
    for i in order:
        old = starts[i]
        if old:
            s, o = jobs[i]
            memory.add(old, s, o, -1)
            starts[i] = memory.earliest(s, o, M)
            assert starts[i] <= old
            memory.add(starts[i], s, o)


def admit(x, dates, order, M):
    """Steps 7-8. Jump over retries only while every tested outcome is unchanged."""
    used, excess = Memory(), Memory()
    n = len(x)
    starts = dates.copy()
    volume = [s * o + o * (o + 1) // 2 for _, s, o in x]
    queue = []
    cursor = peak = t = 0
    while cursor < n or queue:
        if not queue:
            t = dates[order[cursor]]
        changed = False
        while cursor < n and dates[order[cursor]] == t:
            i = order[cursor]
            queue.append(i)
            peak = max(peak, x[i, 1] + x[i, 2])
            cursor += 1
            changed = True
        if changed:
            queue.sort(key=lambda i: (volume[i], i))
        guard = isqrt(M * peak)
        next_check = dates[order[cursor]] if cursor < n else float("inf")
        stopped = False
        waiting = []
        for i in queue:
            _, s, o = x[i]
            first = dates[i] == t
            if not stopped and not first:
                ok, next_check = excess.test(t, s, o, guard, next_check)
                if not ok:
                    waiting.append(i)
                    continue
            if not stopped:
                ok, next_check = used.test(t, s, o, M, next_check)
                stopped = not ok
            if stopped:
                waiting.append(i)
                if first:  # Include unexamined first attempts in planned usage.
                    excess.add(t, s, o, -1)
            else:
                starts[i] = t
                used.add(t, s, o)
                if not first:
                    excess.add(t, s, o)
                changed = True
        queue = waiting
        # With no new candidates or admissions, the profiles and guard are
        # fixed. Each jump crosses an interval boundary or reaches a new date.
        t = t + 1 if changed else next_check
    return starts
