"""Exact evaluation of the preemptive OPT bounds in Theorems C.1 and C.2."""

from bisect import bisect_right
from collections import Counter

# Every price has this denominator. All arithmetic below uses Python integers.
SCALE = 1 << 50


class Prices:
    """Nonnegative, decreasing, convex prices, zero from horizon onward.

    drops lists (exclusive end, scaled price decrease per timestep).
    prefix(t) gives the price at t and sums of price and time*price before t.
    Only the breakpoints are stored, even for very long bursts.
    """

    def __init__(self, drops):
        drops = [(int(end), int(rate)) for end, rate in drops]
        level = 0
        prev = 0
        last = None
        for end, rate in drops:
            if end <= prev or rate <= 0 or (last is not None and rate > last):
                raise ValueError("Price decreases must be positive and nonincreasing")
            level += (end - prev) * rate
            prev, last = end, rate
        self.ends = []
        self.segments = []
        t = total = moment = 0
        for end, rate in drops:
            self.ends.append(end)
            self.segments.append((t, level, rate, total, moment))
            level, total, moment = self._at(self.segments[-1], end)
            t = end
        self.horizon = t
        self.total = total
        self.segments.append((t, 0, 0, total, moment))

    @staticmethod
    def _at(segment, t):
        first, level, rate, total, moment = segment
        n = t - first
        triangle = n * (n - 1) // 2
        area = level * n - rate * triangle
        moment += first * area + level * triangle - rate * (n - 1) * n * (2 * n - 1) // 6
        return level - rate * n, total + area, moment

    def prefix(self, t):
        t = int(t)
        return self._at(self.segments[bisect_right(self.ends, t)], t)

    def minimum(self, s, o):
        """Minimize the scaled C.1 inner cost over every integer start.

        If W(b) is the weighted token charge, telescoping gives
        W(b)-W(b+1) = s*price[b] + sum(price[b:b+o]) - (s+o)*price[b+o].
        Each price decrease is nonincreasing, so this saving is nonincreasing.
        Find the first b where delaying one step saves at most SCALE.
        """
        s, o = int(s), int(o)
        lo, hi = 0, self.horizon
        while lo < hi:
            b = (lo + hi) // 2
            p, u, _ = self.prefix(b)
            q, v, _ = self.prefix(b + o)
            if s * p + v - u - (s + o) * q > SCALE:
                lo = b + 1
            else:
                hi = b
        _, u, a = self.prefix(lo)
        _, v, b = self.prefix(lo + o)
        return (lo + o) * SCALE + (s + 1 - lo) * (v - u) + b - a


def burst_total(requests, M):
    """Return a lower bound on total latency and the chosen price horizon shift.

    Use inverse volumes as price decreases, in ascending volume order.
    Allocate each volume its share of the cumulative processing time at full
    capacity. Test three horizontal shifts and the all-zero price vector.
    The weights need not be optimal to certify the bound.
    """
    if len(requests) == 0 or any(int(a) != 0 for a in requests[:, 0]):
        raise ValueError("C.1 requires a nonempty burst at time zero")
    M = int(M)
    pairs = Counter((int(s), int(o)) for _, s, o in requests)
    return burst_counts(pairs, M)


def burst_counts(pairs, M):
    """Evaluate the burst bound from (prompt, output) multiplicities."""
    n = sum(pairs.values())
    volumes = Counter()
    trivial = 0
    for (s, o), count in pairs.items():
        volumes[s * o + o * (o + 1) // 2] += count
        trivial += count * o
    best = (trivial, None)
    mean = trivial // n
    ordered = sorted(volumes.items())
    for shift in sorted({0, mean // 2, mean}):
        drops = []
        cumulative = 0
        for volume, count in ordered:
            cumulative += volume * count
            end = (cumulative + M // 2) // M - shift
            rate = SCALE // volume
            if end > (drops[-1][0] if drops else 0) and rate:
                drops.append((end, rate))
        prices = Prices(drops)
        numerator = sum(count * prices.minimum(s, o) for (s, o), count in pairs.items())
        lower = -(-(numerator - M * prices.total) // SCALE)
        if lower > best[0]:
            best = (lower, shift)
    return best


def continuous_total(requests):
    """Finite-sample C.2. Each request must decode at least o timesteps."""
    return sum(map(int, requests[:, 2]))
