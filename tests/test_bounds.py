"""Reference checks for the preemptive OPT lower bounds in Appendix D."""

import math
import unittest
from fractions import Fraction
from functools import cache
from itertools import combinations, combinations_with_replacement
from random import Random

import numpy as np

from bounds import percentile, SCALE, Prices, burst_total, continuous_total


def optimum(rows, M, *, preempt=True):
    """Brute-force total latency by enumerating feasible subsets of next tokens.

    One timestep contributes one unit for every arrived, unfinished request.
    Paused requests use no memory. Once all requests have arrived, only the
    token counts matter and an idle timestep can never help.
    """
    arrivals, prompts, outputs = zip(*rows)
    last = max(arrivals)

    @cache
    def solve(t, done):
        if done == outputs:
            return 0
        ready = [i for i in range(len(rows)) if arrivals[i] <= t and done[i] < outputs[i]]
        if not ready:
            return solve(min(a for a in arrivals if a > t), done)
        forced = set() if preempt else {i for i in ready if done[i]}
        best = math.inf
        for size in range(len(ready) + 1):
            for group in combinations(ready, size):
                if not forced.issubset(group) or (not size and t == last):
                    continue
                if sum(prompts[i] + done[i] + 1 for i in group) > M:
                    continue
                updated = list(done)
                for i in group:
                    updated[i] += 1
                cost = len(ready) + solve(min(t + 1, last), tuple(updated))
                best = min(best, cost)
        return best

    total = solve(0, (0,) * len(rows))
    solve.cache_clear()
    return total


def literal_minimum(s, o, prices):
    """Enumerate every relevant b in D.1 and sum charges token by token."""
    return min(
        b + o + sum((s + k) * price for k, price in enumerate(prices[b : b + o], 1))
        for b in range(len(prices) + 1)
    )


def literal_burst(rows, M):
    """Evaluate all three shifts independently with fractions and dense arrays."""
    volumes = sorted(sum(s + k for k in range(1, o + 1)) for _, s, o in rows)
    total = sum(o for _, _, o in rows)
    best = (total, None)
    mean = total // len(rows)
    for shift in sorted({0, mean // 2, mean}):
        drops = []
        occupied = 0
        for v in sorted(set(volumes)):
            occupied += v * volumes.count(v)
            end = math.floor(Fraction(occupied, M) + Fraction(1, 2)) - shift
            drops.extend([Fraction(SCALE // v, SCALE)] * (end - len(drops)))
        prices = [sum(drops[t:]) for t in range(len(drops))]
        objective = sum(literal_minimum(s, o, prices) for _, s, o in rows)
        bound = math.ceil(objective - M * sum(prices))
        if bound > best[0]:
            best = bound, shift
    return best


class TestBounds(unittest.TestCase):
    def test_prefix_and_minimum_at_breakpoints_and_beyond(self):
        rng = Random(854)
        for _ in range(80):
            rates = sorted(
                rng.choices(
                    [1, SCALE // 11, SCALE // 5, SCALE // 2, SCALE, 3 * SCALE], k=rng.randrange(8)
                ),
                reverse=True,
            )
            ends, flat = [], []
            for rate in rates:
                flat.extend([rate] * rng.randint(1, 4))
                ends.append((len(flat), rate))
            p = Prices(ends)
            values = [sum(flat[t:]) for t in range(len(flat))]
            self.assertEqual(p.total, sum(values))
            for t in range(len(flat) + 4):
                expected = (
                    values[t] if t < len(flat) else 0,
                    sum(values[:t]),
                    sum(u * value for u, value in enumerate(values[:t])),
                )
                self.assertEqual(p.prefix(t), expected)
            prices = [Fraction(v, SCALE) for v in values]
            for s, o in [(1, 1), (4, 1), (1, 4), (5, 11), (17, 31)]:
                self.assertEqual(p.minimum(s, o), SCALE * literal_minimum(s, o, prices))

    def test_integer_arithmetic_on_large_horizon(self):
        # One unit of cost saved by each one-step delay, so all starts
        # from 0 through the horizon have the same cost.
        h = 10**12 + 1
        p = Prices([(h, SCALE // 2)])
        self.assertEqual(p.minimum(1, 1), SCALE * (h + 1))
        self.assertEqual(p.total, (SCALE // 2) * h * (h + 1) // 2)

    def test_preemption_strictly_improves_optimum(self):
        rows = [(0, 1, 2)] * 3
        self.assertEqual(optimum(rows, 4), 10)
        self.assertEqual(optimum(rows, 4, preempt=False), 12)
        self.assertEqual(burst_total(np.array(rows), 4)[0], 9)

    def test_every_three_request_burst_through_capacity_five(self):
        for M in range(2, 6):
            types = [(0, s, o) for s in range(1, M) for o in range(1, M - s + 1)]
            for rows in combinations_with_replacement(types, 3):
                actual = burst_total(np.array(rows, dtype=np.int64), np.int64(M))
                self.assertEqual(actual, literal_burst(rows, M), (rows, M))
                self.assertLessEqual(actual[0], optimum(rows, M), (rows, M))

    def test_integer_ceiling_duplicates_and_shift_selection(self):
        rng = Random(813)
        for _ in range(100):
            M = rng.randint(4, 16)
            rows = []
            for _ in range(rng.randint(1, 12)):
                s = rng.randint(1, M - 1)
                rows.append((0, s, rng.randint(1, M - s)))
            self.assertEqual(burst_total(np.array(rows), M), literal_burst(rows, M))

    def test_percentile_bounds_against_all_subsets(self):
        rng = Random(418)
        for n in range(1, 13):
            s = np.array([rng.randint(1, 16) for _ in range(n)])
            o = np.array([rng.randint(1, 13) for _ in range(n)])
            M = int(max(s + o))
            v = np.array([sum(a + j for j in range(1, b + 1)) for a, b in zip(s, o)])
            for q in (50, 95, 99, 100):
                k = math.ceil(Fraction(n * q, 100))
                candidates = combinations(range(n), k)
                lower = min(max(max(o[i] for i in subset),
                                math.ceil(sum(v[i] for i in subset) / M))
                            for subset in candidates)
                self.assertEqual(percentile(o, v, M, q), lower)
                self.assertEqual(percentile(o, v, None, q), sorted(o)[k - 1])

    def test_finite_continuous_bound(self):
        for times in [(0, 1, 1), (0, 2, 8), (5, 5, 6)]:
            rows = list(zip(times, (1, 1, 2), (3, 2, 1)))
            lower = continuous_total(np.array(rows))
            self.assertEqual(lower, 6)
            self.assertLessEqual(lower, optimum(rows, 4))
            self.assertEqual(lower, optimum(rows, 10))
            with self.assertRaises(ValueError):
                burst_total(np.array(rows), 4)


if __name__ == "__main__":
    unittest.main()
