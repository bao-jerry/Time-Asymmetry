"""Compare optimized Time-Asymmetry with a literal implementation of the scheduling algorithm."""

import unittest
from math import isqrt

import numpy as np

from schedulers._memory_events import Memory
from schedulers.time_asymmetry import planned_starts, schedule
from validation import peak_memory, validate


def reference_plan(x, M):
    """Construct forward and reverse occupancy explicitly, one token at a time."""
    dates = x[:, 0].copy()
    profiles = [s + np.arange(1, o + 1) for _, s, o in x]
    for t in np.unique(dates.copy()):
        indices = np.flatnonzero(x[:, 0] == t)
        used = np.zeros(int(x[indices, 2].sum()), np.int64)
        for i in indices:
            used[: len(profiles[i])] += profiles[i]
        if used.max() <= M:
            continue
        indices = sorted(indices, key=lambda i: (profiles[i].sum(), len(profiles[i]), i))
        pending = indices.copy()
        clock = 0
        used.fill(0)
        while pending:
            q = 1
            while q < len(profiles[pending[0]]):
                q *= 2
            group = []
            while pending and len(profiles[pending[0]]) <= q:
                group.append(pending.pop(0))
            backward = np.zeros_like(used)
            finish = {}
            r = 0
            for i in reversed(group):
                need = profiles[i][::-1]
                while backward[r] + need[0] > M:
                    r += 1
                finish[i] = r + len(need)
                backward[r : finish[i]] += need
            h = max(finish.values())
            used[clock : clock + h] = backward[:h][::-1]
            clock += h
            for i in group:
                dates[i] = t + clock - finish[i]
        for i in indices:
            before = dates[i] - t
            need = profiles[i]
            used[before : before + len(need)] -= need
            for b in range(before + 1):
                window = slice(b, b + len(need))
                if np.all(used[window] + need <= M):
                    used[window] += need
                    dates[i] = t + b
                    break
    return dates


def reference(x, m, dates):
    """Use separate planned and actual occupancy arrays exactly as in Steps 7-8."""
    actual = np.zeros(int(dates.max() + x[:, 2].sum()), np.int64)
    planned = np.zeros_like(actual)
    profiles = [s + np.arange(1, o + 1) for _, s, o in x]
    order = sorted(range(len(x)), key=lambda i: (profiles[i].sum(), x[i, 0], i))
    starts = np.full(len(x), -1, np.int64)
    remaining = len(x)
    for t in range(len(actual)):
        peak = max((int(x[i, 1] + x[i, 2]) for i in order if dates[i] <= t), default=0)
        stopped = False
        for i in order:
            if dates[i] > t or starts[i] >= 0:
                continue
            need = profiles[i]
            window = slice(t, t + len(need))
            if dates[i] == t:
                planned[window] += need
            if stopped:
                continue
            proposal = actual[window] + need
            if dates[i] < t and np.any(proposal - planned[window] > isqrt(m * peak)):
                continue
            if np.any(proposal > m):
                stopped = True
                continue
            starts[i] = t
            actual[window] = proposal
            remaining -= 1
        if not remaining:
            return starts
    raise AssertionError("Admission stalled")


class TimeAsymmetry(unittest.TestCase):
    def test_capacity_replay(self):
        rng = np.random.default_rng(729)
        for _ in range(300):
            x = rng.integers(1, 50, (40, 3))
            starts = x[:, 0] + rng.integers(0, 20, size=len(x))
            used = np.zeros(140, np.int64)
            for t, (_, s, o) in zip(starts, x):
                used[t : t + o] += s + np.arange(1, o + 1)
            self.assertEqual(peak_memory(starts, x), used.max())
            with self.assertRaises(ValueError):
                validate(x, int(used.max()) - 1, starts)

    def test_time_asymmetry(self):
        rng = np.random.default_rng(128)
        for _ in range(450):
            x = rng.integers(1, 13, (rng.integers(2, 26), 3))
            x[:, 0] = np.sort(rng.integers(0, rng.choice([1, 4, 25]), len(x)))
            m = int((x[:, 1] + x[:, 2]).max() + rng.integers(0, 35))

            dates = reference_plan(x, m)
            np.testing.assert_array_equal(planned_starts(x, m), dates)
            starts = schedule(x, m)
            expected = reference(x, m, dates)
            np.testing.assert_array_equal(starts, expected)
            # Force the interval implementation on the same small workloads.
            big = x.astype(object)
            np.testing.assert_array_equal(planned_starts(big, m), dates)
            np.testing.assert_array_equal(schedule(big, m), expected)
            validate(x, m, starts)

    def test_conflict_intervals(self):
        # Actual minus planned usage can decrease and can be negative.
        rng = np.random.default_rng(350)
        for _ in range(500):
            memory = Memory()
            occupied = np.zeros(64, dtype=np.int64)
            for _ in range(12):
                b, s, o = map(int, rng.integers([0, 1, 1], [20, 16, 16]))
                sign = int(rng.choice([-1, 1]))
                memory.add(b, s, o, sign)
                occupied[b:b + o] += sign * (s + np.arange(1, o + 1))
            s, o = map(int, rng.integers(1, 16, 2))
            limit = s + o + int(rng.integers(0, 20))
            blocked = {b for lo, hi in memory.blocked(s, o, limit)
                       for b in range(max(0, lo), hi + 1)}
            need = s + np.arange(1, o + 1)
            self.assertEqual(blocked, {b for b in range(40)
                                       if (occupied[b:b + o] + need).max() > limit})

    def test_long_wait_and_idle_gap(self):
        for length in (2**40, 2**100):
            x = np.array([[0, 1, length], [0, 1, length], [1, 1, length],
                          [10 * length, 2, 1]])
            np.testing.assert_array_equal(planned_starts(x, length + 1),
                                          [0, length, 1, 10 * length])
            np.testing.assert_array_equal(schedule(x, length + 1),
                                          [0, length, 2 * length, 10 * length])

    def test_paper_example(self):
        x = np.array(
            [[0, 7, 2], [0, 2, 3], [0, 7, 1], [0, 8, 2], [1, 3, 2], [1, 4, 2]], dtype=np.int64
        )
        np.testing.assert_array_equal(planned_starts(x, 15), [1, 0, 0, 3, 1, 1])
        np.testing.assert_array_equal(schedule(x, 15), [5, 0, 0, 3, 1, 2])

    def test_long_outputs(self):
        x = np.array([[0, 700 - i, 510 + i * 6] for i in range(21)], dtype=np.int64)
        dates = reference_plan(x, 2000)
        np.testing.assert_array_equal(planned_starts(x, 2000), dates)
        np.testing.assert_array_equal(schedule(x, 2000), reference(x, 2000, dates))

    def test_earlier_start_cache(self):
        # Compare with the independent interval search near power-of-two
        # boundaries, with many requests sharing the same rounded lengths.
        rng = np.random.default_rng(613)
        lengths = [1, 2, 3, 7, 8, 9, 31, 32, 33, 63, 64, 65, 127, 128, 129]
        for _ in range(80):
            x = np.zeros((48, 3), dtype=np.int64)
            x[:, 1:] = rng.choice(lengths, (48, 2))
            x[::4, 1:] = [65, 127]
            M = int(x[:, 1:].sum(axis=1).max() + rng.integers(0, 300))
            np.testing.assert_array_equal(planned_starts(x, M), planned_starts(x.astype(object), M))

    def test_dense_capacity_limit(self):
        # Compare the 32-bit free-space array and the large-integer fallback
        # with a literal check of each possible start.
        for M in (2**26, 2**26 + 1):
            x = np.array([[0, M - 64, 64], [0, 1, 1], [0, M - 63, 63]])
            np.testing.assert_array_equal(planned_starts(x, M), reference_plan(x, M))
