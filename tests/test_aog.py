"""Unit tests for Feng et al. Algorithm 5 and the continuous extension."""

import unittest

import numpy as np

from schedulers.aog import schedule


def by_timestep(rows, capacity):
    """Direct simulation. Recompute the sorted queue and reservations each step."""
    starts = [-1] * len(rows)
    for t in range(max(a for a, _, _ in rows) + sum(o for _, _, o in rows)):
        free = capacity - sum(s + o for b, (_, s, o) in zip(starts, rows) if b >= 0 and t < b + o)
        queue = sorted(
            (sum(s + k for k in range(1, o + 1)), a, i)
            for i, (a, s, o) in enumerate(rows)
            if a <= t and starts[i] < 0
        )
        for _, _, i in queue:
            _, s, o = rows[i]
            if s + o > free:
                break
            free -= s + o
            starts[i] = t
        if -1 not in starts:
            return starts
    raise AssertionError("reference schedule did not finish")


class TestAreaOrder(unittest.TestCase):
    def test_volume_priority_not_reserved_area(self):
        # The second row has volume 14 but reserves 20 slot-steps.
        self.assertEqual(schedule([(0, 14, 1), (0, 1, 4)], 15).tolist(), [4, 0])

    def test_peak_reservation(self):
        # Actual first-step load would be 9, but the peaks sum to 10.
        self.assertEqual(schedule([(0, 3, 1), (0, 4, 2)], 9).tolist(), [0, 1])

    def test_blocked_head_prevents_bypass(self):
        rows = [(0, 2, 2), (0, 7, 1), (0, 1, 3)]
        self.assertEqual(schedule(rows, 10).tolist(), [0, 2, 3])

    def test_new_arrival_precedes_waiting_job(self):
        rows = [(0, 2, 2), (0, 7, 1), (1, 1, 1)]
        self.assertEqual(schedule(rows, 10).tolist(), [0, 2, 1])

    def test_tie_breaks_and_simultaneous_release(self):
        rows = [(0, 1, 2), (0, 4, 1), (2, 1, 2)]
        self.assertEqual(schedule(rows, 5).tolist(), [0, 2, 3])
        rows = [(0, 1, 2), (0, 1, 2), (2, 5, 1)]
        self.assertEqual(schedule(rows, 6).tolist(), [0, 0, 2])

    def test_large_area_and_idle_gap(self):
        rows = [(0, 1, 6_000_000_000), (0, 1, 1), (10**12, 2, 1)]
        self.assertEqual(schedule(rows, 6_000_000_001).tolist(), [1, 0, 10**12])

    def test_empty_and_invalid_inputs(self):
        result = schedule(np.empty((0, 3), dtype=np.int64), 10)
        self.assertEqual(result.shape, (0,))
        self.assertEqual(result.dtype, np.int64)
        for rows in [
            [(0, 5, 1)],
            [(1, 1, 1), (0, 1, 1)],
            [(-1, 1, 1)],
            [(0, 1, 0)],
            [(0, 0, 1)],
            [(0, 1, 1.5)],
        ]:
            with self.assertRaises(ValueError):
                schedule(rows, 5)

    def test_against_per_step_simulation(self):
        rng = np.random.default_rng(854)
        for burst in (True, False):
            for _ in range(250):
                capacity = int(rng.integers(2, 25))
                rows = []
                for i in range(int(rng.integers(1, 18))):
                    a = 0 if burst else int(rng.integers(0, 26))
                    s = int(rng.integers(1, capacity))
                    o = int(rng.integers(1, capacity - s + 1))
                    rows.append((a, s, o))
                rows.sort(key=lambda row: row[0])
                data = np.array(rows, dtype=np.int64)
                data.setflags(write=False)
                starts = schedule(data, capacity)
                self.assertEqual(starts.tolist(), by_timestep(rows, capacity))


if __name__ == "__main__":
    unittest.main()
