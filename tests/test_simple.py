"""Check the three baselines against direct per-token simulation."""

import unittest

import numpy as np

from schedulers.simple import schedule, schedule_ordered_burst


def by_timestep(rows, M, method):
    """Rebuild the waiting queue and enumerate every token at every decision."""
    last = max(a for a, _, _ in rows) + sum(o for _, _, o in rows)
    load = [0] * last
    starts = [-1] * len(rows)

    def key(i):
        a, s, o = rows[i]
        score = {"fcfs": a, "sjf": o, "svf": sum(range(s + 1, s + o + 1))}
        return score[method], a, i

    for t in range(last):
        waiting = [i for i, (a, _, _) in enumerate(rows) if a <= t and starts[i] < 0]
        for i in sorted(waiting, key=key):
            _, s, o = rows[i]
            if any(load[t + h] + s + h + 1 > M for h in range(o)):
                break
            starts[i] = t
            for h in range(o):
                load[t + h] += s + h + 1
        if -1 not in starts:
            return starts
    raise AssertionError("reference scheduler failed to finish")


class TestSimple(unittest.TestCase):
    def test_priorities(self):
        rows = [(0, 1, 5), (0, 11, 1), (0, 2, 2)]
        # Volumes 20, 12, 7. Request 1 needs the entire GPU for one step.
        self.assertEqual(schedule(rows, 12, "fcfs").tolist(), [0, 5, 6])
        self.assertEqual(schedule(rows, 12, "sjf").tolist(), [1, 0, 1])
        self.assertEqual(schedule(rows, 12, "svf").tolist(), [3, 2, 0])

    def test_early_release_invalidates_peak_reservation_shortcut(self):
        # Sum of peaks is ten, but they never coincide.
        rows = [(0, 3, 1), (0, 4, 2)]
        for method in ("fcfs", "sjf", "svf"):
            self.assertEqual(schedule(rows, 9, method).tolist(), [0, 0])

    def test_delay_until_before_first_completion(self):
        # Joining at 0 would exceed M at 3. Joining at 1 fits exactly.
        rows = [(0, 1, 4), (0, 1, 4)]
        for method in ("fcfs", "sjf", "svf"):
            self.assertEqual(schedule(rows, 9, method).tolist(), [0, 1])

    def test_no_bypass_and_simultaneous_release(self):
        rows = [(0, 2, 3), (0, 2, 3), (0, 11, 1), (0, 1, 1)]
        self.assertEqual(schedule(rows, 12, "fcfs").tolist(), [0, 0, 3, 4])

    def test_arrival_reorders_queue_at_or_before_earliest_start(self):
        for arrival in (1, 4):
            rows = [(0, 1, 4), (0, 1, 5), (arrival, 1, 1)]
            for method in ("sjf", "svf"):
                # The new request can start at 1 (using 2 slots) or 4.
                expected = by_timestep(rows, 6, method)
                self.assertEqual(expected[2], arrival)
                self.assertEqual(schedule(rows, 6, method).tolist(), expected)

    def test_priority_ties(self):
        # Each request has volume five. The equal-volume older request goes first.
        rows = [(0, 1, 2), (0, 4, 1), (1, 1, 2)]
        self.assertEqual(schedule(rows, 5, "svf").tolist(), [0, 2, 3])
        rows = [(0, 2, 2), (0, 1, 2), (1, 2, 2)]
        self.assertEqual(schedule(rows, 4, "sjf").tolist(), [0, 2, 4])

    def test_large_integers_and_idle_gaps(self):
        rows = [(0, 1, 6_000_000_000), (0, 1, 1), (10**16, 1, 1)]
        # Volume of the long request exceeds the signed 64-bit range.
        self.assertEqual(schedule(rows, 6_000_000_001, "svf").tolist(), [0, 0, 10**16])
        rows = [(0, 1, 6_000_000_000), (0, 6_000_000_000, 1)]
        self.assertEqual(schedule(rows, 6_000_000_001, "svf").tolist(), [1, 0])

    def test_ordered_nonzero_burst(self):
        rows = [(5, 1, 2), (5, 4, 1), (5, 3, 2)]
        starts = schedule_ordered_burst(rows, 5, [2, 0, 1])
        self.assertEqual(starts.tolist(), [7, 9, 5])
        for order in [[0, 0, 1], [0, 2, 3], [0, 1]]:
            with self.assertRaises(ValueError):
                schedule_ordered_burst(rows, 5, order)
        with self.assertRaises(ValueError):
            schedule_ordered_burst([(1, 1, 1), (2, 1, 1)], 4, [0, 1])

    def test_inputs(self):
        self.assertEqual(schedule(np.empty((0, 3), dtype=np.int64), 5, "sjf").size, 0)
        compact = np.array([[0, 1, 2]], dtype=np.int16)
        self.assertEqual(schedule(compact, 420832, "fcfs").tolist(), [0])
        for rows in [
            [(0, 1, 5)],
            [(0, 1, 0)],
            [(0, 0, 1)],
            [(1, 1, 1), (0, 1, 1)],
            [(-1, 1, 1)],
            [(0, 1.5, 1)],
            [(1, 1)],
        ]:
            with self.assertRaises(ValueError):
                schedule(rows, 5, "fcfs")
        with self.assertRaises(ValueError):
            schedule([(0, 1, 1)], 5, "not-a-method")

    def test_against_per_token_reference(self):
        rng = np.random.default_rng(854)
        for burst in (True, False):
            for _ in range(300):
                M = int(rng.integers(2, 45))
                rows = []
                for _ in range(int(rng.integers(1, 20))):
                    a = 0 if burst else int(rng.integers(0, 26))
                    s = int(rng.integers(1, M))
                    o = int(rng.integers(1, M - s + 1))
                    rows.append((a, s, o))
                rows.sort(key=lambda row: row[0])
                data = np.array(rows, dtype=np.int64)
                data.setflags(write=False)
                for method in ("fcfs", "sjf", "svf"):
                    starts = schedule(data, M, method)
                    self.assertEqual(starts.dtype, np.int64)
                    self.assertEqual(
                        starts.tolist(), by_timestep(rows, M, method), (rows, M, method)
                    )
                if burst:
                    order = rng.permutation(len(rows))
                    starts = schedule_ordered_burst(data, M, order)
                    expected = by_timestep([rows[i] for i in order], M, "fcfs")
                    self.assertEqual(starts[order].tolist(), expected)


if __name__ == "__main__":
    unittest.main()
