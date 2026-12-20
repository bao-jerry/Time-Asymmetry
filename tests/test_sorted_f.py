"""Direct checks against the published algorithms, using per-token admission."""

import unittest
from itertools import product
from random import Random

import numpy as np

from schedulers.sorted_f import _plan, _refresh, schedule


def literal_order(indices, x, M):
    """Algorithms 1 and 3, with a literal lexicographic pair scan."""
    p = {i: x[i][1] + x[i][2] for i in indices}
    remaining = set(indices)
    answer = []
    while remaining:
        batch = set()
        total = 0
        for i in sorted(remaining, key=lambda i: (p[i], i)):
            if total + p[i] <= M:
                batch.add(i)
                total += p[i]
        while True:
            improving = next(
                (
                    (i, j)
                    for i in sorted(batch)
                    for j in sorted(remaining - batch)
                    if total - p[i] + p[j] <= M and x[j][2] < x[i][2]
                ),
                None,
            )
            if improving is None:
                break
            i, j = improving
            batch.remove(i)
            batch.add(j)
            total += p[j] - p[i]
        answer.extend(sorted(batch, key=lambda i: (x[i][2], i)))
        remaining -= batch
    return answer


def literal_schedule(rows, M, method):
    """Explicit timestep-by-timestep policy, with no event skipping."""
    x = rows.tolist()
    n = len(x)
    starts = [-1] * n
    usage = {}
    online = method == "continuous"
    queue = [] if online else literal_order(range(n), x, M)
    t, next_arrival, last = 0, 0, -10
    old, new = set(), set()
    while -1 in starts:
        if online:
            while next_arrival < n and x[next_arrival][0] == t:
                queue.append(next_arrival)
                new.add(next_arrival)
                next_arrival += 1
            if queue and (t - last >= 10 or old.isdisjoint(queue) or 2 * len(new) >= len(old)):
                last = t
                old = set(queue)
                new.clear()
                ids = sorted(queue)
                queue = literal_order(ids[:300], x, M)
                queue += sorted(ids[300:], key=lambda i: (x[i][1] + x[i][2], i))
        while queue:
            i = queue[0]
            _, s, o = x[i]
            if any(usage.get(t + d, 0) + s + d + 1 > M for d in range(o)):
                break
            queue.pop(0)
            new.discard(i)
            starts[i] = t
            for d in range(o):
                usage[t + d] = usage.get(t + d, 0) + s + d + 1
        t += 1
    return starts


class TestWang(unittest.TestCase):
    def test_paper_example_one(self):
        x = np.array([(0, 63, 1)] + [(0, 1, 2)] * 21)
        for mode in ("burst", "continuous"):
            starts = schedule(x, 64, mode)
            self.assertEqual(starts.tolist(), [2] + [0] * 21)
            self.assertEqual(sum(starts + x[:, 2]), 45)

    def test_exact_order(self):
        # Includes ties, feasible swaps, multiple iterations and exhausted sets.
        for pairs in product([(1, 1), (1, 2), (2, 1), (1, 3), (4, 1)], repeat=4):
            x = np.array([(0, s, o) for s, o in pairs])
            p = x[:, 1] + x[:, 2]
            for M in (5, 6, 8, 9, 11):
                actual = _plan(range(4), p, x[:, 2], M)
                self.assertEqual(actual, literal_order(range(4), x.tolist(), M))

    def test_fallback(self):
        x = np.array([(0, 2, 2)] * 300 + [(0, 6, 1), (0, 1, 1), (0, 3, 4)])
        order = _refresh(list(reversed(range(len(x)))), x[:, 1] + x[:, 2], x[:, 2], 3000)
        self.assertEqual(list(order), list(range(300)) + [301, 300, 302])

    def test_window_replanning(self):
        # A backlog crossing 300, with later arrivals between refreshes.
        x = np.random.default_rng(0).integers(1, 8, size=(312, 3))
        x[:305, 0] = 3
        x[305:, 0] = np.arange(4, 11)
        expected = literal_schedule(x, 210, "continuous")
        self.assertEqual(schedule(x, 210, "continuous").tolist(), expected)

    def test_exact_starts(self):
        rng = Random(854)
        for mode in ("burst", "continuous"):
            for _ in range(250):
                M = rng.randint(3, 55)
                rows = []
                t = 0
                for i in range(rng.randint(1, 35)):
                    if mode == "continuous":
                        t += rng.choice((0, 0, 0, 1, 2, 4, 10, 12))
                    o = rng.randint(1, M - 1)
                    rows.append((t, rng.randint(1, M - o), o))
                x = np.array(rows, dtype=np.int64)
                original = x.copy()
                starts = schedule(x, M, mode)
                self.assertEqual(starts.dtype, np.int64)
                self.assertEqual(starts.tolist(), literal_schedule(x, M, mode), rows)
                np.testing.assert_array_equal(x, original)

    def test_invalid_inputs(self):
        for x in ([[0, 4, 2]], [[0, 0, 1]], [[0, 1, 0]], [[1, 1, 1], [0, 1, 1]]):
            with self.assertRaises(ValueError):
                schedule(x, 5, "continuous")
        with self.assertRaises(ValueError):
            schedule([[1, 1, 2]], 5, "burst")
        for mode in ("burst", "continuous"):
            self.assertEqual(schedule(np.empty((0, 3), dtype=np.int64), 5, mode).size, 0)


if __name__ == "__main__":
    unittest.main()
