"""Cross-check the finite-window backend against the full scheduler implementations."""

import numpy as np

from run import METHODS, backend, excess_work
from schedulers import schedule


def check(simulate):
    for seed, simultaneous, capacity in [(71, 1, 300), (83, 3, 720), (97, 2, 3100)]:
        rng = np.random.default_rng(seed)
        n = 1200
        x = np.empty((n, 3), dtype=np.int32)
        x[:, 0] = np.arange(n) // simultaneous
        x[:, 1] = rng.integers(11, 96, n)
        x[:, 2] = rng.integers(12, 121, n)
        horizon = int(x[-1, 0]) + 65
        a, s, o = x.astype(np.int64).T
        # Every new group fits on an empty device. Existing jobs still
        # force delays, and the smallest capacity builds a queue past 300.
        assert np.bincount(a, weights=s + o).max() <= capacity
        for method, name in enumerate(METHODS):
            ref = schedule(x.astype(np.int64), capacity, name, "continuous")
            assert np.any(ref > a) and np.any(ref >= horizon)
            starts = simulate(x, capacity, horizon, method)
            np.testing.assert_array_equal(starts, np.minimum(ref, horizon), err_msg=name)
            checkpoints = excess_work(x, starts, horizon)
            for j, amount in enumerate(checkpoints):
                t = j * horizon // 32
                ideal = np.clip(t - a, 0, o)
                actual = np.clip(t - ref, 0, o)
                work = (ideal - actual) * (2 * s + ideal + actual + 1) // 2
                assert amount == int(work.sum()), (name, seed, j)


if __name__ == "__main__":
    check(backend())
    print("All 18 schedules and all excess-work checkpoints matched.")
