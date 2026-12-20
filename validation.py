"""Validate schedules independently of the admission decisions."""

import numpy as np


def peak_memory(starts, x):
    """Exact peak with linear growth. Usage can peak only just before a release.

    At step t each live row uses t + s + 1 - start. Accumulate changes
    to the slope and intercept at starts and exclusive completion times.
    """
    n = len(x)
    if not n:
        return 0
    ends = starts + x[:, 2]
    events = np.concatenate((starts, ends))
    times, inverse = np.unique(events, return_inverse=True)
    change = np.zeros(len(times), dtype=np.int64)
    intercept = np.zeros_like(change)
    offset = x[:, 1] + 1 - starts
    np.add.at(change, inverse[:n], 1)
    np.add.at(change, inverse[n:], -1)
    np.add.at(intercept, inverse[:n], offset)
    np.add.at(intercept, inverse[n:], -offset)
    return int(np.max(change.cumsum()[:-1] * (times[1:] - 1) + intercept.cumsum()[:-1]))


def validate(x, M, starts):
    if starts.shape != (len(x),) or starts.dtype != np.int64:
        raise ValueError("Expected one int64 start per request")
    if np.any(starts < x[:, 0]):
        raise ValueError("Request started before arrival")
    # The studied ranges fit comfortably. Reject inputs outside exact int64 arithmetic.
    if len(x) and (max(map(int, starts)) + 2 * int(M) + 1) * len(x) >= 2**62:
        raise OverflowError("Timeline exceeds safe integer range")
    peak = peak_memory(starts, x)
    if peak > M:
        raise ValueError(f"KV capacity exceeded: {peak} > {M}")
    return peak
