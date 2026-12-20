"""All policies take int64 (arrival, prompt, output) rows in arrival order."""

from . import aog, simple, sorted_f, time_asymmetry

METHODS = ("time_asymmetry", "fcfs", "sjf", "sorted_f", "svf", "aog")


def schedule(x, M, method, setting):
    """Return one absolute start timestep per row. All requests run to completion."""
    if method == "time_asymmetry":
        return time_asymmetry.schedule(x, M)
    if method == "aog":
        return aog.schedule(x, M)
    if method == "sorted_f":
        return sorted_f.schedule(x, M, setting)
    return simple.schedule(x, M, method)
