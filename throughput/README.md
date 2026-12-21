# Continuous throughput

Run these commands from the [experiment directory](../README.md) with Python 3.12 and its dependencies. Each of the 72 CSV rows gives the highest passing load for one trace, memory capacity and scheduler, in integer percent of capacity.

## Recompute from recorded runs

Use an existing directory of per-seed checkpoint JSON files. This route needs neither a compiler nor the trace pools.

```powershell
python -B throughput/run.py --saved reproduction/windows --out reproduction/continuous_throughput.csv
```

## Simulate from prepared trace pools

Use `--python` as in the [main instructions](../README.md) to run without compiling. For a faster sweep, build the C++17 simulator and compare its start times and backlog measurements to the Python schedulers on three congested workloads. On Windows with Zig 0.13.0, use

```powershell
zig c++ -std=c++17 -O3 -DNDEBUG -shared throughput/simulate.cpp -o throughput/throughput.dll
python -B throughput/check.py
python -B throughput/run.py --runs reproduction/windows --out reproduction/continuous_throughput.csv
```

On Linux, build with `c++ -std=c++17 -O3 -DNDEBUG -fPIC -shared throughput/simulate.cpp -o throughput/throughput.so`. The sweep uses three workers by default. Use `--workers 1` to reduce memory use. An interrupted run resumes from the same directory. Use an empty directory whenever inputs or code change.

## Measurement

Only work completed within the observation window counts. The Python version clips starts to the horizon. The native version stops at the horizon and requires each simultaneous arrival group to fit an empty GPU for Time-Asymmetry, so every planned start equals its arrival. It rejects inputs that violate this condition.

For each trace let V be the mean request volume and D the volume-weighted mean output length. The base horizon is the larger of 30,000 V/M and 12 D, rounded up to a multiple of four timesteps. Each tested load is a percentage of M/V. Six seeds generate paired Poisson streams. The 100% control cannot be selected.

At 25 equally spaced times from one quarter of the 16-base-horizon run through its end, measure excess unfinished volume relative to immediate service. Fit a line for each seed and express its slope as a percentage of M. Use a two-sided 95% Student t interval for the mean slope. A load passes if the lower endpoint is at most zero and the upper endpoint is at most 0.1%. For a subcritical load that fails with lower endpoint at most 0.1%, repeat on the same streams for 64 base horizons and use that result. Select the highest tested subcritical load that passed. This finite test estimates sustainable throughput and cannot establish indefinite stability.
