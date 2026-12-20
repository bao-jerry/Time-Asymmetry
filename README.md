# Optimal Latency LLM Scheduling: What Is Impossible and What Is Achievable?

## This repository contains the experimental code for the paper.

**Jerry Bao**

**arXiv** · Link forthcoming <!-- Replace with [arXiv](https://arxiv.org/abs/ARXIV_ID) -->

## Abstract

Up to now, formulating an LLM scheduling algorithm that closely approximates the mean end-to-end request latency of the *optimal scheduler* has remained an open problem. Currently, the strongest-known performance guarantees are achieved by *clairvoyant* schedulers, which are schedulers that know the output lengths of requests ahead of time. However, even the Smallest Volume First (SVF) scheduling algorithm, a state-of-the-art clairvoyant scheduler, only guarantees that its latency is no more than approximately 3× that of the optimal scheduler—a relatively loose bound. In this paper, we investigate two fundamental open problems in LLM scheduling theory: 1) Does there exist any *non-clairvoyant* scheduler that approaches the optimal latency scheduler's performance? 2) How does one construct a scheduler that approaches the performance of the optimal latency scheduler? We prove that the answer to the first question, as it turns out, is “no”. Subsequently, we introduce a *clairvoyant* polynomial-time scheduler called *Time-Asymmetry*, the very first LLM scheduling algorithm to provably approach the optimal latency scheduler's performance on nontrivial request workloads. Indeed, given that solving for the *exact optimal* scheduler is known to be NP-hard, polynomial-time *asymptotically optimal* schedulers like Time-Asymmetry may be the best schedulers one can theoretically hope for. Finally, through simulations, we empirically demonstrate that Time-Asymmetry outperforms contemporary LLM scheduling algorithms that have some of the strongest proven latency guarantees at the time this paper was written. Moreover, the contemporary scheduling algorithms we benchmarked against were themselves clairvoyant, giving Time-Asymmetry no unique informational advantage.

## Time-Asymmetry experiments

This folder reproduces Section 8 of *Optimal Latency LLM Scheduling: What Is Impossible and What Is Achievable?* The experiments give all six schedulers the same workloads and exact output lengths. Request latency is measured in logical timesteps. The computational overhead measurements use elapsed CPU scheduling time.

## Reproduce the paper from saved results

Use Python 3.12 and run the commands below from this directory. The included CSVs in `results/` contain the measurements needed to reproduce the figures, Table 2 and timing summaries. These commands work without downloading any traces or rerunning the simulations.

```powershell
python -m pip install -r requirements.txt
python -B -m unittest discover -s tests
python -B plot.py --out results
python -B overhead.py --out results
```

The plotting command writes the three PDFs and Table 2 to the results directory. It also prints the share of configurations within 1.05 times the OPT lower bound in each setting. The timing command reads the measurements in `timings/`. Neither command changes the manuscript.

| Paper result | Output |
|---|---|
| Figures 1 and 2 | `trace_burst.pdf` and `trace_continuous.pdf` |
| Table 2 | `table2.csv` |
| Section 8.1 scheduling time | `timings/burst.csv` and `timings/continuous.csv` |
| Figure 3 | `adversarial.pdf` from `adversarial.csv` |

## Prepare the traces for a new simulation

After installing the dependencies above, run

```powershell
python -B prepare_traces.py
```

The script downloads about 1.86 GB to `data/raw/`, verifies each file against the SHA-256 checksum of the release used in the paper, and writes the four NumPy archives under `data/`. Allow about 2.1 GB of disk space for the raw and prepared data. To use existing downloads, put the four linked files in `data/raw/` under their original filenames before running the command.

| Source file | Requests | Prepared file relative to `data/` |
|---|---:|---|
| [Azure 2024 Conversation](https://github.com/Azure/AzurePublicDataset/releases/download/dataset-llm-2024/AzureLLMInferenceTrace_conv_1week.csv) | 27,303,999 | `azure/azure2024_conversation_pairs.npz` |
| [Azure 2024 Code](https://github.com/Azure/AzurePublicDataset/releases/download/dataset-llm-2024/AzureLLMInferenceTrace_code_1week.csv) | 16,803,695 | `azure/azure2024_code_pairs.npz` |
| [Mooncake ToolAgent](https://raw.githubusercontent.com/kvcache-ai/Mooncake/f6efa278f3378df138c344f24754ace021e0f8e4/FAST25-release/traces/toolagent_trace.jsonl) | 23,608 | `mooncake/mooncake_fast25_toolagent_pairs.npz` |
| [Qwen-Bailian Thinking](https://media.githubusercontent.com/media/alibaba-edu/qwen-bailian-usagetraces-anon/5f7439c51ec248a0c585f7d90a41a6f57773b912/qwen_thinking_blksz_16.jsonl) | 10,812 | `qwen/qwen_thinking_pairs.npz` |

Each source row represents one request. The script preserves row order and stores the prompt and output token counts as aligned integer arrays `s` and `o`. It uses `ContextTokens` and `GeneratedTokens` for Azure and `input_length` and `output_length` for Mooncake and Qwen-Bailian. The simulator generates arrival times separately.

## Run the simulations

Git excludes `data/`, the per-workload archives in `results/*.npz`, and the local `reproduction/` directory. A fresh run creates the archives needed for `--verify` and for measuring scheduling time again. To load prepared traces from another directory, pass `--data PATH` to each invocation of `run.py`.

Choose a new output directory for a fresh simulation. To resume an interrupted run, add `--resume` and reuse its directory. The default is four workers. Use `--workers 1` for lower memory use.

```powershell
python -B run.py --out reproduction
python -B run.py --verify --out reproduction
python -B plot.py --out reproduction
```

The manifest `cases.json` lists the workloads. Each workload has a NumPy archive containing its requests, start times or counts, and measurements. The verification command regenerates inputs, checks the saved schedules against GPU capacity, recomputes latency and OPT lower bounds, and rebuilds the CSVs. Use the full default grid for the plots.

## Section 8.1

The four traces, three capacities, five values of either burst size or memory load, and three seeds give 180 runs in each setting. Within a trace, requests are sampled with replacement as intact length pairs.

- GPU capacities are 420,832, 1,189,728 and 4,299,600 tokens.
- Seeds are 2026121801, 2026121802 and 2026121803.
- Burst sizes are 1,000, 4,000, 10,000, 40,000 and 100,000. Shorter bursts use prefixes of the same sample for a given trace and seed.
- Memory loads are 0.25, 0.50, 0.75, 0.90 and 0.98. The Poisson arrival rate is `rho * M / mean_volume`, using the full trace mean of `s * o + o * (o + 1) / 2`. Arrivals last `max(2048, ceil(10000 / arrival_rate))` timesteps. Every request is followed to completion.

Time-Asymmetry follows Section 6 and Appendix A. The five baselines are FCFS, SJF, Sorted-F, SVF and AOG. The burst Sorted-F implementation uses local swap search. Sorted-F-Online plans up to the earliest 300 waiting requests. Continuous AOG inserts new arrivals into its priority queue before admission.

Each row of `runs.csv` gives one scheduler's measurements on one workload. Figures 1 and 2 average the three per-seed latency ratios for each configuration, using the lower bounds in Appendix C. FCFS is omitted from both figures but included in Table 2. Table 2 compares the three-seed means of average request latency before rounding. Worst loss is the largest percentage increase relative to the baseline on a losing configuration.

### Computational overhead

The paper reports single-threaded times on an AMD Ryzen AI 7 350 running Windows 11. Burst results are medians of 36 complete schedules at each reported size. Continuous results pool 1,086,625 timesteps with arrivals across 180 streams. The 99th percentile uses the nearest rank. Each simultaneous arrival group fit on an empty GPU, so Step 1 assigned every request its arrival time as its planned start. The replay checks this condition and verifies every start against the saved schedule.

To measure again on Windows, choose a new timing directory. The measurement excludes compilation, input loading, result checks and model execution. Runtime varies across hardware and runs.

```powershell
python -B overhead.py --out reproduction --measure reproduction/timings
```

## Section 8.2

The five adversarial bursts follow the proof of Corollary 4.1 in Appendix F. Each request has one prompt token and L output tokens. With m = 4 and L in {32, 64, 128, 256, 512}, the construction sets `v = L * (L + 3) / 2`, `M = (L + 1) * v * m` and `n = M * m`. The saved filenames retain the original `theorem_4_1` identifier.

The largest burst has 1,082,142,720 identical requests. The simulation stores the number of starts at each timestep. All five baselines admit the same number of requests every L timesteps and share one curve. The tests check the grouped implementation against the request-by-request algorithms on smaller bursts.
