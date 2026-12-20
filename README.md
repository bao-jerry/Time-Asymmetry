# Experimental Code for *Optimal Latency LLM Scheduling: What Is Impossible and What Is Achievable?*

**Jerry Bao**

**Paper:** arXiv link forthcoming <!-- Replace with [arXiv](https://arxiv.org/abs/ARXIV_ID) -->

## Abstract

Up to now, formulating an LLM scheduling algorithm that approaches the mean end-to-end request latency of the *optimal scheduler* has remained an open problem. Currently, the strongest-known performance guarantees are achieved by *clairvoyant* schedulers, which are schedulers that know the output lengths of requests ahead of time. However, even the Smallest Volume First (SVF) scheduling algorithm, a state-of-the-art clairvoyant scheduler, only guarantees that its latency is no more than approximately 3× that of the optimal scheduler—a relatively loose bound. In this paper, we investigate two fundamental open problems in LLM scheduling theory: 1) Does there exist any *non-clairvoyant* scheduler that approaches the optimal latency scheduler's performance? 2) How does one construct a scheduler that approaches the performance of the optimal latency scheduler? We prove that the answer to the first question, as it turns out, is “no”. Subsequently, we introduce a *clairvoyant* polynomial-time scheduler called *Time-Asymmetry*, the very first LLM scheduling algorithm to provably approach the optimal latency scheduler's performance on nontrivial request workloads. Indeed, given that solving for the *exact optimal* scheduler is known to be strongly NP-hard, polynomial-time *asymptotically optimal* schedulers like Time-Asymmetry may be the best schedulers one can theoretically hope for. Finally, through simulations, we empirically demonstrate that Time-Asymmetry outperforms contemporary LLM scheduling algorithms that have some of the strongest proven latency guarantees at the time this paper was written. Moreover, the contemporary scheduling algorithms we benchmarked against were themselves clairvoyant, giving Time-Asymmetry no unique informational advantage.

## Reproduce Section 8 from saved results

Use Python 3.12 and run these commands from the repository root. The included CSVs are enough to recreate Figures 1 through 3, Table 2, and the scheduling time summaries. You don't need a GPU or the original traces.

```powershell
python -m pip install -r requirements.txt
python -B -m unittest discover -s tests
python -B plot.py --out results
python -B overhead.py --out results
```

`plot.py` regenerates the following files in `results/` and prints the percentages reported in Section 8.1.

| Paper result | File |
|---|---|
| Figure 1 (Burst arrivals) | `trace_burst.pdf` |
| Figure 2 (Continuous arrivals) | `trace_continuous.pdf` |
| Figure 3 (Adversarial bursts) | `adversarial.pdf` |
| Table 2 (Head-to-head comparisons) | `table2.csv` |

Request latency is measured in logical timesteps. `overhead.py` reports CPU scheduling time from the saved measurements in `results/timings/`.

## Rerun the simulations

### Prepare the traces

With the dependencies installed, run

```powershell
python -B prepare_traces.py
```

This downloads about 1.86 GB to `data/raw/`, verifies the SHA-256 checksums, and saves each request's prompt and output lengths as a pair. Allow about 2.1 GB for the raw and prepared traces. To reuse existing downloads, place the files below in `data/raw/` with their original names before running the script.

| Trace | Requests |
|---|---:|
| [Azure 2024 Conversation](https://github.com/Azure/AzurePublicDataset/releases/download/dataset-llm-2024/AzureLLMInferenceTrace_conv_1week.csv) | 27,303,999 |
| [Azure 2024 Code](https://github.com/Azure/AzurePublicDataset/releases/download/dataset-llm-2024/AzureLLMInferenceTrace_code_1week.csv) | 16,803,695 |
| [Mooncake ToolAgent](https://raw.githubusercontent.com/kvcache-ai/Mooncake/f6efa278f3378df138c344f24754ace021e0f8e4/FAST25-release/traces/toolagent_trace.jsonl) | 23,608 |
| [Qwen-Bailian Thinking](https://media.githubusercontent.com/media/alibaba-edu/qwen-bailian-usagetraces-anon/5f7439c51ec248a0c585f7d90a41a6f57773b912/qwen_thinking_blksz_16.jsonl) | 10,812 |

### Run and verify

```powershell
python -B run.py --out reproduction
python -B run.py --verify --out reproduction
python -B plot.py --out reproduction
```

The first command creates `reproduction/`. For a fresh run, this directory must not already exist. To resume an interrupted run, use `python -B run.py --resume --out reproduction`. Add `--workers 1` to reduce memory use.

By default, `run.py` simulates 180 burst workloads, 180 continuous workloads, and five adversarial bursts. All six schedulers receive the same requests and exact output lengths. The plots require the full set of workloads.

`--verify` checks the new run against its saved workloads, verifies memory limits, and recomputes latencies and lower bounds. It rebuilds `runs.csv` and `adversarial.csv`. The per-workload files it needs are excluded from Git. Run `plot.py` to generate the figures and `table2.csv`.

### Measure CPU scheduling time on Windows

After the full simulation, run

```powershell
python -B overhead.py --out reproduction --measure reproduction/timings
```

Use a new directory for `--measure` each time. The script checks Time-Asymmetry's start times against the saved schedules. Timing excludes compilation, input loading, and verification.
