# Experimental Code for *Optimal LLM Scheduling: What Is Impossible vs. What Is Achievable*

**Jerry Bao**

**Paper:** arXiv link forthcoming <!-- Replace with [arXiv](https://arxiv.org/abs/ARXIV_ID) -->

## Abstract

Up to now, formulating an LLM scheduling algorithm that approaches the mean end-to-end request latency of the *optimal scheduler* has remained an open problem. Currently, the strongest-known performance guarantees are achieved by *clairvoyant* schedulers, which are schedulers that know the output lengths of requests ahead of time. However, even the Smallest Volume First (SVF) scheduling algorithm, a state-of-the-art clairvoyant scheduler, only guarantees that its latency is no more than approximately 3× that of the optimal scheduler—a relatively loose bound. In this paper, we investigate two fundamental open problems in LLM scheduling theory: 1) Does there exist any *non-clairvoyant* scheduler that approaches the optimal latency scheduler's performance? 2) How does one construct a scheduler that approaches the performance of the optimal latency scheduler? We prove that the answer to the first question, as it turns out, is “no”. Subsequently, we introduce a *clairvoyant* polynomial-time scheduler called *Time-Asymmetry*, the very first LLM scheduling algorithm to provably approach the optimal latency scheduler's performance on nontrivial request workloads. Indeed, given that solving for the *exact optimal* scheduler is known to be strongly NP-hard, polynomial-time *asymptotically optimal* schedulers like Time-Asymmetry may be the best schedulers one can theoretically hope for. Finally, through simulations, we empirically demonstrate that Time-Asymmetry outperforms contemporary LLM scheduling algorithms that have some of the strongest proven latency guarantees at the time this paper was written. Moreover, the contemporary scheduling algorithms we benchmarked against were themselves clairvoyant, giving Time-Asymmetry no unique informational advantage.

## Reproduce Section 8 from saved results

Use Python 3.12 and run the commands from the repository root. The recorded measurements are included, so you can regenerate [Figure 1](results/trace_burst.pdf), [Figure 2](results/trace_continuous.pdf), [Figure 3](results/adversarial_combined.pdf) and [Tables 2–6](results/tables.pdf) ([CSV](results/tables.csv)) without downloading traces.

```sh
python -m pip install -r requirements.txt
python -B plot.py --out results
python -B tables.py --out results
python -B overhead.py --out results
```

Tables 2–5 report Time-Asymmetry's average percentage improvement over each baseline. Table 6 compares latency with lower bounds on the optimum and throughput with upper bounds. The overhead script reports median CPU scheduling times from the saved measurements.

## Rerun the simulations

```sh
python -B -m unittest discover -s tests
python -B prepare_traces.py
python -B run.py --out reproduction
python -B run.py --verify --out reproduction
python -B plot.py --out reproduction
```

The [trace preparation script](prepare_traces.py) downloads Azure 2024 Conversation and Code, Mooncake ToolAgent and Qwen-Bailian Thinking, verifies their checksums and extracts paired prompt and output lengths. Allow about 2.1 GB for the traces. To reuse downloads, place the original files in `data/raw/`.

Start with a new output directory. To resume an interrupted run, add `--resume` to the simulation command. Verification checks all six schedulers on 365 workloads and recomputes the metrics and bounds from saved start times.

Run the separate continuous throughput sweep before generating the tables. The [throughput guide](throughput/README.md) explains the backlog test and the faster C++ option.

```sh
python -B throughput/run.py --python --workers 1 --runs reproduction/windows --out reproduction/continuous_throughput.csv
python -B tables.py --out reproduction
```

To measure scheduling overhead on Windows, run `python -B overhead.py --out reproduction --measure reproduction/timings` with a new timing directory. Timings depend on the machine.
