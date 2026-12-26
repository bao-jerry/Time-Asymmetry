# Experimental Code for *Time Asymmetry, Clairvoyance, and the Fundamental Limits of Optimal LLM Scheduling*

**Jerry Bao**

**Paper:** [arXiv:2612.35423](https://arxiv.org/abs/2612.35423) (earlier version)

## Abstract

Up to now, formulating an LLM scheduling algorithm that approaches the performance of the hypothetical *optimal scheduler* has remained an unsolved challenge. Currently, the strongest-known theoretical performance guarantees are achieved by *clairvoyant* scheduling algorithms, which are schedulers that know the output lengths of requests ahead of time. However, even the Smallest Volume First (SVF) scheduling algorithm, a state-of-the-art clairvoyant scheduler, only guarantees that its mean request latency is no more than approximately 3× that of the optimal scheduler—a relatively loose bound. In this paper, we answer two foundational open problems in LLM scheduling theory: 1) Does there exist any *non-clairvoyant* scheduler that can approach the optimal scheduler's performance? 2) Can one construct a concrete scheduling algorithm that approaches the optimal scheduler's performance? We will start by characterizing several general families of LLM scheduling algorithms that we prove fundamentally cannot approach the optimal scheduler's performance, including the family of non-clairvoyant schedulers. This will subsequently motivate our formulation of a clairvoyant polynomial-time scheduling algorithm called *Time-Asymmetry*—the very first LLM scheduling algorithm to provably approach the optimal scheduler's performance on nontrivial request workloads. Finally, through simulations, we will empirically demonstrate that Time-Asymmetry outperforms contemporary LLM scheduling algorithms that had some of the strongest proven performance guarantees prior to this paper, including other state-of-the-art clairvoyant schedulers.

## Reproduce Section 8 from saved results

Use Python 3.12 and run the commands from the repository root. The recorded measurements are included, so you can regenerate [Figure 2](results/trace_burst.pdf), [Figure 3](results/trace_continuous.pdf), [Figure 4](results/adversarial_combined.pdf) and [Tables 2–6](results/tables.pdf) ([CSV](results/tables.csv)) from Appendix E of the revised manuscript without downloading traces.

```sh
python -m pip install -r requirements.txt
python -B plot.py --out results
python -B tables.py --out results
python -B overhead.py --out results
```

The paper's Tables 2–5 (page 1 of the generated PDF) report Time-Asymmetry's average percentage improvement over each baseline. Table 6 (page 2) compares latency with lower bounds on the optimum and throughput with upper bounds. The overhead script reports median CPU scheduling times from the saved measurements.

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
