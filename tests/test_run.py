"""Reproducibility, common inputs, measurements and table aggregation."""

import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import plot
import run
from workloads import Case, inputs, theorem_burst, workload


class Workloads(unittest.TestCase):
    pool = np.array([[2, 1], [3, 2], [4, 3]], dtype=np.int32)
    mean = (3 + 9 + 18) / 3

    def test_sampling(self):
        a = Case("azure_chat", 10, 21, n=28)
        b = Case("azure_chat", 20, 21, n=50)
        x = workload(a, self.pool, self.mean)[0]
        y = workload(b, self.pool, self.mean)[0]
        self.assertFalse(x[:, 0].any())
        np.testing.assert_array_equal(x, y[:28])
        np.testing.assert_array_equal(x[:, 1], x[:, 2] + 1)
        c = Case("azure_code", 10, 21, rho=0.5, expected=100, min_steps=1)
        x, rate, steps = workload(c, self.pool, self.mean)
        self.assertEqual((rate, steps), (0.5, 200))
        np.testing.assert_array_equal(x[:, 1], x[:, 2] + 1)
        draws = np.random.default_rng([21, 1, 1, 1]).poisson(0.5, size=200)
        np.testing.assert_array_equal(np.bincount(x[:, 0], minlength=200), draws)
        self.assertTrue((draws == 0).any() and (draws > 1).any())

    def test_summaries(self):
        with tempfile.TemporaryDirectory() as dest:
            p = Path(dest)
            cases = [
                Case("qwen", 9, seed, n, rho, 55, 1)
                for seed in [854, 855]
                for n, rho in [(55, 0), (0, 0.8)]
            ]
            for c in cases:
                x, rate, steps = workload(c, self.pool, self.mean)
                run.run_one(p, c, x, rate, steps, self.mean)
            run.summarize(p, cases)
            with (p / "runs.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 24)
            self.assertEqual(len({key.casefold() for key in rows[0]}), len(rows[0]))
            with patch.multiple(plot, TRACES=["qwen"], CAPACITIES=[9], SEEDS=[854, 855],
                                SWEEPS={"burst": [55], "continuous": [0.8]}):
                ratios = plot.read_runs(p)
                self.assertEqual(len(ratios), 12)
                for key in ratios:
                    setting, _, _, _, method = key
                    group = [r for r in rows if r["setting"] == setting and r["method"] == method]
                    self.assertEqual(len(group), 2)
                    self.assertEqual(ratios[key], sum(float(r["ratio_upper"]) for r in group) / 2)
                rows[0]["input_sha256"] = "mismatch"
                with (p / "runs.csv").open("w", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=rows[0])
                    writer.writeheader()
                    writer.writerows(rows)
                with self.assertRaisesRegex(ValueError, "Unmatched workloads"):
                    plot.read_runs(p)

    def test_theorem_burst(self):
        case = theorem_burst(5, 2)
        _, x, rate, steps, mean = next(inputs([case]))
        self.assertEqual((case.M, case.n, mean), (240, 480, 20))
        np.testing.assert_array_equal(x, [[0, 1, 5, 480]])
        schedules, rows = run.evaluate(case, x, rate, steps, mean)
        self.assertEqual(set(schedules), {"requests", "time_asymmetry_counts", "baseline_counts"})
        for row in rows:
            self.assertEqual(row["makespan_lower"], 40)
            if row["method"] != "time_asymmetry":
                self.assertEqual(row["mean_latency"], 5 * (6 * 2 + 1) / 2)

    def test_grouped_matches_request_by_request(self):
        for L in (1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17):
            for m in (1, 2):
                case = theorem_burst(L, m)
                _, x, rate, steps, mean = next(inputs([case]))
                grouped, rows = run.evaluate(case, x, rate, steps, mean)
                expanded = np.repeat(x[:, :3], case.n, axis=0)
                plain = Case("reference", case.M, 1, n=case.n)
                schedules, reference = run.evaluate(plain, expanded, rate, steps, mean)
                for row, expected in zip(rows, reference, strict=True):
                    method = row["method"]
                    with self.subTest(L=L, m=m, method=method):
                        key = (
                            "time_asymmetry_counts" if method == "time_asymmetry" else "baseline_counts"
                        )
                        counts = grouped[key]
                        np.testing.assert_array_equal(
                            np.repeat(np.arange(len(counts)), counts), schedules[method]
                        )
                        for field in (
                            "total_latency",
                            "peak_used",
                            "p100",
                            "opt_lower_total",
                            "makespan_lower",
                            "ratio_upper",
                        ):
                            self.assertEqual(row[field], expected[field])

    def test_latency_includes_waiting_and_uses_nearest_rank(self):
        # Equal lengths, only one request fits at a time. The last ten
        # arrive a step later and therefore have one less step of latency.
        arrivals = [0] * 10 + [1] * 10
        x = np.array([(a, 2, 2) for a in arrivals], dtype=np.int64)
        _, rows = run.evaluate(Case("azure_chat", 4, 1, rho=0.5), x, 1, 2, 7)
        for row in rows:
            self.assertEqual((row["P95"], row["P99"]), (37, 39))
            self.assertEqual((row["P95_lower_bound"], row["P99_lower_bound"]), (2, 2))
            self.assertEqual(row["total_latency"], 410)
            self.assertEqual(row["p100"], "")

    def test_tail_ranks_differ_from_each_other_and_maximum(self):
        # All jobs fit together, so each latency equals its output length.
        for n, expected in [(100, (95, 99)), (101, (96, 100))]:
            x = np.array([(0, 1, o) for o in range(n, 0, -1)], dtype=np.int64)
            case = Case("azure_chat", 10000, 1, n=n)
            _, rows = run.evaluate(case, x, 0, 0, 0)
            for row in rows:
                self.assertEqual((row["P95"], row["P99"]), expected)
                self.assertEqual((row["P95_lower_bound"], row["P99_lower_bound"]), expected)
                self.assertEqual(row["p100"], n)

    def test_trace_replay(self):
        with tempfile.TemporaryDirectory() as dest:
            p = Path(dest)
            (p / "azure").mkdir()
            np.savez(
                p / "azure/azure2024_conversation_pairs.npz", s=self.pool[:, 0], o=self.pool[:, 1]
            )
            case = Case("azure_chat", 10, 854, n=30)
            run.run_one(p, *next(inputs([case], p)))
            run.verify(p, [case], p)
            path = p / (case.label + ".npz")
            with np.load(path) as data:
                saved = dict(data)
            saved["time_asymmetry"][-1] = -1
            np.savez(path, **saved)
            with self.assertRaises(ValueError):
                run.verify(p, [case], p)

    def test_saved_results(self):
        with tempfile.TemporaryDirectory() as dest:
            p = Path(dest)
            case = theorem_burst(3, 1)
            run.run_one(p, *next(inputs([case])))
            run.verify(p, [case], p)
            path = p / (case.label + ".npz")
            with np.load(path) as data:
                saved = dict(data)
            saved["time_asymmetry_counts"][-1] = -1
            np.savez(path, **saved)
            with self.assertRaises(ValueError):
                run.verify(p, [case], p)
