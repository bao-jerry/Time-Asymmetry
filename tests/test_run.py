"""Reproducibility, common inputs, measurements and table aggregation."""

import csv
import tempfile
import unittest
from fractions import Fraction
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
                ratios, means = plot.read_runs(p)
                self.assertEqual(len(ratios), 12)
                for key, latency in means.items():
                    setting, _, _, _, method = key
                    group = [r for r in rows if r["setting"] == setting and r["method"] == method]
                    self.assertEqual(len(group), 2)
                    self.assertEqual(latency, sum(Fraction(int(r["total_latency"]), int(r["n"]))
                                                  for r in group) / 2)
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
            self.assertEqual((row["B"], row["n_over_B"]), (120, 4))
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
                            "waited",
                            "opt_lower_total",
                            "price_shift",
                            "ratio_upper",
                            "B",
                            "n_over_B",
                        ):
                            self.assertEqual(row[field], expected[field])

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
