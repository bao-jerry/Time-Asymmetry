"""Checks for trace preparation, checkpoint arithmetic and report aggregation."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import prepare_traces
import tables
from throughput import run as throughput
from workloads import load_pool


class Reproduction(unittest.TestCase):
    def test_raw_trace_formats_and_integrity(self):
        records = [(9, 4), (2, 5), (9, 4)]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for trace, file in (("azure_chat", "a.csv"), ("mooncake", "b.jsonl")):
                if file.endswith(".csv"):
                    text = "TIMESTAMP,ContextTokens,GeneratedTokens\n" + "".join(
                        f"{i},{s},{o}\n" for i, (s, o) in enumerate(records))
                else:
                    text = "".join(json.dumps(dict(input_length=s, output_length=o)) + "\n"
                                   for s, o in records)
                raw = root / file
                raw.write_bytes(text.encode())
                digest = hashlib.sha256(text.encode()).hexdigest()
                source = prepare_traces.source_file(raw.as_uri(), digest, root / "raw")
                prepare_traces.prepare(trace, source, root)
                pool, mean = load_pool(trace, root)
                np.testing.assert_array_equal(pool, records)
                self.assertEqual(mean, (46 + 25 + 46) / 3)
                source.write_bytes(b"corrupt")
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    prepare_traces.source_file(raw.as_uri(), digest, root / "raw")

    def test_undrained_checkpoint_work(self):
        x = np.array([[0, 2, 3], [1, 4, 1], [31, 3, 5]], np.int32)
        starts = np.array([2, 1, 32], np.int32)
        # First job uses 3,4,5 slots. Last job never starts in the window.
        expected = [0, 3, 7, 9, 5] + [0] * 27 + [4]
        np.testing.assert_array_equal(throughput.excess_work(x, starts, 32), expected)

    def test_slope_excludes_warmup_and_normalizes_by_capacity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for seed in throughput.SEEDS:
                path = throughput.filename(root, "qwen", 2000, seed, 90, 0, 16)
                path.write_text(json.dumps(dict(trace="qwen", M=2000, seed=seed, load=90,
                    method="time_asymmetry", scale=16, H=64,
                    excess=[900] * 8 + [4 * j for j in range(8, 33)])))
            lo, hi, _ = throughput.interval(root, "qwen", 2000, 90, 0, 16)
            self.assertEqual((lo, hi), (0.1, 0.1))

    def test_paired_seed_means_and_per_run_opt_ratios(self):
        data = {}
        for seed, (ta, baseline, bound) in enumerate([(3, 4, 2), (5, 8, 5)]):
            data["burst", "qwen", 420832, 100000, seed] = {
                "time_asymmetry": {"Mean": (ta, bound), "Throughput": (ta, 9)},
                "svf": {"Mean": (baseline, bound), "Throughput": (baseline, 9)},
            }
        cells = tables.summarize(data)
        for group in ("all", "largest_n"):
            self.assertEqual(cells["improvement_pct", "Mean", "burst", group, "svf"], "33.333")
            self.assertEqual(cells["improvement_pct", "Throughput", "burst", group, "svf"], "-33.333")
        self.assertEqual(cells["opt_ratio", "Mean", "burst", "all", "time_asymmetry"], "1.2500")
        self.assertEqual(cells["opt_ratio", "Throughput", "burst", "all", "time_asymmetry"], "0.4444")
