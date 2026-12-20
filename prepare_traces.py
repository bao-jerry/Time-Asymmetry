"""Recreate the four Section 8 trace arrays in the simulator's data directory."""

import hashlib
import json
import shutil
from pathlib import Path
from urllib.request import urlopen

import numpy as np

from workloads import DATA, TRACES


AZURE = "https://github.com/Azure/AzurePublicDataset/releases/download/dataset-llm-2024/"
SOURCES = {
    "azure_chat": (
        AZURE + "AzureLLMInferenceTrace_conv_1week.csv",
        "a0cc9b969a9bbf0fd811802cbf4323edd3a209ace791e3799ad4f9207f213941",
    ),
    "azure_code": (
        AZURE + "AzureLLMInferenceTrace_code_1week.csv",
        "71de5c55cbc35f8f1ed0b6b7806b4cd1e9764b0058469725a6aac98023a1448f",
    ),
    "mooncake": (
        "https://raw.githubusercontent.com/kvcache-ai/Mooncake/"
        "f6efa278f3378df138c344f24754ace021e0f8e4/FAST25-release/traces/toolagent_trace.jsonl",
        "48a2db1a13d3bc05e6330140c64f604ba366df20d3c9e128b5c35a01c1fa5f71",
    ),
    "qwen": (
        "https://media.githubusercontent.com/media/alibaba-edu/qwen-bailian-usagetraces-anon/"
        "5f7439c51ec248a0c585f7d90a41a6f57773b912/qwen_thinking_blksz_16.jsonl",
        "41ac36d9d1b54d084eeb6b05e9d142ba9d02f8bf79cfc9fff418d8ab7cdee906",
    ),
}


def source_file(url, expected, directory):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / url.rsplit("/", 1)[1]
    source = path if path.exists() else path.with_suffix(path.suffix + ".part")
    if source != path:
        print(f"Downloading {path.name}", flush=True)
        with urlopen(url, timeout=120) as response, source.open("wb") as out:
            shutil.copyfileobj(response, out, length=1024 * 1024)
    with source.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch for {source}. Check the source file.")
    if source != path:
        source.replace(path)
    return path


def prepare(trace, source, directory):
    # Preserve the published row order so seeded sampling selects the same calls.
    if source.suffix == ".csv":
        # Both Azure releases have columns TIMESTAMP, ContextTokens, GeneratedTokens.
        pairs = np.loadtxt(source, delimiter=",", skiprows=1, usecols=(1, 2), dtype=np.int64)
    else:
        with source.open(encoding="utf-8") as stream:
            records = (json.loads(line) for line in stream)
            pairs = np.array([(r["input_length"], r["output_length"]) for r in records],
                             dtype=np.int64)
    target = directory / TRACES[trace]
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, s=pairs[:, 0], o=pairs[:, 1])
    print(f"{trace}: {len(pairs):,} requests", flush=True)


if __name__ == "__main__":
    for trace, (url, digest) in SOURCES.items():
        prepare(trace, source_file(url, digest, DATA / "raw"), DATA)
