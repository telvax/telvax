#!/usr/bin/env python3
"""Validate the results JSON schema produced by benchmarks/llm-3b/run.sh or the CPU dry run."""

import json
import sys
from pathlib import Path

REQUIRED = ["command", "perplexity", "exact_match", "latency", "model_sha256", "data_sha256"]
LATENCY = ["p50_ms", "p95_ms", "ttft_ms", "tokens_per_s", "warmup", "runs"]


def validate(path: Path) -> None:
    data = json.loads(path.read_text())
    for k in REQUIRED:
        assert k in data, f"{path}: missing `{k}`"
    for k in LATENCY:
        assert k in data["latency"], f"{path}: latency missing `{k}`"
    assert isinstance(data["perplexity"], (int, float)) and data["perplexity"] > 0
    assert 0.0 <= data["exact_match"] <= 1.0
    assert len(data["model_sha256"]) == 64 and len(data["data_sha256"]) == 64


if __name__ == "__main__":
    target = Path(sys.argv[1])
    if target.is_dir():
        files = sorted(target.glob("*.json"))
        files = [f for f in files if f.name != "manifest.json"]
    else:
        files = [target]
    assert files, "no results JSON files found"
    for f in files:
        validate(f)
        print(f"valid: {f}")
