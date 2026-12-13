#!/usr/bin/env python3
"""Prove the leakage demo: python3 examples/kaggle/leakage-demo/check.py <telvax-binary>"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TELVAX = sys.argv[1] if len(sys.argv) > 1 else "telvax"

ok = subprocess.run(
    [TELVAX, "run", "examples/kaggle/leakage-demo/no-leak.tvx", "main"],
    cwd=ROOT,
    capture_output=True,
    text=True,
)
assert ok.returncode == 0, ok.stdout + ok.stderr
assert "honest AUC:" in ok.stdout, ok.stdout

bad = subprocess.run(
    [TELVAX, "run", "examples/kaggle/leakage-demo/leak.tvx", "main"],
    cwd=ROOT,
    capture_output=True,
    text=True,
)
assert bad.returncode != 0, "the leaking program must be refused"
assert "the target `attrition` is also given as a feature" in bad.stderr, bad.stderr

print(ok.stdout.strip())
print("leakage refused:", bad.stderr.strip().splitlines()[-1])
print("leakage demo: ok")
