#!/usr/bin/env python3
"""Time the Python baseline and the Telvax program on the SAME generated dataset.

One run of each side is discarded as a warm-up; then each side runs 5 times and we
report the median of the end-to-end wall-clock times. The per-stage columns are the
medians of the timers recorded inside the programs themselves.

    source ~/.venvs/telvax-dev/bin/activate
    python prepare.py
    python benchmark.py --telvax /home/ubuntu/repos/telvax/target/release/telvax

Writes BENCHMARK.md and checks that both sides produced the same predictions and
metrics. Never fabricates a number: every cell comes from a measured run.
"""

import argparse
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
STAGES = ["load_s", "inference_s", "train_s", "metrics_s"]

# Measured before the zero-copy tensor handoff and batch inference (commit 27a635f7,
# 2026-12-15 23:05:48 UTC): the same machine and data, but a fixed `[1,160,160,3]`
# backbone and one ONNX Runtime call per image. Kept only as a labelled "Before" table.
BEFORE = {
    "Python": {
        "total": 1.8075, "load_s": 0.1185, "inference_s": 0.3582,
        "train_s": 0.0244, "metrics_s": 0.0120,
    },
    "Telvax": {
        "total": 0.7730, "load_s": 0.1903, "inference_s": 0.4565,
        "train_s": 0.0218, "metrics_s": 0.0001,
    },
}


def check_python(python: Path) -> None:
    """Warn about a Python with no onnxruntime wheel (3.15+ at the time of writing)."""
    try:
        out = subprocess.check_output(
            [str(python), "-c", "import sys; print(sys.version_info[0], sys.version_info[1])"],
            text=True,
        )
        major, minor = (int(x) for x in out.split())
    except (OSError, subprocess.CalledProcessError, ValueError):
        return
    if (major, minor) >= (3, 15):
        print(
            f"warning: Python {major}.{minor} has no onnxruntime wheel yet; "
            "use `python3.12 -m venv .venv` and pass `--python .venv/bin/python`",
            file=sys.stderr,
        )


def machine_details(telvax: Path, python: Path) -> list[str]:
    details = [f"Date (UTC): {time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())}"]
    details.append(f"OS: {platform.platform()}")
    details.append(f"Kernel: {platform.release()}")
    cpu, arch = platform.processor() or "unknown", platform.machine()
    try:
        for line in subprocess.check_output(["lscpu"], text=True).splitlines():
            if line.startswith("Model name:"):
                cpu = line.split(":", 1)[1].strip()
            elif line.startswith("Architecture:"):
                arch = line.split(":", 1)[1].strip()
    except (OSError, subprocess.CalledProcessError):
        pass
    details.append(f"CPU: {cpu} ({arch}); {os.cpu_count()} logical cores")
    details.append(f"Python: {sys.version.split()[0]} ({python})")
    for mod in ("numpy", "PIL", "onnxruntime", "sklearn"):
        try:
            m = __import__(mod)
            details.append(f"  {mod}: {getattr(m, '__version__', '?')}")
        except ImportError:
            pass
    try:
        details.append(f"Telvax: {subprocess.check_output([str(telvax), '--version'], text=True).strip()} ({telvax})")
    except (OSError, subprocess.CalledProcessError):
        details.append(f"Telvax: {telvax}")
    try:
        import torch

        details.append(f"Backbone exported with torch {torch.__version__}, ONNX opset 13")
    except ImportError:
        details.append("Backbone exported with PyTorch, ONNX opset 13")
    return details


def run_once(cmd: list[str], result: Path) -> tuple[float, dict]:
    if result.exists():
        result.unlink()
    t0 = time.perf_counter()
    p = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True)
    elapsed = time.perf_counter() - t0
    if p.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)} failed ({p.returncode}):\n{p.stdout}\n{p.stderr}")
    if not result.exists():
        raise RuntimeError(f"{' '.join(cmd)} did not write {result}:\n{p.stdout}\n{p.stderr}")
    return elapsed, json.loads(result.read_text())


def compare(py: dict, tv: dict) -> tuple[bool, list[str]]:
    notes = []
    ok = True
    for key in ("labels", "predictions"):
        if py[key] != tv[key]:
            ok = False
            notes.append(f"{key} differs")
    for key in ("accuracy", "precision_macro", "recall_macro", "f1_macro"):
        if not abs(py[key] - tv[key]) <= 1e-9:
            ok = False
            notes.append(f"{key}: python {py[key]} vs telvax {tv[key]}")
    if py["classification_report"] != tv["classification_report"]:
        notes.append("classification_report text differs (see below)")
    if ok:
        n = len(py["predictions"])
        notes.append(f"{n}/{n} predictions and all four metrics identical")
    return ok, notes


def fmt(x: float) -> str:
    return f"{x:.4f}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--telvax", default=os.environ.get("TELVAX_BIN") or shutil.which("telvax") or "telvax")
    venv_python = str(Path(os.environ["VIRTUAL_ENV"]) / "bin" / "python") if os.environ.get("VIRTUAL_ENV") else (shutil.which("python") or sys.executable)
    ap.add_argument("--python", default=venv_python)
    ap.add_argument("--runs", type=int, default=5)
    args = ap.parse_args()
    telvax = Path(args.telvax).resolve()
    # Do not resolve symlinks: a venv `python` points at the system binary, which would lose
    # the venv's site-packages (numpy, onnxruntime, scikit-learn).
    python = Path(args.python).absolute()
    check_python(python)

    sides = {
        "Python": ([str(python), str(HERE / "baseline.py")], HERE / "baseline_result.json"),
        "Telvax": ([str(telvax), "run", "classify.tvx", "main"], HERE / "telvax_result.json"),
    }
    measured: dict[str, dict] = {}
    for name, (cmd, result) in sides.items():
        print(f"warm-up: {name}", flush=True)
        run_once(cmd, result)
        totals, stages = [], {s: [] for s in STAGES}
        for i in range(args.runs):
            elapsed, payload = run_once(cmd, result)
            totals.append(elapsed)
            for s in STAGES:
                stages[s].append(payload["stages_s"][s])
            print(f"  run {i + 1}/{args.runs}: {elapsed:.3f}s", flush=True)
        measured[name] = {"total": statistics.median(totals), "stages": {s: statistics.median(stages[s]) for s in STAGES}, "payload": payload}

    ok, notes = compare(measured["Python"]["payload"], measured["Telvax"]["payload"])
    header = "| Implementation | Total (s) | Image loading (s) | ONNX inference (s) | Head training (s) | Metrics (s) |"
    lines = [
        "# Benchmark: Python baseline vs Telvax (fruit classification)",
        "",
        "The same deterministic dataset and the same frozen ONNX backbone are used by both programs.",
        "One run of each side is discarded as a warm-up; the numbers below are the median of "
        f"{args.runs} end-to-end wall-clock runs, as measured by `benchmark.py`. The stage columns "
        "are the medians of the timers each program records itself, so they add up to less than the "
        "total (process startup and model loading are outside the stages).",
        "",
        *[f"- {d}" for d in machine_details(telvax, python)],
        "- Dataset: 50 train + 25 test PNGs, 5 classes, 200x200 source resized to 160x160",
        "- Backbone: frozen CNN stand-in for MobileNetV2, input `input:float32[batch,160,160,3]` "
        "(NHWC, as `std.image` produces), output `features:float32[batch,32]` (global average pooling); "
        "one ONNX Runtime call per split",
        "- Head: logistic regression / softmax, C=1.0, L-BFGS, at most 200 iterations",
        "",
        "## Results",
        "",
        header,
        "|" + "|".join(["---"] * 6) + "|",
    ]
    for name in ("Python", "Telvax"):
        m = measured[name]
        lines.append(
            f"| {name} | {fmt(m['total'])} | {fmt(m['stages']['load_s'])} | "
            f"{fmt(m['stages']['inference_s'])} | {fmt(m['stages']['train_s'])} | "
            f"{fmt(m['stages']['metrics_s'])} |"
        )
    speedup = measured["Python"]["total"] / measured["Telvax"]["total"]
    lines.append("")
    lines.append(f"Python / Telvax total-time ratio: **{speedup:.2f}x** (a ratio above 1 means Telvax is faster).")
    lines += [
        "",
        "## Before (pre-optimization)",
        "",
        "Measured on the same machine and data **before** the zero-copy tensor handoff and batch "
        "inference: the backbone then had a fixed `[1,160,160,3]` input and each side called ONNX "
        "Runtime once per image (commit 27a635f7, 2026-12-15 23:05:48 UTC). The numbers below are "
        "the earlier measurements, not estimates; the table above is the current run.",
        "",
        header,
        "|" + "|".join(["---"] * 6) + "|",
    ]
    for name in ("Python", "Telvax"):
        m = BEFORE[name]
        lines.append(
            f"| {name} | {fmt(m['total'])} | {fmt(m['load_s'])} | "
            f"{fmt(m['inference_s'])} | {fmt(m['train_s'])} | {fmt(m['metrics_s'])} |"
        )
    before_speedup = BEFORE["Python"]["total"] / BEFORE["Telvax"]["total"]
    lines += [
        "",
        f"Python / Telvax total-time ratio then: **{before_speedup:.2f}x**.",
        "",
        "## Correctness on the same data",
    ]
    lines.append("")
    lines.append(f"- Match: **{'yes' if ok else 'no'}**. {'; '.join(notes)}.")
    py_report = measured["Python"]["payload"]["classification_report"].strip()
    tv_report = measured["Telvax"]["payload"]["classification_report"].strip()
    if py_report != tv_report:
        lines += ["", "The `classification_report` strings differ:", "", "Python:", "```text", py_report, "```", "", "Telvax:", "```text", tv_report, "```"]
    lines += [
        "",
        "## Reproduce",
        "",
        "```sh",
        "source ~/.venvs/telvax-dev/bin/activate",
        "python prepare.py",
        f"python benchmark.py --telvax {telvax}",
        "```",
        "",
    ]
    (HERE / "BENCHMARK.md").write_text("\n".join(lines))
    (HERE / "benchmark_raw.json").write_text(json.dumps(measured, indent=2) + "\n")
    print(f"\n{'MATCH' if ok else 'MISMATCH'}: {'; '.join(notes)}")
    print("wrote BENCHMARK.md")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
