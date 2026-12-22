# `benchmarks/llm-3b/` — reproducible 3B validation harness (RFC 0054, #629 / #630)

**Status: specification and CPU dry-run harness only.** No 3B checkpoint, 3B training run,
VRAM, latency or PyTorch+PEFT parity numbers are claimed here. The Linux ARM CI host
(2 vCPU, 11 GiB RAM, no GPU) runs only the tiny-model dry run; the real four-arm run is a
manual/scheduled job on an NVIDIA GPU with >= 24 GB VRAM (RFC 0049 / #621, #630).

## Four arms

All arms share the same seed, tokenizer, train/eval splits, `max_seq_len`, optimizer and LR
schedule recorded in `manifest.json`. No eval prompt may occur in train (verified by SHA-256).

| arm | description |
|---|---|
| `base` | unmodified Qwen 2.5 3B / Llama 3.2 3B checkpoint, eval only |
| `lora-bf16` | BF16 base + LoRA `r=16, alpha=32, dropout=0.05` (RFC 0053) |
| `qlora-nf4` | NF4 block-64 + double quantization + BF16 compute + LoRA (RFC 0053) |
| `pytorch-peft-reference` | PyTorch + PEFT + bitsandbytes LoRA on the same seed/data |

## Metrics recorded per arm

Held-out perplexity, exact-match/accuracy on labeled prompts, qualitative samples on a fixed
prompt set, latency p50/p95, TTFT, tokens/s, peak VRAM (`nvidia-smi` sampled every 100 ms during
training and generation), training wall time, FLOPs/token (`6 * active_params` for a training
step, `2 * active_params` for generation), exact commands, hardware/software versions
(GPU, driver, CUDA, Telvax commit, Python/PyTorch/PEFT versions), and model/dataset URLs with
SHA-256 checksums.

## Running on the GPU validation host

```bash
# 1. Download Qwen/Qwen2.5-3B (or meta-llama/Llama-3.2-3B) and record checksums in manifest.json.
# 2. Prepare strictly separated train.jsonl and eval.jsonl and record their SHA-256 in manifest.json.
MODEL_DIR=/path/to/Qwen2.5-3B TRAIN_JSONL=/path/to/train.jsonl EVAL_JSONL=/path/to/eval.jsonl \
  OUT_DIR=results/2026-12-22 ./benchmarks/llm-3b/run.sh
```

`run.sh` refuses to start unless `nvidia-smi` reports >= 24 GiB VRAM. It invokes `telvax finetune`
and `telvax eval` for the Telvax arms and `py_peft_reference.py` for the PyTorch+PEFT arm, then
validates each results JSON with `validate_results.py`.

## CPU dry run

`cargo test -p telvax_cli --test tools finetune_and_eval_and_benchmark_dry_run_on_tiny_cpu_fixture`
executes all four arm configurations on the tiny synthetic Qwen2 fixture (F32/BF16 base, LoRA,
QLoRA, reference formula), writes `manifest.json` with checksums and a results JSON, and
validates the report schema. No GPU or 3B metrics are asserted.
