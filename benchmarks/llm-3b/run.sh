#!/usr/bin/env bash
# Manual GPU validation job for benchmarks/llm-3b/ (RFC 0054, #629 / #630).
# Never a CI gate: the Linux ARM CI host has no GPU and only runs the tiny CPU dry run.
set -euo pipefail

: "${MODEL_DIR:?set MODEL_DIR to a Qwen2.5-3B / Llama-3.2-3B HF checkpoint}"
: "${TRAIN_JSONL:?set TRAIN_JSONL to the train split}"
: "${EVAL_JSONL:?set EVAL_JSONL to the eval split}"
: "${OUT_DIR:?set OUT_DIR to a results directory}"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TELVAX="${TELVAX_BIN:-telvax}"

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "refusing to run: nvidia-smi not found; CPU host runs only the tiny dry run" >&2
  exit 2
fi
VRAM_MIB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)"
if [ "${VRAM_MIB:-0}" -lt 24576 ]; then
  echo "refusing to run: ${VRAM_MIB} MiB VRAM < 24 GiB required for LoRA BF16" >&2
  exit 2
fi

mkdir -p "$OUT_DIR"
COMMIT="$(git -C "$ROOT" rev-parse --short HEAD)"
MODEL_SHA="$(sha256sum "$MODEL_DIR/config.json" | cut -d' ' -f1)"
TRAIN_SHA="$(sha256sum "$TRAIN_JSONL" | cut -d' ' -f1)"
EVAL_SHA="$(sha256sum "$EVAL_JSONL" | cut -d' ' -f1)"
cat > "$OUT_DIR/manifest.json" <<EOF
{
  "format": "telvax-llm-3b-benchmark-run",
  "telvax_commit": "$COMMIT",
  "gpu": "$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -1)",
  "vram_mib": $VRAM_MIB,
  "model_dir": "$MODEL_DIR",
  "model_config_sha256": "$MODEL_SHA",
  "train_sha256": "$TRAIN_SHA",
  "eval_sha256": "$EVAL_SHA",
  "seed": 0,
  "max_seq_len": 512,
  "arms": ["base", "lora-bf16", "qlora-nf4", "pytorch-peft-reference"]
}
EOF

# Sample peak VRAM every 100 ms while a command runs.
sample_vram() {
  local log="$1"; shift
  ( while true; do
      nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits >> "$log" 2>/dev/null || true
      sleep 0.1
    done ) &
  local sampler=$!
  "$@"
  local status=$?
  kill "$sampler" 2>/dev/null || true
  wait "$sampler" 2>/dev/null || true
  return "$status"
}

# Arm 1: base (eval only).
sample_vram "$OUT_DIR/base.vram" "$TELVAX" eval --base "$MODEL_DIR" --data "$EVAL_JSONL" \
  --batch-size 4 --warmup 3 --runs 20 --out "$OUT_DIR/base.json"

# Arm 2: LoRA BF16.
sample_vram "$OUT_DIR/lora-bf16.vram" "$TELVAX" finetune --base "$MODEL_DIR" --data "$TRAIN_JSONL" \
  --lora r=16,alpha=32,dropout=0.05 --epochs 2 --lr 2e-4 --batch-size 4 --grad-accum 4 \
  --max-seq-len 512 --seed 0 --out "$OUT_DIR/lora-bf16"
sample_vram "$OUT_DIR/lora-bf16-eval.vram" "$TELVAX" eval --base "$MODEL_DIR" \
  --adapter "$OUT_DIR/lora-bf16" --data "$EVAL_JSONL" --batch-size 4 --warmup 3 --runs 20 \
  --out "$OUT_DIR/lora-bf16.json"

# Arm 3: QLoRA NF4.
sample_vram "$OUT_DIR/qlora-nf4.vram" "$TELVAX" finetune --base "$MODEL_DIR" --data "$TRAIN_JSONL" \
  --quantize nf4 --lora r=16,alpha=32,dropout=0.05 --epochs 2 --lr 2e-4 --batch-size 4 \
  --grad-accum 4 --max-seq-len 512 --seed 0 --out "$OUT_DIR/qlora-nf4"
sample_vram "$OUT_DIR/qlora-nf4-eval.vram" "$TELVAX" eval --base "$MODEL_DIR" --quantize nf4 \
  --adapter "$OUT_DIR/qlora-nf4" --data "$EVAL_JSONL" --batch-size 4 --warmup 3 --runs 20 \
  --out "$OUT_DIR/qlora-nf4.json"

# Arm 4: PyTorch + PEFT + bitsandbytes reference.
sample_vram "$OUT_DIR/pytorch-peft-reference.vram" python3 "$ROOT/py_peft_reference.py" \
  --base "$MODEL_DIR" --train "$TRAIN_JSONL" --eval "$EVAL_JSONL" --out "$OUT_DIR/pytorch-peft-reference.json"

python3 "$ROOT/validate_results.py" "$OUT_DIR"
