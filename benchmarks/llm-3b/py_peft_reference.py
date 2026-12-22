#!/usr/bin/env python3
"""PyTorch + PEFT + bitsandbytes calibration arm for benchmarks/llm-3b/ (RFC 0054).

Requires an NVIDIA GPU with >= 24 GiB VRAM and torch, transformers, peft, bitsandbytes.
Never run on the CPU CI host; `run.sh` checks VRAM before invoking this script.
"""

import argparse
import hashlib
import json
import time

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments
import bitsandbytes as bnb


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True)
    p.add_argument("--train", required=True)
    p.add_argument("--eval", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(args.base)
    tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.base,
        quantization_config=bnb.BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        ),
        device_map="auto",
    )
    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(
        model,
        LoraConfig(
            r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        ),
    )
    train = load_dataset("json", data_files=args.train, split="train")
    valid = load_dataset("json", data_files=args.eval, split="train")

    def encode(ex):
        p_ids = tok(ex["prompt"], add_special_tokens=False).input_ids
        c_ids = tok(ex["completion"], add_special_tokens=False).input_ids + [tok.eos_token_id]
        ids = (p_ids + c_ids)[:512]
        labels = ([-100] * len(p_ids) + c_ids)[:512]
        return {"input_ids": ids, "labels": labels, "attention_mask": [1] * len(ids)}

    train = train.map(encode, remove_columns=train.column_names)
    valid = valid.map(encode, remove_columns=valid.column_names)

    def collate(rows):
        width = max(len(r["input_ids"]) for r in rows)
        pad = lambda key, fill: torch.tensor([r[key] + [fill] * (width - len(r[key])) for r in rows])
        return {"input_ids": pad("input_ids", tok.eos_token_id),
                "labels": pad("labels", -100),
                "attention_mask": pad("attention_mask", 0)}

    targs = TrainingArguments(
        output_dir=args.out + ".trainer", num_train_epochs=2, per_device_train_batch_size=4,
        gradient_accumulation_steps=4, learning_rate=2e-4, lr_scheduler_type="cosine",
        warmup_ratio=0.1, bf16=True, logging_steps=10, report_to="none", seed=args.seed,
    )
    t0 = time.time()
    trainer = Trainer(model=model, args=targs, train_dataset=train, eval_dataset=valid,
                      data_collator=collate)
    trainer.train()
    wall = time.time() - t0
    metrics = trainer.evaluate()
    result = {
        "arm": "pytorch-peft-reference",
        "command": f"python3 py_peft_reference.py --base {args.base} --train {args.train} --eval {args.eval}",
        "perplexity": float(torch.exp(torch.tensor(metrics["eval_loss"]))),
        "eval_loss": float(metrics["eval_loss"]),
        "training_wall_time_s": wall,
        "peak_vram_mib": torch.cuda.max_memory_allocated() / 1024**2,
        "seed": args.seed,
        "versions": {
            "python": __import__("sys").version.split()[0],
            "torch": torch.__version__,
            "peft": __import__("peft").__version__,
            "bitsandbytes": bnb.__version__,
        },
        "data_sha256": hashlib.sha256(open(args.eval, "rb").read()).hexdigest(),
    }
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
