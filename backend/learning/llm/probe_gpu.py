"""Hardware check before any long run (tranche L2). About 15 minutes with the 8B model.

Stage 1 (seconds): torch, CUDA, the selected GPU, bfloat16 support, and a 4-bit
bitsandbytes matmul on that GPU. Stage 2 (``--model``): load the model in 4 bit,
time a 50-token greedy generation, then run ``--steps`` QLoRA training steps
on real L1 examples and report the time per step and the peak memory.

    CUDA_VISIBLE_DEVICES=2 python learning/llm/probe_gpu.py \\
        --model meta-llama/Meta-Llama-3-8B-Instruct --data data/llm/teacher

The JSON summary ends with an estimate of the time per epoch.
"""

from __future__ import annotations

import argparse
import json
import time
import traceback
from pathlib import Path
from typing import Any

import torch
from common import (
    attach_lora,
    collate,
    encode_example,
    environment,
    load_model,
    load_tokenizer,
    peak_memory_gb,
    prompt_text,
    read_jsonl,
    resolve_device,
)


def stage_one(device: str) -> dict[str, Any]:
    report: dict[str, Any] = {"cuda_available": torch.cuda.is_available()}
    report |= environment(device)
    try:
        import bitsandbytes as bnb

        report["bitsandbytes"] = bnb.__version__
        if device.startswith("cuda"):
            layer = bnb.nn.Linear4bit(
                64, 64, compute_dtype=torch.float32, quant_type="nf4"
            )
            layer = layer.to(device)
            y = layer(torch.randn(2, 64, device=device))
            report["four_bit_matmul"] = bool(torch.isfinite(y).all())
    except Exception as exc:  # noqa: BLE001 - every failure is the answer here
        report["bitsandbytes_error"] = f"{type(exc).__name__}: {exc}"
    return report


def stage_two(args: argparse.Namespace, device: str) -> dict[str, Any]:
    report: dict[str, Any] = {}
    tokenizer = load_tokenizer(args.model)
    rows = read_jsonl(args.data / "train.jsonl")[: max(args.steps, 1) * args.grad_accum]
    examples = [
        e for r in rows if (e := encode_example(tokenizer, r["messages"], 2048))
    ]
    report["tokens_per_example"] = {
        "mean": round(sum(len(e.input_ids) for e in examples) / len(examples), 1),
        "max": max(len(e.input_ids) for e in examples),
        "answer_mean": round(
            sum(sum(t != -100 for t in e.labels) for e in examples) / len(examples), 1
        ),
    }
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    model = load_model(args.model, device, args.dtype, args.four_bit)
    report["load_seconds"] = round(time.perf_counter() - start, 1)
    report["memory_after_load_gb"] = peak_memory_gb(device)

    encoded = tokenizer(
        prompt_text(tokenizer, rows[0]["messages"]),
        return_tensors="pt",
        add_special_tokens=False,
    ).to(device)
    start = time.perf_counter()
    with torch.no_grad():
        out = model.generate(
            **encoded, max_new_tokens=50, min_new_tokens=50, do_sample=False
        )
    seconds = time.perf_counter() - start
    report["generation_tokens_per_second"] = round(50 / seconds, 2)
    report["generation_sample"] = tokenizer.decode(
        out[0, encoded["input_ids"].shape[1] :], skip_special_tokens=True
    )[:200]

    model.config.use_cache = False
    model = attach_lora(
        model, 16, 32, 0.05, args.four_bit, checkpointing=device != "cpu"
    )
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=2e-4)
    model.train()
    times = []
    for step in range(args.steps):
        start = time.perf_counter()
        for k in range(args.grad_accum):
            e = examples[(step * args.grad_accum + k) % len(examples)]
            batch = {
                key: v.to(device)
                for key, v in collate([e], tokenizer.pad_token_id).items()
            }
            (model(**batch).loss / args.grad_accum).backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        times.append(time.perf_counter() - start)
    report["seconds_per_optimizer_step"] = round(
        sum(times[1:] or times) / len(times[1:] or times), 2
    )
    report["peak_memory_gb"] = peak_memory_gb(device)
    report["estimated_minutes_per_epoch_1500_examples"] = round(
        report["seconds_per_optimizer_step"] * 1500 / args.grad_accum / 60, 1
    )
    return report


def main(argv: list[str] | None = None) -> dict[str, Any]:
    p = argparse.ArgumentParser(description="Check the GPU before fine-tuning.")
    p.add_argument("--device", default="auto")
    p.add_argument("--model", default=None, help="run stage 2 with this model")
    p.add_argument("--data", type=Path, default=Path("data/llm/teacher"))
    p.add_argument(
        "--dtype", default="float32", choices=("float32", "float16", "bfloat16")
    )
    p.add_argument("--no-four-bit", dest="four_bit", action="store_false")
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--grad-accum", type=int, default=8)
    args = p.parse_args(argv)
    device = resolve_device(args.device)
    if device == "cpu":
        args.four_bit = False
    report = {"stage_one": stage_one(device)}
    if args.model:
        try:
            report["stage_two"] = stage_two(args, device)
        except Exception as exc:  # noqa: BLE001
            report["stage_two_error"] = f"{type(exc).__name__}: {exc}"
            report["traceback"] = traceback.format_exc(limit=5)
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    main()
