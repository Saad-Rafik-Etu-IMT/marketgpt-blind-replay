"""LoRA / QLoRA fine-tuning of Llama 3 8B Instruct on the L1 dataset (tranche L2).

The loss is the mean cross-entropy over answer tokens only (prompt tokens are
masked). The base model stays frozen; only LoRA matrices are trained. The
adapter with the lowest dev loss is kept. Nothing reads the eval rows.

Tesla M40 (Maxwell, no bfloat16), from backend/:

    CUDA_VISIBLE_DEVICES=2 python learning/llm/finetune.py \\
        --data data/llm/teacher --out data/llm/runs/teacher-r16 --four-bit

CPU check with the miniature model:

    python learning/llm/tiny.py --data data/llm/teacher --out /tmp/tiny
    python learning/llm/finetune.py --model /tmp/tiny --data data/llm/teacher \\
        --out /tmp/run --max-steps 20 --limit 64
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from common import (
    ADAPTER_NAME,
    BASE_MODEL,
    LICENSE_NOTE,
    Encoded,
    attach_lora,
    collate,
    encode_example,
    environment,
    load_model,
    load_tokenizer,
    peak_memory_gb,
    read_jsonl,
    resolve_device,
    sha256_file,
    trainable_parameters,
)


def parse(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="LoRA/QLoRA fine-tuning on the L1 dataset.")
    p.add_argument("--model", default=BASE_MODEL)
    p.add_argument(
        "--data", type=Path, required=True, help="L1 folder with train/dev.jsonl"
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="auto")
    p.add_argument(
        "--dtype", default="float32", choices=("float32", "float16", "bfloat16")
    )
    p.add_argument("--four-bit", action="store_true", help="QLoRA: NF4 base weights")
    p.add_argument("--no-checkpointing", action="store_true")
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--warmup", type=float, default=0.03, help="fraction of steps")
    p.add_argument("--floor", type=float, default=0.1, help="final lr / initial lr")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--max-length", type=int, default=768)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--eval-every", type=int, default=50, help="optimizer steps")
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--max-minutes", type=float, default=None)
    p.add_argument(
        "--limit", type=int, default=None, help="use the first N train/dev rows"
    )
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args(argv)


def encode_all(
    tokenizer, rows: list[dict[str, Any]], max_length: int
) -> tuple[list[Encoded], int]:
    kept, dropped = [], 0
    for row in rows:
        e = encode_example(tokenizer, row["messages"], max_length)
        if e is None:
            dropped += 1
        else:
            kept.append(e)
    return kept, dropped


def lr_factor(step: int, total: int, warmup: float, floor: float) -> float:
    """Linear warm-up, then cosine decay from 1 to ``floor``."""
    warm = max(1, int(total * warmup))
    if step < warm:
        return (step + 1) / warm
    progress = min(1.0, (step - warm) / max(1, total - warm))
    return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * progress))


@torch.no_grad()
def dev_loss(
    model, examples: list[Encoded], pad_id: int, device: str, batch_size: int
) -> float:
    model.eval()
    total, tokens = 0.0, 0
    for i in range(0, len(examples), batch_size):
        batch = {
            k: v.to(device)
            for k, v in collate(examples[i : i + batch_size], pad_id).items()
        }
        logits = model(
            input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]
        ).logits
        shift_logits, shift_labels = logits[:, :-1].float(), batch["labels"][:, 1:]
        loss = torch.nn.functional.cross_entropy(
            shift_logits.reshape(-1, shift_logits.size(-1)),
            shift_labels.reshape(-1),
            ignore_index=-100,
            reduction="sum",
        )
        total += float(loss)
        tokens += int((shift_labels != -100).sum())
    model.train()
    return total / max(1, tokens)


def run(args: argparse.Namespace) -> dict[str, Any]:
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    tokenizer = load_tokenizer(args.model)
    train_rows = read_jsonl(args.data / "train.jsonl")[: args.limit]
    dev_rows = read_jsonl(args.data / "dev.jsonl")[: args.limit]
    train_set, train_dropped = encode_all(tokenizer, train_rows, args.max_length)
    dev_set, dev_dropped = encode_all(tokenizer, dev_rows, args.max_length)
    if not train_set or not dev_set:
        raise SystemExit("no example fits --max-length")

    model = load_model(args.model, device, args.dtype, args.four_bit)
    model.config.use_cache = False
    model = attach_lora(
        model,
        args.lora_r,
        args.lora_alpha,
        args.lora_dropout,
        args.four_bit,
        checkpointing=not args.no_checkpointing and device != "cpu",
    )
    trainable, total_params = trainable_parameters(model)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)

    per_epoch = math.ceil(len(train_set) / (args.batch_size * args.grad_accum))
    total_steps = args.max_steps or per_epoch * args.epochs
    pad_id = tokenizer.pad_token_id
    args.out.mkdir(parents=True, exist_ok=True)
    adapter_dir = args.out / "adapter"

    history: list[dict[str, Any]] = []
    best = math.inf
    best_step = 0
    step = micro = 0
    stop = None
    model.train()
    start_time = time.perf_counter()
    initial = dev_loss(model, dev_set, pad_id, device, args.batch_size)
    history.append({"step": 0, "dev_loss": initial})
    print(json.dumps(history[-1]), flush=True)
    running, running_tokens = 0.0, 0
    while stop is None:
        order = list(range(len(train_set)))
        random.shuffle(order)
        for start in range(0, len(order), args.batch_size):
            batch = collate(
                [train_set[i] for i in order[start : start + args.batch_size]], pad_id
            )
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            (out.loss / args.grad_accum).backward()
            n_tokens = int((batch["labels"][:, 1:] != -100).sum())
            running += out.loss.item() * n_tokens
            running_tokens += n_tokens
            micro += 1
            if micro % args.grad_accum:
                continue
            for group in optimizer.param_groups:
                group["lr"] = args.lr * lr_factor(
                    step, total_steps, args.warmup, args.floor
                )
            norm = torch.nn.utils.clip_grad_norm_(params, args.clip)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            if not math.isfinite(float(norm)):
                stop = "diverged"
                break
            last = step >= total_steps
            elapsed = (time.perf_counter() - start_time) / 60
            if args.max_minutes and elapsed >= args.max_minutes:
                stop, last = "time budget", True
            if step % args.eval_every == 0 or last:
                loss = dev_loss(model, dev_set, pad_id, device, args.batch_size)
                record = {
                    "step": step,
                    "epoch": round(micro * args.batch_size / len(train_set), 3),
                    "train_loss": running / max(1, running_tokens),
                    "dev_loss": loss,
                    "lr": optimizer.param_groups[0]["lr"],
                    "grad_norm": float(norm),
                    "minutes": round(elapsed, 2),
                    "peak_memory_gb": peak_memory_gb(device),
                }
                running, running_tokens = 0.0, 0
                if loss < best:
                    best, best_step = loss, step
                    model.save_pretrained(adapter_dir)
                    record["saved"] = True
                history.append(record)
                print(json.dumps(record), flush=True)
            if last:
                stop = stop or "max steps"
                break

    minutes = (time.perf_counter() - start_time) / 60
    if best_step == 0:
        model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    data_manifest = args.data / "manifest.json"
    manifest = {
        "name": ADAPTER_NAME,
        "license": LICENSE_NOTE,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "base_model": args.model,
        "data": str(args.data),
        "data_manifest_sha256": (
            sha256_file(data_manifest) if data_manifest.exists() else None
        ),
        "train_sha256": sha256_file(args.data / "train.jsonl"),
        "config": {
            k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()
        },
        "examples": {
            "train": len(train_set),
            "dev": len(dev_set),
            "dropped_too_long": train_dropped + dev_dropped,
        },
        "parameters": {"trainable": trainable, "total": total_params},
        "steps": step,
        "best_step": best_step,
        "best_dev_loss": best if math.isfinite(best) else initial,
        "initial_dev_loss": initial,
        "stopped": stop,
        "minutes": round(minutes, 2),
        "environment": environment(device),
        "peak_memory_gb": peak_memory_gb(device),
        "history": history,
    }
    (args.out / "train_manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def main(argv: list[str] | None = None) -> None:
    manifest = run(parse(argv))
    print(
        json.dumps(
            {k: manifest[k] for k in ("steps", "best_step", "best_dev_loss", "stopped")}
        )
    )


if __name__ == "__main__":
    main()
