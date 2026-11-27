"""Greedy generation on the L1 eval rows, with optional counterfactual variants (tranche L2).

For every eval row the script writes one ``base`` answer. With
``--counterfactual N`` the first N rows also get two short variants, each with
one fact replaced by its inner-training median (the text counterpart of the
teacher's occlusion): the fact the teacher relies on most (``occlude-top``) and
the one it relies on least (``occlude-low``). Variants only need the decision
and probability, so they are cut after ``--variant-tokens`` tokens.

Output is appended line by line; a rerun skips what is already written, so a
long run on a shared GPU can be interrupted and resumed.

    CUDA_VISIBLE_DEVICES=2 python learning/llm/generate.py --four-bit \\
        --adapter data/llm/runs/teacher-r16/adapter --data data/llm/teacher \\
        --out data/llm/runs/teacher-r16/generations.jsonl --counterfactual 100

Without ``--adapter`` it scores the base model (zero-shot reference).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
from common import (
    BASE_MODEL,
    load_for_inference,
    load_tokenizer,
    prompt_text,
    read_jsonl,
    resolve_device,
)

from src.llm.facts import FactSheet
from src.llm.prompts import messages


def parse(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate answers for the L1 eval rows.")
    p.add_argument("--model", default=BASE_MODEL)
    p.add_argument("--adapter", default=None)
    p.add_argument(
        "--data", type=Path, required=True, help="L1 folder (eval.jsonl, manifest.json)"
    )
    p.add_argument("--split", default="eval", choices=("eval", "dev", "train"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="auto")
    p.add_argument(
        "--dtype", default="float32", choices=("float32", "float16", "bfloat16")
    )
    p.add_argument("--four-bit", action="store_true")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--counterfactual", type=int, default=0)
    p.add_argument("--max-new-tokens", type=int, default=320)
    p.add_argument("--variant-tokens", type=int, default=24)
    p.add_argument("--batch-size", type=int, default=4)
    return p.parse_args(argv)


def jobs(
    rows: list[dict[str, Any]], neutral: dict, counterfactual: int
) -> list[dict[str, Any]]:
    """Base prompt for every row, two occlusion variants for the first ``counterfactual`` rows."""
    out = []
    for k, row in enumerate(rows):
        out.append(
            {
                "id": row["id"],
                "variant": "base",
                "occluded": None,
                "messages": row["messages"][:2],
            }
        )
        if k >= counterfactual:
            continue
        contributions = row["meta"]["contributions"]
        ranked = sorted(contributions, key=lambda f: abs(contributions[f]))
        sheet = FactSheet.from_dict(row["meta"]["facts"])
        for variant, fact in (("occlude-top", ranked[-1]), ("occlude-low", ranked[0])):
            out.append(
                {
                    "id": row["id"],
                    "variant": variant,
                    "occluded": fact,
                    "messages": messages(sheet.occlude(fact, neutral)),
                }
            )
    return out


def done(path: Path) -> set[tuple[str, str]]:
    if not path.exists():
        return set()
    return {(r["id"], r["variant"]) for r in read_jsonl(path)}


@torch.no_grad()
def generate_batch(
    model, tokenizer, batch, device: str, max_new_tokens: int
) -> list[dict]:
    tokenizer.padding_side = "left"
    texts = [prompt_text(tokenizer, job["messages"]) for job in batch]
    encoded = tokenizer(
        texts, return_tensors="pt", padding=True, add_special_tokens=False
    )
    encoded = {k: v.to(device) for k, v in encoded.items()}
    stops = [tokenizer.convert_tokens_to_ids("<|eot_id|>"), tokenizer.eos_token_id]
    start = time.perf_counter()
    output = model.generate(
        **encoded,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        eos_token_id=[s for s in stops if s is not None],
        pad_token_id=tokenizer.pad_token_id,
    )
    seconds = time.perf_counter() - start
    width = encoded["input_ids"].shape[1]
    results = []
    for job, ids in zip(batch, output[:, width:], strict=True):
        text = tokenizer.decode(ids, skip_special_tokens=True).strip()
        new = int((ids != tokenizer.pad_token_id).sum())
        results.append(
            {
                "id": job["id"],
                "variant": job["variant"],
                "occluded": job["occluded"],
                "text": text,
                "new_tokens": new,
                "seconds": round(seconds / len(batch), 3),
            }
        )
    return results


def run(args: argparse.Namespace) -> int:
    device = resolve_device(args.device)
    rows = read_jsonl(args.data / f"{args.split}.jsonl")[: args.limit]
    neutral = json.loads((args.data / "manifest.json").read_text())["neutral_facts"]
    todo = [
        j
        for j in jobs(rows, neutral, args.counterfactual)
        if (j["id"], j["variant"]) not in done(args.out)
    ]
    if not todo:
        return 0
    tokenizer = load_tokenizer(args.adapter or args.model)
    model = load_for_inference(
        args.model, args.adapter, device, args.dtype, args.four_bit
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    for variant_kind in ("base", "occlude"):
        group = [j for j in todo if j["variant"].startswith(variant_kind)]
        limit = args.max_new_tokens if variant_kind == "base" else args.variant_tokens
        for i in range(0, len(group), args.batch_size):
            results = generate_batch(
                model, tokenizer, group[i : i + args.batch_size], device, limit
            )
            with args.out.open("a", encoding="utf-8") as handle:
                for r in results:
                    handle.write(json.dumps(r, ensure_ascii=False) + "\n")
            written += len(results)
            print(f"{written}/{len(todo)}", file=sys.stderr, flush=True)
    return written


def main(argv: list[str] | None = None) -> None:
    print(run(parse(argv)), "answers written")


if __name__ == "__main__":
    main()
