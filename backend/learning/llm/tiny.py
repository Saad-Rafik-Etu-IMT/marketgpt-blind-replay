"""A miniature Llama (random weights, local tokenizer) to test the L2 scripts on CPU.

Same architecture class and chat template as Llama 3 8B Instruct, about 150 000
parameters instead of eight billion, and a byte-level BPE tokenizer
trained in a second on the prompts themselves. Nothing is downloaded. It
learns to copy answers it has seen; it is not a usable model.

    python learning/llm/tiny.py --data data/llm/teacher --out /tmp/tiny-llama
"""

from __future__ import annotations

import argparse
from pathlib import Path

from common import LLAMA3_TEMPLATE, SPECIAL_TOKENS, read_jsonl


def texts(folder: Path) -> list[str]:
    out = []
    for name in ("train.jsonl", "dev.jsonl", "eval.jsonl"):
        path = folder / name
        if path.exists():
            for row in read_jsonl(path):
                out.extend(m["content"] for m in row["messages"])
    return out


def build_tokenizer(corpus: list[str], vocab_size: int = 600):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    core = Tokenizer(models.BPE())
    core.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    core.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=list(SPECIAL_TOKENS),
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    core.train_from_iterator(corpus + ["user", "assistant", "system"], trainer)
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=core,
        bos_token="<|begin_of_text|>",
        eos_token="<|eot_id|>",
        pad_token="<|end_of_text|>",
    )
    tokenizer.chat_template = LLAMA3_TEMPLATE
    return tokenizer


def build_model(tokenizer, hidden: int = 64, layers: int = 2, seed: int = 0):
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(seed)
    config = LlamaConfig(
        vocab_size=len(tokenizer),
        hidden_size=hidden,
        intermediate_size=2 * hidden,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=2048,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
        tie_word_embeddings=False,
    )
    return LlamaForCausalLM(config)


def build(data: Path, out: Path, seed: int = 0) -> Path:
    tokenizer = build_tokenizer(texts(data))
    model = build_model(tokenizer, seed=seed)
    out.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(out)
    model.save_pretrained(out)
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    print(build(args.data, args.out, args.seed))


if __name__ == "__main__":
    main()
