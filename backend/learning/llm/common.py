"""Shared pieces of the L2 scripts: data, chat template, tokenization, model loading.

Needs the optional ``llm`` dependencies (torch, transformers, peft; bitsandbytes
for 4-bit loading). Run the scripts from ``backend/`` so ``src`` is importable:

    python learning/llm/finetune.py --help
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

BACKEND = Path(__file__).resolve().parents[2]
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

import torch  # noqa: E402

BASE_MODEL = "meta-llama/Meta-Llama-3-8B-Instruct"
ADAPTER_NAME = "Llama-3-MarketGPT-decision-lora"
LICENSE_NOTE = (
    "Built with Meta Llama 3. Base model under the Meta Llama 3 Community License; "
    "the adapter is a derivative and stays local (never committed)."
)
LORA_TARGETS = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)

# Llama 3 Instruct chat template (same text as the official tokenizer_config.json).
LLAMA3_TEMPLATE = (
    "{% set loop_messages = messages %}{% for message in loop_messages %}"
    "{% set content = '<|start_header_id|>' + message['role'] + '<|end_header_id|>\n\n'"
    " + message['content'] | trim + '<|eot_id|>' %}"
    "{% if loop.index0 == 0 %}{% set content = bos_token + content %}{% endif %}"
    "{{ content }}{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|start_header_id|>assistant<|end_header_id|>\n\n' }}"
    "{% endif %}"
)
SPECIAL_TOKENS = (
    "<|begin_of_text|>",
    "<|end_of_text|>",
    "<|start_header_id|>",
    "<|end_header_id|>",
    "<|eot_id|>",
)


# ------------------------------------------------------------------------ data
def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@dataclass
class Encoded:
    input_ids: list[int]
    labels: list[int]


def prompt_text(tokenizer, messages: list[dict[str, str]]) -> str:
    return tokenizer.apply_chat_template(
        messages[:2], tokenize=False, add_generation_prompt=True
    )


def encode_example(
    tokenizer, messages: list[dict[str, str]], max_length: int
) -> Encoded | None:
    """Token ids of the whole conversation; labels are -100 except on the answer and its <|eot_id|>.

    Returns None when the conversation is longer than ``max_length``: the answer
    is never truncated, the example is dropped and counted by the caller.
    """
    prompt = tokenizer(prompt_text(tokenizer, messages), add_special_tokens=False)[
        "input_ids"
    ]
    full_text = tokenizer.apply_chat_template(messages, tokenize=False)
    full = tokenizer(full_text, add_special_tokens=False)["input_ids"]
    if full[: len(prompt)] != prompt:
        raise ValueError(
            "the chat template does not extend the prompt; check the tokenizer"
        )
    if len(full) > max_length:
        return None
    return Encoded(full, [-100] * len(prompt) + full[len(prompt) :])


def collate(batch: list[Encoded], pad_id: int) -> dict[str, torch.Tensor]:
    """Right padding for training; padded positions are masked and ignored by the loss."""
    width = max(len(e.input_ids) for e in batch)
    ids = torch.full((len(batch), width), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), width), -100, dtype=torch.long)
    mask = torch.zeros((len(batch), width), dtype=torch.long)
    for i, e in enumerate(batch):
        n = len(e.input_ids)
        ids[i, :n] = torch.tensor(e.input_ids)
        labels[i, :n] = torch.tensor(e.labels)
        mask[i, :n] = 1
    return {"input_ids": ids, "attention_mask": mask, "labels": labels}


# ----------------------------------------------------------------------- model
def dtype_of(name: str) -> torch.dtype:
    return {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }[name]


def resolve_device(name: str) -> str:
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but not available")
    return name


def load_tokenizer(model: str):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model)
    if tokenizer.chat_template is None:
        tokenizer.chat_template = LLAMA3_TEMPLATE
    if tokenizer.pad_token is None:
        # Llama 3 has no pad token; padded positions are masked, so any id works.
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_model(model: str, device: str, dtype: str = "float32", four_bit: bool = False):
    """Base model on ``device``; ``four_bit`` loads NF4 weights with bitsandbytes (QLoRA)."""
    from transformers import AutoModelForCausalLM

    kwargs: dict[str, Any] = {"dtype": dtype_of(dtype)}
    if four_bit:
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype_of(dtype),
        )
        kwargs["device_map"] = {"": torch.device(device).index or 0}
    try:
        loaded = AutoModelForCausalLM.from_pretrained(model, **kwargs)
    except TypeError:  # transformers < 4.56 names the argument torch_dtype
        kwargs["torch_dtype"] = kwargs.pop("dtype")
        loaded = AutoModelForCausalLM.from_pretrained(model, **kwargs)
    if not four_bit:
        loaded.to(device)
    return loaded


def attach_lora(
    model, r: int, alpha: int, dropout: float, four_bit: bool, checkpointing: bool
):
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    if four_bit:
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=checkpointing
        )
    elif checkpointing:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    present = {name.split(".")[-1] for name, _ in model.named_modules()}
    config = LoraConfig(
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        target_modules=[t for t in LORA_TARGETS if t in present],
        bias="none",
        task_type="CAUSAL_LM",
    )
    return get_peft_model(model, config)


def load_for_inference(
    model: str, adapter: str | None, device: str, dtype: str, four_bit: bool
):
    base = load_model(model, device, dtype, four_bit)
    if adapter:
        from peft import PeftModel

        base = PeftModel.from_pretrained(base, adapter)
    base.eval()
    return base


def trainable_parameters(model) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, total


# ---------------------------------------------------------------- environment
def environment(device: str) -> dict[str, Any]:
    import transformers

    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "device": device,
    }
    try:
        import peft

        info["peft"] = peft.__version__
    except ImportError:  # pragma: no cover - peft is required by the scripts
        pass
    if device.startswith("cuda"):
        index = torch.device(device).index or 0
        props = torch.cuda.get_device_properties(index)
        info |= {
            "gpu": props.name,
            "capability": f"{props.major}.{props.minor}",
            "gpu_memory_gb": round(props.total_memory / 2**30, 1),
            "bf16_supported": bool(torch.cuda.is_bf16_supported()),
        }
    return info


def peak_memory_gb(device: str) -> float | None:
    if device.startswith("cuda"):
        return round(torch.cuda.max_memory_allocated() / 2**30, 2)
    return None


class Timer:
    def __enter__(self) -> Timer:
        self.start = time.perf_counter()
        return self

    def __exit__(self, *_: object) -> None:
        self.seconds = time.perf_counter() - self.start
