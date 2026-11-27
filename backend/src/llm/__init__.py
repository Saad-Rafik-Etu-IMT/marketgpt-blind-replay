"""Decision-and-argument LLM: fact sheets, prompts, datasets and validation (tranche L1).

See ``docs/llm.md``. Pure NumPy and standard library; the fine-tuning
dependencies (torch, transformers, peft) are only needed in tranche L2.
"""

from src.llm.facts import (
    FACT_FEATURES,
    FACT_IDS,
    FACTS,
    FactSheet,
    PercentileReference,
    fact_sheets,
)
from src.llm.prompts import PROMPT_VERSION, SYSTEM, messages
from src.llm.validator import ValidationReport, validate

__all__ = [
    "FACTS",
    "FACT_FEATURES",
    "FACT_IDS",
    "PROMPT_VERSION",
    "SYSTEM",
    "FactSheet",
    "PercentileReference",
    "ValidationReport",
    "fact_sheets",
    "messages",
    "validate",
]
