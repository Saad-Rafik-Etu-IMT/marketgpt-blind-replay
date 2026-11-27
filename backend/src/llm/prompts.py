"""Chat messages and answer format for the decision-and-argument task (tranche L1).

Messages are plain role/content dictionaries; the Llama 3 chat template is
applied by the tokenizer at training time (tranche L2).
"""

from __future__ import annotations

import json
from typing import Any

from src.llm.facts import FactSheet

PROMPT_VERSION = "decision-v1"

SYSTEM = (
    "You are a cautious trading assistant in an educational simulation. "
    "You see ten facts about one anonymous asset, computed only from past prices "
    "and volumes. Decide whether to be long or flat for the next session and "
    "justify the decision using only the facts given. "
    "Answer with one JSON object and nothing else:\n"
    '{"decision": "long" or "flat", "probability": probability of a rise between 0 and 1 '
    'or null, "for": [{"fact": id, "value": value exactly as given, "argument": one '
    'sentence}], "against": [{"fact": id, "value": value exactly as given, "argument": '
    "one sentence}]}\n"
    'Cite one to three facts in "for" and at most one in "against". '
    "Every number in an argument must be the cited value. "
    "Never mention a date, a company, a ticker or any information not in the facts."
)


def user_message(sheet: FactSheet) -> str:
    return "Facts:\n" + sheet.render() + "\nDecision?"


def messages(sheet: FactSheet, answer: dict[str, Any] | None = None) -> list[dict]:
    out = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": user_message(sheet)},
    ]
    if answer is not None:
        out.append({"role": "assistant", "content": dump_answer(answer)})
    return out


def dump_answer(answer: dict[str, Any]) -> str:
    """Compact, key-ordered JSON so every target has the same shape."""
    ordered = {k: answer[k] for k in ("decision", "probability", "for", "against")}
    return json.dumps(ordered, ensure_ascii=False, separators=(", ", ": "))
