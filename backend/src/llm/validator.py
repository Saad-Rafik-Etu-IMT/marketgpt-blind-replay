"""Checks every LLM answer against the fact sheet it was given (tranche L1).

``validate`` separates two questions:

- ``valid``: the answer is usable. JSON object with the four keys, a decision,
  a probability consistent with it (when required), one to three supporting
  facts and at most one counter-fact, every cited fact present in the sheet
  with its value copied exactly, every number in an argument equal to the
  cited value, no date, ticker or uncited number.
- ``faithful`` (only when measured contributions are supplied): every
  supporting fact pushes the teacher's probability in the decided direction
  and every counter-fact pushes the other way.

An invalid answer falls back to the measured template; it is never repaired.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

from src.llm.facts import FactSheet

Mode = Literal["teacher", "outcome"]
KEYS = ("decision", "probability", "for", "against")
NUMBER = re.compile(r"[+-]?\d+(?:[.,]\d+)?%?")
YEAR = re.compile(r"\b(?:19|20)\d{2}\b")
TICKERS = frozenset(
    [
        "SPY",
        "QQQ",
        "IWM",
        "DIA",
        "XLF",
        "XLE",
        "XLK",
        "XLV",
        "XLU",
        "EFA",
        "EEM",
        "IEF",
        "TLT",
        "LQD",
        "GLD",
    ]
)
TOKEN = re.compile(r"\b[A-Z]{2,5}\b")
ALLOWED_UPPER = frozenset({"RSI"})
MONTHS = re.compile(
    r"\b(?:january|february|march|april|may|june|july|august|september|october|"
    r"november|december)\b",
    re.IGNORECASE,
)


@dataclass
class ValidationReport:
    valid: bool
    errors: list[str] = field(default_factory=list)
    answer: dict[str, Any] | None = None
    faithful: bool | None = None
    unfaithful: list[str] = field(default_factory=list)


def _parse(output: str | Mapping[str, Any]) -> tuple[dict[str, Any] | None, str]:
    if isinstance(output, Mapping):
        return dict(output), ""
    text = output.strip()
    try:
        value = json.loads(text)
    except json.JSONDecodeError as exc:
        return None, f"not JSON: {exc.msg}"
    if not isinstance(value, dict):
        return None, "not a JSON object"
    return value, ""


def _numbers(text: str) -> list[str]:
    return [n.replace(",", ".") for n in NUMBER.findall(text)]


def _same_number(found: str, value: str, label: str) -> bool:
    """The cited value (sign optional when the text gives none) or a number of the fact's label."""
    f, v = found.replace("%", "").lstrip("+"), value.replace("%", "").lstrip("+")
    if f == v or (not found.startswith(("+", "-")) and f == v.lstrip("-")):
        return True
    return found in _numbers(label)


def _check_item(
    item: Any, sheet: FactSheet, where: str, errors: list[str]
) -> str | None:
    if not isinstance(item, dict) or set(item) != {"fact", "value", "argument"}:
        errors.append(f"{where}: needs exactly fact, value and argument")
        return None
    fact_id, value, argument = item["fact"], item["value"], item["argument"]
    if not all(isinstance(v, str) for v in (fact_id, value, argument)):
        errors.append(f"{where}: fact, value and argument must be strings")
        return None
    try:
        fact = sheet.get(fact_id)
    except ValueError:
        errors.append(f"{where}: unknown fact {fact_id}")
        return None
    if value != fact.value:
        errors.append(f"{where}: {fact_id} value {value!r} differs from {fact.value!r}")
    if not argument.strip() or len(argument) > 240:
        errors.append(
            f"{where}: argument must be one sentence of at most 240 characters"
        )
    for number in _numbers(argument):
        if not _same_number(number, fact.value, fact.label):
            errors.append(
                f"{where}: number {number} is not the cited value {fact.value}"
            )
    if YEAR.search(argument) or MONTHS.search(argument):
        errors.append(f"{where}: mentions a date")
    for token in TOKEN.findall(argument):
        if token in TICKERS:
            errors.append(f"{where}: mentions the ticker {token}")
        elif token not in ALLOWED_UPPER:
            errors.append(f"{where}: mentions {token!r}, which is not a fact")
    return fact_id


def validate(
    output: str | Mapping[str, Any],
    sheet: FactSheet,
    mode: Mode = "teacher",
    contributions: Mapping[str, float] | None = None,
) -> ValidationReport:
    """Validate one answer; ``contributions`` maps fact id to the teacher's p(x) - p(x without it)."""
    answer, problem = _parse(output)
    if answer is None:
        return ValidationReport(False, [problem])
    errors: list[str] = []
    if set(answer) != set(KEYS):
        errors.append(f"keys must be exactly {KEYS}")
        return ValidationReport(False, errors, answer)
    decision = answer["decision"]
    if decision not in ("long", "flat"):
        errors.append("decision must be 'long' or 'flat'")
    p = answer["probability"]
    if mode == "teacher" or p is not None:
        if isinstance(p, bool) or not isinstance(p, int | float) or not 0 <= p <= 1:
            errors.append("probability must be a number between 0 and 1")
        elif decision in ("long", "flat") and (p >= 0.5) != (decision == "long"):
            errors.append(
                "probability and decision disagree (long iff probability >= 0.5)"
            )
    cited: dict[str, list[str]] = {"for": [], "against": []}
    for side, limits in (("for", (1, 3)), ("against", (0, 1))):
        items = answer[side]
        if not isinstance(items, list) or not limits[0] <= len(items) <= limits[1]:
            low, high = limits
            if not (mode == "outcome" and side == "for" and items == []):
                errors.append(f"'{side}' must list {low} to {high} facts")
            if not isinstance(items, list):
                continue
        for i, item in enumerate(items):
            fact_id = _check_item(item, sheet, f"{side}[{i}]", errors)
            if fact_id:
                cited[side].append(fact_id)
    every = cited["for"] + cited["against"]
    if len(every) != len(set(every)):
        errors.append("a fact is cited twice")
    report = ValidationReport(not errors, errors, answer)
    if contributions is not None and decision in ("long", "flat"):
        sign = 1.0 if decision == "long" else -1.0
        bad = [f for f in cited["for"] if sign * contributions.get(f, 0.0) <= 0] + [
            f for f in cited["against"] if sign * contributions.get(f, 0.0) >= 0
        ]
        report.faithful, report.unfaithful = not bad, bad
    return report
