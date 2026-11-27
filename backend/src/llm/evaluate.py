"""Scores LLM generations on the L1 eval rows (tranche L2). Pure NumPy; no model needed.

Four blocks:

- **validity**: share of answers the validator accepts, and why the others fail;
- **teacher fidelity** (teacher mode): same decision as the teacher, probability
  error, cited facts versus the teacher's, faithful citations;
- **decisions**: accuracy and log loss against the realized direction, compared
  with the class frequency, always-long and the teacher on the same rows by a
  paired date-block bootstrap (T7). An invalid answer counts as the fallback
  (class frequency, always long), as it would in the application;
- **counterfactual sensitivity**: when the fact the teacher relies on most is
  replaced by its median, does the LLM's probability move more than when the
  least-used fact is replaced, and in the teacher's direction?

    python -m src.llm.evaluate --data data/llm/teacher \\
        --generations data/llm/runs/teacher-r16/generations.jsonl --out report.json
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from src.evaluation.stats import paired_difference
from src.llm.facts import FactSheet
from src.llm.validator import Mode, validate

CATEGORIES = (
    ("not JSON", "not JSON"),
    ("not a JSON object", "not JSON"),
    ("keys must be", "wrong keys"),
    ("decision must be", "decision"),
    ("probability", "probability"),
    ("must list", "number of citations"),
    ("needs exactly", "citation shape"),
    ("must be strings", "citation shape"),
    ("unknown fact", "unknown fact"),
    ("differs from", "value not copied"),
    ("number ", "invented number"),
    ("mentions a date", "date"),
    ("ticker", "ticker or name"),
    ("which is not a fact", "ticker or name"),
    ("one sentence", "argument length"),
    ("cited twice", "duplicate citation"),
)
DECISION = re.compile(r'"decision"\s*:\s*"(long|flat)"')
PROBABILITY = re.compile(r'"probability"\s*:\s*(null|[01](?:\.\d+)?)')
EPS = 1e-3
BLOCK = 10


def category(error: str) -> str:
    for needle, name in CATEGORIES:
        if needle in error:
            return name
    return "other"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def head(text: str) -> tuple[str | None, float | None]:
    """Decision and probability from the start of an answer, even a truncated one."""
    d, p = DECISION.search(text), PROBABILITY.search(text)
    prob = None if p is None or p.group(1) == "null" else float(p.group(1))
    return (d.group(1) if d else None), prob


def _log_loss_rows(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1 - EPS)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def evaluate(
    examples: list[dict[str, Any]],
    generations: list[dict[str, Any]],
    mode: Mode,
    share_up: float,
    *,
    n_boot: int = 1000,
) -> dict[str, Any]:
    by_key = {(g["id"], g["variant"]): g for g in generations}
    rows, reports = [], []
    missing = 0
    for e in examples:
        g = by_key.get((e["id"], "base"))
        if g is None:
            missing += 1
            continue
        sheet = FactSheet.from_dict(e["meta"]["facts"])
        contributions = e["meta"]["contributions"]
        report = validate(
            g["text"], sheet, mode, contributions if mode == "teacher" else None
        )
        rows.append(e)
        reports.append(report)

    n = len(rows)
    if not n:
        raise ValueError("no generation matches the examples")
    valid = np.array([r.valid for r in reports])
    errors = Counter(
        category(err) for r in reports if not r.valid for err in r.errors[:1]
    )
    out: dict[str, Any] = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "mode": mode,
        "rows": n,
        "missing_generations": missing,
        "note_rows": "rows with a base generation; missing ones are excluded",
        "validity": {
            "valid_rate": float(valid.mean()),
            "first_error_by_category": dict(errors.most_common()),
        },
    }

    labels = np.array([e["meta"]["label"] for e in rows], dtype=int)
    dates = np.array([e["meta"]["date"] for e in rows])
    teacher_p = np.array([e["meta"]["teacher_probability"] for e in rows])
    llm_decision = np.array(
        [r.answer["decision"] == "long" if r.valid else True for r in reports]
    )
    llm_p = np.array(
        [
            (
                r.answer["probability"]
                if r.valid and r.answer["probability"] is not None
                else share_up
            )
            for r in reports
        ],
        dtype=float,
    )

    if mode == "teacher" and valid.any():
        idx = np.flatnonzero(valid)
        targets = [json.loads(rows[i]["messages"][2]["content"]) for i in idx]
        precision, recall = [], []
        for i, target in zip(idx, targets, strict=True):
            cited = {c["fact"] for c in reports[i].answer["for"]}
            expected = {c["fact"] for c in target["for"]}
            precision.append(len(cited & expected) / len(cited))
            recall.append(len(cited & expected) / len(expected))
        out["teacher_fidelity"] = {
            "rows": int(len(idx)),
            "same_decision": float(
                np.mean(llm_decision[idx] == (teacher_p[idx] >= 0.5))
            ),
            "probability_mae": float(np.mean(np.abs(llm_p[idx] - teacher_p[idx]))),
            "citation_precision": float(np.mean(precision)),
            "citation_recall": float(np.mean(recall)),
            "faithful_rate": float(np.mean([reports[i].faithful for i in idx])),
        }

    errors_llm = (llm_decision.astype(int) != labels).astype(float)
    baselines = {
        "always_long": (labels != 1).astype(float),
        "teacher": ((teacher_p >= 0.5).astype(int) != labels).astype(float),
    }
    decisions: dict[str, Any] = {
        "note": "invalid answers count as the fallback (always long, class-frequency probability)",
        "share_long": float(llm_decision.mean()),
        "accuracy": float(1 - errors_llm.mean()),
        "accuracy_always_long": float(1 - baselines["always_long"].mean()),
        "accuracy_teacher": float(1 - baselines["teacher"].mean()),
        "error_rate_vs": {
            name: paired_difference(errors_llm, base, dates, block=BLOCK, n_boot=n_boot)
            for name, base in baselines.items()
        },
    }
    if mode == "teacher":
        loss_llm = _log_loss_rows(llm_p, labels)
        loss_freq = _log_loss_rows(np.full(n, share_up), labels)
        loss_teacher = _log_loss_rows(teacher_p, labels)
        decisions |= {
            "log_loss": float(loss_llm.mean()),
            "log_loss_class_frequency": float(loss_freq.mean()),
            "log_loss_teacher": float(loss_teacher.mean()),
            "log_loss_vs": {
                "class_frequency": paired_difference(
                    loss_llm, loss_freq, dates, block=BLOCK, n_boot=n_boot
                ),
                "teacher": paired_difference(
                    loss_llm, loss_teacher, dates, block=BLOCK, n_boot=n_boot
                ),
            },
        }
    out["decisions"] = decisions
    out["counterfactual"] = counterfactual(rows, reports, by_key)
    return out


def counterfactual(rows, reports, by_key) -> dict[str, Any] | None:
    """Probability shifts of the LLM when the teacher's most and least used facts are neutralized."""
    top, low, flips_top, flips_low, teacher_delta = [], [], [], [], []
    for e, r in zip(rows, reports, strict=True):
        a, b = by_key.get((e["id"], "occlude-top")), by_key.get(
            (e["id"], "occlude-low")
        )
        if not r.valid or r.answer["probability"] is None or a is None or b is None:
            continue
        (da, pa), (db, pb) = head(a["text"]), head(b["text"])
        if pa is None or pb is None or da is None or db is None:
            continue
        p0 = r.answer["probability"]
        top.append(p0 - pa)
        low.append(p0 - pb)
        flips_top.append(da != r.answer["decision"])
        flips_low.append(db != r.answer["decision"])
        teacher_delta.append(e["meta"]["contributions"][a["occluded"]])
    if not top:
        return None
    top_a, low_a, t = np.array(top), np.array(low), np.array(teacher_delta)
    same_sign = np.sign(top_a) == np.sign(t)
    return {
        "rows": len(top),
        "mean_abs_shift_top": float(np.abs(top_a).mean()),
        "mean_abs_shift_low": float(np.abs(low_a).mean()),
        "share_top_moves_more": float(np.mean(np.abs(top_a) > np.abs(low_a))),
        "decision_flip_rate_top": float(np.mean(flips_top)),
        "decision_flip_rate_low": float(np.mean(flips_low)),
        "share_shift_in_teacher_direction": (
            float(np.mean(same_sign[top_a != 0])) if (top_a != 0).any() else None
        ),
        "correlation_with_teacher": (
            float(np.corrcoef(top_a, t)[0, 1])
            if top_a.std() > 0 and t.std() > 0
            else None
        ),
    }


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(
        description="Score LLM generations on the L1 eval rows."
    )
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--generations", type=Path, required=True)
    parser.add_argument("--split", default="eval", choices=("eval", "dev"))
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--n-boot", type=int, default=1000)
    args = parser.parse_args(argv)
    manifest = json.loads((args.data / "manifest.json").read_text())
    report = evaluate(
        read_jsonl(args.data / f"{args.split}.jsonl"),
        read_jsonl(args.generations),
        manifest["mode"],
        manifest["inner_train_share_up"],
        n_boot=args.n_boot,
    )
    report["generations"] = str(args.generations)
    text = json.dumps(report, indent=2)
    if args.out:
        args.out.write_text(text)
    print(text)
    return report


if __name__ == "__main__":
    main()
