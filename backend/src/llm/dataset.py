"""Fine-tuning and evaluation examples for the decision-and-argument LLM (tranche L1).

Two target modes share the same rows, prompts and answer format:

- ``teacher`` (main): the answer reproduces an MLP seed ensemble trained on the
  ten facts. The decision is the ensemble decision, the probability its
  probability of a rise, the supporting facts the (at most three) facts whose
  occlusion moves that probability most in the decided direction, the
  counter-fact the strongest one pushing the other way. Occlusion replaces one
  standardized fact by 0, i.e. its inner-training mean.
- ``outcome`` (comparison): the decision is the realized executed-return
  direction. The cited facts are chosen before looking at the outcome (the
  four most extreme facts that have a conventional reading), so the outcome
  only decides which side they are listed on. No probability is given.

Rows: ``train`` and ``dev`` come from the inner-training dates (``dev`` is the
last 15 %, purged by the embargo), ``eval`` from inner validation. The
validation and test parts are never built. Prompts contain no ticker and no
date; asset and date stay in ``meta``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import numpy as np

from src.ai.mlp import MLP, TrainingData, preset, train
from src.data.split import SplitConfig, load_split_config
from src.datasets import Dataset, DatasetSpec, build_dataset
from src.llm.facts import (
    BY_ID,
    FACT_FEATURES,
    FACT_IDS,
    FACTS,
    FactSheet,
    PercentileReference,
    check_columns,
    fact_sheets,
    stance,
)
from src.llm.prompts import PROMPT_VERSION, SYSTEM, messages
from src.llm.validator import validate
from src.targets import metrics as m
from src.targets import softmax

Mode = Literal["teacher", "outcome"]
TARGET = "direction_binary_v1"
DEV_FRACTION = 0.15
FOR_MAX = 3
OUTCOME_CITED = 4


class LLMDatasetError(ValueError):
    """Inconsistent request or a dataset without enough rows."""


# --------------------------------------------------------------------- teacher
@dataclass
class Teacher:
    models: list[MLP]
    seeds: tuple[int, ...]
    preset: str

    def probability(self, x: np.ndarray) -> np.ndarray:
        return np.mean(
            [softmax(model.predict(x)[TARGET])[:, 1] for model in self.models], axis=0
        )

    def contributions(self, x: np.ndarray) -> np.ndarray:
        """p(x) - p(x with fact j at its training mean), per row and fact."""
        base = self.probability(x)
        out = np.empty((len(x), x.shape[1]))
        for j in range(x.shape[1]):
            occluded = x.copy()
            occluded[:, j] = 0.0
            out[:, j] = base - self.probability(occluded)
        return out


def train_teacher(
    dataset: Dataset,
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4),
    preset_name: str = "small",
    epochs: int | None = None,
) -> Teacher:
    architecture, config = preset(preset_name, (TARGET,))
    data = TrainingData.from_datasets([dataset])
    models = []
    for seed in seeds:
        update: dict[str, Any] = {"seed": seed}
        if epochs is not None:
            update["epochs"] = epochs
        model = MLP(data.x_train.shape[1], architecture, seed=seed)
        train(model, data, config.model_copy(update=update))
        models.append(model)
    return Teacher(models, tuple(seeds), preset_name)


# --------------------------------------------------------------------- answers
def _argument(
    fact_id: str, sheet: FactSheet, side: str, decision: str, mode: Mode
) -> dict:
    fact = sheet.get(fact_id)
    head = f"{fact.label} is {fact.level} at {fact.value}"
    if mode == "teacher":
        towards = "a rise" if decision == "long" else "staying flat"
        if side == "against":
            towards = "staying flat" if decision == "long" else "a rise"
        tail = f"which weighs towards {towards}"
    else:
        reading = BY_ID[fact_id].convention.split(":")[0]
        tail = (
            f"a {reading} signal that conventionally supports this decision"
            if side == "for"
            else f"a {reading} signal that conventionally points the other way"
        )
    return {"fact": fact_id, "value": fact.value, "argument": f"{head}, {tail}."}


def teacher_answer(sheet: FactSheet, p: float, contributions: np.ndarray) -> dict:
    decision = "long" if p >= 0.5 else "flat"
    reported = round(float(p), 3)
    if (reported >= 0.5) != (decision == "long"):
        reported = 0.499 if decision == "flat" else 0.5
    sign = 1.0 if decision == "long" else -1.0
    order = np.argsort(-np.abs(contributions), kind="stable")
    supporting = [j for j in order if sign * contributions[j] > 0][:FOR_MAX]
    opposing = [j for j in order if sign * contributions[j] < 0][:1]
    if not supporting:
        raise LLMDatasetError("no fact supports the teacher decision")
    return {
        "decision": decision,
        "probability": reported,
        "for": [
            _argument(FACT_IDS[j], sheet, "for", decision, "teacher")
            for j in supporting
        ],
        "against": [
            _argument(FACT_IDS[j], sheet, "against", decision, "teacher")
            for j in opposing
        ],
    }


def outcome_cited(percentiles: np.ndarray) -> list[tuple[str, str]]:
    """Outcome-independent choice: most extreme facts with a conventional reading."""
    candidates = []
    for spec, p in zip(FACTS, percentiles, strict=True):
        side = stance(spec, p)
        if side is not None:
            candidates.append((abs(p - 50), spec.id, side))
    candidates.sort(key=lambda c: (-c[0], FACT_IDS.index(c[1])))
    return [(fact_id, side) for _, fact_id, side in candidates[:OUTCOME_CITED]]


def outcome_answer(sheet: FactSheet, percentiles: np.ndarray, label: int) -> dict:
    decision = "long" if label == 1 else "flat"
    cited = outcome_cited(percentiles)
    return {
        "decision": decision,
        "probability": None,
        "for": [
            _argument(f, sheet, "for", decision, "outcome")
            for f, s in cited
            if s == decision
        ][:FOR_MAX],
        "against": [
            _argument(f, sheet, "against", decision, "outcome")
            for f, s in cited
            if s != decision
        ][:1],
    }


# ------------------------------------------------------------------------ rows
def dev_split(dates: np.ndarray, embargo: int) -> tuple[np.ndarray, np.ndarray]:
    """Masks for train and dev rows: dev is the last 15 % of dates, purged by ``embargo`` dates."""
    unique = np.unique(dates)
    cut = int(len(unique) * (1 - DEV_FRACTION))
    if cut <= embargo or cut >= len(unique):
        raise LLMDatasetError("not enough inner-training dates for a dev split")
    dev_start = unique[cut]
    train_end = unique[cut - embargo - 1]
    return dates <= train_end, dates >= dev_start


def balanced_sample(
    rng: np.random.Generator, candidates: np.ndarray, classes: np.ndarray, n: int
) -> np.ndarray:
    """Up to ``n`` rows with equal class counts when possible, sorted by row index."""
    picked = []
    for value in (0, 1):
        rows = candidates[classes[candidates] == value]
        take = min(len(rows), n // 2)
        picked.append(rng.choice(rows, take, replace=False))
    return np.sort(np.concatenate(picked))


# --------------------------------------------------------------------- builder
@dataclass
class LLMDataset:
    examples: dict[str, list[dict[str, Any]]]
    manifest: dict[str, Any]


def build_llm_dataset(
    frames,
    mode: Mode = "teacher",
    *,
    n_train: int = 1500,
    n_dev: int = 200,
    n_eval: int = 300,
    seed: int = 0,
    teacher_seeds: tuple[int, ...] = (0, 1, 2, 3, 4),
    teacher_preset: str = "small",
    teacher_epochs: int | None = None,
    split: SplitConfig | None = None,
) -> LLMDataset:
    split = split or load_split_config()
    dataset = build_dataset(
        frames,
        DatasetSpec(
            features=FACT_FEATURES, target=TARGET, scaler="standard", blind=True
        ),
        split,
    )
    check_columns(dataset.columns)
    inner, select = dataset.parts["inner_train"], dataset.parts["inner_validation"]
    reference = PercentileReference.fit(inner.x_raw)
    teacher = train_teacher(dataset, teacher_seeds, teacher_preset, teacher_epochs)
    rng = np.random.default_rng(seed)

    dates = inner.index["date"].to_numpy()
    train_mask, dev_mask = dev_split(dates, split.embargo)
    p_inner = teacher.probability(inner.x)
    classes = (p_inner >= 0.5).astype(int) if mode == "teacher" else inner.y.astype(int)
    rows = {
        "train": balanced_sample(rng, np.flatnonzero(train_mask), classes, n_train),
        "dev": balanced_sample(rng, np.flatnonzero(dev_mask), classes, n_dev),
    }
    eval_rng = np.random.default_rng(seed + 1)  # same eval rows for both modes
    rows["eval"] = np.sort(
        eval_rng.choice(len(select), min(n_eval, len(select)), replace=False)
    )

    examples: dict[str, list[dict[str, Any]]] = {}
    for name, idx in rows.items():
        part = inner if name != "eval" else select
        x, x_raw = part.x[idx], part.x_raw[idx]
        sheets = fact_sheets(x_raw, reference)
        percentiles = reference.percentiles(x_raw)
        p = teacher.probability(x)
        contrib = teacher.contributions(x)
        out = []
        for k, i in enumerate(idx):
            c = dict(zip(FACT_IDS, map(float, contrib[k]), strict=True))
            if mode == "teacher":
                answer = teacher_answer(sheets[k], float(p[k]), contrib[k])
            else:
                answer = outcome_answer(sheets[k], percentiles[k], int(part.y[i]))
            report = validate(answer, sheets[k], mode, c if mode == "teacher" else None)
            if not report.valid or report.faithful is False:
                raise LLMDatasetError(
                    f"generated target fails validation: {report.errors}"
                )
            row = part.index.iloc[int(i)]
            out.append(
                {
                    "id": f"{name}-{k:05d}",
                    "messages": messages(sheets[k], answer),
                    "meta": {
                        "part": "inner_train" if name != "eval" else "inner_validation",
                        "asset": str(row["asset"]),
                        "date": str(row["date"]),
                        "label": int(part.y[i]),
                        "executed_return": float(part.label_values[i]),
                        "teacher_probability": float(p[k]),
                        "contributions": c,
                        "facts": sheets[k].to_dict(),
                    },
                }
            )
        examples[name] = out

    y_select = select.y.astype(int)
    p_select = teacher.probability(select.x)
    share_up = float(inner.y.mean())
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "mode": mode,
        "prompt_version": PROMPT_VERSION,
        "system_prompt_sha256": hashlib.sha256(SYSTEM.encode()).hexdigest(),
        "facts": [{"id": f.id, "feature": f.feature, "label": f.label} for f in FACTS],
        "assets": sorted(frames),
        "neutral_facts": reference.neutral(),
        "inner_train_share_up": share_up,
        "dataset_fingerprint": dataset.fingerprint,
        "seed": seed,
        "teacher": {
            "preset": teacher_preset,
            "seeds": list(teacher_seeds),
            "inner_validation": {
                "rows": int(len(select)),
                "log_loss": m.log_loss(np.c_[1 - p_select, p_select], y_select),
                "class_frequency_log_loss": m.log_loss(
                    np.tile([1 - share_up, share_up], (len(y_select), 1)), y_select
                ),
                "auc": m.auc(p_select, y_select),
                "share_long": float((p_select >= 0.5).mean()),
            },
        },
        "counts": {
            name: {
                "examples": len(ex),
                "long": sum(
                    e["messages"][2]["content"].startswith('{"decision": "long"')
                    for e in ex
                ),
            }
            for name, ex in examples.items()
        },
        "date_ranges": {
            name: [
                min(e["meta"]["date"] for e in ex),
                max(e["meta"]["date"] for e in ex),
            ]
            for name, ex in examples.items()
            if ex
        },
    }
    return LLMDataset(examples, manifest)


def write(dataset: LLMDataset, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name, rows in dataset.examples.items():
        with (folder / f"{name}.jsonl").open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    (folder / "manifest.json").write_text(
        json.dumps(dataset.manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def main(argv: list[str] | None = None) -> None:
    from src.experiments.sources import load_frames

    parser = argparse.ArgumentParser(
        description="Build the L1 LLM fine-tuning dataset."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--sources", default="SPY,IEF,QQQ,XLE,GLD,EEM")
    parser.add_argument("--mode", choices=("teacher", "outcome"), default="teacher")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n-train", type=int, default=1500)
    parser.add_argument("--n-dev", type=int, default=200)
    parser.add_argument("--n-eval", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--teacher-seeds", default="0,1,2,3,4")
    parser.add_argument("--teacher-epochs", type=int, default=None)
    args = parser.parse_args(argv)
    frames = load_frames(tuple(args.sources.split(",")), args.data_dir)
    built = build_llm_dataset(
        frames,
        args.mode,
        n_train=args.n_train,
        n_dev=args.n_dev,
        n_eval=args.n_eval,
        seed=args.seed,
        teacher_seeds=tuple(int(v) for v in args.teacher_seeds.split(",")),
        teacher_epochs=args.teacher_epochs,
    )
    write(built, args.out)
    print(json.dumps(built.manifest["counts"]), "->", args.out)


if __name__ == "__main__":
    main()
