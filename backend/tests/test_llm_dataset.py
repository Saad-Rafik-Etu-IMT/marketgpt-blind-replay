"""L1 dataset: rows, chronology, anonymity, valid targets, outcome independence."""

import json
import re

import numpy as np
import pytest

from src.experiments.sources import synthetic_frames
from src.llm.dataset import (
    LLMDatasetError,
    balanced_sample,
    build_llm_dataset,
    dev_split,
    outcome_answer,
    outcome_cited,
    teacher_answer,
    write,
)
from src.llm.facts import FACT_IDS, PercentileReference, fact_sheets
from src.llm.prompts import SYSTEM
from src.llm.validator import validate

SIZES = dict(n_train=120, n_dev=40, n_eval=60, teacher_seeds=(0, 1), teacher_epochs=3)


@pytest.fixture(scope="module")
def built():
    frames = synthetic_frames()
    return {
        mode: build_llm_dataset(frames, mode, **SIZES)
        for mode in ("teacher", "outcome")
    }


def _answer(example):
    return json.loads(example["messages"][2]["content"])


def test_counts_balance_and_parts(built):
    for mode, data in built.items():
        counts = data.manifest["counts"]
        assert counts["train"] == {"examples": 120, "long": 60}
        assert counts["dev"] == {"examples": 40, "long": 20}
        assert counts["eval"]["examples"] == 60
        assert {e["meta"]["part"] for e in data.examples["eval"]} == {
            "inner_validation"
        }
        assert {e["meta"]["part"] for e in data.examples["train"]} == {"inner_train"}
        assert data.manifest["mode"] == mode


def test_chronology_train_before_dev_before_eval(built):
    ranges = built["teacher"].manifest["date_ranges"]
    assert ranges["train"][1] < ranges["dev"][0] <= ranges["dev"][1] < ranges["eval"][0]


def test_prompts_are_anonymous(built):
    for data in built.values():
        for rows in data.examples.values():
            for e in rows:
                system, user, assistant = (m["content"] for m in e["messages"])
                assert system == SYSTEM
                for text in (user, assistant):
                    assert not re.search(r"SYN_|\b(?:19|20)\d{2}-\d{2}", text)
                assert e["meta"]["asset"].startswith("SYN_")


def test_every_target_validates(built):
    for mode, data in built.items():
        for rows in data.examples.values():
            for e in rows:
                sheet_text = e["messages"][1]["content"]
                facts = e["meta"]["facts"]
                assert all(f["value"] in sheet_text for f in facts)
                answer = _answer(e)
                if mode == "teacher":
                    p = e["meta"]["teacher_probability"]
                    assert answer["decision"] == ("long" if p >= 0.5 else "flat")
                    assert abs(answer["probability"] - p) < 2e-3
                else:
                    assert answer["decision"] == (
                        "long" if e["meta"]["label"] else "flat"
                    )
                    assert answer["probability"] is None


def test_teacher_citations_follow_measured_contributions(built):
    for e in built["teacher"].examples["eval"]:
        answer, c = _answer(e), e["meta"]["contributions"]
        sign = 1 if answer["decision"] == "long" else -1
        cited = [i["fact"] for i in answer["for"]]
        assert all(sign * c[f] > 0 for f in cited)
        others = [f for f in FACT_IDS if sign * c[f] > 0 and f not in cited]
        assert all(abs(c[f]) <= min(abs(c[g]) for g in cited) for f in others)


def test_same_eval_rows_for_both_modes(built):
    a, b = (
        [(e["meta"]["asset"], e["meta"]["date"]) for e in built[m].examples["eval"]]
        for m in ("teacher", "outcome")
    )
    assert a == b


def test_outcome_citations_do_not_depend_on_the_outcome():
    reference = PercentileReference.fit(np.random.default_rng(0).normal(size=(500, 10)))
    rng = np.random.default_rng(1)
    for _ in range(50):
        x = rng.normal(size=10) * 2
        sheet, pct = fact_sheets(x, reference)[0], reference.percentiles(x)[0]
        up, down = outcome_answer(sheet, pct, 1), outcome_answer(sheet, pct, 0)
        cited = {f for f, _ in outcome_cited(pct)}
        for answer in (up, down):
            listed = {i["fact"] for i in answer["for"] + answer["against"]}
            assert listed <= cited
            assert validate(answer, sheet, "outcome").valid


def test_teacher_answer_edge_cases():
    reference = PercentileReference.fit(np.random.default_rng(0).normal(size=(100, 10)))
    sheet = fact_sheets(np.zeros(10), reference)[0]
    c = np.r_[-0.01, 0.003, np.zeros(8)]
    answer = teacher_answer(sheet, 0.4996, c)
    assert answer["decision"] == "flat" and answer["probability"] == 0.499
    assert [i["fact"] for i in answer["for"]] == ["F1"] and answer["against"][0][
        "fact"
    ] == "F2"
    assert teacher_answer(sheet, 0.5, -c)["probability"] == 0.5
    with pytest.raises(LLMDatasetError):
        teacher_answer(sheet, 0.6, np.zeros(10))


def test_helpers():
    dates = np.repeat(np.arange(100), 2)
    train, dev = dev_split(dates, 5)
    assert dates[train].max() + 5 < dates[dev].min() and dev.sum() == 30
    with pytest.raises(LLMDatasetError):
        dev_split(np.arange(4), 5)
    rows = balanced_sample(
        np.random.default_rng(0),
        np.arange(10),
        np.r_[np.zeros(8), np.ones(2)].astype(int),
        6,
    )
    assert len(rows) == 5 and list(rows) == sorted(rows)


def test_write_and_determinism(built, tmp_path):
    write(built["teacher"], tmp_path)
    lines = (tmp_path / "train.jsonl").read_text().splitlines()
    assert len(lines) == 120 and json.loads(lines[0])["id"] == "train-00000"
    assert (
        json.loads((tmp_path / "manifest.json").read_text())["prompt_version"]
        == "decision-v1"
    )
    again = build_llm_dataset(synthetic_frames(), "teacher", **SIZES)
    assert again.examples == built["teacher"].examples


def test_command_line(tmp_path, capsys):
    from src.llm.dataset import main

    out = tmp_path / "llm"
    main(
        ["--data-dir", str(tmp_path), "--sources", "synthetic", "--out", str(out)]
        + ["--n-train", "20", "--n-dev", "10", "--n-eval", "10"]
        + ["--teacher-seeds", "0", "--teacher-epochs", "2", "--mode", "outcome"]
    )
    assert sorted(p.name for p in out.iterdir()) == [
        "dev.jsonl",
        "eval.jsonl",
        "manifest.json",
        "train.jsonl",
    ]
    assert str(out) in capsys.readouterr().out
