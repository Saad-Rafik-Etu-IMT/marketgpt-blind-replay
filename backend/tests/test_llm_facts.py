"""L1 fact sheets: formatting, train-only percentiles, anonymity, point in time."""

import re

import numpy as np
import pytest

from src.datasets import DatasetSpec, build_dataset
from src.experiments.sources import synthetic_frames
from src.llm.facts import (
    BY_ID,
    FACT_FEATURES,
    FACT_IDS,
    FACTS,
    FactError,
    FactSheet,
    PercentileReference,
    bucket,
    check_columns,
    fact_sheets,
    format_value,
    stance,
)


def test_catalogue_is_ten_single_column_features():
    assert tuple(f"F{i}" for i in range(1, 11)) == FACT_IDS
    assert len(set(FACT_FEATURES)) == 10
    check_columns(FACT_FEATURES)
    with pytest.raises(FactError):
        check_columns(FACT_FEATURES[:-1])


@pytest.mark.parametrize(
    ("kind", "value", "text"),
    [
        ("percent", 0.01834, "+1.83%"),
        ("percent", -0.1722, "-17.22%"),
        ("level", 0.019, "1.90%"),
        ("share", 0.35, "35%"),
        ("index", 22.06, "22.1"),
        ("ratio", 1.567, "1.57"),
        ("zscore", -0.271, "-0.27"),
        ("ratio", np.nan, "n/a"),
    ],
)
def test_format_value(kind, value, text):
    assert format_value(kind, value) == text


def test_buckets_and_conventional_stance():
    assert [bucket(p) for p in (5, 20, 50, 80, 95)] == [
        "very low",
        "low",
        "typical",
        "high",
        "very high",
    ]
    assert stance(BY_ID["F1"], 90) == "long" and stance(BY_ID["F1"], 10) == "flat"
    assert stance(BY_ID["F5"], 10) == "long" and stance(BY_ID["F7"], 90) == "flat"
    assert stance(BY_ID["F1"], 50) is None and stance(BY_ID["F10"], 99) is None


def test_percentiles_use_reference_only():
    rng = np.random.default_rng(0)
    train = rng.normal(size=(1000, 10))
    reference = PercentileReference.fit(train)
    before = [r.copy() for r in reference.sorted_values]
    pct = reference.percentiles(np.r_[train[:3], np.full((1, 10), 99.0)])
    assert ((pct[:3] > 0) & (pct[:3] < 100)).all() and (pct[3] == 100).all()
    assert all(
        np.array_equal(a, b)
        for a, b in zip(before, reference.sorted_values, strict=True)
    )
    assert reference.percentiles(np.zeros(10)).shape == (1, 10)
    with pytest.raises(FactError):
        PercentileReference.fit(np.zeros((0, 10)))


def test_sheet_is_anonymous_and_complete():
    reference = PercentileReference.fit(np.random.default_rng(1).normal(size=(200, 10)))
    sheet = fact_sheets(np.zeros(10), reference)[0]
    text = sheet.render()
    assert len(text.splitlines()) == 10 and [f.id for f in sheet.facts] == list(
        FACT_IDS
    )
    assert not re.search(r"(19|20)\d{2}|SPY|SYN", text)
    assert sheet.get("F3").label == FACTS[2].label and sheet.to_dict()[0]["id"] == "F1"
    with pytest.raises(FactError):
        sheet.get("F11")


def test_sheets_do_not_depend_on_later_bars():
    frames = synthetic_frames()
    spec = DatasetSpec(features=FACT_FEATURES, scaler="standard")
    original = build_dataset(frames, spec)
    mutated = {}
    for name, frame in frames.items():
        frame = frame.copy()
        later = frame.index >= "2016-01-01"
        frame.loc[later, ["open", "high", "low", "close", "adjusted_close"]] *= 3.0
        frame.loc[later, "volume"] *= 7.0
        mutated[name] = frame
    changed = build_dataset(mutated, spec)
    a, b = original.parts["inner_train"], changed.parts["inner_train"]
    assert a.index.equals(b.index)
    ref_a, ref_b = PercentileReference.fit(a.x_raw), PercentileReference.fit(b.x_raw)
    sheets_a = [s.render() for s in fact_sheets(a.x_raw[:200], ref_a)]
    sheets_b = [s.render() for s in fact_sheets(b.x_raw[:200], ref_b)]
    assert sheets_a == sheets_b


def test_occlusion_and_round_trip():
    reference = PercentileReference.fit(
        np.random.default_rng(2).normal(0, 0.02, (300, 10))
    )
    sheet = fact_sheets(np.full(10, 0.05), reference)[0]
    neutral = reference.neutral()
    assert set(neutral) == set(FACT_IDS) and neutral["F1"]["percentile"] == 50
    occluded = sheet.occlude("F3", neutral)
    assert occluded.get("F3").value == neutral["F3"]["value"]
    assert occluded.get("F3").level == "typical" and occluded.get("F1") == sheet.get(
        "F1"
    )
    assert FactSheet.from_dict(sheet.to_dict()) == sheet
    with pytest.raises(FactError):
        sheet.occlude("F99", neutral)
