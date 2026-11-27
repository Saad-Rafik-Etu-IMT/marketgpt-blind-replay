"""L1 validator: every rule rejects the answer it should and accepts the reference."""

import copy
import json

import numpy as np
import pytest

from src.llm.facts import PercentileReference, fact_sheets
from src.llm.validator import validate

REFERENCE = PercentileReference.fit(np.random.default_rng(0).normal(0, 0.02, (500, 10)))
SHEET = fact_sheets(
    np.array([[0.0183, -0.05, 0.01, 0.02, 0.6, 0.55, 0.01, 1.2, -0.03, 0.4]]), REFERENCE
)[0]


def item(fact_id, text=None):
    fact = SHEET.get(fact_id)
    return {
        "fact": fact_id,
        "value": fact.value,
        "argument": (
            text
            if text is not None
            else f"{fact.label} is {fact.level} at {fact.value}, which weighs towards a rise."
        ),
    }


GOOD = {
    "decision": "long",
    "probability": 0.56,
    "for": [item("F1"), item("F3")],
    "against": [item("F2")],
}


def broken(**changes):
    answer = copy.deepcopy(GOOD)
    answer.update(changes)
    return answer


def test_reference_answer_is_valid_and_faithful():
    report = validate(
        json.dumps(GOOD), SHEET, contributions={"F1": 0.01, "F3": 0.002, "F2": -0.004}
    )
    assert report.valid and report.errors == [] and report.faithful
    assert validate(GOOD, SHEET).faithful is None


def test_unfaithful_citations_are_reported_separately():
    report = validate(
        GOOD, SHEET, contributions={"F1": 0.01, "F3": -0.002, "F2": 0.004}
    )
    assert (
        report.valid and report.faithful is False and report.unfaithful == ["F3", "F2"]
    )


@pytest.mark.parametrize(
    ("answer", "message"),
    [
        ("not json", "not JSON"),
        ("[1, 2]", "not a JSON object"),
        ({"decision": "long"}, "keys must be"),
        (broken(decision="short"), "decision must be"),
        (broken(probability=1.4), "between 0 and 1"),
        (broken(probability=True), "between 0 and 1"),
        (broken(probability=0.4), "disagree"),
        (broken(probability=None), "between 0 and 1"),
        (broken(**{"for": []}), "'for' must list 1 to 3"),
        (
            broken(**{"for": [item(f) for f in ("F1", "F3", "F4", "F5")]}),
            "'for' must list",
        ),
        (broken(against=[item("F2"), item("F4")]), "'against' must list 0 to 1"),
        (broken(against="F2"), "'against' must list"),
        (broken(**{"for": [{"fact": "F1"}]}), "needs exactly fact"),
        (
            broken(**{"for": [{"fact": 1, "value": "x", "argument": "y"}]}),
            "must be strings",
        ),
        (broken(**{"for": [{**item("F1"), "fact": "F12"}]}), "unknown fact F12"),
        (broken(**{"for": [{**item("F1"), "value": "+1.84%"}]}), "differs from"),
        (broken(**{"for": [item("F1", "It rose 7.5% last week.")]}), "number 7.5%"),
        (
            broken(**{"for": [item("F1", "Just like in 2008, momentum is strong.")]}),
            "mentions a date",
        ),
        (
            broken(**{"for": [item("F1", "Strong since March, momentum helps.")]}),
            "mentions a date",
        ),
        (broken(**{"for": [item("F1", "SPY momentum is strong.")]}), "ticker SPY"),
        (broken(**{"for": [item("F1", "The FED is supportive.")]}), "'FED'"),
        (broken(**{"for": [item("F1", " ")]}), "one sentence"),
        (broken(against=[item("F1")]), "cited twice"),
    ],
)
def test_each_rule(answer, message):
    report = validate(answer, SHEET)
    assert not report.valid
    assert any(message in e for e in report.errors), report.errors


def test_numbers_of_labels_and_unsigned_values_are_allowed():
    fact = SHEET.get("F2")
    text = f"The 20-session return fell by {fact.value.lstrip('-')}."
    assert validate(broken(**{"for": [item("F2", text)]}, against=[]), SHEET).valid
    assert validate(broken(**{"for": [item("F5", "RSI 14 is typical.")]}), SHEET).valid


def test_outcome_mode_allows_no_probability_and_no_support():
    answer = broken(probability=None, **{"for": []})
    assert validate(answer, SHEET, "outcome").valid
    assert not validate(answer, SHEET, "teacher").valid
