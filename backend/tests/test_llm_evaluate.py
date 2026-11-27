"""L2 evaluation of generations (pure NumPy): validity, fidelity, decisions, counterfactuals."""

import json

import pytest

from src.experiments.sources import synthetic_frames
from src.llm.dataset import build_llm_dataset, write
from src.llm.evaluate import category, evaluate, head, main

SIZES = dict(n_train=40, n_dev=20, n_eval=60, teacher_seeds=(0,), teacher_epochs=2)


@pytest.fixture(scope="module")
def data():
    frames = synthetic_frames()
    return {m: build_llm_dataset(frames, m, **SIZES) for m in ("teacher", "outcome")}


def perfect(examples):
    return [
        {"id": e["id"], "variant": "base", "text": e["messages"][2]["content"]}
        for e in examples
    ]


def test_perfect_copy_of_the_teacher(data):
    examples = data["teacher"].examples["eval"]
    report = evaluate(examples, perfect(examples), "teacher", 0.52, n_boot=100)
    assert report["rows"] == 60 and report["missing_generations"] == 0
    assert report["validity"]["valid_rate"] == 1.0
    fidelity = report["teacher_fidelity"]
    assert fidelity["same_decision"] == 1.0 and fidelity["probability_mae"] < 1e-3
    assert fidelity["citation_precision"] == fidelity["citation_recall"] == 1.0
    assert fidelity["faithful_rate"] == 1.0
    d = report["decisions"]
    assert d["accuracy"] == d["accuracy_teacher"]
    assert d["error_rate_vs"]["teacher"]["mean_difference"] == 0.0
    assert d["log_loss_vs"]["teacher"]["verdict"] == "no measurable difference"
    assert report["counterfactual"] is None


def test_errors_fallback_and_missing_rows(data):
    examples = data["teacher"].examples["eval"]
    gens = perfect(examples)[:50]
    gens[0]["text"] = "I think long."
    gens[1]["text"] = gens[1]["text"].replace('"F', '"G', 1)
    answer = json.loads(gens[2]["text"])
    answer["for"][0]["value"] = "+9.99%"
    gens[2]["text"] = json.dumps(answer)
    report = evaluate(examples, gens, "teacher", 0.52, n_boot=50)
    assert report["rows"] == 50 and report["missing_generations"] == 10
    assert report["validity"]["valid_rate"] == pytest.approx(47 / 50)
    assert report["validity"]["first_error_by_category"] == {
        "not JSON": 1,
        "unknown fact": 1,
        "value not copied": 1,
    }
    with pytest.raises(ValueError, match="no generation"):
        evaluate(examples, [], "teacher", 0.5)


def test_outcome_mode_has_no_probability_block(data):
    examples = data["outcome"].examples["eval"]
    report = evaluate(examples, perfect(examples), "outcome", 0.52, n_boot=50)
    assert report["validity"]["valid_rate"] == 1.0
    assert "teacher_fidelity" not in report and "log_loss" not in report["decisions"]
    assert report["decisions"]["accuracy"] == 1.0


def test_counterfactual_shifts(data):
    examples = data["teacher"].examples["eval"][:20]
    gens = perfect(examples)
    for e, g in zip(examples, list(gens), strict=True):
        p0 = json.loads(g["text"])["probability"]
        c = e["meta"]["contributions"]
        top = max(c, key=lambda f: abs(c[f]))
        low = min(c, key=lambda f: abs(c[f]))
        moved = round(p0 - 0.05 * (1 if c[top] > 0 else -1), 3)
        gens.append(
            {
                "id": e["id"],
                "variant": "occlude-top",
                "occluded": top,
                "text": f'{{"decision": "{"long" if moved >= 0.5 else "flat"}", "probability": {moved}, "for',
            }
        )
        gens.append(
            {
                "id": e["id"],
                "variant": "occlude-low",
                "occluded": low,
                "text": g["text"][:45],
            }
        )
    cf = evaluate(examples, gens, "teacher", 0.52, n_boot=50)["counterfactual"]
    assert cf["rows"] == 20 and cf["mean_abs_shift_low"] == pytest.approx(0, abs=1e-9)
    assert cf["mean_abs_shift_top"] == pytest.approx(0.05, abs=1e-3)
    assert (
        cf["share_top_moves_more"] == 1.0
        and cf["share_shift_in_teacher_direction"] == 1.0
    )
    assert cf["decision_flip_rate_low"] == 0.0


def test_helpers():
    assert head('{"decision": "flat", "probability": 0.47, "fo') == ("flat", 0.47)
    assert head('{"decision": "long", "probability": null') == ("long", None)
    assert head("garbage") == (None, None)
    assert category("something odd") == "other"
    assert category("for[0]: mentions the ticker SPY") == "ticker or name"


def test_command_line(data, tmp_path, capsys):
    write(data["teacher"], tmp_path / "d")
    gens = tmp_path / "g.jsonl"
    gens.write_text(
        "\n".join(json.dumps(g) for g in perfect(data["teacher"].examples["eval"]))
    )
    report = main(
        [
            "--data",
            str(tmp_path / "d"),
            "--generations",
            str(gens),
            "--out",
            str(tmp_path / "r.json"),
        ]
        + ["--n-boot", "20"]
    )
    assert json.loads((tmp_path / "r.json").read_text())["rows"] == report["rows"] == 60
    assert '"valid_rate": 1.0' in capsys.readouterr().out
