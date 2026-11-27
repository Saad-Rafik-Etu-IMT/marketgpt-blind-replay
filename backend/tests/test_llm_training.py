"""L2 scripts on CPU with the miniature Llama: template, label mask, training, generation, probe.

Skipped when torch, transformers or peft are missing (main CI); run in the
optional-model CI job.
"""

import json
from importlib import import_module
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")

from src.experiments.sources import synthetic_frames  # noqa: E402
from src.llm.dataset import build_llm_dataset, write  # noqa: E402
from src.llm.evaluate import evaluate  # noqa: E402
from src.llm.facts import FactSheet  # noqa: E402
from src.llm.validator import validate  # noqa: E402

SCRIPTS = Path(__file__).resolve().parents[1] / "learning/llm"


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    import sys

    sys.path.insert(0, str(SCRIPTS))
    root = tmp_path_factory.mktemp("llm")
    data = root / "teacher"
    built = build_llm_dataset(
        synthetic_frames(),
        "teacher",
        n_train=20,
        n_dev=10,
        n_eval=6,
        teacher_seeds=(0,),
        teacher_epochs=2,
    )
    write(built, data)
    tiny = import_module("tiny").build(data, root / "tiny")
    yield {"root": root, "data": data, "tiny": tiny, "examples": built.examples}
    sys.path.remove(str(SCRIPTS))


def test_chat_template_is_llama3(setup):
    common = import_module("common")
    tokenizer = common.load_tokenizer(str(setup["tiny"]))
    messages = setup["examples"]["train"][0]["messages"]
    system, user, answer = (m["content"] for m in messages)

    def turn(role, text):
        return f"<|start_header_id|>{role}<|end_header_id|>\n\n{text}<|eot_id|>"

    expected = "<|begin_of_text|>" + turn("system", system) + turn("user", user)
    assert common.prompt_text(tokenizer, messages) == (
        expected + "<|start_header_id|>assistant<|end_header_id|>\n\n"
    )
    full = tokenizer.apply_chat_template(messages, tokenize=False)
    assert full == expected + turn("assistant", answer)


def test_only_the_answer_is_learned(setup):
    common = import_module("common")
    tokenizer = common.load_tokenizer(str(setup["tiny"]))
    messages = setup["examples"]["train"][0]["messages"]
    encoded = common.encode_example(tokenizer, messages, 4096)
    learned = [t for t in encoded.labels if t != -100]
    assert encoded.labels[: len(encoded.labels) - len(learned)] == [-100] * (
        len(encoded.labels) - len(learned)
    )
    assert tokenizer.decode(learned) == messages[2]["content"] + "<|eot_id|>"
    assert common.encode_example(tokenizer, messages, 10) is None
    batch = common.collate([encoded, encoded], tokenizer.pad_token_id)
    assert batch["input_ids"].shape == (2, len(encoded.input_ids))
    assert int(batch["attention_mask"].sum()) == 2 * len(encoded.input_ids)


def test_learning_rate_schedule():
    finetune = import_module("finetune")
    factors = [finetune.lr_factor(s, 100, 0.1, 0.1) for s in range(100)]
    assert factors[0] == pytest.approx(0.1) and factors[9] == pytest.approx(1.0)
    assert factors[-1] == pytest.approx(0.1, abs=1e-3)
    assert all(a >= b for a, b in zip(factors[10:], factors[11:], strict=False))


def test_overfit_then_generate_valid_answers(setup):
    finetune, generate = import_module("finetune"), import_module("generate")
    out = setup["root"] / "overfit"
    manifest = finetune.run(
        finetune.parse(
            [
                "--model",
                str(setup["tiny"]),
                "--data",
                str(setup["data"]),
                "--out",
                str(out),
            ]
            + [
                "--limit",
                "2",
                "--max-steps",
                "250",
                "--eval-every",
                "250",
                "--grad-accum",
                "1",
            ]
            + [
                "--batch-size",
                "2",
                "--lr",
                "1e-2",
                "--lora-r",
                "32",
                "--lora-alpha",
                "64",
            ]
            + ["--lora-dropout", "0", "--warmup", "0.02"]
        )
    )
    assert manifest["steps"] == 250 and manifest["stopped"] == "max steps"
    assert manifest["best_dev_loss"] < manifest["initial_dev_loss"]
    assert manifest["parameters"]["trainable"] < manifest["parameters"]["total"]
    assert (out / "adapter" / "adapter_config.json").exists()
    assert json.loads((out / "train_manifest.json").read_text())["name"].startswith(
        "Llama-3"
    )
    gens = out / "train.jsonl"
    written = generate.run(
        generate.parse(
            ["--model", str(setup["tiny"]), "--adapter", str(out / "adapter")]
            + ["--data", str(setup["data"]), "--split", "train", "--limit", "2"]
            + ["--out", str(gens), "--max-new-tokens", "400"]
        )
    )
    assert written == 2
    for line, example in zip(
        gens.read_text().splitlines(), setup["examples"]["train"], strict=False
    ):
        text = json.loads(line)["text"]
        assert validate(text, FactSheet.from_dict(example["meta"]["facts"])).valid, text


def test_generation_variants_resume_and_evaluation(setup):
    generate = import_module("generate")
    gens = setup["root"] / "eval.jsonl"
    args = [
        "--model",
        str(setup["tiny"]),
        "--data",
        str(setup["data"]),
        "--out",
        str(gens),
    ]
    args += [
        "--limit",
        "3",
        "--counterfactual",
        "2",
        "--max-new-tokens",
        "8",
        "--batch-size",
        "2",
    ]
    assert generate.run(generate.parse(args)) == 7
    assert generate.run(generate.parse(args)) == 0
    rows = [json.loads(line) for line in gens.read_text().splitlines()]
    assert sorted(r["variant"] for r in rows).count("occlude-top") == 2
    assert all(r["occluded"] for r in rows if r["variant"] != "base")
    report = evaluate(setup["examples"]["eval"], rows, "teacher", 0.5, n_boot=20)
    assert report["rows"] == 3 and report["missing_generations"] == 3


def test_probe_on_cpu(setup, capsys):
    probe = import_module("probe_gpu")
    report = probe.main(
        ["--device", "cpu", "--model", str(setup["tiny"]), "--data", str(setup["data"])]
        + ["--steps", "2", "--grad-accum", "1"]
    )
    assert report["stage_one"]["device"] == "cpu"
    two = report["stage_two"]
    assert (
        two["tokens_per_example"]["max"] > two["tokens_per_example"]["answer_mean"] > 0
    )
    assert (
        two["seconds_per_optimizer_step"] > 0
        and two["generation_tokens_per_second"] > 0
    )
    assert '"stage_two"' in capsys.readouterr().out
