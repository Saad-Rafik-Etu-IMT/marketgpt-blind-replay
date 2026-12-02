import numpy as np
import pandas as pd
import pytest

from src.datasets import ContextRule, DatasetSpec, build_dataset
from src.evaluation.stats import block_bootstrap_mean
from src.experiments.contracts import target_contract
from src.experiments.runner import chronological_masks
from src.experiments.sources import synthetic_frames
from src.targets import get_target


def test_sparse_decisions_use_actual_market_calendar():
    days = pd.bdate_range("2015-01-02", periods=35).date
    bars = np.array([4, 8, 12, 14, 25, 30])
    index = pd.DataFrame({"bar": bars, "asset": "A", "date": days[bars]})
    fit, evaluate = chronological_masks(
        index, days[15], None, 2, 1, 3, ContextRule.OWN_PARTITION, {"A": days}
    )
    assert bars[fit].tolist() == [4, 8]
    assert bars[evaluate].tolist() == [25, 30]


def test_unseen_asset_cannot_change_training_or_scaler():
    frames = synthetic_frames()
    spec = DatasetSpec(
        profile="returns_only_v1",
        target="direction_binary_v1",
        held_out_assets=("SYN_B",),
    )
    before = build_dataset(frames, spec)
    frames["SYN_B"].loc[:, "volume"] *= 3
    for col in ("open", "high", "low", "close", "adjusted_close"):
        frames["SYN_B"][col] *= np.exp(np.arange(len(frames["SYN_B"])) * 0.0005)
    after = build_dataset(frames, spec)
    for part in ("train", "inner_train", "inner_validation"):
        assert set(after.parts[part].index.asset) == {"SYN_A"}
        np.testing.assert_array_equal(before.parts[part].x, after.parts[part].x)
    assert before.scaler.to_dict() == after.scaler.to_dict()
    assert before.target_state == after.target_state
    assert set(after.parts["validation"].index.asset) == {"SYN_B"}
    assert not np.array_equal(before.parts["validation"].x, after.parts["validation"].x)


def test_prefix_sums_match_naive_paired_date_draws():
    dates = np.array([0, 0, 1, 2, 2, 3, 4, 5, 6, 6])
    values = np.random.default_rng(42).normal(size=len(dates))
    starts = np.random.default_rng(9).integers(0, 7, (210, 3))
    means = []
    for row in starts:
        sampled = ((row[:, None] + np.arange(3)) % 7).ravel()[:7]
        means.append(np.concatenate([values[dates == day] for day in sampled]).mean())
    np.testing.assert_allclose(
        block_bootstrap_mean(values, dates, block=3, seed=9, n_boot=210),
        np.quantile(means, [0.025, 0.975]),
    )


def test_registered_timing_distinguishes_overnight_signal():
    from src.features.canonical import to_canonical

    frame = synthetic_frames()["SYN_A"].iloc[:4].copy()
    frame.loc[:, ["open", "high", "low", "close", "adjusted_close"]] = [
        [100, 101, 99, 100, 100],
        [120, 130, 119, 130, 130],
        [110, 112, 109, 111, 111],
        [101, 103, 99, 101, 101],
    ]
    bars = to_canonical(frame)
    executed, close = (
        get_target("direction_binary_v1"),
        get_target("direction_binary_close_v1"),
    )
    assert executed.raw(bars)[0, 0] == pytest.approx(np.log(110 / 120))
    assert close.raw(bars)[0, 0] == pytest.approx(np.log(130 / 100))
    assert target_contract(executed)["future_bars_required"] == 2
    assert target_contract(close)["broker_policy"] is None


def test_recovery_checks_weight_content_and_serializes_ledger(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    from src.experiments import ExperimentSpec, Runner, write_spec
    from src.services.artifact_lock import writer_lock
    from src.services.study_artifacts import read_json

    folder = tmp_path / "experiments" / "example"
    write_spec(folder, ExperimentSpec(name="recovery", epochs=1))
    runner = Runner(folder, tmp_path)
    with writer_lock(folder / "worker.sqlite3"), pytest.raises(BlockingIOError):
        runner.run()
    assert runner.run()["state"] == "complete"
    run = runner.spec.runs()[0]
    path = folder / "checkpoints" / (run.key + ".npz")
    original = path.read_bytes()
    path.write_bytes(b"truncated")
    assert not runner._completed(run)
    assert runner.run()["state"] == "complete"
    assert runner._completed(run)
    assert path.read_bytes() == original
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda i: runner.record_validation_read(str(i), None), range(12)))
    assert len(read_json(folder.parent / "validation_reads.json")["reads"]) == 12


@pytest.mark.parametrize("method", ["bayesian", "successive_halving"])
def test_adaptive_campaign_keeps_pilot_history_and_only_registers_finalists(
    tmp_path, method
):
    from src.experiments import ExperimentSpec, Runner, write_spec
    from src.services.study_artifacts import read_json

    spec = ExperimentSpec(
        name="bounded",
        presets=("small",),
        epochs=3,
        search={"method": method, "budget": 4},
    )
    folder = tmp_path / "experiments" / "bounded"
    write_spec(folder, spec)
    assert Runner(folder, tmp_path).run()["state"] == "complete"
    history = folder / "search" / "returns_only_v1.json"
    frozen = history.read_bytes()
    record = read_json(history)
    assert len(record["scores"]) == (4 if method == "successive_halving" else 2)
    assert len(record["finalists"]) == (2 if method == "successive_halving" else 1)
    assert len(list((folder / "checkpoints").glob("*.npz"))) == len(record["finalists"])
    assert not (tmp_path / "experiments" / "validation_reads.json").exists()
    assert Runner(folder, tmp_path).run()["state"] == "complete"
    assert frozen == history.read_bytes()


def test_interrupted_mlp_resumes_exactly(tmp_path):
    from src.ai.mlp import MLP, TrainingData, preset, train
    from src.ai.mlp.continuation import EpochStore

    rng = np.random.default_rng(7)
    x = rng.normal(size=(90, 8))
    y = (x[:, 0] > 0).astype(int)
    target = "direction_binary_v1"
    data = TrainingData(x[:60], {target: y[:60]}, x[60:], {target: y[60:]})
    arch, cfg = preset("small", (target,))
    cfg = cfg.model_copy(update={"epochs": 5, "batch_size": 8, "seed": 42})
    baseline = train(MLP(8, arch, seed=42), data, cfg)
    store = EpochStore(tmp_path / "epoch.npz", "fixture")

    def interrupt(row):
        if row["epoch"] == 2:
            raise InterruptedError

    with pytest.raises(InterruptedError):
        train(MLP(8, arch, seed=42), data, cfg, on_epoch=interrupt, continuation=store)
    resumed = train(MLP(8, arch, seed=42), data, cfg, continuation=store)
    assert resumed.history == baseline.history
    assert resumed.steps == baseline.steps
    for name in resumed.params:
        np.testing.assert_array_equal(resumed.params[name], baseline.params[name])


def test_cache_is_identical_and_repairs_corruption(tmp_path):
    from src.datasets.cache import FeatureCache

    cache = FeatureCache(tmp_path, "fixture")
    spec = DatasetSpec(profile="returns_only_v1", target="direction_binary_v1")
    frames = synthetic_frames()
    reference = build_dataset(frames, spec)
    assert (
        build_dataset(frames, spec, feature_cache=cache).fingerprint
        == reference.fingerprint
    )
    paths = sorted(tmp_path.glob("*.npz"))
    assert paths
    paths[0].write_bytes(b"interrupted")
    assert (
        build_dataset(frames, spec, feature_cache=cache).fingerprint
        == reference.fingerprint
    )
    assert paths[0].stat().st_size > 100


def test_scheduler_respects_cpu_slots_and_gpu_reservation(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from src.api import routes_experiments as api
    from src.experiments import ExperimentSpec, write_spec

    base = ExperimentSpec(name="gpu", presets=("transformer_reference",), device="auto")
    write_spec(tmp_path / "gpu", base)
    monkeypatch.setattr(api, "root", lambda: tmp_path)
    monkeypatch.setattr(api, "workers", {"gpu": SimpleNamespace(poll=lambda: None)})
    monkeypatch.setattr(api, "capacity", lambda: {"worker_limit": 2})
    assert not api._slot(base)
    assert api._slot(ExperimentSpec(name="CPU"))
    monkeypatch.setattr(api, "capacity", lambda: {"worker_limit": 1})
    assert not api._slot(ExperimentSpec(name="CPU"))


def test_resume_refuses_changed_runtime(tmp_path):
    from src.experiments import ExperimentSpec, Runner, write_spec
    from src.services.study_artifacts import read_json, write_json

    folder = tmp_path / "campaign"
    write_spec(folder, ExperimentSpec(name="runtime identity"))
    runner = Runner(folder, tmp_path)
    runner.verify_runtime()
    path = folder / "runtime_lock.json"
    write_json(path, {**read_json(path), "python": "different"})
    assert runner.run()["state"] == "failed"
    assert "runtime changed" in read_json(folder / "status.json")["message"]
