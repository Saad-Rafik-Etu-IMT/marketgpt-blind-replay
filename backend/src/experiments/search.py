"""Finite-pool, cancellable development search. The scoring adapter receives only
inner-train and inner-selection arrays. A campaign never updates the search from
historical validation, outer-fold outcomes or the protected evaluator.
"""

from pathlib import Path

import numpy as np

from src.ai.mlp import MLP, TrainingData, train
from src.services.study_artifacts import read_json, write_json

ADAPTIVE = {"successive_halving", "bayesian"}


def next_proposal(candidates, observed, seed):
    """Gaussian-process lower-confidence bound on a finite, predeclared pool.

    Numeric coordinates use normalized search-space ranges. Preset membership
    is one-hot. A fixed RBF covariance avoids fitting kernel hyperparameters to
    a handful of pilot scores. Stable candidate order breaks acquisition ties.
    """
    keys = list(candidates)
    if not observed:
        return keys[seed % len(keys)]
    presets = sorted({base for base, _ in candidates.values()})
    x = np.asarray(
        [
            [
                *(float(base == p) for p in presets),
                np.log(cfg["learning_rate"]),
                np.log1p(cfg["weight_decay"] * 1000),
                cfg["dropout"],
                np.log2(cfg["batch_size"]),
            ]
            for base, cfg in candidates.values()
        ]
    )
    x = (x - x.min(axis=0)) / np.maximum(np.ptp(x, axis=0), 1e-12)
    covariance = np.exp(-0.5 * ((x[:, None] - x[None, :]) ** 2).sum(axis=2))
    used = [keys.index(k) for k in observed]
    left = [i for i, key in enumerate(keys) if key not in observed]
    y = np.asarray(list(observed.values()))
    y = (y - y.mean()) / max(y.std(), 1e-8)
    cross = covariance[np.ix_(used, left)]
    factor = np.linalg.cholesky(
        covariance[np.ix_(used, used)] + 1e-5 * np.eye(len(used))
    )
    basis = np.linalg.solve(factor, cross)
    mean = basis.T @ np.linalg.solve(factor, y)
    sd = np.sqrt(np.maximum(0, 1 - (basis**2).sum(axis=0)))
    return keys[left[int(np.argmin(mean - 1.5 * sd))]]


def screen(spec, feature_profile: str, data: TrainingData, folder: Path, check, status):
    search = spec.search
    candidates = spec.candidates()
    path = folder / "search" / (feature_profile + ".json")
    path.parent.mkdir(exist_ok=True)
    identity = spec.fingerprint()
    record = (
        read_json(path)
        if path.exists()
        else {
            "spec_fingerprint": identity,
            "method": search.method,
            "feature_profile": feature_profile,
            "scores": {},
        }
    )
    if record["spec_fingerprint"] != identity:
        raise ValueError("Search history differs from the frozen spec")
    count = len(candidates)
    attempts = (
        count
        if search.method == "successive_halving"
        else min(count, max(2, (count + 1) // 2))
    )
    # Same pilot epoch count, same seeds and same rows for all proposals.
    epochs = max(1, min(spec.train_config(key, 0).epochs for key in candidates) // 3)
    means = {}
    for i in range(attempts):
        key = (
            list(candidates)[i]
            if search.method == "successive_halving"
            else next_proposal(candidates, means, search.seed)
        )
        scores = record["scores"].setdefault(key, {})
        for seed in spec.resolved_seeds:
            check()
            if str(seed) in scores:
                continue
            status(
                message=f"Screening {feature_profile} / {key} / seed {seed} ({epochs} pilot epochs)"
            )
            net = MLP(data.x_train.shape[1], spec.architecture(key), seed=seed)
            config = spec.train_config(key, seed).model_copy(
                update={"epochs": epochs, "patience": None}
            )
            result = train(net, data, config, on_epoch=lambda _: check())
            scores[str(seed)] = next(
                row["select_loss"] for row in result.history if row["selected"]
            )
            record["pilot_epochs"] = epochs
            write_json(path, record)
        means[key] = float(np.mean([scores[str(seed)] for seed in spec.resolved_seeds]))
    keep = (count + 1) // 2 if search.method == "successive_halving" else 1
    record["finalists"] = sorted(means, key=lambda key: (means[key], key))[:keep]
    record["means"] = means
    write_json(path, record)
    return set(record["finalists"])
