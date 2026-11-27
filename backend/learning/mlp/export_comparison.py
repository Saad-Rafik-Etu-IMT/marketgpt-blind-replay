"""Export the learning model and two baselines on a shared validation replay.

Protocol (docs/training_audit.md):
- label = the return a decision earns in the replay (next open -> following open);
- an inner-validation set carved from train selects the epoch, fits the
  temperature and the default-long decision rule; validation is evaluated once;
- optionally, training pools several assets (same calendar split, no ticker
  input); the replay and the per-asset report use the primary asset.
"""

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from deep_mlp import (
    compute_best_decisions,
    predict_deep_mlp,
    train_deep_mlp,
)
from protocol import (
    LABEL_HORIZON,
    MIN_HOLD,
    HoldPolicy,
    adjusted_opens,
    executed_returns,
    fit_policy,
    inner_cutoff,
    inner_split,
    pooled_report,
)
from step8_train import fit_normalizer, make_xy, mlp_forward, normalize

from src.ai.baselines import BuyAndHoldPlayer, MovingAverageCrossoverPlayer
from src.ai.player import BinaryProbabilities, PlayerDecision
from src.ai.tokenizer import NumericReturnTokenizer
from src.core.risk_metrics import max_drawdown
from src.data.split import assign_splits, build_examples, load_split_config
from src.database import Base, build_engine, build_session_factory
from src.eval.execution import (
    DecisionWindow,
    decide_and_submit,
    load_benchmark_profile,
    resolve_outcome,
    start_benchmark_session,
)
from src.models.market import OHLCVBarORM
from src.schemas.market import OHLCVBar
from src.services.portfolio_service import current_snapshot
from src.services.replay_engine import step_session


class LearningPlayer:
    name = "MLP"

    def __init__(self, params, mean, std):
        self.params, self.mean, self.std = params, mean, std

    def decide(self, observation):
        if "scaler_median" in self.params:
            p = float(predict_deep_mlp(np.array([observation.log_returns]), self.params)[0, 1])
        else:
            x = normalize(np.array([observation.log_returns]), self.mean, self.std)
            p = float(mlp_forward(x, self.params)[0][0, 1])
        return PlayerDecision(
            "long" if p >= 0.5 else "flat", BinaryProbabilities(p, 1 - p)
        )


def synthetic_frame():
    """Sine-plus-noise positive control, 1995-2019 so train and validation are large.

    The per-bar drift 0.002*sin(t/10) is a quarter of the noise; a predictor
    knowing the phase reaches about 56-57% accuracy on validation.
    """
    rng = np.random.default_rng(41)
    dates = pd.bdate_range("1995-01-02", "2019-12-31")
    returns = rng.normal(0, 0.008, len(dates)) + 0.002 * np.sin(
        np.arange(len(dates)) / 10
    )
    closes = 100 * np.exp(np.cumsum(returns))
    opens = np.r_[closes[0], closes[:-1]]
    return pd.DataFrame(
        dict(
            open=opens,
            close=closes,
            adjusted_close=closes,
            volume=1000,
            high=np.maximum(opens, closes),
            low=np.minimum(opens, closes),
        ),
        index=dates,
    )


def dataset_timeline(frame, config):
    """Only development values; the sealed period is configuration metadata."""
    frame = frame.loc[frame.index <= pd.Timestamp(config.validation_end)]
    dates = list(frame.index.date)
    labels = assign_splits(dates, config)
    returns = np.diff(np.log(frame.adjusted_close.to_numpy()))
    return dict(
        dataset=hashlib.sha256(frame.to_csv().encode()).hexdigest(),
        split=config.model_dump(mode="json"),
        points=[
            dict(date=str(day), split=label.value, value=float(value))
            for day, previous, label, value in zip(
                dates[1:], labels[:-1], labels[1:], returns, strict=True
            )
            if label is not None and label == previous
        ],
        gapBars=sum(label is not None and label.value == "gap" for label in labels),
        first=str(dates[0]),
        last=str(dates[-1]),
    )


def prepare_asset(frame, config):
    """Examples of one asset under the executed-return label (validation cut applied)."""
    frame = frame.loc[frame.index <= pd.Timestamp(config.validation_end)].copy()
    if not frame.index.is_monotonic_increasing or not frame.index.is_unique:
        raise ValueError("Expected unique dates in chronological order")
    closes = frame.adjusted_close.to_numpy()
    if not np.isfinite(closes).all() or min(closes) <= 0:
        raise ValueError("Adjusted closes must be positive and finite")
    values = np.diff(np.log(closes))
    label_config = config.model_copy(update=dict(label_horizon=LABEL_HORIZON))
    splits = build_examples(list(frame.index[1:].date), label_config)
    opens = adjusted_opens(frame)

    def usable(indices):
        # Executed returns need finite, positive opens on bars t+2 and t+3.
        return tuple(
            t
            for t in indices
            if np.isfinite(opens[t + 2 : t + 4]).all() and (opens[t + 2 : t + 4] > 0).all()
        )

    # A 64-return window needs 65 closes inside the partition.
    val = usable(
        t for t in splits.validation if frame.index[t - 63].date() >= config.validation_start
    )
    return dict(
        frame=frame,
        values=values,
        opens=opens,
        train=usable(splits.train),
        val=val,
        bar_dates=list(frame.index.date),
    )


def windows(values, indices):
    return make_xy(values, tuple(indices), 64)[0] if len(indices) else np.zeros((0, 64))


def export(
    frame,
    origin,
    seed,
    checkpoint,
    model="MLP",
    variant="reference",
    epochs=40,
    progress=lambda message: None,
    research=False,
    *,
    config=None,
    profile=None,
    name="primary",
    pool=None,
    device="cpu",
    min_hold=MIN_HOLD,
):
    """Train, select on inner-validation, evaluate once on validation, replay.

    ``pool`` optionally maps other asset names to frames used for training,
    inner-validation and the pooled validation report.
    """
    config = config if config is not None else load_split_config()
    profile = profile if profile is not None else load_benchmark_profile()
    primary = prepare_asset(frame, config)
    frame, values, val = primary["frame"], primary["values"], primary["val"]
    if not primary["train"] or not val:
        raise ValueError("Insufficient train or validation history")
    bars = [OHLCVBar(date=d.date(), **row) for d, row in frame.to_dict("index").items()]

    assets = {name: primary}
    for other, other_frame in (pool or {}).items():
        if other != name:
            assets[other] = prepare_asset(other_frame, config)

    # Inner-validation: last 20% of the primary's training decisions, by calendar.
    cutoff = inner_cutoff([primary["bar_dates"][t + 1] for t in primary["train"]])
    parts = {}
    for key, a in assets.items():
        inner_train, inner_val = inner_split(
            a["train"], a["bar_dates"], cutoff, embargo=config.embargo
        )
        parts[key] = dict(
            xit=windows(a["values"], inner_train),
            rit=executed_returns(a["opens"], inner_train),
            xiv=windows(a["values"], inner_val),
            riv=executed_returns(a["opens"], inner_val),
            xv=windows(a["values"], a["val"]),
            rv=executed_returns(a["opens"], a["val"]),
            val_dates=[a["bar_dates"][t + 1] for t in a["val"]],
        )
    xt = np.concatenate([p["xit"] for p in parts.values()])
    yt = (np.concatenate([p["rit"] for p in parts.values()]) > 0).astype(np.int64)
    xs = np.concatenate([p["xiv"] for p in parts.values()])
    ys = (np.concatenate([p["riv"] for p in parts.values()]) > 0).astype(np.int64)
    if len(parts[name]["xiv"]) == 0 or len(xt) == 0:
        raise ValueError("Insufficient training history for an inner-validation set")
    xv, rv = parts[name]["xv"], parts[name]["rv"]
    yv = (rv > 0).astype(np.int64)
    mean, std = fit_normalizer(xt)
    return_dates = list(frame.index[1:].date)
    train_oracle = compute_best_decisions(
        values, primary["train"], dates=return_dates, split_name="train", horizon=3
    )
    val_oracle = compute_best_decisions(
        values, val, dates=return_dates, split_name="validation", horizon=3
    )

    progress("Training")
    temperature = None
    if model == "Transformer":
        from transformer_reference import fit_transformer

        predict, history, parameter_count = fit_transformer(
            xt, yt, xs, ys, seed, variant, epochs, checkpoint, device=device
        )
    else:
        params, history, parameter_count = train_deep_mlp(
            xt, yt, xs, ys, seed=seed, epochs=epochs
        )
        temperature = float(params["temperature"])
        np.savez(checkpoint, **params, mean=mean, std=std)

        def predict(windows_):
            return predict_deep_mlp(windows_, params)[:, 1]

    def batched(x):
        if len(x) == 0:
            return np.zeros(0)
        return np.concatenate([predict(b) for b in np.array_split(x, max(1, len(x) // 512))])

    progress("Fitting the decision rule on inner-validation")
    policy_fit = fit_policy(
        [(batched(p["xiv"]), p["riv"]) for p in parts.values() if len(p["xiv"])],
        min_hold=min_hold,
        cost=profile.spread_bps / 2 / 10000,
    )

    pooled = None
    if len(assets) > 1:
        progress("Scoring pooled validation")
        pv, py, pdates, passets = [], [], [], []
        for key, p in parts.items():
            if len(p["xv"]):
                pv.append(batched(p["xv"]))
                py.append((p["rv"] > 0).astype(int))
                pdates += p["val_dates"]
                passets += [key] * len(p["xv"])
        pooled = pooled_report(np.concatenate(pv), np.concatenate(py), pdates, passets)

    class Predictor:
        name = model

        def __init__(self):
            self.policy = HoldPolicy(policy_fit["flat_below"], policy_fit["min_hold"])

        def decide(self, observation):
            p = float(predict(np.array([observation.log_returns]))[0])
            target = "long" if self.policy.step(p) else "flat"
            return PlayerDecision(target, BinaryProbabilities(p, 1 - p))

    progress("Replaying three strategies")
    engine = build_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    segment = bars[val[0] - 63 : val[-1] + 3]
    accounting = "raw-price"
    if research and origin == "experimental":
        # A synthetic total-return unit anchored to the first visible raw close.
        # Its relative adjusted closes incorporate distributions and splits.
        anchor = segment[0].close / segment[0].adjusted_close
        segment = [
            bar.model_copy(
                update={
                    field: getattr(bar, field) * anchor * bar.adjusted_close / bar.close
                    for field in ("open", "high", "low", "close")
                }
            )
            for bar in segment
        ]
        accounting = "reinvested total-return index; synthetic tradable units"
    window = DecisionWindow(64, len(segment) - 2)
    strategies = []
    cases = []
    player_traces = []
    with build_session_factory(engine)() as db:
        db.add_all(OHLCVBarORM(instrument="ETF", **bar.model_dump()) for bar in segment)
        db.commit()
        for player in (
            Predictor(),
            MovingAverageCrossoverPlayer(),
            BuyAndHoldPlayer(),
        ):
            sid = start_benchmark_session(
                db, "ETF", segment[0].date, segment[-1].date, profile
            ).session_id
            step_session(db, sid, 64)
            initial = current_snapshot(db, sid)
            events = []
            equity = [profile.initial_cash]
            exposures, fees = [], []
            for i, t in enumerate(val):
                decision = decide_and_submit(db, sid, player, window, 64, profile)
                step_session(db, sid)
                result = resolve_outcome(db, decision)
                snapshot = current_snapshot(db, sid)
                if research:
                    events.append(
                        dict(
                            decision=decision.model_dump(mode="json"),
                            execution=(
                                result.model_dump(mode="json") if result else None
                            ),
                            portfolio=snapshot.model_dump(mode="json"),
                        )
                    )
                equity.append(snapshot.equity)
                exposures.append(
                    1 - snapshot.cash / snapshot.equity if snapshot.equity else 0
                )
                fees.append(snapshot.total_fees)
                if len(cases) == i:
                    cases.append(
                        dict(
                            p=decision.probabilities.long,
                            # The label: return earned from the next open to the
                            # following open (what a decision at this close earns).
                            next=float(rv[i]),
                            nextClose=float(values[t + 1]),
                            actions=[],
                        )
                    )
                cases[i]["actions"].append(
                    dict(
                        target=decision.target,
                        action=decision.action,
                        status=result.status if result else decision.action,
                        price=result.fill_price if result else None,
                        reason=(
                            result.rejection_reason
                            if result
                            else decision.pre_trade_rejection
                        ),
                    )
                )
            strategies.append(
                dict(
                    name=player.name,
                    gain=equity[-1] / equity[0] - 1,
                    dd=max_drawdown(equity),
                    equity=equity,
                    exposure=exposures,
                    fees=fees,
                )
            )
            if research:
                player_traces.append(
                    dict(
                        name=player.name,
                        initial=initial.model_dump(mode="json"),
                        events=events,
                    )
                )
    engine.dispose()
    probs = np.array([case["p"] for case in cases])
    predicted = probs >= 0.5
    diff = (predicted == yv).astype(float) - (yv == 1).astype(float)
    # Paired circular moving-block bootstrap over chronological validation decisions.
    rng = np.random.default_rng(seed)
    starts = rng.integers(len(diff), size=(1000, (len(diff) + 9) // 10))
    indices = ((starts[..., None] + np.arange(10)) % len(diff)).reshape(1000, -1)
    interval = np.quantile(diff[indices[:, : len(diff)]].mean(axis=1), [0.025, 0.975])
    f1 = []
    for cls in (0, 1):
        denominator = int((predicted == cls).sum() + (yv == cls).sum())
        f1.append(
            2 * ((predicted == cls) & (yv == cls)).sum() / denominator
            if denominator
            else 0
        )
    calibration = []
    for i in range(5):
        mask = np.minimum((probs * 5).astype(int), 4) == i
        if mask.any():
            calibration.append(
                dict(
                    count=int(mask.sum()),
                    predicted=float(probs[mask].mean()),
                    observed=float(yv[mask].mean()),
                )
            )
    bins = NumericReturnTokenizer().fit(xt).bin_edges
    inspection = []
    if research:
        progress("Measuring occlusion sensitivity")
        for start in range(0, 64, 8):
            masked = xv.copy()
            masked[:, start : start + 8] = mean
            inspection.append(batched(masked))
        for i, case in enumerate(cases):
            case["occlusion"] = [float(case["p"] - column[i]) for column in inspection]
            case["period"] = str(segment[i + 64].date)[:7]
            case["bestDecision"] = val_oracle["records"][i]["bestDecision"]
            case["forward3dReturn"] = val_oracle["records"][i]["forward3dReturn"]
            case["oracleReason"] = val_oracle["records"][i]["reason"]
    oracle_pred_match = float(np.mean(predicted.astype(int) == val_oracle["labels"]))
    oracle_f1_scores = []
    for cls in (0, 1):
        denom = int((predicted == cls).sum() + (val_oracle["labels"] == cls).sum())
        oracle_f1_scores.append(
            float(2 * ((predicted == cls) & (val_oracle["labels"] == cls)).sum() / denom)
            if denom
            else 0.0
        )
    best_decisions_payload = dict(
        horizon=val_oracle["horizon"],
        trainCount=train_oracle["count"],
        trainLongShare=train_oracle["longShare"],
        trainNaiveUpShare=train_oracle["naiveUpShare"],
        trainAgreementRate=train_oracle["agreementRate"],
        trainFilteredCount=train_oracle["naiveFilteredCount"],
        trainTrendHeldCount=train_oracle["trendHeldCount"],
        validationCount=val_oracle["count"],
        validationLongShare=val_oracle["longShare"],
        validationNaiveUpShare=val_oracle["naiveUpShare"],
        validationAgreementRate=val_oracle["agreementRate"],
        validationFilteredCount=val_oracle["naiveFilteredCount"],
        validationTrendHeldCount=val_oracle["trendHeldCount"],
        oracleCumulativeReturn=val_oracle["oracleCumulativeReturn"],
        oracleMaxDrawdown=val_oracle["oracleMaxDrawdown"],
        modelOracleAgreement=oracle_pred_match,
        modelOracleMacroF1=float(np.mean(oracle_f1_scores)),
        records=val_oracle["records"],
    )
    return dict(
        **(
            dict(
                trace=dict(
                    version=1,
                    profile=profile.model_dump(mode="json"),
                    profileHash=profile.sha256,
                    market=[bar.model_dump(mode="json") for bar in segment],
                    firstDecision=window.first_decision_index,
                    players=player_traces,
                )
            )
            if research
            else {}
        ),
        accounting=accounting,
        model=model,
        variant=variant,
        epochs=epochs,
        parameters=parameter_count,
        normalization=dict(mean=float(mean), std=float(std)),
        trainUp=float(yt.mean()),
        validationUp=float(yv.mean()),
        rows=len(frame),
        missing=int(frame.isna().sum().sum()),
        bins=list(bins),
        version=2,
        macroF1=float(np.mean(f1)),
        interval=interval.tolist(),
        calibration=calibration,
        split="validation",
        origin=origin,
        seed=seed,
        trainEnd=str(config.train_end),
        validationStart=str(segment[0].date),
        validationEnd=str(segment[-1].date),
        trainCount=len(xt),
        protocol=dict(
            label="executed: log(open[d+2] / open[d+1]) for a decision at close d",
            labelHorizon=LABEL_HORIZON,
            selection="inner-validation (lowest cross-entropy)",
            innerValidationStart=str(cutoff),
            innerValidationCount=len(xs),
            classBalance=False,
            temperature=temperature,
            decisionRule=policy_fit,
            classificationThreshold=0.5,
            device=device,
            assets=sorted(assets),
            replayAsset=name,
        ),
        pooled=pooled,
        profile=profile.profile_id,
        dataset=hashlib.sha256(frame.to_csv().encode()).hexdigest(),
        fingerprint=run_fingerprint(assets, config, model, checkpoint, mean, std),
        checkpoint=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        # A copy without .git (e.g. a remote GPU server) gets the source commit.
        commit=os.environ.get("MARKETGPT_COMMIT")
        or subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, text=True
        ).strip(),
        curves=[
            dict(
                step=h["epoch"],
                trainingLoss=h["train_loss"],
                # Selection-set loss: inner-validation, never the reported validation.
                validationLoss=h["val_loss"],
                **({"selected": h["selected"]} if "selected" in h else {}),
            )
            for h in history
        ],
        returns=values[val[0] - 63 : val[-1] + 1].tolist(),
        cases=cases,
        strategies=strategies,
        bestDecisions=best_decisions_payload,
    )


def run_fingerprint(assets, config, model, checkpoint, mean, std):
    """Identity of everything a run's numbers depend on besides code and seed.

    Two runs are comparable only when ``data``, ``split`` and ``label`` match;
    ``preprocessing`` hashes the fitted tokenizer bins (Transformer) or the
    normalizer (MLP), both learned on the training windows only.
    """

    def digest(text):
        return hashlib.sha256(text.encode()).hexdigest()

    data = digest(
        "".join(
            f"{key}:{digest(assets[key]['frame'].to_csv())}\n" for key in sorted(assets)
        )
    )
    if model == "Transformer":
        import torch

        state = torch.load(checkpoint, weights_only=True)["edges"]
    else:
        state = [float(mean), float(std)]
    return dict(
        data=data,
        split=digest(config.model_dump_json()),
        preprocessing=digest(json.dumps(state)),
    )


def load_pool(directory: Path) -> dict[str, pd.DataFrame]:
    """Every CSV of a local F1 download, keyed by file stem."""
    return {
        path.stem: pd.read_csv(path, index_col="date", parse_dates=["date"])
        for path in sorted(directory.glob("*.csv"))
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--csv", type=Path)
    source.add_argument("--synthetic", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--model", choices=["MLP", "Transformer"], default="MLP")
    parser.add_argument(
        "--device",
        default="cpu",
        help="cpu, auto (best GPU, else CPU) or cuda[:N] (Transformer only)",
    )
    parser.add_argument(
        "--pooled", action="store_true", help="also train on every CSV next to --csv"
    )
    args = parser.parse_args()
    if args.out.suffix.lower() != ".json" or (
        args.csv and args.csv.resolve() == args.out.resolve()
    ):
        parser.error("Choose a separate .json output path")
    if args.pooled and not args.csv:
        parser.error("--pooled needs --csv")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    frame = (
        synthetic_frame()
        if args.synthetic
        else pd.read_csv(args.csv, index_col="date", parse_dates=["date"])
    )
    report = export(
        frame,
        "synthetic" if args.synthetic else "experimental",
        args.seed,
        args.out.with_suffix(".pt" if args.model == "Transformer" else ".npz"),
        model=args.model,
        epochs=args.epochs,
        name="synthetic" if args.synthetic else args.csv.stem,
        pool=load_pool(args.csv.parent) if args.pooled else None,
        device=args.device,
    )
    args.out.write_text(json.dumps(report, allow_nan=False), encoding="utf-8")
