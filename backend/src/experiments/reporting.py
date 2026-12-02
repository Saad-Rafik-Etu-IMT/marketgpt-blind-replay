"""Exports use saved evidence only; generating a report never trains a model."""

import csv
import io
import json
from pathlib import Path

from src.evaluation import read_evaluation
from src.services.study_artifacts import read_json


def export_report(folder: Path, kind: str) -> tuple[str, str]:
    spec = read_json(folder / "spec.json")
    status = read_json(folder / "status.json")
    runs = [read_json(p) for p in sorted((folder / "runs").glob("*.json"))]
    evaluations = {
        p.stem: read_evaluation(folder, p.stem)
        for p in sorted((folder / "evaluation").glob("*.json"))
    }
    datasets = {
        p.stem: read_json(p) for p in sorted((folder / "datasets").glob("*.json"))
    }
    searches = {
        p.stem: read_json(p) for p in sorted((folder / "search").glob("*.json"))
    }
    replays = []
    for path in sorted((folder / "replays").glob("*.json")):
        recorded = read_json(path)
        key = recorded["run"]
        current = next((r for r in runs if r["key"] == key), {})
        if recorded.get("checkpoint_sha256") != current.get("checkpoint_sha256"):
            continue
        replays.append(
            {
                "run": key,
                "asset": recorded["asset"],
                "part": recorded["part"],
                "accounting": recorded["accounting"],
                "profile_hash": recorded["profile_hash"],
                "players": [
                    {
                        k: v
                        for k, v in player.items()
                        if k not in {"events", "equity", "initial"}
                    }
                    for player in recorded["players"]
                ],
            }
        )
    if kind == "json":
        return json.dumps(
            {
                "spec": spec,
                "status": status,
                "runs": runs,
                "evaluations": evaluations,
                "datasets": datasets,
                "search_history": searches,
                "replays": replays,
            },
            indent=2,
        ), "application/json"
    if kind == "csv":
        out = io.StringIO()
        writer = csv.writer(out)
        writer.writerow(["run", "state", "partition", "target", "metric", "value"])
        for run in runs:
            for part in ("inner_validation", "validation"):
                for target, metrics in run.get(part, {}).items():
                    for name, value in metrics.items():
                        if isinstance(value, (float, int)) and not isinstance(
                            value, bool
                        ):
                            writer.writerow(
                                [run["key"], run["state"], part, target, name, value]
                            )
        for part, evaluation in evaluations.items():
            for e in evaluation["results"]:
                cohort = e["feature_profile"] + "/" + e["preset"] + "/ensemble"
                for name, result in e["baselines"].items():
                    c = result["comparison"]
                    lo, hi = c.get("familywise", {}).get("interval", [None, None])
                    for label, value in (
                        ("loss", result["loss"]),
                        ("model_minus_reference", c["mean_difference"]),
                        ("familywise_low", lo),
                        ("familywise_high", hi),
                    ):
                        writer.writerow(
                            [
                                cohort,
                                "evaluated",
                                part,
                                e["target"],
                                f"{name}.{label}",
                                value,
                            ]
                        )
        return out.getvalue(), "text/csv"
    if kind == "md":
        lines = [
            f"# {spec['spec']['name']}",
            "",
            f"State: {status['state']} · {status['done']}/{status['total']} runs.",
            "",
            f"Spec fingerprint: `{spec['fingerprint']}`",
            "",
            "## Research question",
            "",
            "Does the recorded feature and model configuration improve the registered target loss on later observations?",
            "",
            "Predeclared hypothesis: "
            + (
                spec["spec"].get("hypothesis")
                or "No hypothesis stored in this protocol."
            ),
            "",
            "## Protocol",
            "",
            "```json",
            json.dumps(spec["spec"], indent=2),
            "```",
            "",
            "## Run evidence",
            "",
            "| Run | State | Selected epoch | Parameters |",
            "|---|---|---:|---:|",
        ]
        for run in runs:
            lines.append(
                f"| {run['key']} | {run['state']} | {run.get('best_epoch', '—')} | {run.get('parameter_count', '—')} |"
            )
        lines += ["", "## Data and artifacts", ""]
        for name, ds in datasets.items():
            lines.append(
                f"- {name}: {ds['dataset_fingerprint']}. Training cutoff {ds['selection']['inner_cutoff']}."
            )
            for asset, d in ds["data"].items():
                lines.append(
                    f"  - {asset}: {d['rows']} bars from {d['first']} to {d['last']}, SHA-256 {d['fingerprint']}."
                )
            if ds.get("target"):
                lines.append(f"  - Target: {ds['target']['definition']}")
        for run in runs:
            if run.get("state") == "complete":
                lines.append(
                    f"- {run['key']}: {run.get('seconds')} training seconds on {run.get('device')}. Checkpoint manifest {run.get('checkpoint_sha256', 'identity in checkpoint manifest')}."
                )
        for part, evaluation in evaluations.items():
            lines += [
                "",
                f"## {part}",
                "",
                evaluation["ablation"]["summary"],
                "",
                "| Configuration | Target | Rows | Ensemble loss | Strongest baseline | Paired difference | Familywise 95% interval | Screening |",
                "|---|---|---:|---:|---|---:|---|---|",
            ]
            shifts = []
            for entry in evaluation["results"]:
                baseline = entry["strongest_baseline"]
                comparison = entry["baselines"][baseline]["comparison"]
                adjusted = comparison.get("familywise", {})
                lines.append(
                    f"| {entry['feature_profile']} / {entry['preset']} | {entry['target']} | {entry['rows']} | {entry['ensemble']['loss']:.6g} | {baseline} | {comparison['mean_difference']:.6g} | {adjusted.get('interval', 'unavailable')} | {adjusted.get('verdict', 'pointwise only')} |"
                )
                if entry.get("importance"):
                    top = entry["importance"][0]
                    shifts.append(
                        f"- Feature shift ({entry['feature_profile']}, {entry['target']}): {top['feature']}, loss change {top['loss_increase']:.5g}."
                    )
            if shifts:
                lines.extend(["", *shifts])
            if evaluation.get("registry"):
                lines.extend(
                    [
                        "",
                        f"Seed cohorts eligible for independent confirmation: {evaluation['registry']['eligible_count']}.",
                    ]
                )
            lines.extend(["", *[f"- {note}" for note in evaluation["notes"]]])
        lines += [
            "",
            "## Economic evidence",
            "",
            *[
                f"- {r['run']} / {r['asset']} / {player['name']}: simulated gain {player['gain']:.4%}, drawdown {player['max_drawdown']:.4%} ({r['accounting']})."
                for r in replays
                for player in r["players"]
            ],
            *(
                [
                    "No deterministic replay was recorded. The evaluation JSON distinguishes the vectorized cost sweep."
                ]
                if not replays
                else []
            ),
            "",
            "## Reproduction",
            "",
            "Open Overview and select Reproduce recorded campaign with the original source snapshot and clean revision. The JSON export contains dataset manifests, settings, per-seed history, uncertainty, regime slices and search trials.",
            "",
            "## Limitations",
            "",
            "Development evidence, not final holdout results. "
            "Seed variance and market-date uncertainty are distinct. No live-trading or profitability claim.",
        ]
        return "\n".join(lines) + "\n", "text/markdown"
    raise ValueError("Unknown export format")
