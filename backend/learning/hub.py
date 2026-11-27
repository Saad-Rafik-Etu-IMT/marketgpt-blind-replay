"""Share frozen data, finished runs and fine-tuned models between teammates.

Everyone trains locally; this tool keeps what must be common in one place:

* code                         -> git (as before)
* data identity                -> ``config/data_manifest.json``, in git
* run metrics                  -> ``results/<study-uuid>.csv``, in git
* optional: full study folders -> a private Hugging Face *dataset* repo
* optional: fine-tuned LLM     -> a private Hugging Face *model* repo

Git only, from ``backend/``::

    python -m learning.hub manifest          # freeze local raw CSVs into the manifest
    python -m learning.hub verify            # do my CSVs match the manifest?
    python -m learning.hub export            # write results/<uuid>.csv, then commit
    python -m learning.hub leaderboard       # rebuild data/leaderboard*.csv

Optional Hub commands (``pip install -e ".[hub]"`` and ``hf auth login`` once)::

    python -m learning.hub status            # what is only local / only on the Hub
    python -m learning.hub pull [--raw]      # fetch teammates' runs (and the CSVs)
    python -m learning.hub push [--dry-run] [--include-raw]
    python -m learning.hub push-model PATH --name NAME
    python -m learning.hub pull-model --name NAME

Repository ids come from ``--repo`` / ``--model-repo`` or the environment
variables ``MARKETGPT_HUB_REPO`` and ``MARKETGPT_HUB_MODEL_REPO``.

Study and experiment folders are named by UUID, so sharing is append-only:
one results file per study (no merge conflicts), only *complete* studies are
exported or pushed, an existing results file or Hub folder is never
overwritten, and ``pull`` only downloads folders that are missing locally.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

BACKEND = Path(__file__).resolve().parents[1]
DATA = BACKEND / "data"
RAW = DATA / "raw" / "yfinance"
SPLIT = BACKEND / "config" / "split.json"
MANIFEST = BACKEND / "config" / "data_manifest.json"
RESULTS = BACKEND.parent / "results"
KINDS = ("studies", "experiments")
INDEX = "hub_index"
RUN_FILE = re.compile(r"^(MLP|Transformer)-(.+)-(\d+)\.json$")
UUID = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
MANIFEST_VERSION = 1


class HubError(RuntimeError):
    """A user-facing failure (bad configuration, data mismatch, ...)."""


# --------------------------------------------------------------------------
# Data manifest: the identity of the shared raw data, versioned in git.
# --------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def build_manifest(raw: Path = RAW, split: Path = SPLIT) -> dict[str, Any]:
    files = sorted(raw.glob("*.csv"))
    if not files:
        raise HubError(f"No CSV in {raw}; download the data first.")
    entries = {}
    for path in files:
        with path.open(encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        entries[path.name] = dict(
            sha256=sha256_file(path),
            rows=len(rows),
            first_date=rows[0]["date"] if rows else None,
            last_date=rows[-1]["date"] if rows else None,
        )
    provenance = raw / "provenance.json"
    source = {}
    if provenance.is_file():
        meta = json.loads(provenance.read_text(encoding="utf-8"))
        source = {k: meta.get(k) for k in ("source", "source_version", "retrieved_at")}
    data_id = hashlib.sha256(
        "".join(f"{name}:{e['sha256']}\n" for name, e in entries.items()).encode()
    ).hexdigest()
    return dict(
        version=MANIFEST_VERSION,
        data_id=data_id,
        split_sha256=sha256_file(split),
        source=source,
        files=entries,
    )


def verify(raw: Path = RAW, manifest: Path = MANIFEST) -> dict[str, list[str]]:
    """Compare local CSVs with the manifest; empty lists mean identical data."""
    if not manifest.is_file():
        raise HubError(f"{manifest} is missing; run `python -m learning.hub manifest`.")
    expected = json.loads(manifest.read_text(encoding="utf-8"))["files"]
    local = {p.name: p for p in raw.glob("*.csv")} if raw.is_dir() else {}
    return dict(
        missing=sorted(set(expected) - set(local)),
        different=sorted(
            name
            for name in set(expected) & set(local)
            if sha256_file(local[name]) != expected[name]["sha256"]
        ),
        extra=sorted(set(local) - set(expected)),
    )


def split_matches(manifest: Path = MANIFEST, split: Path = SPLIT) -> bool:
    return json.loads(manifest.read_text(encoding="utf-8"))["split_sha256"] == (
        sha256_file(split)
    )


# --------------------------------------------------------------------------
# Local folders
# --------------------------------------------------------------------------


def local_folders(data: Path = DATA) -> dict[str, dict[str, str]]:
    """``{kind: {uuid: state}}`` for every study/experiment folder."""
    found: dict[str, dict[str, str]] = {}
    for kind in KINDS:
        found[kind] = {}
        root = data / kind
        if not root.is_dir():
            continue
        for folder in root.iterdir():
            if not (folder.is_dir() and UUID.match(folder.name)):
                continue
            try:
                state = json.loads((folder / "status.json").read_text("utf-8"))["state"]
            except (OSError, ValueError, KeyError, TypeError):
                state = "unknown"
            found[kind][folder.name] = str(state)
    return found


def is_synthetic(folder: Path) -> bool:
    """Synthetic studies are smoke tests, never shared as results."""
    try:
        return json.loads((folder / "config.json").read_text("utf-8")).get(
            "source"
        ) == "synthetic"
    except (OSError, ValueError, AttributeError):
        return False


# --------------------------------------------------------------------------
# Hub access (huggingface_hub is optional and imported lazily)
# --------------------------------------------------------------------------


def hub_api() -> Any:
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise HubError('Install the Hub client: pip install -e ".[hub]"') from exc
    return HfApi()


def remote_folders(api: Any, repo: str) -> dict[str, set[str]]:
    """``{kind: {uuid}}`` already published on the dataset repo."""
    found: dict[str, set[str]] = {kind: set() for kind in KINDS}
    if not api.repo_exists(repo, repo_type="dataset"):
        return found
    for kind in KINDS:
        try:
            entries = api.list_repo_tree(repo, path_in_repo=kind, repo_type="dataset")
            for entry in entries:
                name = entry.path.rsplit("/", 1)[-1]
                if UUID.match(name):
                    found[kind].add(name)
        except Exception as exc:  # the folder does not exist yet
            if "404" not in str(exc) and "not found" not in str(exc).lower():
                raise
    return found


def require_private(api: Any, repo: str, repo_type: str) -> None:
    api.create_repo(repo, repo_type=repo_type, private=True, exist_ok=True)
    if not api.repo_info(repo, repo_type=repo_type).private:
        raise HubError(f"{repo} is public; make it private before sharing data.")


def username(api: Any) -> str:
    try:
        return str(api.whoami()["name"])
    except Exception:
        return os.environ.get("USERNAME") or os.environ.get("USER") or "unknown"


def push(
    api: Any,
    repo: str,
    data: Path = DATA,
    *,
    dry_run: bool = False,
    include_raw: bool = False,
    out=print,
) -> list[str]:
    """Upload complete local folders that the Hub does not have yet."""
    local = local_folders(data)
    remote = remote_folders(api, repo)
    new = [
        f"{kind}/{uid}"
        for kind in KINDS
        for uid, state in sorted(local[kind].items())
        if state == "complete"
        and uid not in remote[kind]
        and not is_synthetic(data / kind / uid)
    ]
    skipped = [
        f"{kind}/{uid} ({state})"
        for kind in KINDS
        for uid, state in sorted(local[kind].items())
        if state != "complete"
    ]
    for item in skipped:
        out(f"  skip, not complete: {item}")
    if include_raw:
        problems = verify(data / "raw" / "yfinance")
        if any(problems.values()):
            raise HubError(f"Local CSVs do not match the manifest: {problems}")
    if not new and not include_raw:
        out("Nothing new to push.")
        return []
    for item in new:
        out(f"  push {item}")
    if include_raw:
        out("  push raw/yfinance (private repo only; data stays within the team)")
    if dry_run:
        return new
    require_private(api, repo, "dataset")
    who = username(api)
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    index = data / INDEX
    index.mkdir(parents=True, exist_ok=True)
    manifest_id = (
        json.loads(MANIFEST.read_text("utf-8"))["data_id"] if MANIFEST.is_file() else None
    )
    for item in new:
        kind, uid = item.split("/")
        (index / f"{kind}-{uid}.json").write_text(
            json.dumps(dict(kind=kind, id=uid, contributor=who, pushed_at=stamp,
                            data_id=manifest_id), indent=2),
            encoding="utf-8",
        )
    patterns = [f"{item}/**" for item in new]
    patterns += [f"{INDEX}/{item.replace('/', '-')}.json" for item in new]
    if include_raw:
        patterns += ["raw/yfinance/*.csv", "raw/yfinance/provenance.json"]
    api.upload_folder(
        repo_id=repo,
        repo_type="dataset",
        folder_path=str(data),
        allow_patterns=patterns,
        ignore_patterns=["**/__pycache__/**", "**/*.tmp"],
        commit_message=f"{who}: add {len(new)} run folder(s)"
        + (" and raw data" if include_raw else ""),
    )
    out(f"Pushed {len(new)} folder(s) to {repo}.")
    return new


def pull(
    repo: str,
    data: Path = DATA,
    *,
    raw: bool = False,
    api: Any = None,
    download: Any = None,
    out=print,
) -> list[str]:
    """Download the run folders missing locally (and optionally the CSVs)."""
    api = api if api is not None else hub_api()
    if download is None:
        from huggingface_hub import snapshot_download as download
    local = local_folders(data)
    remote = remote_folders(api, repo)
    missing = [
        f"{kind}/{uid}" for kind in KINDS for uid in sorted(remote[kind] - set(local[kind]))
    ]
    patterns = [f"{item}/**" for item in missing] + [f"{INDEX}/*.json"]
    if raw:
        problems = verify(data / "raw" / "yfinance")
        if any(problems[k] for k in ("missing", "different")):
            backup_raw(data / "raw" / "yfinance", problems["different"], out)
            patterns += ["raw/yfinance/*.csv", "raw/yfinance/provenance.json"]
        else:
            out("Raw CSVs already match the manifest.")
    for item in missing:
        out(f"  pull {item}")
    download(
        repo_id=repo,
        repo_type="dataset",
        local_dir=str(data),
        allow_patterns=patterns,
    )
    out(f"Pulled {len(missing)} new folder(s).")
    return missing


def backup_raw(raw: Path, names: list[str], out=print) -> Path | None:
    if not names:
        return None
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    backup = raw.parent / f"yfinance.backup-{stamp}"
    backup.mkdir(parents=True)
    for name in names:
        shutil.copy2(raw / name, backup / name)
    out(f"  kept your differing CSVs in {backup}")
    return backup


# --------------------------------------------------------------------------
# Leaderboard: one row per run, grouped only within identical data.
# --------------------------------------------------------------------------

COLUMNS = [
    "study", "contributor", "source", "model", "variant", "seed", "epochs",
    "label", "auc", "auc_low", "auc_high", "accuracy", "always_up",
    "acc_minus_always_up", "log_loss", "constant_log_loss", "macro_f1",
    "selected_epoch", "strategy_gain", "buy_hold_gain", "data", "split",
    "preprocessing", "commit", "manifest",
]
NUMERIC = {
    "seed", "epochs", "auc", "auc_low", "auc_high", "accuracy", "always_up",
    "acc_minus_always_up", "log_loss", "constant_log_loss", "macro_f1",
    "selected_epoch", "strategy_gain", "buy_hold_gain",
}


def contributors(data: Path = DATA) -> dict[str, str]:
    names = {}
    for path in (data / INDEX).glob("studies-*.json"):
        try:
            entry = json.loads(path.read_text("utf-8"))
            names[entry["id"]] = entry.get("contributor", "?")
        except (OSError, ValueError, KeyError):
            continue
    return names


def run_row(study: str, path: Path, who: str) -> dict[str, Any] | None:
    match = RUN_FILE.match(path.name)
    if not match:
        return None
    try:
        run = json.loads(path.read_text("utf-8"))
    except (OSError, ValueError):
        return None
    pooled = run.get("pooled") or {}
    curves = run.get("curves") or []
    strategies = {s.get("name"): s for s in run.get("strategies") or []}
    fingerprint = run.get("fingerprint") or {}
    auc_interval = pooled.get("aucInterval") or [None, None]
    accuracy, always = pooled.get("accuracy"), pooled.get("alwaysUpAccuracy")
    return dict(
        study=study,
        contributor=who,
        source=(run.get("protocol") or {}).get("replayAsset"),
        model=run.get("model", match.group(1)),
        variant=run.get("variant", match.group(2)),
        seed=run.get("seed", int(match.group(3))),
        epochs=run.get("epochs"),
        label=(run.get("protocol") or {}).get("label"),
        auc=pooled.get("auc"),
        auc_low=auc_interval[0],
        auc_high=auc_interval[1],
        accuracy=accuracy,
        always_up=always,
        acc_minus_always_up=(
            accuracy - always if accuracy is not None and always is not None else None
        ),
        log_loss=pooled.get("logLoss"),
        constant_log_loss=pooled.get("constantLogLoss"),
        macro_f1=run.get("macroF1"),
        selected_epoch=next((c["step"] for c in curves if c.get("selected")), None),
        strategy_gain=(strategies.get(run.get("model")) or {}).get("gain"),
        buy_hold_gain=(strategies.get("buy_and_hold") or {}).get("gain"),
        # Runs made before fingerprints existed fall back to the primary dataset.
        data=fingerprint.get("data") or f"primary:{run.get('dataset', '?')[:12]}",
        split=fingerprint.get("split"),
        preprocessing=fingerprint.get("preprocessing"),
        commit=run.get("commit"),
        manifest=None,
    )


def study_rows(folder: Path, who: str) -> list[dict[str, Any]]:
    rows = []
    for path in sorted(folder.glob("*.json")):
        row = run_row(folder.name, path, who)
        if row:
            rows.append(row)
    return rows


def git_author() -> str:
    try:
        name = subprocess.check_output(
            ["git", "config", "user.name"], cwd=BACKEND, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        name = ""
    return name or os.environ.get("USERNAME") or os.environ.get("USER") or "unknown"


def export_results(
    data: Path = DATA,
    results: Path = RESULTS,
    *,
    author: str | None = None,
    force: bool = False,
    out=print,
) -> list[Path]:
    """Write ``results/<uuid>.csv`` for each complete local study not yet exported."""
    author = author or git_author()
    who = contributors(data)
    manifest_id = (
        json.loads(MANIFEST.read_text("utf-8"))["data_id"] if MANIFEST.is_file() else None
    )
    written = []
    for uid, state in sorted(local_folders(data)["studies"].items()):
        target = results / f"{uid}.csv"
        if state != "complete":
            out(f"  skip, not complete: {uid} ({state})")
            continue
        if target.exists() and not force:
            continue
        if is_synthetic(data / "studies" / uid):
            continue
        rows = study_rows(data / "studies" / uid, who.get(uid, author))
        if not rows:
            continue
        for row in rows:
            row["manifest"] = manifest_id
        results.mkdir(parents=True, exist_ok=True)
        write_csv(target, rows, COLUMNS)
        written.append(target)
        out(f"  wrote {target.name} ({len(rows)} runs)")
    if written:
        out(f"Exported {len(written)} study file(s); commit them with: "
            f"git add {results.name} && git commit")
    else:
        out("Nothing new to export.")
    return written


def read_results(results: Path = RESULTS) -> list[dict[str, Any]]:
    rows = []
    for path in sorted(results.glob("*.csv")):
        with path.open(encoding="utf-8", newline="") as handle:
            for raw in csv.DictReader(handle):
                row: dict[str, Any] = {k: (v if v != "" else None) for k, v in raw.items()}
                for key in NUMERIC & set(row):
                    if row[key] is not None:
                        number = float(row[key])
                        row[key] = int(number) if key in {"seed", "epochs",
                                                          "selected_epoch"} else number
                rows.append(row)
    return rows


def leaderboard(
    data: Path = DATA, results: Path = RESULTS
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Committed results first, then local studies that were not exported."""
    rows = read_results(results)
    seen = {(r["study"], r["model"], r["variant"], r["seed"]) for r in rows}
    who = contributors(data)
    for folder in sorted((data / "studies").glob("*")):
        if folder.is_dir():
            for row in study_rows(folder, who.get(folder.name, "local")):
                if (row["study"], row["model"], row["variant"], row["seed"]) not in seen:
                    rows.append(row)
    groups: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        key = (row["data"], row["split"], row["label"], row["model"], row["variant"])
        groups[key].append(row)
    summary = []
    for (dataset, split, label, model, variant), members in sorted(
        groups.items(), key=lambda item: tuple(str(x) for x in item[0])
    ):
        aucs = [r["auc"] for r in members if r["auc"] is not None]
        edges = [r["acc_minus_always_up"] for r in members
                 if r["acc_minus_always_up"] is not None]
        summary.append(
            dict(
                data=dataset, split=split, label=label, model=model, variant=variant,
                runs=len(members),
                studies=len({r["study"] for r in members}),
                contributors=",".join(sorted({r["contributor"] for r in members})),
                auc_mean=statistics.fmean(aucs) if aucs else None,
                auc_std=statistics.stdev(aucs) if len(aucs) > 1 else None,
                acc_minus_always_up_mean=statistics.fmean(edges) if edges else None,
            )
        )
    return rows, summary


def write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_leaderboard(data: Path = DATA, results: Path = RESULTS, out=print) -> None:
    rows, summary = leaderboard(data, results)
    data.mkdir(parents=True, exist_ok=True)
    write_csv(data / "leaderboard.csv", rows, COLUMNS)
    if summary:
        write_csv(data / "leaderboard_summary.csv", summary, list(summary[0]))
    datasets = {s["data"] for s in summary}
    out(f"{len(rows)} runs, {len(summary)} groups -> {data / 'leaderboard.csv'}")
    if len(datasets) > 1:
        out(f"  warning: {len(datasets)} different datasets; compare within one only.")
    for s in summary:
        auc = "n/a" if s["auc_mean"] is None else f"{s['auc_mean']:.3f}"
        out(f"  {s['model']:<11} {s['variant']:<12} runs={s['runs']:<3} "
            f"AUC={auc} by {s['contributors']}  data={str(s['data'])[:12]}")


# --------------------------------------------------------------------------
# Fine-tuned models (one sub-folder per model in a private model repo)
# --------------------------------------------------------------------------


def push_model(api: Any, repo: str, path: Path, name: str, out=print) -> None:
    if not path.is_dir():
        raise HubError(f"{path} is not a folder (save_pretrained output expected).")
    require_private(api, repo, "model")
    api.upload_folder(
        repo_id=repo,
        repo_type="model",
        folder_path=str(path),
        path_in_repo=name,
        commit_message=f"{username(api)}: upload {name}",
    )
    out(f"Uploaded {path} to {repo}/{name}.")


def pull_model(repo: str, name: str, data: Path = DATA, download: Any = None,
               out=print) -> Path:
    if download is None:
        from huggingface_hub import snapshot_download as download
    target = data / "models"
    download(repo_id=repo, repo_type="model", local_dir=str(target),
             allow_patterns=[f"{name}/**"])
    out(f"Model available in {target / name}")
    return target / name


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def load_env(paths: tuple[Path, ...] = (BACKEND.parent / ".env", BACKEND / ".env")) -> None:
    """Read ``KEY=value`` lines from the git-ignored ``.env`` files.

    Variables already set in the environment win. ``HF_ACCESS_TOKEN`` becomes
    ``HF_TOKEN`` (read by huggingface_hub), and ``HF_ORGANIZATION`` +
    ``HF_DATASET`` / ``HF_MODEL`` become the repository ids.
    """
    for path in paths:
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.removeprefix("export ").split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip("\"'"))
    env = os.environ
    if env.get("HF_ACCESS_TOKEN"):
        env.setdefault("HF_TOKEN", env["HF_ACCESS_TOKEN"])
    org = env.get("HF_ORGANIZATION")
    for name, target in (("HF_DATASET", "MARKETGPT_HUB_REPO"),
                         ("HF_MODEL", "MARKETGPT_HUB_MODEL_REPO")):
        repo = env.get(name)
        if repo:
            env.setdefault(target, repo if "/" in repo or not org else f"{org}/{repo}")


def need(value: str | None, flag: str, env: str) -> str:
    if not value:
        raise HubError(f"Pass {flag} or set {env} (e.g. your-team/marketgpt-shared).")
    return value


def main(argv: list[str] | None = None) -> int:
    load_env()
    parser = argparse.ArgumentParser(prog="python -m learning.hub", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", default=os.environ.get("MARKETGPT_HUB_REPO"))
    parser.add_argument("--model-repo", default=os.environ.get("MARKETGPT_HUB_MODEL_REPO"))
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("manifest", help="freeze local CSVs into config/data_manifest.json")
    commands.add_parser("verify", help="check local CSVs against the manifest")
    p = commands.add_parser("export", help="write results/<uuid>.csv for complete studies")
    p.add_argument("--author", help="contributor name (default: git user.name)")
    p.add_argument("--force", action="store_true", help="rewrite existing files")
    commands.add_parser("status", help="compare local and Hub run folders")
    p = commands.add_parser("pull", help="download teammates' runs")
    p.add_argument("--raw", action="store_true", help="also align CSVs with the Hub")
    p = commands.add_parser("push", help="upload complete local runs")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--include-raw", action="store_true", help="also upload the CSVs")
    commands.add_parser("leaderboard", help="rebuild data/leaderboard*.csv")
    p = commands.add_parser("push-model", help="upload a fine-tuned model folder")
    p.add_argument("path", type=Path)
    p.add_argument("--name", required=True)
    p = commands.add_parser("pull-model", help="download a fine-tuned model folder")
    p.add_argument("--name", required=True)
    args = parser.parse_args(argv)

    try:
        if args.command == "manifest":
            manifest = build_manifest()
            MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            print(f"{len(manifest['files'])} files, data_id {manifest['data_id'][:12]} "
                  f"-> {MANIFEST.relative_to(BACKEND)} (commit it)")
        elif args.command == "verify":
            problems = verify()
            same_split = split_matches()
            for kind, names in problems.items():
                for name in names:
                    print(f"  {kind}: {name}")
            if not same_split:
                print("  config/split.json differs from the manifest")
            if any(problems[k] for k in ("missing", "different")) or not same_split:
                print("Data differs from the shared manifest.")
                return 1
            print("Local data matches the shared manifest.")
        elif args.command == "export":
            export_results(author=args.author, force=args.force)
            write_leaderboard()
        elif args.command == "status":
            repo = need(args.repo, "--repo", "MARKETGPT_HUB_REPO")
            remote = remote_folders(hub_api(), repo)
            for kind, folders in local_folders().items():
                only_local = sorted(set(folders) - remote[kind])
                only_remote = sorted(remote[kind] - set(folders))
                print(f"{kind}: {len(folders)} local, {len(remote[kind])} on the Hub")
                for uid in only_local:
                    print(f"  only local  {uid} ({folders[uid]})")
                for uid in only_remote:
                    print(f"  only remote {uid}")
        elif args.command == "pull":
            pull(need(args.repo, "--repo", "MARKETGPT_HUB_REPO"), raw=args.raw)
            write_leaderboard()
        elif args.command == "push":
            repo = need(args.repo, "--repo", "MARKETGPT_HUB_REPO")
            push(hub_api(), repo, dry_run=args.dry_run, include_raw=args.include_raw)
        elif args.command == "leaderboard":
            write_leaderboard()
        elif args.command == "push-model":
            repo = need(args.model_repo, "--model-repo", "MARKETGPT_HUB_MODEL_REPO")
            push_model(hub_api(), repo, args.path, args.name)
        elif args.command == "pull-model":
            repo = need(args.model_repo, "--model-repo", "MARKETGPT_HUB_MODEL_REPO")
            pull_model(repo, args.name)
    except HubError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
