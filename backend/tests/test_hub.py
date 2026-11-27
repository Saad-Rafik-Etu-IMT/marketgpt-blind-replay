"""Sharing tool: manifest, append-only push/pull and leaderboard, without network."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from learning import hub

A = "11111111-1111-1111-1111-111111111111"
B = "22222222-2222-2222-2222-222222222222"
C = "33333333-3333-3333-3333-333333333333"


def write(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def study(data: Path, uid: str, state: str = "complete", **run) -> Path:
    folder = data / "studies" / uid
    write(folder / "status.json", dict(state=state))
    write(folder / "Transformer-reference-0.json", run or dict(model="Transformer"))
    return folder


class FakeApi:
    def __init__(self, remote=None, private=True):
        self.remote = remote or {}
        self.private = private
        self.uploads = []

    def repo_exists(self, repo, repo_type):
        return True

    def list_repo_tree(self, repo, path_in_repo, repo_type):
        if path_in_repo not in self.remote:
            raise RuntimeError("404 Client Error: entry not found")
        return [SimpleNamespace(path=f"{path_in_repo}/{u}") for u in self.remote[path_in_repo]]

    def create_repo(self, *args, **kwargs):
        pass

    def repo_info(self, repo, repo_type):
        return SimpleNamespace(private=self.private)

    def whoami(self):
        return {"name": "adam"}

    def upload_folder(self, **kwargs):
        self.uploads.append(kwargs)


@pytest.fixture
def raw(tmp_path):
    folder = tmp_path / "data" / "raw" / "yfinance"
    folder.mkdir(parents=True)
    (folder / "SPY.csv").write_text("date,close\n2020-01-02,1\n2020-01-03,2\n")
    (folder / "QQQ.csv").write_text("date,close\n2020-01-02,3\n")
    split = tmp_path / "split.json"
    split.write_text('{"train_end": "2016-12-31"}')
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(hub.build_manifest(folder, split)))
    return folder, split, manifest


def test_manifest_detects_changed_missing_and_extra_csv(raw):
    folder, split, manifest = raw
    entry = json.loads(manifest.read_text())
    assert entry["files"]["SPY.csv"]["rows"] == 2
    assert entry["files"]["SPY.csv"]["last_date"] == "2020-01-03"
    assert hub.verify(folder, manifest) == dict(missing=[], different=[], extra=[])
    assert hub.split_matches(manifest, split)

    (folder / "SPY.csv").write_text("date,close\n2020-01-02,9\n")
    (folder / "QQQ.csv").unlink()
    (folder / "GLD.csv").write_text("date,close\n")
    assert hub.verify(folder, manifest) == dict(
        missing=["QQQ.csv"], different=["SPY.csv"], extra=["GLD.csv"]
    )
    split.write_text("{}")
    assert not hub.split_matches(manifest, split)


def test_manifest_requires_data(tmp_path):
    with pytest.raises(hub.HubError):
        hub.build_manifest(tmp_path, tmp_path / "split.json")
    with pytest.raises(hub.HubError):
        hub.verify(tmp_path, tmp_path / "missing.json")


def test_push_uploads_only_new_complete_folders(tmp_path):
    data = tmp_path / "data"
    study(data, A)
    study(data, B)
    study(data, C, state="running")
    smoke = study(data, "44444444-4444-4444-4444-444444444444")
    write(smoke / "config.json", dict(source="synthetic"))
    (data / "studies" / "not-a-uuid").mkdir()
    api = FakeApi(remote={"studies": [A]})
    lines = []

    assert hub.push(api, "team/repo", data, dry_run=True, out=lines.append) == [
        f"studies/{B}"
    ]
    assert not api.uploads
    assert any("not complete" in line and C in line for line in lines)

    assert hub.push(api, "team/repo", data, out=lines.append) == [f"studies/{B}"]
    upload = api.uploads[0]
    assert upload["repo_type"] == "dataset"
    assert f"studies/{B}/**" in upload["allow_patterns"]
    assert f"studies/{A}/**" not in upload["allow_patterns"]
    index = json.loads((data / "hub_index" / f"studies-{B}.json").read_text())
    assert index["contributor"] == "adam"


def test_push_refuses_public_repo_and_reports_nothing_new(tmp_path):
    data = tmp_path / "data"
    study(data, A)
    with pytest.raises(hub.HubError):
        hub.push(FakeApi(private=False), "team/repo", data, out=lambda _: None)
    lines = []
    assert hub.push(FakeApi({"studies": [A]}), "team/repo", data, out=lines.append) == []
    assert lines == ["Nothing new to push."]


def test_pull_downloads_only_missing_folders(tmp_path):
    data = tmp_path / "data"
    study(data, A)
    calls = []
    pulled = hub.pull(
        "team/repo",
        data,
        api=FakeApi(remote={"studies": [A, B], "experiments": [C]}),
        download=lambda **kwargs: calls.append(kwargs),
        out=lambda _: None,
    )
    assert pulled == [f"studies/{B}", f"experiments/{C}"]
    patterns = calls[0]["allow_patterns"]
    assert f"studies/{B}/**" in patterns and f"studies/{A}/**" not in patterns
    assert calls[0]["local_dir"] == str(data)


def test_backup_keeps_differing_csv(tmp_path):
    folder = tmp_path / "yfinance"
    folder.mkdir()
    (folder / "SPY.csv").write_text("mine")
    assert hub.backup_raw(folder, [], out=lambda _: None) is None
    backup = hub.backup_raw(folder, ["SPY.csv"], out=lambda _: None)
    assert (backup / "SPY.csv").read_text() == "mine"


def test_leaderboard_groups_by_data_and_variant(tmp_path):
    data = tmp_path / "data"
    run = dict(
        model="Transformer",
        variant="reference",
        seed=0,
        protocol=dict(label="direction", replayAsset="SPY"),
        pooled=dict(auc=0.5, aucInterval=[0.48, 0.52], accuracy=0.55,
                    alwaysUpAccuracy=0.55, logLoss=0.69, constantLogLoss=0.68),
        curves=[dict(step=1, selected=False), dict(step=2, selected=True)],
        strategies=[dict(name="Transformer", gain=0.3), dict(name="buy_and_hold", gain=0.3)],
        fingerprint=dict(data="d1", split="s1", preprocessing="p1"),
    )
    study(data, A, **run)
    study(data, B, **{**run, "pooled": {**run["pooled"], "auc": 0.6}})
    study(data, C, **{**run, "fingerprint": dict(data="d2", split="s1")})
    write(data / "studies" / A / "notes.json", {})
    write(data / "hub_index" / f"studies-{B}.json", dict(id=B, contributor="friend"))

    rows, summary = hub.leaderboard(data, tmp_path / "results")
    assert len(rows) == 3
    assert rows[0]["selected_epoch"] == 2 and rows[0]["acc_minus_always_up"] == 0
    assert {r["contributor"] for r in rows} == {"local", "friend"}
    groups = {s["data"]: s for s in summary}
    assert groups["d1"]["runs"] == 2 and groups["d1"]["auc_mean"] == pytest.approx(0.55)
    assert groups["d2"]["runs"] == 1 and groups["d2"]["auc_std"] is None

    lines = []
    hub.write_leaderboard(data, tmp_path / "results", out=lines.append)
    assert (data / "leaderboard.csv").read_text().count("\n") == 4
    assert any("2 different datasets" in line for line in lines)


def test_models_go_to_named_subfolders(tmp_path):
    api = FakeApi()
    with pytest.raises(hub.HubError):
        hub.push_model(api, "team/models", tmp_path / "absent", "lora-v1")
    hub.push_model(api, "team/models", tmp_path, "lora-v1", out=lambda _: None)
    assert api.uploads[0]["path_in_repo"] == "lora-v1"
    calls = []
    target = hub.pull_model("team/models", "lora-v1", tmp_path,
                            download=lambda **k: calls.append(k), out=lambda _: None)
    assert target == tmp_path / "models" / "lora-v1"
    assert calls[0]["allow_patterns"] == ["lora-v1/**"]


def test_cli_requires_a_repository(monkeypatch, capsys):
    monkeypatch.setattr(hub, "load_env", lambda: None)
    monkeypatch.delenv("MARKETGPT_HUB_REPO", raising=False)
    assert hub.main(["push"]) == 2
    assert "MARKETGPT_HUB_REPO" in capsys.readouterr().err


RUN = dict(
    model="Transformer",
    variant="reference",
    seed=0,
    epochs=30,
    protocol=dict(label="direction", replayAsset="SPY"),
    pooled=dict(auc=0.49, aucInterval=[0.47, 0.51], accuracy=0.55, alwaysUpAccuracy=0.55),
    curves=[dict(step=3, selected=True)],
    fingerprint=dict(data="d1", split="s1", preprocessing="p1"),
)


def test_export_writes_one_file_per_complete_study_once(tmp_path):
    data, results = tmp_path / "data", tmp_path / "results"
    study(data, A, **RUN)
    study(data, B, state="running", **RUN)
    smoke = study(data, C, **RUN)
    write(smoke / "config.json", dict(source="synthetic"))
    lines = []
    written = hub.export_results(data, results, author="adam", out=lines.append)
    assert written == [results / f"{A}.csv"]
    assert any("not complete" in line and B in line for line in lines)

    (rows,) = [hub.read_results(results)]
    assert rows[0]["contributor"] == "adam"
    assert rows[0]["seed"] == 0 and rows[0]["selected_epoch"] == 3
    assert rows[0]["auc"] == pytest.approx(0.49) and rows[0]["log_loss"] is None

    # Never overwrite someone's committed file unless forced.
    assert hub.export_results(data, results, author="other", out=lambda _: None) == []
    hub.export_results(data, results, author="other", force=True, out=lambda _: None)
    assert hub.read_results(results)[0]["contributor"] == "other"


def test_leaderboard_merges_committed_results_with_local_studies(tmp_path):
    data, results = tmp_path / "data", tmp_path / "results"
    study(tmp_path / "friend", B, **{**RUN, "pooled": {**RUN["pooled"], "auc": 0.51}})
    hub.export_results(tmp_path / "friend", results, author="friend", out=lambda _: None)
    study(data, A, **RUN)
    study(data, B, **RUN)  # also present locally: the committed row wins

    rows, summary = hub.leaderboard(data, results)
    assert sorted((r["study"], r["contributor"]) for r in rows) == [
        (A, "local"),
        (B, "friend"),
    ]
    assert summary[0]["runs"] == 2
    assert summary[0]["contributors"] == "friend,local"
    assert summary[0]["auc_mean"] == pytest.approx(0.50)


def test_cli_export(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(hub, "export_results", lambda **kw: calls.append(kw))
    monkeypatch.setattr(hub, "write_leaderboard", lambda: calls.append("board"))
    assert hub.main(["export", "--author", "adam"]) == 0
    assert calls == [dict(author="adam", force=False), "board"]


def test_env_file_provides_token_and_repositories(monkeypatch, tmp_path):
    for key in ("HF_ACCESS_TOKEN", "HF_TOKEN", "HF_ORGANIZATION", "HF_DATASET",
                "HF_MODEL", "MARKETGPT_HUB_REPO", "MARKETGPT_HUB_MODEL_REPO"):
        monkeypatch.setenv(key, "")  # records the original value for restore
        monkeypatch.delenv(key)
    env = tmp_path / ".env"
    env.write_text(
        "# secrets\nHF_ACCESS_TOKEN=hf_abc\nHF_ORGANIZATION=Groupe-LLM\n"
        'HF_DATASET="marketgpt-shared"\nexport HF_MODEL=other/models\n\nnot a pair\n'
    )
    monkeypatch.setenv("MARKETGPT_HUB_MODEL_REPO", "kept/explicit")
    hub.load_env((env, tmp_path / "absent.env"))
    import os

    assert os.environ["HF_TOKEN"] == "hf_abc"
    assert os.environ["MARKETGPT_HUB_REPO"] == "Groupe-LLM/marketgpt-shared"
    assert os.environ["MARKETGPT_HUB_MODEL_REPO"] == "kept/explicit"
