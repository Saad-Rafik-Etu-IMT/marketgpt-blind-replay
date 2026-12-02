from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api import routes_experiments
from src.experiments.imports import import_source
from src.experiments.sources import health, load_frames, synthetic_frames
from src.main import create_app


def test_import_is_immutable_and_shared_with_campaigns(tmp_path, monkeypatch):
    monkeypatch.setattr(routes_experiments, "data_dir", lambda: tmp_path)
    client = TestClient(create_app())
    frame = synthetic_frames()["SYN_A"].iloc[:90]
    content = frame.to_csv().encode()
    response = client.post(
        "/api/experiments/sources/import",
        files={"file": ("sample.csv", content)},
        data={"symbol": "AAA", "origin": "generated fixture"},
    )
    assert response.status_code == 201, response.text
    name = response.json()["source"]
    with ThreadPoolExecutor(4) as pool:
        ids = list(
            pool.map(
                lambda _: import_source(tmp_path, "AAA", "generated fixture", content)[
                    "source"
                ],
                range(8),
            )
        )
    assert ids == [name] * 8
    assert len(load_frames((name,), tmp_path)[name]) == 90
    other = import_source(
        tmp_path, "AAA", "generated fixture", frame.iloc[:-1].to_csv().encode()
    )
    assert other["source"] != name
    path = tmp_path / "imports" / name / "bars.csv"
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="SHA-256"):
        load_frames((name,), tmp_path)
    assert (
        next(item for item in health(tmp_path) if item["source"] == name)["status"]
        == "unreadable"
    )
    assert (
        client.post(
            "/api/experiments/estimate", json={"name": "bad", "sources": [name]}
        ).status_code
        == 422
    )


def test_final_dates_and_duplicate_dates_refused(tmp_path):
    frame = synthetic_frames()["SYN_A"].iloc[:20].copy()
    frame.index = pd.bdate_range("2030-01-01", periods=len(frame), name="date")
    with pytest.raises(ValueError, match="development"):
        import_source(tmp_path, "AAA", "fixture", frame.to_csv().encode())
    raw = tmp_path / "raw" / "yfinance"
    raw.mkdir(parents=True)
    frame.to_csv(raw / "AAA.csv")
    with pytest.raises(ValueError, match="cutoff"):
        load_frames(("AAA",), tmp_path)
    frame.index = pd.DatetimeIndex(["2010-01-01"] * len(frame), name="date")
    frame.to_csv(raw / "AAA.csv")
    assert health(tmp_path)[0]["status"] == "unreadable"


def test_managed_snapshot_requires_original_provenance(tmp_path):
    import json

    name = import_source(tmp_path, "BBB", "fixture", synthetic_frames()["SYN_A"].iloc[:20].to_csv().encode())["source"]
    manifest = tmp_path / "imports" / name / "provenance.json"
    value = json.loads(manifest.read_text())
    value["tickers"][0]["origin"] = "changed origin"
    manifest.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="identity"):
        load_frames((name,), tmp_path)
    manifest.unlink()
    with pytest.raises(ValueError, match="provenance"):
        load_frames((name,), tmp_path)


def test_pooled_legacy_study_refuses_mixed_period_file(tmp_path, monkeypatch):
    from src.api import routes_studies

    frame = synthetic_frames()["SYN_A"].iloc[:20].copy()
    frame.to_csv(tmp_path / "AAA.csv")
    frame.index = pd.bdate_range("2030-01-01", periods=len(frame), name="date")
    frame.to_csv(tmp_path / "BBB.csv")
    monkeypatch.setattr(routes_studies, "sources", lambda: {p.stem: p for p in tmp_path.glob("*.csv")})
    response = TestClient(create_app()).post("/api/studies", json={"source": "AAA", "pooled": True})
    assert response.status_code == 422 and "cutoff" in response.text
