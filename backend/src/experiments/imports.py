"""Atomically publish immutable, content-identified development CSV snapshots."""

import hashlib
import io
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from src.data.pipeline import process_ticker
from src.data.split import load_split_config
from src.experiments.sources import SYNTHETIC, SYNTHETIC_SIGNAL

MAX_BYTES = 8 * 1024 * 1024


def import_source(data_dir: Path, symbol: str, origin: str, content: bytes) -> dict:
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,16}", symbol) or symbol.lower() in {
        SYNTHETIC,
        SYNTHETIC_SIGNAL,
    }:
        raise ValueError(
            "Provide a source symbol of 1–16 letters, numbers, underscores or hyphens"
        )
    if not origin.strip() or len(origin) > 240 or not 0 < len(content) <= MAX_BYTES:
        raise ValueError("Provide a CSV up to 8 MiB and its data origin")
    split = load_split_config()
    dates = pd.to_datetime(pd.read_csv(io.BytesIO(content), usecols=["date"])["date"])
    if (
        dates.isna().any()
        or not dates.equals(dates.dt.normalize())
        or (dates > pd.Timestamp(split.validation_end)).any()
    ):
        raise ValueError(
            f"Import daily development bars through {split.validation_end} only"
        )
    frame = pd.read_csv(io.BytesIO(content))
    csv, record = process_ticker(frame, symbol, split)
    payload = csv.encode()
    identity = hashlib.sha256(origin.strip().encode() + b"\0" + payload).hexdigest()
    name = f"{symbol}_{identity[:20]}"
    root = data_dir / "imports"
    root.mkdir(exist_ok=True, parents=True)
    metadata = {
        **record.model_dump(mode="json"),
        "ticker": name,
        "file": "bars.csv",
        "origin": origin.strip(),
        "imported_at": datetime.now(timezone.utc).isoformat(),
        "input_sha256": hashlib.sha256(content).hexdigest(),
    }
    with TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp) / "snapshot"
        stage.mkdir()
        (stage / "bars.csv").write_bytes(payload)
        (stage / "provenance.json").write_text(
            json.dumps({"tickers": [metadata]}), encoding="utf-8"
        )
        try:
            stage.rename(root / name)
        except OSError:
            existing = root / name
            if not existing.is_dir() or (existing / "bars.csv").read_bytes() != payload:
                raise
            metadata = json.loads(
                (existing / "provenance.json").read_text(encoding="utf-8")
            )["tickers"][0]
    return {"source": name, **metadata}
