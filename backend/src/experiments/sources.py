"""Local data sources for experiments: health report, loading, synthetic demo.

Only files under ``<data_dir>/raw/yfinance/`` (written by the F1 pipeline) are
sources; names are validated against that folder, never used as paths. The
``synthetic`` source is a deterministic two-asset random walk covering the
default split, so experiments run without any downloaded data.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.split import load_split_config
from src.features.canonical import RAW_FIELDS, to_canonical

SYNTHETIC = "synthetic"
SYNTHETIC_SIGNAL = "synthetic_signal"
SOURCE_NAME = re.compile(r"^[A-Za-z0-9_-]{1,40}$")


class SourceError(ValueError):
    """Unknown or unreadable data source."""


def raw_dir(data_dir: Path) -> Path:
    return data_dir / "raw" / "yfinance"


def available(data_dir: Path) -> dict[str, Path]:
    folder = raw_dir(data_dir)
    files = {
        p.stem: p
        for p in sorted(folder.glob("*.csv"))
        if p.is_file() and SOURCE_NAME.fullmatch(p.stem)
    }
    for p in (data_dir / "imports").glob("*/bars.csv"):
        if SOURCE_NAME.fullmatch(p.parent.name):
            files[p.parent.name] = p
    return files


def _provenance(path: Path, name: str) -> dict:
    file = path.parent / "provenance.json"
    if not file.exists():
        return {}
    raw = json.loads(file.read_text(encoding="utf-8"))
    return next((t for t in raw["tickers"] if t["ticker"] == name), {})


def checked_source(path: Path, name: str):
    """Read one consistent version. A mixed-period legacy archive needs a development export."""
    record = _provenance(path, name)
    managed = path.name == "bars.csv" and path.parent.parent.name == "imports"
    if managed and not (record.get("sha256") and record.get("origin")):
        raise ValueError("Missing immutable source provenance")
    cutoff = load_split_config().validation_end
    if record.get("last_date", "") > cutoff.isoformat():
        raise ValueError(
            f"source extends beyond development cutoff {cutoff}; import a bounded export"
        )
    with path.open("rb") as stream:
        dates = pd.to_datetime(
            pd.read_csv(stream, usecols=["date"])["date"], errors="raise"
        )
        if dates.isna().any() or (dates > pd.Timestamp(cutoff)).any():
            raise ValueError(
                f"invalid dates or observations beyond development cutoff {cutoff}"
            )
        stream.seek(0)
        content = stream.read()
    digest = hashlib.sha256(content).hexdigest()
    if record.get("sha256") and digest != record["sha256"]:
        raise ValueError("CSV differs from recorded provenance SHA-256")
    if managed:
        identity = hashlib.sha256(record["origin"].encode() + b"\0" + content).hexdigest()
        if name.rsplit("_", 1)[-1] != identity[:20]:
            raise ValueError("Source identity differs from its origin or CSV")
    frame = pd.read_csv(io.BytesIO(content), parse_dates=["date"], index_col="date")
    validated = to_canonical(frame)
    if not validated.index.equals(validated.index.normalize()):
        raise ValueError("expected one daily bar per trading date")
    return frame, digest, record


def synthetic_frames(signal: bool = False) -> dict[str, pd.DataFrame]:
    """Two seeded random-walk assets, 2005-2019 business days (demonstration data)."""
    out = {}
    for name, seed, drift, vol in (
        ("SYN_A", 11, 0.0003, 0.011),
        ("SYN_B", 12, 0.0001, 0.006),
    ):
        rng = np.random.default_rng(seed)
        dates = pd.bdate_range("2005-01-03", "2019-12-31", name="date")
        n = len(dates)
        returns = rng.normal(drift, vol, n)
        if signal:
            # Deliberately strong causal autocorrelation for a positive control,
            # not an example of realistic market skill.
            for t in range(1, n):
                returns[t] += 0.75 * returns[t - 1]
        close = 100 * np.exp(np.cumsum(returns))
        opens = np.r_[
            close[0],
            close[:-1] * (1 if signal else np.exp(rng.normal(0, vol / 3, n - 1))),
        ]
        spread = np.abs(rng.normal(0, vol / 2, n))
        out[name] = pd.DataFrame(
            {
                "open": opens,
                "high": np.maximum(opens, close) * (1 + spread),
                "low": np.minimum(opens, close) * (1 - spread),
                "close": close,
                "volume": rng.integers(1_000_000, 5_000_000, n).astype(float),
                "adjusted_close": close,
            },
            index=dates,
        )
    return out


def load_frames(sources: tuple[str, ...], data_dir: Path) -> dict[str, pd.DataFrame]:
    if sources == (SYNTHETIC,):
        return synthetic_frames()
    if sources == (SYNTHETIC_SIGNAL,):
        return synthetic_frames(signal=True)
    if SYNTHETIC in sources or SYNTHETIC_SIGNAL in sources:
        raise SourceError("the synthetic source cannot be mixed with real sources")
    files = available(data_dir)
    unknown = [s for s in sources if s not in files]
    if unknown:
        raise SourceError(f"unknown local source(s): {unknown}")
    frames = {}
    for name in sources:
        try:
            frames[name], _, _ = checked_source(files[name], name)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise SourceError(f"{name}: unreadable CSV ({exc})") from exc
    return frames


def health(data_dir: Path) -> list[dict[str, Any]]:
    """Per-source rows, date range, file hash and recorded provenance hash."""
    out = []
    for name, path in available(data_dir).items():
        entry: dict[str, Any] = {"source": name, "kind": "local csv"}
        try:
            frame, digest, record = checked_source(path, name)
            entry.update(
                rows=len(frame),
                first=frame.index.min().date().isoformat(),
                last=frame.index.max().date().isoformat(),
                sha256=digest,
                status="ok",
                provenance_match=True if record.get("sha256") else None,
                origin=record.get("origin"),
                missing_cells=int(frame[list(RAW_FIELDS)].isna().sum().sum()),
            )
        except (OSError, ValueError, KeyError, TypeError) as exc:
            entry.update(status="unreadable", error=str(exc))
        out.append(entry)
    out.append(
        {
            "source": SYNTHETIC_SIGNAL,
            "kind": "generated positive control (strong causal autocorrelation)",
            "status": "ok",
        }
    )
    out.append(
        {
            "source": SYNTHETIC,
            "kind": "generated demonstration data (2 assets, 2005-2019)",
            "status": "ok",
        }
    )
    return out
