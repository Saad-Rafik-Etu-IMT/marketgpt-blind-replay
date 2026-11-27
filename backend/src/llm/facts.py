"""Point-in-time fact sheets for the LLM (tranche L1).

A fact sheet turns one dataset row into ten readable facts. Every value comes
from the T2 feature engine (bars t-lookback..t only); percentiles are fitted on
the inner-training rows only. A sheet never contains a ticker or a date: the
asset and date stay in the example metadata, outside the prompt.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

import numpy as np

Kind = Literal["percent", "level", "index", "ratio", "zscore", "share"]
Bullish = Literal["high", "low"] | None


class FactError(ValueError):
    """Unknown fact, wrong columns or a reference fitted on no data."""


@dataclass(frozen=True)
class FactSpec:
    id: str
    feature: str
    label: str
    kind: Kind
    convention: str
    bullish_when: Bullish
    """Conventional reading used only by the outcome mode; None means no direction."""


FACTS: tuple[FactSpec, ...] = (
    FactSpec(
        "F1",
        "cum_return_5",
        "5-session return",
        "percent",
        "momentum: a high value conventionally favours a rise",
        "high",
    ),
    FactSpec(
        "F2",
        "cum_return_20",
        "20-session return",
        "percent",
        "momentum: a high value conventionally favours a rise",
        "high",
    ),
    FactSpec(
        "F3",
        "dist_sma_50",
        "Distance to the 50-session average",
        "percent",
        "trend: above the average conventionally favours a rise",
        "high",
    ),
    FactSpec(
        "F4",
        "dist_sma_200",
        "Distance to the 200-session average",
        "percent",
        "trend: above the average conventionally favours a rise",
        "high",
    ),
    FactSpec(
        "F5",
        "rsi_14",
        "RSI 14",
        "index",
        "reversal: a low RSI (oversold) conventionally favours a rise",
        "low",
    ),
    FactSpec(
        "F6",
        "up_fraction_20",
        "Share of up sessions over 20",
        "share",
        "momentum: a high share conventionally favours a rise",
        "high",
    ),
    FactSpec(
        "F7",
        "realized_vol_20",
        "20-session volatility",
        "level",
        "risk: low volatility conventionally favours holding",
        "low",
    ),
    FactSpec(
        "F8",
        "vol_ratio_5_20",
        "Volatility ratio 5/20",
        "ratio",
        "risk: a falling short-term volatility conventionally favours holding",
        "low",
    ),
    FactSpec(
        "F9",
        "drawdown_252",
        "Drawdown from the 252-session high",
        "percent",
        "risk: a shallow drawdown (high value) conventionally favours holding",
        "high",
    ),
    FactSpec(
        "F10",
        "volume_z_20",
        "Volume z-score over 20",
        "zscore",
        "activity: no conventional direction",
        None,
    ),
)
FACT_FEATURES: tuple[str, ...] = tuple(f.feature for f in FACTS)
FACT_IDS: tuple[str, ...] = tuple(f.id for f in FACTS)
BY_ID: dict[str, FactSpec] = {f.id: f for f in FACTS}


def format_value(kind: Kind, value: float) -> str:
    """Fixed text for a value; the validator compares these strings exactly."""
    if not np.isfinite(value):
        return "n/a"
    if kind == "percent":
        return f"{100 * value:+.2f}%"
    if kind == "level":
        return f"{100 * value:.2f}%"
    if kind == "share":
        return f"{100 * value:.0f}%"
    if kind == "index":
        return f"{value:.1f}"
    if kind == "ratio":
        return f"{value:.2f}"
    return f"{value:+.2f}"


def bucket(percentile: float) -> str:
    if percentile < 10:
        return "very low"
    if percentile < 30:
        return "low"
    if percentile <= 70:
        return "typical"
    if percentile <= 90:
        return "high"
    return "very high"


def shown(percentile: float) -> int:
    """Integer percentile written in the sheet; buckets and stances use it too."""
    return int(np.clip(np.floor(percentile), 0, 100))


def stance(spec: FactSpec, percentile: float) -> str | None:
    """Conventional reading of an extreme value: 'long', 'flat' or None (typical / no direction)."""
    percentile = shown(percentile)
    if spec.bullish_when is None or 30 <= percentile <= 70:
        return None
    high = percentile > 70
    return "long" if high == (spec.bullish_when == "high") else "flat"


@dataclass(frozen=True)
class PercentileReference:
    """Sorted inner-training values per fact; percentiles never see evaluation rows."""

    sorted_values: tuple[np.ndarray, ...]

    @classmethod
    def fit(cls, x_raw: np.ndarray) -> PercentileReference:
        x = np.asarray(x_raw, dtype=float)
        if x.ndim != 2 or x.shape[1] != len(FACTS) or len(x) == 0:
            raise FactError(
                f"expected a non-empty (rows, {len(FACTS)}) training matrix"
            )
        return cls(tuple(np.sort(col[np.isfinite(col)]) for col in x.T))

    def neutral(self) -> dict[str, dict[str, object]]:
        """Fact at its inner-training median: the text counterpart of the teacher's occlusion."""
        return {
            spec.id: {
                "value": format_value(spec.kind, float(np.median(ref))),
                "percentile": 50,
                "level": bucket(50),
            }
            for spec, ref in zip(FACTS, self.sorted_values, strict=True)
        }

    def percentiles(self, x_raw: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(np.asarray(x_raw, dtype=float))
        out = np.empty_like(x)
        for j, ref in enumerate(self.sorted_values):
            below = np.searchsorted(ref, x[:, j], side="left")
            equal = np.searchsorted(ref, x[:, j], side="right") - below
            out[:, j] = 100 * (below + 0.5 * equal) / len(ref)
        return out


@dataclass(frozen=True)
class Fact:
    id: str
    label: str
    value: str
    percentile: int
    level: str


@dataclass(frozen=True)
class FactSheet:
    facts: tuple[Fact, ...]

    def get(self, fact_id: str) -> Fact:
        for fact in self.facts:
            if fact.id == fact_id:
                return fact
        raise FactError(f"unknown fact {fact_id!r}")

    def occlude(self, fact_id: str, neutral: dict[str, dict[str, object]]) -> FactSheet:
        """Same sheet with one fact replaced by its neutral (median) value."""
        self.get(fact_id)
        n = neutral[fact_id]
        return FactSheet(
            tuple(
                (
                    Fact(
                        f.id,
                        f.label,
                        str(n["value"]),
                        int(n["percentile"]),
                        str(n["level"]),
                    )
                    if f.id == fact_id
                    else f
                )
                for f in self.facts
            )
        )

    @classmethod
    def from_dict(cls, facts: list[dict[str, object]]) -> FactSheet:
        return cls(
            tuple(
                Fact(
                    str(f["id"]),
                    str(f["label"]),
                    str(f["value"]),
                    int(f["percentile"]),  # type: ignore[call-overload]
                    str(f["level"]),
                )
                for f in facts
            )
        )

    def render(self) -> str:
        return "\n".join(
            f"{f.id} | {f.label} | {f.value} | percentile {f.percentile} ({f.level})"
            for f in self.facts
        )

    def to_dict(self) -> list[dict[str, object]]:
        return [asdict(f) for f in self.facts]


def check_columns(columns: tuple[str, ...]) -> None:
    if tuple(columns) != FACT_FEATURES:
        raise FactError(f"dataset columns must be exactly {FACT_FEATURES}")


def fact_sheets(x_raw: np.ndarray, reference: PercentileReference) -> list[FactSheet]:
    """One sheet per row of unscaled feature values (columns in ``FACT_FEATURES`` order)."""
    x = np.atleast_2d(np.asarray(x_raw, dtype=float))
    pct = reference.percentiles(x)
    sheets = []
    for row, prow in zip(x, pct, strict=True):
        sheets.append(
            FactSheet(
                tuple(
                    Fact(
                        spec.id,
                        spec.label,
                        format_value(spec.kind, value),
                        shown(p),
                        bucket(shown(p)),
                    )
                    for spec, value, p in zip(FACTS, row, prow, strict=True)
                )
            )
        )
    return sheets
