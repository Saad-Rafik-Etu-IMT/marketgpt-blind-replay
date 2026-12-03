"""Domain models for dated financial news and sentiment context."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import math


class TextualContextModelError(ValueError):
    """A textual-context model contains an invalid value."""


@dataclass(frozen=True, slots=True)
class NewsItem:
    """One normalized news item available to the system."""

    provider_id: str
    symbol: str
    published_at: datetime
    available_at: datetime
    headline: str
    source: str | None = None
    summary: str | None = None
    url: str | None = None

    def __post_init__(self) -> None:
        if not self.provider_id.strip() or not self.symbol.strip():
            raise TextualContextModelError("provider_id and symbol are required")
        if not self.headline.strip():
            raise TextualContextModelError("headline must not be empty")
        if self.published_at.tzinfo is None or self.available_at.tzinfo is None:
            raise TextualContextModelError("timestamps must be timezone-aware")
        if self.available_at < self.published_at:
            raise TextualContextModelError("available_at cannot precede published_at")


@dataclass(frozen=True, slots=True)
class SentimentScore:
    """Sentiment probabilities and derived score for one news item."""

    positive: float
    neutral: float
    negative: float
    model_version: str

    def __post_init__(self) -> None:
        values = (self.positive, self.neutral, self.negative)
        if not all(math.isfinite(v) and 0 <= v <= 1 for v in values):
            raise TextualContextModelError("probabilities must be finite and in [0, 1]")
        if abs(sum(values) - 1) > 1e-6:
            raise TextualContextModelError("probabilities must sum to 1")
        if not self.model_version.strip():
            raise TextualContextModelError("model_version must not be empty")

    @property
    def value(self) -> float:
        """Return a signed score in [-1, 1]."""
        return self.positive - self.negative

    @property
    def confidence(self) -> float:
        return max(self.positive, self.neutral, self.negative)


@dataclass(frozen=True, slots=True)
class ScoredNews:
    """A normalized news item paired with its sentiment score."""

    item: NewsItem
    sentiment: SentimentScore


@dataclass(frozen=True, slots=True)
class SentimentAggregate:
    """Causal sentiment indicators over a fixed look-back window."""

    symbol: str
    as_of: datetime
    window_days: int
    article_count: int
    mean_score: float
    weighted_score: float
    positive_count: int
    neutral_count: int
    negative_count: int

    def __post_init__(self) -> None:
        if not self.symbol.strip() or self.as_of.tzinfo is None:
            raise TextualContextModelError("symbol and timezone-aware as_of are required")
        if self.window_days < 1 or self.article_count < 0:
            raise TextualContextModelError("window_days and article_count are invalid")
        if not all(math.isfinite(v) and -1 <= v <= 1 for v in (self.mean_score, self.weighted_score)):
            raise TextualContextModelError("aggregate scores must be in [-1, 1]")
        if self.positive_count + self.neutral_count + self.negative_count != self.article_count:
            raise TextualContextModelError("sentiment counts must match article_count")

