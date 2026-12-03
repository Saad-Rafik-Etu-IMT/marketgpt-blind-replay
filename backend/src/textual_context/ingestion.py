"""Normalize and deduplicate raw Finnhub news responses."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from datetime import datetime, timezone
from typing import Any

from .models import NewsItem


class NewsIngestionError(ValueError):
    """A raw Finnhub news item cannot be normalized safely."""


def _text(raw: Mapping[str, Any], field: str, *, required: bool = False) -> str | None:
    value = raw.get(field)
    if value is None:
        if required:
            raise NewsIngestionError(f"missing Finnhub field: {field}")
        return None
    if not isinstance(value, str):
        raise NewsIngestionError(f"Finnhub field {field!r} must be a string")
    value = value.strip()
    if required and not value:
        raise NewsIngestionError(f"Finnhub field {field!r} must not be empty")
    return value or None


def normalize_news_item(raw: Mapping[str, Any], symbol: str) -> NewsItem:
    """Convert one raw Finnhub company-news object into a ``NewsItem``."""
    if not isinstance(raw, Mapping):
        raise NewsIngestionError("Finnhub news item must be an object")

    provider_id = raw.get("id")
    if provider_id is None or isinstance(provider_id, bool):
        raise NewsIngestionError("Finnhub news item is missing a valid id")

    timestamp = raw.get("datetime")
    if isinstance(timestamp, bool) or not isinstance(timestamp, (int, float)):
        raise NewsIngestionError("Finnhub datetime must be a Unix timestamp")
    try:
        published_at = datetime.fromtimestamp(timestamp, tz=timezone.utc)
    except (OverflowError, OSError, ValueError) as exc:
        raise NewsIngestionError("Finnhub datetime is outside the supported range") from exc

    return NewsItem(
        provider_id=str(provider_id),
        symbol=symbol.strip().upper(),
        published_at=published_at,
        # Until Finnhub supplies a separate availability timestamp, publication
        # time is the conservative causal boundary for replay decisions.
        available_at=published_at,
        headline=_text(raw, "headline", required=True) or "",
        source=_text(raw, "source"),
        summary=_text(raw, "summary"),
        url=_text(raw, "url"),
    )


def normalize_news(
    raw_items: Iterable[Mapping[str, Any]],
    symbol: str,
) -> list[NewsItem]:
    """Normalize all items, deduplicate by provider id, and sort chronologically."""
    normalized_symbol = symbol.strip().upper()
    if not normalized_symbol:
        raise NewsIngestionError("symbol must not be empty")

    unique: dict[str, NewsItem] = {}
    for raw in raw_items:
        item = normalize_news_item(raw, normalized_symbol)
        unique.setdefault(item.provider_id, item)

    return sorted(unique.values(), key=lambda item: item.published_at)

