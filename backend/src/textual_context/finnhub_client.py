"""Small HTTP client for Finnhub's Company News endpoint."""

from __future__ import annotations

import json
from datetime import date
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

DEFAULT_BASE_URL = "https://finnhub.io/api/v1"
COMPANY_NEWS_PATH = "company-news"


class FinnhubClientError(RuntimeError):
    """The Finnhub request could not be completed safely."""


class FinnhubClient:
    """Fetch raw company-news payloads from Finnhub.

    This class deliberately does not persist, deduplicate, score, or select news.
    Those responsibilities belong respectively to ingestion, sentiment, and
    retrieval modules.
    """

    def __init__(
        self,
        api_key: str,
        base_url: str = DEFAULT_BASE_URL,
        timeout_seconds: float = 15.0,
    ) -> None:
        if not api_key.strip():
            raise ValueError("Finnhub API key must not be empty")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")

        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._timeout_seconds = timeout_seconds

    def fetch_company_news(
        self,
        symbol: str,
        start: date,
        end: date,
    ) -> list[dict[str, Any]]:
        """Return raw news published between two inclusive calendar dates."""
        normalized_symbol = symbol.strip().upper()
        if not normalized_symbol:
            raise ValueError("symbol must not be empty")
        if start > end:
            raise ValueError("start date must be before or equal to end date")

        query = urlencode(
            {
                "symbol": normalized_symbol,
                "from": start.isoformat(),
                "to": end.isoformat(),
                "token": self._api_key,
            }
        )
        url = f"{self._base_url}/{COMPANY_NEWS_PATH}?{query}"
        request = Request(
            url,
            headers={
                "Accept": "application/json",
                "User-Agent": "marketgpt-blind-replay/0.1",
            },
        )

        try:
            with urlopen(request, timeout=self._timeout_seconds) as response:
                payload: object = json.load(response)
        except HTTPError as exc:
            # Do not include `url`: it includes the API key in the query string.
            raise FinnhubClientError(
                f"Finnhub returned HTTP {exc.code} for company news"
            ) from exc
        except (URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise FinnhubClientError(
                "Unable to retrieve a valid Finnhub company-news response"
            ) from exc

        if not isinstance(payload, list):
            raise FinnhubClientError(
                "Finnhub company-news response must be a JSON array"
            )

        if not all(isinstance(item, dict) for item in payload):
            raise FinnhubClientError(
                "Finnhub company-news response contains a non-object item"
            )

        return payload
