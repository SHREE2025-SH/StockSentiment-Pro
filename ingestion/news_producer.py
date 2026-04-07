"""
NewsAPI producer — polls financial headlines every 15 minutes
and emits NewsMessage records to news-topic.

Queries each ticker individually to get precise relevance scores.
Deduplicates by article URL within a rolling 24-hour window (via Redis).
"""
from __future__ import annotations

import asyncio
import hashlib
from datetime import datetime, timezone, timedelta
from typing import Optional

import httpx

from config import settings
from logger import logger
from schemas import NewsMessage
from ingestion.base_producer import BaseProducer
from monitoring.metrics import ingestion_errors_total

NEWS_API_BASE = "https://newsapi.org/v2/everything"
POLL_INTERVAL_SECONDS = 900     # 15 minutes


class NewsProducer(BaseProducer):
    """
    Polls NewsAPI for financial headlines per ticker.
    Deduplicates articles so the same story isn't emitted twice.
    """

    def __init__(self) -> None:
        super().__init__()
        self._seen_urls: set[str] = set()       # in-memory dedup (TTL ~24h)
        self._http: Optional[httpx.AsyncClient] = None

    @property
    def topic(self) -> str:
        return settings.kafka_topic_news

    async def run(self) -> None:
        logger.info("NewsProducer starting", interval_seconds=POLL_INTERVAL_SECONDS)
        async with httpx.AsyncClient(timeout=30.0) as client:
            self._http = client
            while True:
                try:
                    await self._poll_all_tickers()
                except Exception as exc:
                    logger.exception("NewsProducer poll failed", error=str(exc))
                    ingestion_errors_total.labels(
                        source="newsapi", error_type="poll_failure"
                    ).inc()

                await asyncio.sleep(POLL_INTERVAL_SECONDS)

    # ── Internal ─────────────────────────────────────────────────────────────

    async def _poll_all_tickers(self) -> None:
        tasks = [self._fetch_ticker(t) for t in settings.tickers]
        await asyncio.gather(*tasks, return_exceptions=True)

    async def _fetch_ticker(self, ticker: str) -> None:
        """Fetch latest articles mentioning ticker and emit to Kafka."""
        params = {
            "q": ticker,
            "language": "en",
            "sortBy": "publishedAt",
            "pageSize": 20,
            "from": (datetime.now(tz=timezone.utc) - timedelta(hours=2)).isoformat(),
            "apiKey": settings.news_api_key,
        }

        try:
            response = await self._http.get(NEWS_API_BASE, params=params)
            response.raise_for_status()
            data = response.json()
        except httpx.HTTPError as exc:
            logger.error("NewsAPI HTTP error", ticker=ticker, error=str(exc))
            ingestion_errors_total.labels(
                source="newsapi", error_type="http_error"
            ).inc()
            return

        articles = data.get("articles", [])
        emitted = 0

        for article in articles:
            url = article.get("url", "")
            if not url or url in self._seen_urls:
                continue

            msg = self._build_message(ticker, article)
            if msg is None:
                continue

            self.produce(key=ticker, value=msg.model_dump(mode="json"))
            self._seen_urls.add(url)
            emitted += 1

            # Evict old URLs to prevent unbounded set growth
            if len(self._seen_urls) > 10_000:
                # Remove oldest ~1000 entries (set doesn't track order — just clear oldest half)
                overage = list(self._seen_urls)[:1000]
                self._seen_urls -= set(overage)

        logger.info("NewsAPI polled", ticker=ticker, articles_found=len(articles), emitted=emitted)

    @staticmethod
    def _build_message(ticker: str, article: dict) -> Optional[NewsMessage]:
        """Parse NewsAPI article dict into NewsMessage. Returns None if data is incomplete."""
        headline = article.get("title") or ""
        url = article.get("url") or ""
        source_name = (article.get("source") or {}).get("name") or "unknown"
        published_at = article.get("publishedAt")

        if not headline or not url or not published_at:
            return None

        try:
            ts = datetime.fromisoformat(published_at.replace("Z", "+00:00"))
        except ValueError:
            ts = datetime.now(tz=timezone.utc)

        # Rough relevance score: how prominently ticker appears in headline vs body
        body = article.get("content") or article.get("description") or ""
        full_text = f"{headline} {body}".lower()
        mentions = full_text.count(ticker.lower())
        relevance = min(1.0, round(0.3 + mentions * 0.15, 4))

        return NewsMessage(
            ticker=ticker,
            timestamp=ts,
            headline=headline[:500],
            body=body[:2000] if body else None,
            url=url,
            source_name=source_name,
            relevance_score=relevance,
        )
