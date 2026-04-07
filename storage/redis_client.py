"""
Redis cache client.

Three responsibilities:
  1. Latest signal cache — O(1) reads for the API /signal/{ticker} endpoint
  2. Alert state        — tracks which tickers have active alerts
  3. Pub/Sub publisher  — pushes new signals to WebSocket subscribers

Keys:
    signal:{ticker}         → JSON CompositeSignal (TTL: redis_signal_ttl)
    alert:{ticker}          → "1" if ticker has an active alert (TTL: 3600)
    channel: ss:signals     → pub/sub channel for live updates
"""
from __future__ import annotations

import json
from datetime import datetime
from typing import Optional

import redis.asyncio as aioredis

from config import settings
from logger import logger
from monitoring.metrics import storage_write_duration_seconds, storage_errors_total
from schemas import CompositeSignal


class RedisCache:
    """
    Async Redis client.
    Uses redis.asyncio for non-blocking ops inside the pipeline event loop.
    """

    SIGNAL_KEY = "signal:{ticker}"
    ALERT_KEY = "alert:{ticker}"
    PUBSUB_CHANNEL = "ss:signals"

    def __init__(self) -> None:
        self._redis: Optional[aioredis.Redis] = None

    async def init(self) -> None:
        """Connect to Redis. Must be called once at startup."""
        try:
            self._redis = aioredis.from_url(
                settings.redis_url,
                encoding="utf-8",
                decode_responses=True,
                socket_connect_timeout=5,
                socket_timeout=5,
                retry_on_timeout=True,
                health_check_interval=30,
            )
            await self._redis.ping()
            logger.info("Redis connected", url=settings.redis_url)
        except Exception as exc:
            logger.error("Redis connection failed", error=str(exc))
            raise

    async def close(self) -> None:
        if self._redis:
            await self._redis.aclose()
            logger.info("Redis connection closed")

    # ── Signal cache ──────────────────────────────────────────────────────────

    async def set_signal(self, signal: CompositeSignal) -> None:
        """Cache latest CompositeSignal for a ticker with configured TTL."""
        if not self._redis:
            return

        key = self.SIGNAL_KEY.format(ticker=signal.ticker)
        value = signal.model_dump_json()

        import time
        start = time.monotonic()
        try:
            await self._redis.setex(
                name=key,
                time=settings.redis_signal_ttl,
                value=value,
            )
            elapsed = time.monotonic() - start
            storage_write_duration_seconds.labels(backend="redis").observe(elapsed)
            logger.debug("Redis signal cached", ticker=signal.ticker, ttl=settings.redis_signal_ttl)

            # Also publish to pub/sub channel for live subscribers
            await self._redis.publish(
                self.PUBSUB_CHANNEL,
                json.dumps({"ticker": signal.ticker, "signal": value}),
            )
        except Exception as exc:
            storage_errors_total.labels(backend="redis", operation="set_signal").inc()
            logger.error("Redis set_signal failed", ticker=signal.ticker, error=str(exc))

    async def get_signal(self, ticker: str) -> Optional[dict]:
        """Return cached signal dict for ticker, or None if expired/missing."""
        if not self._redis:
            return None
        try:
            key = self.SIGNAL_KEY.format(ticker=ticker)
            raw = await self._redis.get(key)
            return json.loads(raw) if raw else None
        except Exception as exc:
            storage_errors_total.labels(backend="redis", operation="get_signal").inc()
            logger.error("Redis get_signal failed", ticker=ticker, error=str(exc))
            return None

    async def get_all_latest(self, tickers: list[str]) -> dict[str, Optional[dict]]:
        """Batch fetch latest signals for all tickers using pipeline."""
        if not self._redis or not tickers:
            return {}
        try:
            pipe = self._redis.pipeline()
            for ticker in tickers:
                pipe.get(self.SIGNAL_KEY.format(ticker=ticker))
            results = await pipe.execute()
            return {
                ticker: json.loads(raw) if raw else None
                for ticker, raw in zip(tickers, results)
            }
        except Exception as exc:
            storage_errors_total.labels(backend="redis", operation="batch_get").inc()
            logger.error("Redis batch get failed", error=str(exc))
            return {}

    # ── Alert state ───────────────────────────────────────────────────────────

    async def set_alert(self, ticker: str, ttl: int = 3600) -> None:
        """Mark ticker as having an active alert."""
        if not self._redis:
            return
        try:
            await self._redis.setex(self.ALERT_KEY.format(ticker=ticker), ttl, "1")
        except Exception as exc:
            logger.warning("Redis set_alert failed", ticker=ticker, error=str(exc))

    async def get_alert(self, ticker: str) -> bool:
        """Return True if ticker has an active alert."""
        if not self._redis:
            return False
        try:
            val = await self._redis.get(self.ALERT_KEY.format(ticker=ticker))
            return val == "1"
        except Exception:
            return False

    async def clear_alert(self, ticker: str) -> None:
        if not self._redis:
            return
        try:
            await self._redis.delete(self.ALERT_KEY.format(ticker=ticker))
        except Exception:
            pass

    # ── Health ────────────────────────────────────────────────────────────────

    async def health_check(self) -> bool:
        if not self._redis:
            return False
        try:
            return await self._redis.ping()
        except Exception:
            return False
