"""
PostgreSQL async storage client.

Writes composite signals + model audit records.
Uses asyncpg for non-blocking I/O — runs in the pipeline event loop.

Tables (defined in storage/init.sql):
    composite_signals   — full signal record per tick
    model_audit         — per-model prediction trace + latency
    tickers             — ticker metadata
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Optional

import asyncpg

from config import settings
from logger import logger
from monitoring.metrics import storage_write_duration_seconds, storage_errors_total
from schemas import CompositeSignal


class PostgresStorage:
    """
    Async PostgreSQL client using a connection pool.
    Call await init() before first use.
    """

    def __init__(self) -> None:
        self._pool: Optional[asyncpg.Pool] = None

    async def init(self) -> None:
        """Create the connection pool. Must be called once at startup."""
        try:
            self._pool = await asyncpg.create_pool(
                dsn=settings.postgres_dsn,
                min_size=2,
                max_size=10,
                command_timeout=30,
            )
            logger.info("PostgreSQL pool created", dsn=settings.postgres_dsn)
        except Exception as exc:
            logger.error("PostgreSQL pool creation failed", error=str(exc))
            raise

    async def close(self) -> None:
        if self._pool:
            await self._pool.close()
            logger.info("PostgreSQL pool closed")

    # ── Write ─────────────────────────────────────────────────────────────────

    async def write_signal(self, signal: CompositeSignal) -> None:
        """Insert a CompositeSignal into composite_signals table."""
        if not self._pool:
            raise RuntimeError("PostgreSQL pool not initialised — call await init() first")

        sql = """
            INSERT INTO composite_signals (
                ticker, timestamp,
                composite_score, confidence_lower, confidence_upper, direction,
                finbert_score, lstm_delta, xgb_probability,
                attention_weight_finbert, attention_weight_lstm, attention_weight_xgb,
                is_anomaly, anomaly_score
            ) VALUES (
                $1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14
            )
            ON CONFLICT DO NOTHING
        """
        start = __import__("time").monotonic()
        try:
            async with self._pool.acquire() as conn:
                await conn.execute(
                    sql,
                    signal.ticker,
                    signal.timestamp,
                    float(signal.composite_score),
                    float(signal.confidence_lower),
                    float(signal.confidence_upper),
                    signal.direction.value,
                    float(signal.finbert_score),
                    float(signal.lstm_delta),
                    float(signal.xgb_probability),
                    float(signal.attention_weight_finbert),
                    float(signal.attention_weight_lstm),
                    float(signal.attention_weight_xgb),
                    signal.is_anomaly,
                    float(signal.anomaly_score),
                )
            elapsed = __import__("time").monotonic() - start
            storage_write_duration_seconds.labels(backend="postgres").observe(elapsed)
            logger.debug("Postgres write OK", ticker=signal.ticker, latency_ms=f"{elapsed*1000:.1f}")
        except Exception as exc:
            storage_errors_total.labels(backend="postgres", operation="write").inc()
            logger.error("Postgres write failed", ticker=signal.ticker, error=str(exc))
            raise

    async def write_audit(
        self,
        model_name: str,
        ticker: str,
        timestamp: datetime,
        input_data: dict,
        prediction: dict,
        latency_ms: float,
        error: Optional[str] = None,
    ) -> None:
        """Write a model audit record for reproducibility / drift tracking."""
        if not self._pool:
            return

        input_hash = hashlib.sha256(
            json.dumps(input_data, sort_keys=True, default=str).encode()
        ).hexdigest()

        sql = """
            INSERT INTO model_audit (
                model_name, ticker, timestamp,
                input_hash, prediction_raw, latency_ms, error
            ) VALUES ($1, $2, $3, $4, $5, $6, $7)
        """
        try:
            async with self._pool.acquire() as conn:
                await conn.execute(
                    sql,
                    model_name, ticker, timestamp,
                    input_hash,
                    json.dumps(prediction, default=str),
                    latency_ms,
                    error,
                )
        except Exception as exc:
            storage_errors_total.labels(backend="postgres", operation="audit_write").inc()
            logger.warning("Audit write failed", model=model_name, error=str(exc))

    # ── Query ──────────────────────────────────────────────────────────────────

    async def get_latest_signal(self, ticker: str) -> Optional[dict]:
        """Return the most recent composite signal for a ticker."""
        if not self._pool:
            return None
        sql = """
            SELECT * FROM composite_signals
            WHERE ticker = $1
            ORDER BY timestamp DESC
            LIMIT 1
        """
        try:
            async with self._pool.acquire() as conn:
                row = await conn.fetchrow(sql, ticker)
            return dict(row) if row else None
        except Exception as exc:
            storage_errors_total.labels(backend="postgres", operation="query").inc()
            logger.error("Postgres query failed", ticker=ticker, error=str(exc))
            return None

    async def get_signal_history(
        self,
        ticker: str,
        limit: int = 100,
        offset: int = 0,
    ) -> list[dict]:
        """Return paginated signal history for a ticker, newest first."""
        if not self._pool:
            return []
        sql = """
            SELECT * FROM composite_signals
            WHERE ticker = $1
            ORDER BY timestamp DESC
            LIMIT $2 OFFSET $3
        """
        try:
            async with self._pool.acquire() as conn:
                rows = await conn.fetch(sql, ticker, limit, offset)
            return [dict(r) for r in rows]
        except Exception as exc:
            storage_errors_total.labels(backend="postgres", operation="history_query").inc()
            logger.error("Postgres history query failed", ticker=ticker, error=str(exc))
            return []

    async def health_check(self) -> bool:
        """Simple connectivity check."""
        if not self._pool:
            return False
        try:
            async with self._pool.acquire() as conn:
                await conn.fetchval("SELECT 1")
            return True
        except Exception:
            return False
