"""
InfluxDB storage client.

Writes CompositeSignal records as time-series points to InfluxDB.
Used for fast range queries by the dashboard and API.

Measurement schema:
    measurement : "composite_signal"
    tags        : ticker, direction
    fields      : composite_score, confidence_lower, confidence_upper,
                  finbert_score, lstm_delta, xgb_probability,
                  w_finbert, w_lstm, w_xgb,
                  is_anomaly, anomaly_score
"""
from __future__ import annotations

import time
from contextlib import contextmanager
from datetime import datetime, timezone, timedelta
from typing import Optional

from influxdb_client import InfluxDBClient, Point
from influxdb_client.client.write_api import SYNCHRONOUS

from config import settings
from logger import logger
from monitoring.metrics import storage_write_duration_seconds, storage_errors_total
from schemas import CompositeSignal


class InfluxStorage:
    """InfluxDB writer/reader for composite signals."""

    def __init__(self) -> None:
        self._client = InfluxDBClient(
            url=settings.influxdb_url,
            token=settings.influxdb_token,
            org=settings.influxdb_org,
            timeout=10_000,
        )
        self._write_api = self._client.write_api(write_options=SYNCHRONOUS)
        self._query_api = self._client.query_api()
        logger.info("InfluxDB client initialised", url=settings.influxdb_url)

    # ── Write ─────────────────────────────────────────────────────────────────

    def write_signal(self, signal: CompositeSignal) -> None:
        """Write a single CompositeSignal as an InfluxDB point."""
        with storage_write_duration_seconds.labels(backend="influxdb").time():
            try:
                point = (
                    Point("composite_signal")
                    .tag("ticker", signal.ticker)
                    .tag("direction", signal.direction.value)
                    .field("composite_score", float(signal.composite_score))
                    .field("confidence_lower", float(signal.confidence_lower))
                    .field("confidence_upper", float(signal.confidence_upper))
                    .field("finbert_score", float(signal.finbert_score))
                    .field("lstm_delta", float(signal.lstm_delta))
                    .field("xgb_probability", float(signal.xgb_probability))
                    .field("w_finbert", float(signal.attention_weight_finbert))
                    .field("w_lstm", float(signal.attention_weight_lstm))
                    .field("w_xgb", float(signal.attention_weight_xgb))
                    .field("is_anomaly", int(signal.is_anomaly))
                    .field("anomaly_score", float(signal.anomaly_score))
                    .time(signal.timestamp, "s")
                )
                self._write_api.write(
                    bucket=settings.influxdb_bucket,
                    org=settings.influxdb_org,
                    record=point,
                )
                logger.debug("InfluxDB write OK", ticker=signal.ticker)
            except Exception as exc:
                storage_errors_total.labels(backend="influxdb", operation="write").inc()
                logger.error("InfluxDB write failed", ticker=signal.ticker, error=str(exc))
                raise

    def write_batch(self, signals: list[CompositeSignal]) -> None:
        """Write multiple signals in a single batch."""
        if not signals:
            return
        with storage_write_duration_seconds.labels(backend="influxdb").time():
            try:
                points = []
                for s in signals:
                    points.append(
                        Point("composite_signal")
                        .tag("ticker", s.ticker)
                        .tag("direction", s.direction.value)
                        .field("composite_score", float(s.composite_score))
                        .field("confidence_lower", float(s.confidence_lower))
                        .field("confidence_upper", float(s.confidence_upper))
                        .field("finbert_score", float(s.finbert_score))
                        .field("anomaly_score", float(s.anomaly_score))
                        .time(s.timestamp, "s")
                    )
                self._write_api.write(
                    bucket=settings.influxdb_bucket,
                    org=settings.influxdb_org,
                    record=points,
                )
                logger.info(f"InfluxDB batch write OK: {len(points)} points")
            except Exception as exc:
                storage_errors_total.labels(backend="influxdb", operation="batch_write").inc()
                logger.error("InfluxDB batch write failed", error=str(exc))
                raise

    # ── Query ─────────────────────────────────────────────────────────────────

    def query_history(
        self,
        ticker: str,
        hours: int = 24,
        limit: int = 200,
    ) -> list[dict]:
        """
        Return last `hours` of composite_signal records for ticker.
        Sorted ascending by time.
        """
        flux = f'''
from(bucket: "{settings.influxdb_bucket}")
  |> range(start: -{hours}h)
  |> filter(fn: (r) => r._measurement == "composite_signal")
  |> filter(fn: (r) => r.ticker == "{ticker}")
  |> filter(fn: (r) => r._field == "composite_score")
  |> sort(columns: ["_time"], desc: false)
  |> limit(n: {limit})
'''
        try:
            tables = self._query_api.query(flux, org=settings.influxdb_org)
            records = []
            for table in tables:
                for record in table.records:
                    records.append({
                        "timestamp": record.get_time().isoformat(),
                        "composite_score": record.get_value(),
                        "ticker": record.values.get("ticker"),
                        "direction": record.values.get("direction"),
                    })
            return records
        except Exception as exc:
            storage_errors_total.labels(backend="influxdb", operation="query").inc()
            logger.error("InfluxDB query failed", ticker=ticker, error=str(exc))
            return []

    def query_latest(self, ticker: str) -> Optional[dict]:
        """Return the single most recent signal for ticker."""
        records = self.query_history(ticker, hours=1, limit=1)
        return records[-1] if records else None

    def health_check(self) -> bool:
        """Ping InfluxDB — returns True if reachable."""
        try:
            self._client.health()
            return True
        except Exception:
            return False

    def close(self) -> None:
        self._client.close()
