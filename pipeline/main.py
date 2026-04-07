"""
Pipeline consumer orchestrator.

Consumes from all four Kafka topics simultaneously, runs the three
inference engines, fuses the results, and writes CompositeSignal to
all three storage backends (InfluxDB + PostgreSQL + Redis).

Flow per ticker per cycle:
    sentiment-topic  ─► FinBERT.aggregate()  ─┐
    prices-topic     ─► LSTM.predict()        ─┼─► AttentionFusion.fuse() ─► write all storage
    prices-topic     ─► XGB.predict()         ─┘

Design:
    - One asyncio task per Kafka topic consumer
    - Shared in-memory buffer accumulates messages per ticker
      before running inference (configurable flush interval)
    - All three model inferences run concurrently via asyncio.gather
    - Graceful shutdown on SIGTERM/SIGINT
    - Prometheus metrics exported on port 8000
"""
from __future__ import annotations

import asyncio
import json
import signal
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Optional

import pandas as pd
import yfinance as yf
from confluent_kafka import Consumer, KafkaError, KafkaException

from config import settings
from logger import logger
from models.finbert.inference import get_finbert
from models.lstm.inference import get_lstm
from models.ensemble.xgb_inference import get_xgb
from models.ensemble.fusion import FusionRegistry
from monitoring.metrics import start_metrics_server, model_prediction_total
from storage.influx_client import InfluxStorage
from storage.postgres_client import PostgresStorage
from storage.redis_client import RedisCache
from schemas import SentimentMessage, PriceMessage

# How often (seconds) to flush buffered messages and run inference
FLUSH_INTERVAL = 60
# Minimum texts needed before running FinBERT (avoid single-text noise)
MIN_TEXTS_FOR_FINBERT = 3
# Price history cache: ticker → DataFrame
_price_cache: dict[str, pd.DataFrame] = {}


def _make_consumer(group_suffix: str) -> Consumer:
    """Create a Kafka consumer with standard config."""
    return Consumer({
        "bootstrap.servers": settings.kafka_bootstrap_servers,
        "group.id": f"{settings.kafka_consumer_group}-{group_suffix}",
        "auto.offset.reset": settings.kafka_auto_offset_reset,
        "enable.auto.commit": True,
        "session.timeout.ms": 30_000,
        "max.poll.interval.ms": 300_000,
    })


async def _fetch_price_df(ticker: str) -> Optional[pd.DataFrame]:
    """Download latest 3 months of daily OHLCV for a ticker (cached)."""
    loop = asyncio.get_running_loop()
    try:
        df = await loop.run_in_executor(
            None,
            lambda: yf.download(
                ticker, period="3mo", interval="1d",
                auto_adjust=True, progress=False,
            )
        )
        if df.empty:
            return None
        df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
        _price_cache[ticker] = df
        return df
    except Exception as exc:
        logger.warning("Price fetch failed", ticker=ticker, error=str(exc))
        return _price_cache.get(ticker)  # return stale if available


class PipelineOrchestrator:
    """
    Consumes Kafka messages, runs model inference, writes to all storage.
    """

    def __init__(self) -> None:
        # Buffers: ticker → list of text strings (for FinBERT)
        self._sentiment_buffer: dict[str, list[str]] = defaultdict(list)
        self._weight_buffer: dict[str, list[float]] = defaultdict(list)

        # Storage clients (initialised in run())
        self._influx: Optional[InfluxStorage] = None
        self._postgres: Optional[PostgresStorage] = None
        self._redis: Optional[RedisCache] = None

        # Bounded executor prevents thread starvation from heavy ML concurrent inference
        self._executor = ThreadPoolExecutor(max_workers=16)

        self._running = True

    async def run(self) -> None:
        """Main entry point — starts all consumers + flush loop."""
        logger.info("Pipeline orchestrator starting")

        # Init storage
        self._influx = InfluxStorage()
        self._postgres = PostgresStorage()
        self._redis = RedisCache()
        await self._postgres.init()
        await self._redis.init()

        # Start Prometheus metrics server
        start_metrics_server(port=8000)

        # Graceful shutdown
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGTERM, signal.SIGINT):
            loop.add_signal_handler(sig, self._shutdown)

        # Run consumers + flush loop concurrently
        await asyncio.gather(
            self._consume_sentiment(),
            self._consume_prices(),
            self._flush_loop(),
            return_exceptions=True,
        )

        # Cleanup
        await self._postgres.close()
        await self._redis.close()
        self._influx.close()
        self._executor.shutdown(wait=False)
        logger.info("Pipeline stopped cleanly")

    def _shutdown(self) -> None:
        logger.info("Shutdown signal received")
        self._running = False

    # ── Kafka consumers ───────────────────────────────────────────────────────

    async def _consume_sentiment(self) -> None:
        """Consume sentiment-topic and buffer texts per ticker."""
        loop = asyncio.get_running_loop()
        consumer = _make_consumer("sentiment")
        consumer.subscribe([
            settings.kafka_topic_sentiment,
            settings.kafka_topic_news,
            settings.kafka_topic_filings,
        ])
        logger.info("Sentiment consumer started")

        try:
            while self._running:
                msg = await loop.run_in_executor(
                    None, lambda: consumer.poll(timeout=1.0)
                )
                if msg is None:
                    continue
                if msg.error():
                    if msg.error().code() != KafkaError._PARTITION_EOF:
                        logger.error("Kafka error", error=str(msg.error()))
                    continue

                try:
                    data = json.loads(msg.value().decode("utf-8"))
                    ticker = data.get("ticker", "").upper()
                    if ticker not in settings.tickers:
                        continue

                    # Extract text from either sentiment or news message
                    text = data.get("text") or data.get("headline") or data.get("title") or ""
                    if text:
                        self._sentiment_buffer[ticker].append(text[:512])
                        engagement = float(data.get("engagement_score", 0.5))
                        self._weight_buffer[ticker].append(engagement)

                except Exception as exc:
                    logger.warning("Failed to process sentiment message", error=str(exc))

        finally:
            consumer.close()

    async def _consume_prices(self) -> None:
        """Consume prices-topic and update price cache."""
        loop = asyncio.get_running_loop()
        consumer = _make_consumer("prices")
        consumer.subscribe([settings.kafka_topic_prices])
        logger.info("Price consumer started")

        try:
            while self._running:
                msg = await loop.run_in_executor(
                    None, lambda: consumer.poll(timeout=1.0)
                )
                if msg is None:
                    continue
                if msg.error():
                    continue

                try:
                    data = json.loads(msg.value().decode("utf-8"))
                    ticker = data.get("ticker", "").upper()
                    if ticker not in settings.tickers:
                        continue

                    # Update in-memory price cache with latest row
                    ts = pd.Timestamp(data["timestamp"])
                    new_row = pd.DataFrame([{
                        "Open": data["open"],
                        "High": data["high"],
                        "Low": data["low"],
                        "Close": data["close"],
                        "Volume": data["volume"],
                    }], index=[ts])

                    if ticker in _price_cache:
                        _price_cache[ticker] = pd.concat(
                            [_price_cache[ticker], new_row]
                        ).tail(200)  # keep last 200 rows
                    else:
                        _price_cache[ticker] = new_row

                except Exception as exc:
                    logger.warning("Failed to process price message", error=str(exc))

        finally:
            consumer.close()

    # ── Inference + storage flush ─────────────────────────────────────────────

    async def _flush_loop(self) -> None:
        """Every FLUSH_INTERVAL seconds, run inference for all tickers."""
        # Pre-fetch price data on startup
        await asyncio.gather(*[
            _fetch_price_df(ticker) for ticker in settings.tickers
        ])

        while self._running:
            await asyncio.sleep(FLUSH_INTERVAL)
            await asyncio.gather(*[
                self._run_ticker(ticker) for ticker in settings.tickers
            ], return_exceptions=True)

    async def _run_ticker(self, ticker: str) -> None:
        """Run full inference pipeline for a single ticker."""
        ts = datetime.now(tz=timezone.utc)

        try:
            # Get or refresh price data
            price_df = _price_cache.get(ticker) or await _fetch_price_df(ticker)
            if price_df is None or len(price_df) < 30:
                logger.warning("Insufficient price data", ticker=ticker)
                return

            # Drain sentiment buffer
            texts = self._sentiment_buffer.pop(ticker, [])
            weights = self._weight_buffer.pop(ticker, [])

            if len(texts) < MIN_TEXTS_FOR_FINBERT:
                # Pad with neutral placeholder to avoid zero-text inference
                texts = texts or ["No significant news today."]
                weights = weights or [0.5]

            # Run all three models concurrently
            loop = asyncio.get_running_loop()
            finbert_task = loop.run_in_executor(
                self._executor,
                lambda: get_finbert().aggregate(ticker, texts, weights, ts)
            )
            lstm_task = loop.run_in_executor(
                self._executor,
                lambda: get_lstm().predict(ticker, price_df, ts)
            )
            xgb_task = loop.run_in_executor(
                self._executor,
                lambda: get_xgb().predict(ticker, price_df, ts)
            )

            finbert_score, lstm_pred, xgb_signal = await asyncio.gather(
                finbert_task, lstm_task, xgb_task
            )

            # Fuse
            fusion = FusionRegistry.get(ticker)
            signal = fusion.fuse(finbert_score, lstm_pred, xgb_signal, ts)

            logger.info(
                "Signal computed",
                ticker=ticker,
                score=f"{signal.composite_score:.4f}",
                direction=signal.direction.value,
                anomaly=signal.is_anomaly,
            )

            # Write to all storage concurrently
            await asyncio.gather(
                self._write_influx(signal),
                self._postgres.write_signal(signal),
                self._redis.set_signal(signal),
                return_exceptions=True,
            )

            # Set Redis alert if anomaly detected
            if signal.is_anomaly:
                await self._redis.set_alert(ticker)

        except Exception as exc:
            logger.error("Ticker pipeline failed", ticker=ticker, error=str(exc))

    async def _write_influx(self, signal) -> None:
        """Write to InfluxDB in thread pool (blocking client)."""
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(self._executor, self._influx.write_signal, signal)
