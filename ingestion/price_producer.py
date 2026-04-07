"""
Yahoo Finance producer — polls live OHLCV + VWAP every N seconds
and emits PriceMessage records to the prices-topic.

Uses yfinance with 1-minute interval for near-real-time data.
In production, swap for a paid WebSocket feed (Polygon.io, Alpaca, etc.).
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone

import yfinance as yf
import pandas as pd

from config import settings
from logger import logger
from schemas import PriceMessage
from ingestion.base_producer import BaseProducer
from monitoring.metrics import ingestion_errors_total


class PriceProducer(BaseProducer):
    """
    Polls Yahoo Finance for 1-minute OHLCV bars for all configured tickers.
    Emits one PriceMessage per ticker per poll cycle to `prices-topic`.
    """

    @property
    def topic(self) -> str:
        return settings.kafka_topic_prices

    async def run(self) -> None:
        logger.info(
            "PriceProducer starting",
            tickers=settings.tickers,
            interval_seconds=settings.price_poll_interval_seconds,
        )
        while True:
            try:
                await self._poll_all_tickers()
            except Exception as exc:
                logger.exception("PriceProducer poll cycle failed", error=str(exc))
                ingestion_errors_total.labels(
                    source="yahoo_finance", error_type="poll_failure"
                ).inc()

            await asyncio.sleep(settings.price_poll_interval_seconds)

    # ── Internal ─────────────────────────────────────────────────────────────

    async def _poll_all_tickers(self) -> None:
        """Download 5-minute history for all tickers in one batch call."""
        loop = asyncio.get_running_loop()

        # Run blocking yfinance download in thread pool to avoid blocking event loop
        df: pd.DataFrame = await loop.run_in_executor(
            None,
            lambda: yf.download(
                tickers=" ".join(settings.tickers),
                period="1d",
                interval="1m",
                group_by="ticker",
                auto_adjust=True,
                progress=False,
                threads=True,
            ),
        )

        if df.empty:
            logger.warning("yfinance returned empty DataFrame")
            return

        for ticker in settings.tickers:
            try:
                await loop.run_in_executor(None, self._emit_ticker, ticker, df)
            except Exception as exc:
                logger.error("Failed to emit ticker", ticker=ticker, error=str(exc))
                ingestion_errors_total.labels(
                    source="yahoo_finance", error_type="emit_error"
                ).inc()

    def _emit_ticker(self, ticker: str, df: pd.DataFrame) -> None:
        """Extract latest row for ticker and produce to Kafka."""
        try:
            # Multi-ticker DataFrames are column-multi-indexed
            if isinstance(df.columns, pd.MultiIndex):
                ticker_df = df[ticker].dropna()
            else:
                ticker_df = df.dropna()

            if ticker_df.empty:
                logger.debug("No data for ticker", ticker=ticker)
                return

            latest = ticker_df.iloc[-1]
            ts = ticker_df.index[-1]

            # Compute VWAP = sum(close * volume) / sum(volume) over the day
            vwap = None
            if "Volume" in ticker_df.columns and ticker_df["Volume"].sum() > 0:
                vwap = float(
                    (ticker_df["Close"] * ticker_df["Volume"]).sum()
                    / ticker_df["Volume"].sum()
                )

            msg = PriceMessage(
                ticker=ticker,
                timestamp=ts.to_pydatetime().replace(tzinfo=timezone.utc)
                if ts.tzinfo is None
                else ts.to_pydatetime(),
                open=float(latest["Open"]),
                high=float(latest["High"]),
                low=float(latest["Low"]),
                close=float(latest["Close"]),
                volume=int(latest["Volume"]),
                vwap=round(vwap, 4) if vwap else None,
            )

            self.produce(key=ticker, value=msg.model_dump(mode="json"))
            logger.debug("Price emitted", ticker=ticker, close=msg.close)

        except Exception as exc:
            logger.error("_emit_ticker error", ticker=ticker, error=str(exc))
            raise
