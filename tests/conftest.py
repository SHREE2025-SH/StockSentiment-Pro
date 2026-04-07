"""
Shared pytest fixtures — imported automatically by all test modules.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from typing import AsyncGenerator, Generator
from unittest.mock import AsyncMock, MagicMock

import pytest
import pytest_asyncio

from schemas import (
    CompositeSignal,
    FinBERTScore,
    LSTMPrediction,
    NewsMessage,
    PriceMessage,
    SentimentLabel,
    SentimentMessage,
    SignalDirection,
    XGBSignal,
)


# ── Event loop ───────────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def event_loop():
    """Single event loop for the whole test session."""
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


# ── Timestamps ───────────────────────────────────────────────────────────────

@pytest.fixture
def now() -> datetime:
    return datetime.now(tz=timezone.utc)


# ── Sample domain objects ────────────────────────────────────────────────────

@pytest.fixture
def sample_price(now) -> PriceMessage:
    return PriceMessage(
        ticker="AAPL",
        timestamp=now,
        open=185.0,
        high=187.5,
        low=184.2,
        close=186.8,
        volume=52_000_000,
        vwap=186.1,
    )


@pytest.fixture
def sample_sentiment(now) -> SentimentMessage:
    return SentimentMessage(
        ticker="AAPL",
        timestamp=now,
        text="Apple just crushed earnings, bullish AF",
        source="reddit",
        source_id="post_abc123",
        upvotes=1842,
        engagement_score=0.87,
    )


@pytest.fixture
def sample_news(now) -> NewsMessage:
    return NewsMessage(
        ticker="AAPL",
        timestamp=now,
        headline="Apple reports record iPhone sales amid AI supercycle",
        body="Apple Inc. reported quarterly revenue of $95.4 billion...",
        url="https://example.com/apple-earnings",
        source_name="Reuters",
        relevance_score=0.95,
    )


@pytest.fixture
def sample_finbert_score(now) -> FinBERTScore:
    return FinBERTScore(
        ticker="AAPL",
        timestamp=now,
        label=SentimentLabel.POSITIVE,
        positive=0.82,
        negative=0.07,
        neutral=0.11,
        confidence=0.82,
        source_count=15,
    )


@pytest.fixture
def sample_lstm_prediction(now) -> LSTMPrediction:
    return LSTMPrediction(
        ticker="AAPL",
        timestamp=now,
        predicted_close=189.2,
        predicted_direction=SignalDirection.BULLISH,
        attention_weights=[0.02] * 55 + [0.08, 0.12, 0.15, 0.18, 0.25],
        mse_rolling=2.14,
    )


@pytest.fixture
def sample_xgb_signal(now) -> XGBSignal:
    return XGBSignal(
        ticker="AAPL",
        timestamp=now,
        direction=SignalDirection.BULLISH,
        probability=0.74,
        feature_importances={
            "rsi_14": 0.18,
            "macd_signal": 0.14,
            "bb_width": 0.12,
            "volume_sma_ratio": 0.11,
            "close_sma_20": 0.10,
        },
        anomaly_score=0.12,
    )


@pytest.fixture
def sample_composite_signal(now) -> CompositeSignal:
    return CompositeSignal(
        ticker="AAPL",
        timestamp=now,
        composite_score=0.61,
        confidence_lower=0.52,
        confidence_upper=0.70,
        direction=SignalDirection.BULLISH,
        finbert_score=0.82,
        lstm_delta=1.28,
        xgb_probability=0.74,
        attention_weight_finbert=0.45,
        attention_weight_lstm=0.35,
        attention_weight_xgb=0.20,
        is_anomaly=False,
        anomaly_score=0.12,
    )


# ── Mock external clients ────────────────────────────────────────────────────

@pytest.fixture
def mock_kafka_producer() -> MagicMock:
    producer = MagicMock()
    producer.produce = MagicMock()
    producer.flush = MagicMock(return_value=0)
    return producer


@pytest.fixture
def mock_redis() -> AsyncMock:
    redis = AsyncMock()
    redis.set = AsyncMock(return_value=True)
    redis.get = AsyncMock(return_value=None)
    redis.ping = AsyncMock(return_value=True)
    return redis


@pytest.fixture
def mock_influxdb() -> MagicMock:
    client = MagicMock()
    client.write_api.return_value = MagicMock()
    client.query_api.return_value = MagicMock()
    return client
