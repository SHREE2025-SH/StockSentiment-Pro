"""
Shared Pydantic schemas / data contracts.
Producers serialize to these models; consumers validate incoming data against them.
This ensures type safety across all services end-to-end.
"""
from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field, field_validator


# ── Enums ────────────────────────────────────────────────────────────────────

class SentimentLabel(str, Enum):
    POSITIVE = "positive"
    NEGATIVE = "negative"
    NEUTRAL = "neutral"


class SignalDirection(str, Enum):
    BULLISH = "bullish"
    BEARISH = "bearish"
    NEUTRAL = "neutral"


# ── Layer 1: Raw messages off Kafka topics ────────────────────────────────────

class PriceMessage(BaseModel):
    """Emitted to prices-topic by the Yahoo Finance producer."""
    ticker: str
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: int
    vwap: Optional[float] = None
    source: str = "yahoo_finance"

    @field_validator("close", "open", "high", "low")
    @classmethod
    def price_positive(cls, v: float) -> float:
        if v <= 0:
            raise ValueError("Price must be positive")
        return round(v, 4)


class SentimentMessage(BaseModel):
    """Emitted to sentiment-topic by Reddit/Twitter producers."""
    ticker: str
    timestamp: datetime
    text: str
    source: str                       # "reddit" | "twitter"
    source_id: str                    # post/tweet id
    upvotes: int = 0
    engagement_score: float = 0.0    # normalised


class NewsMessage(BaseModel):
    """Emitted to news-topic by NewsAPI producer."""
    ticker: str
    timestamp: datetime
    headline: str
    body: Optional[str] = None
    url: str
    source_name: str
    relevance_score: float = Field(ge=0.0, le=1.0, default=1.0)


class FilingMessage(BaseModel):
    """Emitted to filings-topic by SEC EDGAR producer."""
    ticker: str
    timestamp: datetime
    filing_type: str                  # "8-K" | "10-Q" | "10-K" etc.
    accession_number: str
    url: str
    title: str


# ── Layer 3: Model outputs ────────────────────────────────────────────────────

class FinBERTScore(BaseModel):
    ticker: str
    timestamp: datetime
    label: SentimentLabel
    positive: float = Field(ge=0.0, le=1.0)
    negative: float = Field(ge=0.0, le=1.0)
    neutral: float = Field(ge=0.0, le=1.0)
    confidence: float = Field(ge=0.0, le=1.0)
    source_count: int = 1            # how many texts were aggregated


class LSTMPrediction(BaseModel):
    ticker: str
    timestamp: datetime
    predicted_close: float
    predicted_direction: SignalDirection
    attention_weights: list[float]   # one weight per timestep
    mse_rolling: float               # rolling validation MSE


class XGBSignal(BaseModel):
    ticker: str
    timestamp: datetime
    direction: SignalDirection
    probability: float = Field(ge=0.0, le=1.0)
    feature_importances: dict[str, float]
    anomaly_score: float             # isolation forest score; >0.5 = anomaly


# ── Layer 4: Fused output ────────────────────────────────────────────────────

class CompositeSignal(BaseModel):
    """Final fused signal written to all three storage layers."""
    ticker: str
    timestamp: datetime

    # Fused score [-1.0 bearish … +1.0 bullish]
    composite_score: float = Field(ge=-1.0, le=1.0)
    confidence_lower: float
    confidence_upper: float
    direction: SignalDirection

    # Component scores (for auditability)
    finbert_score: float
    lstm_delta: float                # predicted % change
    xgb_probability: float
    attention_weight_finbert: float
    attention_weight_lstm: float
    attention_weight_xgb: float

    # Flags
    is_anomaly: bool = False
    anomaly_score: float = 0.0

    model_config = {"json_encoders": {}}

    def model_post_init(self, __context) -> None:
        pass


# ── API response schemas ──────────────────────────────────────────────────────

class SignalResponse(BaseModel):
    ticker: str
    latest_signal: CompositeSignal
    signal_history: list[CompositeSignal]
    generated_at: datetime = Field(default_factory=datetime.utcnow)


class HealthResponse(BaseModel):
    status: str
    version: str
    services: dict[str, bool]
    uptime_seconds: float
