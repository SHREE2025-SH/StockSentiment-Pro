"""
Tests for shared Pydantic schemas.
These are pure unit tests — no external dependencies required.
"""
from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from schemas import (
    CompositeSignal,
    FinBERTScore,
    PriceMessage,
    SentimentLabel,
    SignalDirection,
)


class TestPriceMessage:
    def test_valid_price(self, sample_price):
        assert sample_price.ticker == "AAPL"
        assert sample_price.close == 186.8

    def test_negative_price_raises(self, now):
        with pytest.raises(ValidationError, match="Price must be positive"):
            PriceMessage(
                ticker="AAPL",
                timestamp=now,
                open=-1.0,
                high=187.5,
                low=184.2,
                close=186.8,
                volume=1000,
            )

    def test_zero_price_raises(self, now):
        with pytest.raises(ValidationError):
            PriceMessage(
                ticker="AAPL",
                timestamp=now,
                open=0.0,
                high=187.5,
                low=184.2,
                close=186.8,
                volume=1000,
            )

    def test_price_rounded_to_4dp(self, now):
        msg = PriceMessage(
            ticker="MSFT",
            timestamp=now,
            open=415.123456789,
            high=416.0,
            low=414.0,
            close=415.5,
            volume=500_000,
        )
        assert msg.open == 415.1235


class TestFinBERTScore:
    def test_valid_score(self, sample_finbert_score):
        assert sample_finbert_score.label == SentimentLabel.POSITIVE
        assert sample_finbert_score.confidence == pytest.approx(0.82)

    def test_probability_out_of_range(self, now):
        with pytest.raises(ValidationError):
            FinBERTScore(
                ticker="AAPL",
                timestamp=now,
                label=SentimentLabel.POSITIVE,
                positive=1.5,       # > 1.0 — should fail
                negative=0.07,
                neutral=0.11,
                confidence=0.82,
            )


class TestCompositeSignal:
    def test_composite_score_bounds(self, now):
        with pytest.raises(ValidationError):
            CompositeSignal(
                ticker="AAPL",
                timestamp=now,
                composite_score=1.5,   # > 1.0
                confidence_lower=0.5,
                confidence_upper=0.7,
                direction=SignalDirection.BULLISH,
                finbert_score=0.8,
                lstm_delta=1.0,
                xgb_probability=0.7,
                attention_weight_finbert=0.4,
                attention_weight_lstm=0.3,
                attention_weight_xgb=0.3,
            )

    def test_json_serialisation(self, sample_composite_signal):
        json_str = sample_composite_signal.model_dump_json()
        assert "AAPL" in json_str
        assert "bullish" in json_str

    def test_direction_enum(self, sample_composite_signal):
        assert sample_composite_signal.direction == SignalDirection.BULLISH
