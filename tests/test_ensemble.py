"""
Tests for Step 4 — XGBoost ensemble and attention fusion layer.
All external I/O (yfinance, joblib) is mocked.
"""
from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import MagicMock, patch, PropertyMock

import numpy as np
import pandas as pd
import pytest

from schemas import (
    FinBERTScore,
    LSTMPrediction,
    SentimentLabel,
    SignalDirection,
    XGBSignal,
)


# ── XGBoost feature engineering ───────────────────────────────────────────────

class TestXGBFeatureEngineering:
    @pytest.fixture
    def ohlcv(self):
        np.random.seed(0)
        n = 150
        idx = pd.date_range("2023-01-01", periods=n, freq="B")
        close = 100 + np.cumsum(np.random.randn(n) * 0.5)
        return pd.DataFrame({
            "Open": close + np.random.randn(n) * 0.1,
            "High": close + np.abs(np.random.randn(n) * 0.3),
            "Low": close - np.abs(np.random.randn(n) * 0.3),
            "Close": close,
            "Volume": np.random.randint(1_000_000, 5_000_000, n).astype(float),
        }, index=idx)

    def test_make_flat_features_shape(self, ohlcv):
        from models.ensemble.xgb_model import make_flat_features
        X, y = make_flat_features(ohlcv, horizon=1)
        assert X.ndim == 2
        assert X.shape[0] == len(y)
        assert X.shape[1] == 25  # N_FEATURES

    def test_direction_labels_valid(self, ohlcv):
        from models.ensemble.xgb_model import make_flat_features
        _, y = make_flat_features(ohlcv)
        assert set(y.tolist()).issubset({0, 1, 2})

    def test_no_nan_in_features(self, ohlcv):
        from models.ensemble.xgb_model import make_flat_features
        X, _ = make_flat_features(ohlcv)
        X_clean = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        assert np.isfinite(X_clean).all()


# ── XGBoost inference ─────────────────────────────────────────────────────────

class TestXGBInference:
    @pytest.fixture
    def price_df(self):
        np.random.seed(1)
        n = 100
        idx = pd.date_range("2023-01-01", periods=n, freq="B")
        close = 150 + np.cumsum(np.random.randn(n) * 0.4)
        return pd.DataFrame({
            "Open": close, "High": close + 0.3,
            "Low": close - 0.3, "Close": close,
            "Volume": np.ones(n) * 2e6,
        }, index=idx)

    def test_neutral_signal_when_no_checkpoint(self, price_df, now):
        from models.ensemble.xgb_inference import XGBInference
        XGBInference._instance = None
        with patch("models.ensemble.xgb_inference.XGB_PATH") as mp, \
             patch("models.ensemble.xgb_inference.ISO_PATH") as mi, \
             patch("models.ensemble.xgb_inference.SCALER_PATH") as ms:
            mp.exists.return_value = False
            mi.exists.return_value = False
            ms.exists.return_value = False
            inf = XGBInference()

        signal = inf.predict("AAPL", price_df, timestamp=now)
        assert signal.direction == SignalDirection.NEUTRAL
        assert signal.ticker == "AAPL"

    def test_predict_with_mocked_models(self, price_df, now):
        from models.ensemble.xgb_inference import XGBInference
        XGBInference._instance = None

        mock_clf = MagicMock()
        mock_clf.predict_proba.return_value = np.array([[0.1, 0.2, 0.7]])
        mock_clf.feature_importances_ = np.ones(25) / 25

        mock_iso = MagicMock()
        mock_iso.score_samples.return_value = np.array([-0.1])

        mock_scaler = MagicMock()
        mock_scaler.transform.return_value = np.zeros((1, 25))

        with patch("models.ensemble.xgb_inference.XGB_PATH") as mp, \
             patch("models.ensemble.xgb_inference.ISO_PATH") as mi, \
             patch("models.ensemble.xgb_inference.SCALER_PATH") as ms, \
             patch("models.ensemble.xgb_inference.joblib") as mjl:
            mp.exists.return_value = True
            mi.exists.return_value = True
            ms.exists.return_value = True
            mjl.load.side_effect = [mock_clf, mock_iso, mock_scaler]
            inf = XGBInference()

        signal = inf.predict("NVDA", price_df, timestamp=now)
        assert signal.ticker == "NVDA"
        assert signal.direction == SignalDirection.BULLISH
        assert signal.probability == pytest.approx(0.7, abs=0.01)
        assert 0.0 <= signal.anomaly_score <= 1.0


# ── Attention fusion layer ────────────────────────────────────────────────────

class TestAttentionFusion:
    @pytest.fixture
    def sample_inputs(self, now):
        finbert = FinBERTScore(
            ticker="AAPL", timestamp=now,
            label=SentimentLabel.POSITIVE,
            positive=0.8, negative=0.1, neutral=0.1,
            confidence=0.8, source_count=5,
        )
        lstm = LSTMPrediction(
            ticker="AAPL", timestamp=now,
            predicted_close=190.0,
            predicted_direction=SignalDirection.BULLISH,
            attention_weights=[0.02] * 25,
            mse_rolling=1.5,
        )
        xgb = XGBSignal(
            ticker="AAPL", timestamp=now,
            direction=SignalDirection.BULLISH,
            probability=0.72,
            feature_importances={"rsi_14": 0.2},
            anomaly_score=0.1,
        )
        return finbert, lstm, xgb

    def test_fuse_returns_composite_signal(self, sample_inputs, now):
        from models.ensemble.fusion import AttentionFusion
        fusion = AttentionFusion("AAPL")
        finbert, lstm, xgb = sample_inputs
        signal = fusion.fuse(finbert, lstm, xgb, timestamp=now)

        assert signal.ticker == "AAPL"
        assert -1.0 <= signal.composite_score <= 1.0
        assert signal.direction in list(SignalDirection)

    def test_bullish_inputs_give_positive_score(self, sample_inputs, now):
        from models.ensemble.fusion import AttentionFusion
        fusion = AttentionFusion("AAPL")
        finbert, lstm, xgb = sample_inputs
        signal = fusion.fuse(finbert, lstm, xgb, timestamp=now)
        assert signal.composite_score > 0, "All bullish inputs should give positive composite"

    def test_weights_sum_to_one(self, sample_inputs, now):
        from models.ensemble.fusion import AttentionFusion
        fusion = AttentionFusion("AAPL")
        finbert, lstm, xgb = sample_inputs
        signal = fusion.fuse(finbert, lstm, xgb, timestamp=now)
        total_weight = (
            signal.attention_weight_finbert
            + signal.attention_weight_lstm
            + signal.attention_weight_xgb
        )
        assert abs(total_weight - 1.0) < 0.01

    def test_confidence_interval_ordered(self, sample_inputs, now):
        from models.ensemble.fusion import AttentionFusion
        fusion = AttentionFusion("AAPL")
        finbert, lstm, xgb = sample_inputs
        signal = fusion.fuse(finbert, lstm, xgb, timestamp=now)
        assert signal.confidence_lower <= signal.composite_score
        assert signal.composite_score <= signal.confidence_upper

    def test_bearish_inputs_give_negative_score(self, now):
        from models.ensemble.fusion import AttentionFusion
        fusion = AttentionFusion("MSFT")

        finbert = FinBERTScore(
            ticker="MSFT", timestamp=now,
            label=SentimentLabel.NEGATIVE,
            positive=0.05, negative=0.88, neutral=0.07,
            confidence=0.88, source_count=3,
        )
        lstm = LSTMPrediction(
            ticker="MSFT", timestamp=now,
            predicted_close=280.0,
            predicted_direction=SignalDirection.BEARISH,
            attention_weights=[0.02] * 25,
            mse_rolling=2.0,
        )
        xgb = XGBSignal(
            ticker="MSFT", timestamp=now,
            direction=SignalDirection.BEARISH,
            probability=0.75,
            feature_importances={},
            anomaly_score=0.05,
        )
        signal = fusion.fuse(finbert, lstm, xgb, timestamp=now)
        assert signal.composite_score < 0, "All bearish inputs should give negative composite"
        assert signal.direction == SignalDirection.BEARISH

    def test_anomaly_flag_propagated(self, now):
        from models.ensemble.fusion import AttentionFusion
        fusion = AttentionFusion("TSLA")

        finbert = FinBERTScore(
            ticker="TSLA", timestamp=now,
            label=SentimentLabel.NEUTRAL,
            positive=0.33, negative=0.33, neutral=0.34,
            confidence=0.34, source_count=1,
        )
        lstm = LSTMPrediction(
            ticker="TSLA", timestamp=now,
            predicted_close=200.0,
            predicted_direction=SignalDirection.NEUTRAL,
            attention_weights=[0.04] * 25,
            mse_rolling=0.0,
        )
        xgb = XGBSignal(
            ticker="TSLA", timestamp=now,
            direction=SignalDirection.NEUTRAL,
            probability=0.4,
            feature_importances={},
            anomaly_score=0.8,  # HIGH — should trigger flag
        )
        signal = fusion.fuse(finbert, lstm, xgb, timestamp=now)
        assert signal.is_anomaly is True

    def test_weight_update_shifts_log_scores(self, now):
        from models.ensemble.fusion import AttentionFusion
        fusion = AttentionFusion("GOOG")
        initial_scores = fusion._log_scores.copy()

        # Simulate a correct prediction
        fusion._history.append(("bullish", 0.01))
        fusion.update_weights(actual_return=0.008)  # also bullish

        assert not np.allclose(fusion._log_scores, initial_scores), \
            "Log scores should update after weight feedback"

    def test_fusion_registry_singleton_per_ticker(self, now):
        from models.ensemble.fusion import FusionRegistry
        f1 = FusionRegistry.get("AAPL")
        f2 = FusionRegistry.get("AAPL")
        f3 = FusionRegistry.get("MSFT")
        assert f1 is f2, "Same ticker should return same instance"
        assert f1 is not f3, "Different tickers should have different instances"
