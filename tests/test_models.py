"""
Tests for Step 3 — FinBERT data loading + Bi-LSTM architecture + feature engineering.
All heavy model I/O is mocked — suite runs in under 10 seconds.
"""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
import torch

from schemas import SentimentLabel, SignalDirection


# ── FinBERT data utilities ────────────────────────────────────────────────────

class TestFinBERTDataLoading:
    def test_synthetic_fallback_has_all_classes(self):
        from models.finbert.trainer import _synthetic_fallback, LABEL2ID
        records = _synthetic_fallback()
        labels = {r["label"] for r in records}
        assert labels == {"positive", "negative", "neutral"}
        for r in records:
            assert r["label"] in LABEL2ID
            assert len(r["text"]) > 0

    def test_compute_metrics_perfect(self):
        from models.finbert.trainer import compute_metrics
        logits = np.array([[0.1, 0.2, 0.7], [0.8, 0.1, 0.1], [0.1, 0.7, 0.2]])
        labels = np.array([2, 0, 1])
        result = compute_metrics((logits, labels))
        assert result["accuracy"] == 1.0
        assert result["f1_macro"] == pytest.approx(1.0)

    def test_compute_metrics_partial(self):
        from models.finbert.trainer import compute_metrics
        logits = np.array([[0.1, 0.2, 0.7], [0.8, 0.1, 0.1]])
        labels = np.array([2, 2])
        result = compute_metrics((logits, labels))
        assert result["accuracy"] == 0.5


# ── FinBERT inference (mocked) ────────────────────────────────────────────────

class TestFinBERTInference:
    def _make_inf(self, mock_pipeline, mock_path):
        mock_path.exists.return_value = False
        mock_pipe = MagicMock()
        mock_pipe.return_value = [
            [{"label": "positive", "score": 0.75},
             {"label": "negative", "score": 0.15},
             {"label": "neutral",  "score": 0.10}]
        ]
        mock_pipeline.return_value = mock_pipe
        from models.finbert.inference import FinBERTInference
        FinBERTInference._instance = None
        return FinBERTInference(), mock_pipe

    @patch("models.finbert.inference.pipeline")
    @patch("models.finbert.inference._FINETUNED")
    def test_score_texts_structure(self, mock_path, mock_pipeline):
        inf, _ = self._make_inf(mock_pipeline, mock_path)
        results = inf.score_texts(["Apple beats earnings"])
        assert len(results) == 1
        s = results[0]
        assert set(s.keys()) == {"positive", "negative", "neutral"}
        total = s["positive"] + s["negative"] + s["neutral"]
        assert abs(total - 1.0) < 0.02

    @patch("models.finbert.inference.pipeline")
    @patch("models.finbert.inference._FINETUNED")
    def test_aggregate_positive_label(self, mock_path, mock_pipeline, now):
        mock_path.exists.return_value = False
        mock_pipe = MagicMock()
        mock_pipe.return_value = [
            [{"label": "positive", "score": 0.9},
             {"label": "negative", "score": 0.05},
             {"label": "neutral",  "score": 0.05}]
        ] * 3
        mock_pipeline.return_value = mock_pipe
        from models.finbert.inference import FinBERTInference
        FinBERTInference._instance = None
        inf = FinBERTInference()
        score = inf.aggregate("AAPL", ["text1", "text2", "text3"], timestamp=now)
        assert score.label == SentimentLabel.POSITIVE
        assert score.source_count == 3
        assert 0 < score.confidence <= 1.0

    @patch("models.finbert.inference.pipeline")
    @patch("models.finbert.inference._FINETUNED")
    def test_aggregate_empty_is_neutral(self, mock_path, mock_pipeline, now):
        mock_path.exists.return_value = False
        mock_pipeline.return_value = MagicMock()
        from models.finbert.inference import FinBERTInference
        FinBERTInference._instance = None
        inf = FinBERTInference()
        score = inf.aggregate("MSFT", [], timestamp=now)
        assert score.label == SentimentLabel.NEUTRAL
        assert score.source_count == 0


# ── BiLSTM model architecture ─────────────────────────────────────────────────

class TestBiLSTMModel:
    @pytest.fixture
    def small_model(self):
        from models.lstm.model import BiLSTMAttention
        model = BiLSTMAttention(n_features=26, hidden_size=32, num_layers=1, dropout=0.0)
        model.eval()
        return model

    def test_forward_output_shapes(self, small_model):
        x = torch.randn(4, 60, 26)
        with torch.no_grad():
            dir_logits, price_delta, attn = small_model(x)
        assert dir_logits.shape == (4, 3)
        assert price_delta.shape == (4, 1)
        assert attn.shape == (4, 60)

    def test_attention_non_negative(self, small_model):
        x = torch.randn(2, 30, 26)
        with torch.no_grad():
            _, _, attn = small_model(x)
        assert (attn >= 0).all()

    def test_logits_finite(self, small_model):
        x = torch.randn(3, 60, 26)
        with torch.no_grad():
            dir_logits, _, _ = small_model(x)
        assert torch.isfinite(dir_logits).all()

    def test_batch_size_1(self, small_model):
        x = torch.randn(1, 60, 26)
        with torch.no_grad():
            dir_logits, delta, attn = small_model(x)
        assert dir_logits.shape == (1, 3)

    def test_parameter_count(self):
        from models.lstm.model import BiLSTMAttention
        model = BiLSTMAttention(n_features=26, hidden_size=256, num_layers=3)
        count = model.count_parameters()
        assert 500_000 < count < 15_000_000, f"Unexpected: {count:,}"

    def test_gradient_flows(self):
        from models.lstm.model import BiLSTMAttention
        model = BiLSTMAttention(n_features=26, hidden_size=32, num_layers=1, dropout=0.0)
        x = torch.randn(2, 30, 26)
        dir_logits, delta, _ = model(x)
        loss = dir_logits.sum() + delta.sum()
        loss.backward()
        for name, param in model.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"No gradient for {name}"


# ── Feature engineering ───────────────────────────────────────────────────────

class TestFeatureEngineering:
    @pytest.fixture
    def ohlcv_200(self):
        np.random.seed(42)
        n = 200
        idx = pd.date_range("2023-01-01", periods=n, freq="B")
        close = 150 + np.cumsum(np.random.randn(n) * 0.5)
        high = close + np.abs(np.random.randn(n) * 0.3)
        low = close - np.abs(np.random.randn(n) * 0.3)
        open_ = close + np.random.randn(n) * 0.2
        volume = np.random.randint(1_000_000, 10_000_000, n).astype(float)
        return pd.DataFrame(
            {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume},
            index=idx
        )

    def test_returns_26_features(self, ohlcv_200):
        from models.lstm.features import compute_features, N_FEATURES
        f = compute_features(ohlcv_200)
        assert f.shape[1] == N_FEATURES

    def test_no_nan_after_dropna(self, ohlcv_200):
        from models.lstm.features import compute_features
        f = compute_features(ohlcv_200)
        assert not f.isna().any().any()

    def test_no_inf(self, ohlcv_200):
        from models.lstm.features import compute_features
        f = compute_features(ohlcv_200)
        assert np.isfinite(f.values).all()

    def test_sequence_shapes(self, ohlcv_200):
        from models.lstm.features import compute_features, make_sequences, N_FEATURES
        f = compute_features(ohlcv_200)
        X, y_dir, y_delta = make_sequences(f, seq_len=30)
        assert X.ndim == 3
        assert X.shape[1] == 30
        assert X.shape[2] == N_FEATURES
        assert len(X) == len(y_dir) == len(y_delta)

    def test_direction_labels_valid(self, ohlcv_200):
        from models.lstm.features import compute_features, make_sequences
        f = compute_features(ohlcv_200)
        _, y_dir, _ = make_sequences(f, seq_len=30)
        assert set(y_dir.tolist()).issubset({0, 1, 2})

    def test_sequences_roughly_normalised(self, ohlcv_200):
        from models.lstm.features import compute_features, make_sequences
        f = compute_features(ohlcv_200)
        X, _, _ = make_sequences(f, seq_len=30)
        means = X.mean(axis=1)
        assert np.abs(means).mean() < 0.2, "Sequences not normalised — mean too large"
