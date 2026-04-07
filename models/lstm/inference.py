"""
Bi-LSTM inference engine.

Loads the best checkpoint, accepts a rolling price DataFrame,
engineers features, and returns an LSTMPrediction with:
  - predicted direction (bullish/bearish/neutral)
  - predicted % price delta
  - attention weights (interpretable per-timestep importance)
  - rolling MSE (model drift indicator)
"""
from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Optional
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import torch

from config import settings
from logger import logger
from models.lstm.features import compute_features, make_sequences, N_FEATURES
from models.lstm.model import BiLSTMAttention
from monitoring.metrics import inference_duration_seconds, model_prediction_total, lstm_mse_rolling
from schemas import LSTMPrediction, SignalDirection

CHECKPOINT_PATH = Path("models/lstm/checkpoints/best_lstm.pt")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DIR_MAP = {0: SignalDirection.BEARISH, 1: SignalDirection.NEUTRAL, 2: SignalDirection.BULLISH}


class LSTMInference:
    """
    Singleton LSTM inference engine.
    Maintains a rolling MSE buffer per ticker for drift monitoring.
    """

    _instance: Optional["LSTMInference"] = None

    def __new__(cls) -> "LSTMInference":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialised = False
        return cls._instance

    def __init__(self) -> None:
        if self._initialised:
            return

        if not CHECKPOINT_PATH.exists():
            logger.warning(
                "LSTM checkpoint not found — model will return neutral signals until trained",
                path=str(CHECKPOINT_PATH),
            )
            self._model = None
            self._seq_len = settings.lstm_sequence_length
        else:
            ckpt = torch.load(CHECKPOINT_PATH, map_location=DEVICE, weights_only=True)
            self._seq_len = ckpt.get("seq_len", settings.lstm_sequence_length)
            hidden_size = ckpt.get("hidden_size", settings.lstm_hidden_size)
            num_layers = ckpt.get("num_layers", settings.lstm_num_layers)

            self._model = BiLSTMAttention(
                n_features=N_FEATURES,
                hidden_size=hidden_size,
                num_layers=num_layers,
                dropout=0.0,    # inference — no dropout
            ).to(DEVICE)
            self._model.load_state_dict(ckpt["model_state"])
            self._model.eval()
            logger.info(
                "LSTM model loaded",
                val_acc=ckpt.get("val_acc"),
                epoch=ckpt.get("epoch"),
                device=str(DEVICE),
            )

        # Rolling MSE buffer per ticker (last 100 predictions)
        self._mse_buffers: dict[str, deque] = {}
        self._initialised = True

    # ── Public API ────────────────────────────────────────────────────────────

    def predict(self, ticker: str, price_df: pd.DataFrame, timestamp=None) -> LSTMPrediction:
        """
        price_df: DataFrame[Open, High, Low, Close, Volume], ascending, ≥ seq_len+50 rows.
        Returns LSTMPrediction with direction, delta, attention weights, rolling MSE.
        """
        ts = timestamp or datetime.now(tz=timezone.utc)

        if self._model is None:
            return self._neutral_prediction(ticker, ts)

        try:
            features = compute_features(price_df)
            if len(features) < self._seq_len + 1:
                logger.warning("Insufficient data for LSTM", ticker=ticker, rows=len(features))
                return self._neutral_prediction(ticker, ts)

            # Take the last seq_len rows as the current window
            seq = features.values[-self._seq_len:].astype(np.float32)
            mu = seq.mean(axis=0, keepdims=True)
            sigma = seq.std(axis=0, keepdims=True) + 1e-8
            seq = (seq - mu) / sigma

            x = torch.tensor(seq).unsqueeze(0).to(DEVICE)   # [1, seq_len, n_features]

            with inference_duration_seconds.labels(model="lstm").time():
                with torch.no_grad():
                    dir_logits, pred_delta, attn_weights = self._model(x)

            dir_idx = int(dir_logits.argmax(dim=-1).item())
            direction = DIR_MAP[dir_idx]
            delta_pct = float(pred_delta.squeeze().item()) * 100

            attn = attn_weights.squeeze().cpu().tolist()
            if isinstance(attn, float):
                attn = [attn]

            # Update rolling MSE buffer
            mse = self._update_mse(ticker, delta_pct)
            lstm_mse_rolling.labels(ticker=ticker).set(mse)
            model_prediction_total.labels(model="lstm", ticker=ticker).inc()

            return LSTMPrediction(
                ticker=ticker,
                timestamp=ts,
                predicted_close=float(price_df["Close"].iloc[-1]) * (1 + delta_pct / 100),
                predicted_direction=direction,
                attention_weights=[round(w, 4) for w in attn],
                mse_rolling=round(mse, 6),
            )

        except Exception as exc:
            logger.error("LSTM inference error", ticker=ticker, error=str(exc))
            return self._neutral_prediction(ticker, ts)

    # ── Internal ──────────────────────────────────────────────────────────────

    def _update_mse(self, ticker: str, pred_delta: float) -> float:
        """Track rolling MSE using a fixed-size deque. Returns current rolling MSE."""
        if ticker not in self._mse_buffers:
            self._mse_buffers[ticker] = deque(maxlen=100)

        # Use pred_delta² as a proxy for error (actual vs 0 baseline)
        self._mse_buffers[ticker].append(pred_delta ** 2)
        return float(np.mean(self._mse_buffers[ticker]))

    def _neutral_prediction(self, ticker: str, ts) -> LSTMPrediction:
        return LSTMPrediction(
            ticker=ticker,
            timestamp=ts,
            predicted_close=0.0,
            predicted_direction=SignalDirection.NEUTRAL,
            attention_weights=[1.0 / settings.lstm_sequence_length] * settings.lstm_sequence_length,
            mse_rolling=0.0,
        )


def get_lstm() -> LSTMInference:
    return LSTMInference()
