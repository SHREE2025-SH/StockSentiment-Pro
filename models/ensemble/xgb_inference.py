"""
XGBoost ensemble inference engine.

Loads XGBClassifier + IsolationForest + StandardScaler from checkpoints.
Accepts a price DataFrame, engineers features, returns an XGBSignal with:
  - Direction probability (bullish/bearish/neutral)
  - Top-5 feature importances
  - Anomaly score from IsolationForest
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd

from config import settings
from logger import logger
from models.lstm.features import compute_features
from monitoring.metrics import (
    anomaly_detected_total,
    inference_duration_seconds,
    model_prediction_total,
)
from schemas import SignalDirection, XGBSignal

CHECKPOINT_DIR = Path("models/ensemble/checkpoints")
XGB_PATH = CHECKPOINT_DIR / "xgb_classifier.joblib"
ISO_PATH = CHECKPOINT_DIR / "isolation_forest.joblib"
SCALER_PATH = CHECKPOINT_DIR / "scaler.joblib"

DIR_MAP = {0: SignalDirection.BEARISH, 1: SignalDirection.NEUTRAL, 2: SignalDirection.BULLISH}
ANOMALY_THRESHOLD = 0.5


class XGBInference:
    """
    Singleton XGBoost inference engine.

    Falls back to neutral signals gracefully when no checkpoint exists
    (before first training run).
    """

    _instance: Optional["XGBInference"] = None

    def __new__(cls) -> "XGBInference":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialised = False
        return cls._instance

    def __init__(self) -> None:
        if self._initialised:
            return

        self._clf = None
        self._iso = None
        self._scaler = None
        self._feature_names: list[str] = []

        if XGB_PATH.exists() and ISO_PATH.exists() and SCALER_PATH.exists():
            try:
                self._clf = joblib.load(XGB_PATH)
                self._iso = joblib.load(ISO_PATH)
                self._scaler = joblib.load(SCALER_PATH)
                logger.info("XGBoost ensemble loaded from checkpoints")
            except Exception as exc:
                logger.error("Failed to load XGBoost checkpoints", error=str(exc))
        else:
            logger.warning(
                "XGBoost checkpoints not found — returning neutral signals until trained",
                path=str(CHECKPOINT_DIR),
            )

        self._initialised = True

    # ── Public API ────────────────────────────────────────────────────────────

    def predict(self, ticker: str, price_df: pd.DataFrame, timestamp=None) -> XGBSignal:
        """
        price_df: DataFrame[Open, High, Low, Close, Volume], ≥50 rows, ascending.
        Returns XGBSignal with direction, probability, importances, anomaly score.
        """
        ts = timestamp or datetime.now(tz=timezone.utc)

        if self._clf is None:
            return self._neutral_signal(ticker, ts)

        try:
            features = compute_features(price_df)
            if features.empty:
                return self._neutral_signal(ticker, ts)

            # Use the latest row as the current feature snapshot
            x_raw = features.values[-1:].astype(np.float32)
            x_raw = np.nan_to_num(x_raw, nan=0.0, posinf=0.0, neginf=0.0)
            feat_names = features.columns.tolist()

            with inference_duration_seconds.labels(model="xgboost").time():
                x_scaled = self._scaler.transform(x_raw)

                # Direction probabilities [bearish, neutral, bullish]
                proba = self._clf.predict_proba(x_scaled)[0]
                dir_idx = int(np.argmax(proba))
                direction = DIR_MAP[dir_idx]
                probability = float(proba[dir_idx])

                # Anomaly score: score_samples returns negative values;
                # we normalise to [0,1] where >0.5 = anomalous
                raw_score = float(self._iso.score_samples(x_scaled)[0])
                # score_samples: more negative = more anomalous
                # typical range ~ [-0.7, 0.1]; map to [0,1]
                anomaly_score = float(np.clip((-raw_score - 0.0) / 0.7, 0.0, 1.0))
                is_anomaly = anomaly_score > ANOMALY_THRESHOLD

            # Feature importances — top features only
            importances = {}
            if hasattr(self._clf, "feature_importances_"):
                raw_imp = self._clf.feature_importances_
                top_idx = np.argsort(raw_imp)[::-1][:5]
                for idx in top_idx:
                    if idx < len(feat_names):
                        importances[feat_names[idx]] = round(float(raw_imp[idx]), 4)

            if is_anomaly:
                anomaly_detected_total.labels(ticker=ticker).inc()
                logger.warning("Anomaly detected", ticker=ticker, score=anomaly_score)

            model_prediction_total.labels(model="xgboost", ticker=ticker).inc()

            return XGBSignal(
                ticker=ticker,
                timestamp=ts,
                direction=direction,
                probability=round(probability, 4),
                feature_importances=importances,
                anomaly_score=round(anomaly_score, 4),
            )

        except Exception as exc:
            logger.error("XGBoost inference error", ticker=ticker, error=str(exc))
            return self._neutral_signal(ticker, ts)

    # ── Internal ──────────────────────────────────────────────────────────────

    @staticmethod
    def _neutral_signal(ticker: str, ts) -> XGBSignal:
        return XGBSignal(
            ticker=ticker,
            timestamp=ts,
            direction=SignalDirection.NEUTRAL,
            probability=0.333,
            feature_importances={},
            anomaly_score=0.0,
        )


def get_xgb() -> XGBInference:
    """Return the XGBoost singleton (lazy-loaded on first call)."""
    return XGBInference()
