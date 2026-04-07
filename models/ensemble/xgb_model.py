"""
XGBoost ensemble model.

Two sub-models trained together:
  1. XGBClassifier  — predicts direction (bearish/neutral/bullish)
                      from technical indicator features
  2. IsolationForest — unsupervised anomaly detection on the same
                       feature space; flags unusual market microstructure

Both models are saved to checkpoints/ as joblib files so they can be
loaded in the inference engine without re-training.

Usage:
    python -m models.ensemble.xgb_model --tickers AAPL MSFT --period 2y
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
import typer
import yfinance as yf
from sklearn.ensemble import IsolationForest
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from config import settings
from logger import logger
from models.lstm.features import compute_features   # reuse same feature set

app = typer.Typer()

CHECKPOINT_DIR = Path("models/ensemble/checkpoints")
XGB_PATH = CHECKPOINT_DIR / "xgb_classifier.joblib"
ISO_PATH = CHECKPOINT_DIR / "isolation_forest.joblib"
SCALER_PATH = CHECKPOINT_DIR / "scaler.joblib"

DIRECTION_MAP = {0: "bearish", 1: "neutral", 2: "bullish"}


# ── Feature engineering ───────────────────────────────────────────────────────

def make_flat_features(df: pd.DataFrame, horizon: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """
    Unlike LSTM sequences, XGBoost uses the latest snapshot of features.
    Returns X[N, n_features] and y[N] direction labels.
    """
    features = compute_features(df)
    arr = features.values
    X, y = [], []

    for i in range(len(arr) - horizon):
        future_return = arr[i + horizon, 0]   # return_1 col
        direction = 1
        if future_return > 0.005:
            direction = 2
        elif future_return < -0.005:
            direction = 0
        X.append(arr[i])
        y.append(direction)

    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int64)


def load_ticker_data(tickers: list[str], period: str = "2y") -> dict:
    data = {}
    for ticker in tickers:
        try:
            df = yf.download(ticker, period=period, interval="1d",
                             auto_adjust=True, progress=False)
            if not df.empty:
                data[ticker] = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
        except Exception as e:
            logger.error("Download failed", ticker=ticker, error=str(e))
    return data


# ── Training ──────────────────────────────────────────────────────────────────

@app.command()
def train(
    tickers: list[str] = typer.Option(None, help="Tickers (default: config)"),
    period: str = typer.Option("2y", help="yfinance period"),
    n_estimators: int = typer.Option(settings.xgb_n_estimators),
    max_depth: int = typer.Option(settings.xgb_max_depth),
    lr: float = typer.Option(settings.xgb_learning_rate),
    contamination: float = typer.Option(0.05, help="IsolationForest contamination ratio"),
    cv_folds: int = typer.Option(5, help="Cross-validation folds"),
) -> None:
    tickers = tickers or settings.tickers
    logger.info("XGBoost ensemble training", tickers=tickers)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    # ── Collect data across all tickers ──────────────────────────────────────
    ticker_data = load_ticker_data(tickers, period=period)
    all_X, all_y = [], []

    for ticker, df in ticker_data.items():
        try:
            X, y = make_flat_features(df)
            all_X.append(X)
            all_y.append(y)
            logger.debug(f"{ticker}: {len(X)} samples")
        except Exception as e:
            logger.error("Feature engineering failed", ticker=ticker, error=str(e))

    if not all_X:
        raise RuntimeError("No data to train on")

    X_all = np.concatenate(all_X)
    y_all = np.concatenate(all_y)

    # Replace inf/nan
    X_all = np.nan_to_num(X_all, nan=0.0, posinf=0.0, neginf=0.0)

    logger.info(f"Total samples: {len(X_all)}, class dist: {np.bincount(y_all).tolist()}")

    # ── Scale features ────────────────────────────────────────────────────────
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_all)

    # ── Stratified k-fold CV ──────────────────────────────────────────────────
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    cv_scores = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(X_scaled, y_all)):
        X_tr, X_val = X_scaled[train_idx], X_scaled[val_idx]
        y_tr, y_val = y_all[train_idx], y_all[val_idx]

        clf = XGBClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=lr,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=3,
            gamma=0.1,
            reg_alpha=0.1,
            reg_lambda=1.0,
            use_label_encoder=False,
            eval_metric="mlogloss",
            random_state=42,
            n_jobs=-1,
            early_stopping_rounds=20,
        )
        clf.fit(
            X_tr, y_tr,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )
        val_preds = clf.predict(X_val)
        score = f1_score(y_val, val_preds, average="macro")
        cv_scores.append(score)
        logger.info(f"Fold {fold+1}/{cv_folds} — F1 macro: {score:.4f}")

    logger.info(f"CV F1 macro: {np.mean(cv_scores):.4f} ± {np.std(cv_scores):.4f}")

    # ── Final model on full data ──────────────────────────────────────────────
    final_clf = XGBClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=lr,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=3,
        gamma=0.1,
        reg_alpha=0.1,
        reg_lambda=1.0,
        use_label_encoder=False,
        eval_metric="mlogloss",
        random_state=42,
        n_jobs=-1,
    )
    final_clf.fit(X_scaled, y_all, verbose=False)

    # Classification report on full set (train metric — for reference only)
    y_pred_full = final_clf.predict(X_scaled)
    report = classification_report(y_all, y_pred_full, target_names=["bearish", "neutral", "bullish"])
    print(f"\nFull-data classification report:\n{report}")

    # Feature importances
    feat_names = compute_features(
        list(ticker_data.values())[0]
    ).columns.tolist()
    importances = dict(zip(feat_names, final_clf.feature_importances_.tolist()))
    top5 = sorted(importances.items(), key=lambda x: x[1], reverse=True)[:5]
    logger.info("Top 5 feature importances", **dict(top5))

    # ── Isolation Forest ─────────────────────────────────────────────────────
    iso = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        max_features=0.8,
        random_state=42,
        n_jobs=-1,
    )
    iso.fit(X_scaled)
    anomaly_scores = iso.score_samples(X_scaled)
    logger.info(
        "IsolationForest fitted",
        anomaly_rate=f"{(iso.predict(X_scaled) == -1).mean():.3f}",
        score_range=f"[{anomaly_scores.min():.3f}, {anomaly_scores.max():.3f}]",
    )

    # ── Save ──────────────────────────────────────────────────────────────────
    joblib.dump(final_clf, XGB_PATH)
    joblib.dump(iso, ISO_PATH)
    joblib.dump(scaler, SCALER_PATH)
    logger.info("Models saved", xgb=str(XGB_PATH), iso=str(ISO_PATH))


if __name__ == "__main__":
    app()
