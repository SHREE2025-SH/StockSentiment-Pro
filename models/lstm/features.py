"""
Feature engineering for the Bi-LSTM model.

Computes 26 technical indicators from raw OHLCV data.
All features are z-score normalised per-sequence (no data leakage).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Number of features produced — must match model n_features param
N_FEATURES = 25


def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Input:  DataFrame[Open, High, Low, Close, Volume], datetime index, sorted ascending.
    Output: DataFrame of 26 normalised feature columns (NaN warmup rows dropped).
    """
    f = pd.DataFrame(index=df.index)
    c, o, h, lo = df["Close"], df["Open"], df["High"], df["Low"]
    v = df["Volume"].replace(0, np.nan).ffill()

    # Price
    f["return_1"] = c.pct_change()
    f["log_return"] = np.log(c / c.shift(1))
    f["gap"] = (o - c.shift(1)) / c.shift(1)
    f["hl_range"] = (h - lo) / c
    f["body"] = (c - o) / c

    # Moving averages
    for w in [5, 10, 20]:
        f[f"sma_{w}_ratio"] = c / c.rolling(w).mean() - 1
    f["ema12_ratio"] = c / c.ewm(span=12).mean() - 1
    f["ema26_ratio"] = c / c.ewm(span=26).mean() - 1

    # RSI 14
    delta = c.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    f["rsi_14"] = (100 - 100 / (1 + gain / loss.replace(0, np.nan))) / 100

    # MACD
    ema12 = c.ewm(span=12).mean()
    ema26 = c.ewm(span=26).mean()
    macd = ema12 - ema26
    macd_sig = macd.ewm(span=9).mean()
    f["macd_line"] = macd / c
    f["macd_signal"] = macd_sig / c
    f["macd_hist"] = (macd - macd_sig) / c

    # Bollinger Bands
    sma20 = c.rolling(20).mean()
    std20 = c.rolling(20).std()
    upper, lower = sma20 + 2 * std20, sma20 - 2 * std20
    f["bb_pct_b"] = (c - lower) / (upper - lower + 1e-8)
    f["bb_width"] = (upper - lower) / sma20

    # ATR 14
    tr = pd.concat([(h - lo), (h - c.shift(1)).abs(), (lo - c.shift(1)).abs()], axis=1).max(axis=1)
    f["atr_14"] = tr.rolling(14).mean() / c

    # Volume
    f["volume_change"] = v.pct_change()
    f["volume_sma_ratio"] = v / v.rolling(20).mean() - 1
    obv = (np.sign(c.diff()) * v).fillna(0).cumsum()
    f["obv_norm"] = (obv - obv.rolling(20).mean()) / (obv.rolling(20).std() + 1e-8)

    # ADX
    plus_dm = h.diff().clip(lower=0)
    minus_dm = (-lo.diff()).clip(lower=0)
    atr14 = tr.rolling(14).mean()
    plus_di = 100 * plus_dm.rolling(14).mean() / (atr14 + 1e-8)
    minus_di = 100 * minus_dm.rolling(14).mean() / (atr14 + 1e-8)
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di + 1e-8)
    f["adx_14"] = dx.rolling(14).mean() / 100
    f["plus_di"] = plus_di / 100
    f["minus_di"] = minus_di / 100

    # Calendar
    dow = pd.Series(df.index.dayofweek, index=df.index).astype(float)
    f["dow_sin"] = np.sin(2 * np.pi * dow / 5)
    f["dow_cos"] = np.cos(2 * np.pi * dow / 5)

    assert f.shape[1] == N_FEATURES, f"Expected {N_FEATURES} features, got {f.shape[1]}"
    return f.replace([np.inf, -np.inf], np.nan).dropna()


def make_sequences(
    features: pd.DataFrame,
    seq_len: int = 60,
    horizon: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Sliding window sequences.
    Returns: X[N, seq_len, n_features], y_direction[N], y_delta[N]
    y_direction: 0=bearish(<-0.5%), 1=neutral, 2=bullish(>+0.5%)
    """
    arr = features.values
    X, y_dir, y_delta = [], [], []

    for i in range(seq_len, len(arr) - horizon):
        seq = arr[i - seq_len: i].copy()
        mu = seq.mean(axis=0, keepdims=True)
        sigma = seq.std(axis=0, keepdims=True) + 1e-8
        seq = (seq - mu) / sigma

        future_return = float(arr[i + horizon - 1, 0])   # return_1 column
        direction = 1
        if future_return > 0.005:
            direction = 2
        elif future_return < -0.005:
            direction = 0

        X.append(seq)
        y_dir.append(direction)
        y_delta.append(future_return)

    return (
        np.array(X, dtype=np.float32),
        np.array(y_dir, dtype=np.int64),
        np.array(y_delta, dtype=np.float32),
    )
